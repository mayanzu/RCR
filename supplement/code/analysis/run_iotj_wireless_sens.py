"""Unified TDMA wireless rate degradation (B in {0.5, 0.75}) and heterogeneous payload sensitivity benchmark.

Uses the exact frozen unified policy (beta=0, use_exposure=False, end_to_end_budget=True, 0.1 s soft budget),
grid seeds 20463000-20463029, and independent slot-by-slot TDMA network audit.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "code"
sys.path[:0] = [str(CODE), str(CODE / "baselines"), str(ROOT / "supplement/code/osm_hefei")]

from rosr.boot import EPS, model
from rosr.comparison import DensityPolicy, JointLnsPolicy
from rosr.network_audit import check_episode as check_network_episode
from rosr.network_model import NetworkEnv
from rosr.policy import RosrPolicy
from rosr.transmission import Uplink
from lit_dpso import DpsoPolicy
from lit_lyapunov import LyapunovPolicy
from reanalyse_paired_results import holm
from run_protected_nosearch import paired_stats

GRID_SEEDS = list(range(20463000, 20463030))
OUT_DIR = ROOT.parent / (ROOT.name + "_runs") / "extended_results"
METHODS = ("rcr", "no_search", "density", "joint_dr", "dpso", "lyapunov")

# Heterogeneous payload tied to sensing/inference tier:
# w=0.5 (light telemetry) -> 0.1 min, w=1.0 (camera) -> 0.2 min, w=1.5 (high-res/LiDAR) -> 0.4 min
PAYLOAD_MAP = {0.5: 0.1, 1.0: 0.2, 1.5: 0.4}


def gen_tasks(seed: int, hetero: bool):
    prof = next(p for p in model.PROFILES if p.name == "coupled_primary")
    tasks, vehicles = model.generate(seed, prof, n_vehicles=8)
    if hetero:
        tasks = [replace(t, upload=PAYLOAD_MAP.get(round(t.work, 1), t.upload)) for t in tasks]
    return tasks, vehicles, prof


def tdma_clairvoyant_ub(tasks, mult: float, rate: float, n_vehicles: int = 8) -> float:
    uplink = Uplink(n_vehicles, slot=0.025, rate=rate)
    total_v = sum(t.value for t in tasks)
    feas_tasks, jobs = [], []
    for t in tasks:
        min_up = uplink.finish_time(0, 0.0, t.upload)
        r_min = t.release + t.service + min_up
        q = t.work * mult
        if r_min + q <= t.deadline + EPS:
            feas_tasks.append(t)
            jobs.append((r_min, t.deadline, q))
    if not feas_tasks:
        return 0.0
    starts = sorted({r for r, _, _ in jobs} | {max(0.0, d - q) for _, d, q in jobs})
    ends = sorted({d for _, d, _ in jobs} | {r + q for r, _, q in jobs})
    r_arr = np.array([x[0] for x in jobs])
    d_arr = np.array([x[1] for x in jobs])
    q_arr = np.array([x[2] for x in jobs])
    rows, rhs = [], []
    for a in starts:
        for b in ends:
            if b <= a + 1e-9:
                continue
            ov = np.maximum(0.0, np.minimum(np.minimum(q_arr, b - a),
                                            np.minimum(r_arr + q_arr - a, b - (d_arr + EPS) + q_arr)))
            if ov.sum() > (b - a) + 1e-9:
                rows.append(ov)
                rhs.append(b - a)
    if not rows:
        return 100.0 * sum(t.value for t in feas_tasks) / total_v
    c = -np.array([t.value for t in feas_tasks], dtype=float)
    res = linprog(c, A_ub=np.asarray(rows, dtype=float), b_ub=np.asarray(rhs, dtype=float),
                  bounds=(0.0, 1.0), method="highs", options={"threads": 1})
    return 100.0 * float(-res.fun) / total_v


def make_policy(method: str, seed: int):
    if method == "rcr":
        return RosrPolicy(seed=seed, seconds=0.1, beta=0, use_exposure=False,
                          end_to_end_budget=True, enable_search=True,
                          conflict_cuts=True, strengthen_conflicts=True)
    if method == "no_search":
        return RosrPolicy(seed=seed, seconds=0.1, beta=0, use_exposure=False,
                          end_to_end_budget=True, enable_search=False)
    if method == "density":
        return DensityPolicy()
    if method == "joint_dr":
        return JointLnsPolicy(seconds=0.1, end_to_end_budget=True)
    if method == "dpso":
        return DpsoPolicy(seconds=0.1, seed=seed)
    if method == "lyapunov":
        return LyapunovPolicy(seed=seed)
    raise ValueError(method)


def worker(job):
    wname, rate, hetero, seed = job
    tasks, vehicles, prof = gen_tasks(seed, hetero)
    stream_hash = model.signature(tasks, vehicles)
    offset = seed % len(METHODS)
    ordered = METHODS[offset:] + METHODS[:offset]
    rows = []
    for method in ordered:
        pol = make_policy(method, seed)
        env = NetworkEnv(tasks, vehicles, prof.edge_multiplier, Uplink(len(vehicles), slot=0.025, rate=rate))
        latencies = []
        while not env.done:
            t0 = time.perf_counter()
            plan = pol(env.snapshot())
            dt = time.perf_counter() - t0
            latencies.append(1000.0 * dt)
            env.planning_seconds += dt
            env.apply(plan)
            env.advance()
        summ, tasks_out, events = env.results()
        check_network_episode(tasks, vehicles, prof.edge_multiplier, env.uplink, summ, tasks_out, events)
        decisions = getattr(pol, "decisions", [])
        rows.append(dict(
            workload=wname, rate=rate, hetero=int(hetero), seed=seed, method=method,
            stream_hash=stream_hash,
            value_percent=100.0 * summ["value_rate"],
            count_percent=100.0 * summ["count_rate"],
            downstream_lost_percent=100.0 * summ["downstream_lost_value_rate"],
            episode_seconds=sum(latencies) / 1000.0,
            decisions=len(latencies),
            event_p99_ms=float(np.percentile(latencies, 99)),
            exceed_budget=sum(x > 100.0 for x in latencies),
            interval_rows=sum(d.get("meta", {}).get("horn_cuts", 0) for d in decisions),
            conflict_rows=sum(d.get("meta", {}).get("no_good_cuts", 0) for d in decisions),
        ))
    return rows


def main():
    t0 = time.perf_counter()
    specs = [
        ("tdma_rate_075", 0.75, False),
        ("tdma_rate_050", 0.50, False),
        ("tdma_hetero",   1.00, True),
    ]
    ubs = {}
    for wname, rate, hetero in specs:
        vals = []
        for s in GRID_SEEDS:
            tasks, _, prof = gen_tasks(s, hetero)
            vals.append(tdma_clairvoyant_ub(tasks, prof.edge_multiplier, rate))
        ubs[wname] = dict(mean=float(np.mean(vals)), n=len(vals))
        print(f"UB {wname:16s}: {np.mean(vals):.2f}%", flush=True)

    jobs = [(wname, rate, hetero, s) for wname, rate, hetero in specs for s in GRID_SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(worker, j) for j in jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if idx % 15 == 0 or idx == len(jobs):
                print(f"Progress: {idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "tdma_wireless_sens_observations.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["workload"], r["seed"], r["method"])))

    by_group = {}
    for r in rows:
        by_group.setdefault(r["workload"], {}).setdefault(r["seed"], {})[r["method"]] = r

    arms, paired = [], []
    for g, by_seed in sorted(by_group.items()):
        seeds = sorted(by_seed)
        for m in METHODS:
            ms = [by_seed[s][m] for s in seeds]
            arms.append(dict(
                group=g, method=m, n=len(ms),
                value_percent=float(np.mean([x["value_percent"] for x in ms])),
                downstream_lost_percent=float(np.mean([x["downstream_lost_percent"] for x in ms])),
                episode_seconds=float(np.mean([x["episode_seconds"] for x in ms])),
                event_p99_ms=float(np.mean([x["event_p99_ms"] for x in ms])),
                exceed_percent=100.0 * sum(x["exceed_budget"] for x in ms) / max(1, sum(x["decisions"] for x in ms)),
                total_conflict_rows=int(sum(x["conflict_rows"] for x in ms)),
            ))
        for ctrl in ("no_search", "density", "joint_dr", "dpso", "lyapunov"):
            a = [by_seed[s]["rcr"]["value_percent"] for s in seeds]
            b = [by_seed[s][ctrl]["value_percent"] for s in seeds]
            st = paired_stats(a, b, percent_decimals=10)
            paired.append(dict(
                group=g, treatment="rcr", control=ctrl, n=len(seeds),
                value_pp=st["mean"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                wtl=st["wtl"], p_unadjusted=st["p_wilcoxon"],
            ))
    holm(paired)
    out = dict(ubs=ubs, arms=arms, paired=paired)
    (OUT_DIR / "tdma_wireless_sens_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for a in arms:
        print(f"  {a['group']:16s} {a['method']:10s}: val={a['value_percent']:6.2f}% plan={a['episode_seconds']:5.2f}s ov={a['exceed_percent']:5.2f}%", flush=True)
    for p in paired:
        print(f"  paired {p['group']:16s} rcr-{p['control']:10s}: {p['value_pp']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] p_holm={p['p_holm']:.4g}", flush=True)


if __name__ == "__main__":
    main()
