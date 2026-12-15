"""Unified IEEE IoTJ experimental additions on the frozen unified protocol and seeds.

All experiments use the exact unified policy (beta=0, use_exposure=False,
end_to_end_budget=True) and unified seeds (grid: 20463000-20463029,
Hefei: 20464000-20464029).

Subcommands / flags:
  --part ub         Offline clairvoyant energetic LP upper bounds
  --part tdma       Unified TDMA reserved-uplink benchmark (4 workloads x 6 methods x 30 streams)
  --part cuts       Tighter-budget (30ms, 50ms) cut-family ablation on edge_dominant
  --part mono       Unified matched-snapshot monolithic MILP vs LBBD (single-thread)
  --part all        Run all parts in order
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "code"
sys.path[:0] = [str(CODE), str(CODE / "baselines"), str(ROOT / "supplement/code/osm_hefei")]

from rosr.boot import EPS, audit, model
from rosr.capacity import mandatory_overlap
from rosr.comparison import DensityPolicy, JointLnsPolicy
from rosr.network_audit import check_episode as check_network_episode
from rosr.network_model import NetworkEnv, Scenario, generate as generate_scenario
from rosr.policy import RosrPolicy
from rosr.transmission import Uplink
from lit_dpso import DpsoPolicy
from lit_lyapunov import LyapunovPolicy
from reanalyse_paired_results import holm
from run_protected_nosearch import paired_stats
import run_matched_monolithic as mono_mod
import rosr.policy as policy_module

GRID_SEEDS = list(range(20463000, 20463030))
HEFEI_SEEDS = list(range(20464000, 20464030))
OUT_DIR = ROOT.parent / (ROOT.name + "_runs") / "extended_results"


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Part 1: Offline Clairvoyant Energetic LP Upper Bound
# ---------------------------------------------------------------------------
def offline_clairvoyant_ub(tasks, multiplier: float, tdma: bool = False, n_vehicles: int = 8) -> float:
    """Provable offline clairvoyant upper bound via Baptiste-Demassey energetic LP.

    Even with zero travel time and full clairvoyance, task j cannot reach the edge
    server before r_j + p_j + min_upload_j, and nonpreemptive execution in [a, b]
    requires at least mandatory_overlap(r_min, d_j, q_j, a, b) server time.
    """
    uplink = Uplink(n_vehicles, slot=0.025, rate=1.0) if tdma else None
    total_v = sum(t.value for t in tasks)
    feas_tasks = []
    jobs = []
    for t in tasks:
        min_up = uplink.finish_time(0, 0.0, t.upload) if tdma else t.upload
        r_min = t.release + t.service + min_up
        q = t.work * multiplier
        if r_min + q <= t.deadline + EPS:
            feas_tasks.append(t)
            jobs.append((r_min, t.deadline, q))
    if not feas_tasks:
        return 0.0

    starts = sorted({r for r, _, _ in jobs} | {max(0.0, d - q) for _, d, q in jobs})
    ends = sorted({d for _, d, _ in jobs} | {r + q for r, _, q in jobs})
    rows, rhs = [], []
    # Keep intervals where aggregate mandatory overlap exceeds interval length
    r_arr = np.array([x[0] for x in jobs])
    d_arr = np.array([x[1] for x in jobs])
    q_arr = np.array([x[2] for x in jobs])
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
    if not res.success:
        raise RuntimeError(f"Clairvoyant LP failed: {res.message}")
    # Dual-certified upper bound (exact LP optimum)
    return 100.0 * float(-res.fun) / total_v


def run_ub():
    print("=== Part 1: Offline Clairvoyant Upper Bounds ===", flush=True)
    summary = {"grid": {}, "sweep": {}, "tdma": {}, "hefei": {}}

    # Grid 5 reference profiles
    for prof in model.PROFILES:
        vals = [offline_clairvoyant_ub(model.generate(s, prof)[0], prof.edge_multiplier, tdma=False)
                for s in GRID_SEEDS]
        summary["grid"][prof.name] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)),
                                          min=float(np.min(vals)), max=float(np.max(vals)), n=len(vals))
        print(f"  grid/{prof.name:20s}: UB = {np.mean(vals):.2f}%", flush=True)

    # Sweep multipliers
    for mult in (1.0, 2.0, 3.0):
        prof = model.Profile(f"edge_m{mult:.1f}", edge_multiplier=mult)
        vals = [offline_clairvoyant_ub(model.generate(s, prof)[0], mult, tdma=False) for s in GRID_SEEDS]
        summary["sweep"][prof.name] = dict(mean=float(np.mean(vals)), n=len(vals))
        print(f"  sweep/{prof.name:19s}: UB = {np.mean(vals):.2f}%", flush=True)

    # TDMA workloads
    tdma_specs = [
        ("primary_tdma", next(p for p in model.PROFILES if p.name == "coupled_primary"), False, False),
        ("edge_limited_tdma", next(p for p in model.PROFILES if p.name == "edge_dominant"), False, False),
        ("tight_deadlines_tdma", next(p for p in model.PROFILES if p.name == "tighter_deadlines"), False, False),
        ("burst_corr_tdma", next(p for p in model.PROFILES if p.name == "coupled_primary"), True, True),
    ]
    for wname, prof, batch, corr in tdma_specs:
        vals = []
        for s in GRID_SEEDS:
            tasks, _ = _gen_tdma_tasks(s, prof, batch, corr)
            vals.append(offline_clairvoyant_ub(tasks, prof.edge_multiplier, tdma=True))
        summary["tdma"][wname] = dict(mean=float(np.mean(vals)), n=len(vals))
        print(f"  tdma/{wname:20s}: UB = {np.mean(vals):.2f}%", flush=True)

    # Hefei (same task generation, road network only changes travel)
    for pname in ("coupled_primary", "edge_dominant", "tighter_deadlines"):
        prof = next(p for p in model.PROFILES if p.name == pname)
        vals = [offline_clairvoyant_ub(model.generate(s, prof)[0], prof.edge_multiplier, tdma=False)
                for s in HEFEI_SEEDS]
        summary["hefei"][pname] = dict(mean=float(np.mean(vals)), n=len(vals))
        print(f"  hefei/{pname:19s}: UB = {np.mean(vals):.2f}%", flush=True)

    write_json(OUT_DIR / "ub_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Part 2: Unified TDMA Reserved-Uplink Benchmark
# ---------------------------------------------------------------------------
def _gen_tdma_tasks(seed: int, profile, batch: bool, correlated: bool):
    tasks, vehicles = model.generate(seed, profile, n_vehicles=8)
    if batch:
        tasks = [replace(t, release=(t.release // 5) * 5,
                         deadline=t.deadline - t.release + (t.release // 5) * 5) for t in tasks]
    if correlated:
        ranked = sorted(tasks, key=lambda t: (t.service + profile.edge_multiplier * t.work, t.task_id))
        priorities = sorted(t.value for t in tasks)
        values = {t.task_id: v for t, v in zip(ranked, priorities)}
        tasks = [replace(t, value=values[t.task_id]) for t in tasks]
    return tasks, vehicles


def _make_tdma_policy(method: str, seed: int, budget: float = 0.1):
    if method == "rcr":
        return RosrPolicy(seed=seed, seconds=budget, beta=0, use_exposure=False,
                          end_to_end_budget=True, enable_search=True,
                          conflict_cuts=True, strengthen_conflicts=True)
    if method == "no_search":
        return RosrPolicy(seed=seed, seconds=budget, beta=0, use_exposure=False,
                          end_to_end_budget=True, enable_search=False)
    if method == "density":
        return DensityPolicy()
    if method == "joint_dr":
        return JointLnsPolicy(seconds=budget, end_to_end_budget=True)
    if method == "dpso":
        return DpsoPolicy(seconds=budget, seed=seed)
    if method == "lyapunov":
        return LyapunovPolicy(seed=seed)
    raise ValueError(f"Unknown TDMA method: {method}")


def _tdma_worker(job):
    wname, prof_name, batch, corr, seed, methods = job
    prof = next(p for p in model.PROFILES if p.name == prof_name)
    tasks, vehicles = _gen_tdma_tasks(seed, prof, batch, corr)
    stream_hash = model.signature(tasks, vehicles)
    offset = seed % len(methods)
    ordered = methods[offset:] + methods[:offset]
    rows = []
    for method in ordered:
        pol = _make_tdma_policy(method, seed, 0.1)
        env = NetworkEnv(tasks, vehicles, prof.edge_multiplier, Uplink(len(vehicles), slot=0.025, rate=1.0))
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
            workload=wname, seed=seed, method=method, stream_hash=stream_hash,
            value_percent=100.0 * summ["value_rate"],
            count_percent=100.0 * summ["count_rate"],
            downstream_lost_percent=100.0 * summ["downstream_lost_value_rate"],
            wasted_vehicle_minutes=summ["wasted_capture_time"],
            episode_seconds=sum(latencies) / 1000.0,
            decisions=len(latencies),
            event_p99_ms=float(np.percentile(latencies, 99)),
            exceed_budget=sum(x > 100.0 for x in latencies),
            interval_rows=sum(d.get("meta", {}).get("horn_cuts", 0) for d in decisions),
            conflict_rows=sum(d.get("meta", {}).get("no_good_cuts", 0) for d in decisions),
        ))
    return rows


def _summarize_paired(rows, group_key, treatment, controls):
    by_group = {}
    for r in rows:
        by_group.setdefault(r[group_key], {}).setdefault(r["seed"], {})[r["method"]] = r

    arms = []
    for g, by_seed in sorted(by_group.items()):
        methods = sorted({m for d in by_seed.values() for m in d})
        for m in methods:
            ms = [by_seed[s][m] for s in sorted(by_seed)]
            arms.append(dict(
                group=g, method=m, n=len(ms),
                value_percent=float(np.mean([x["value_percent"] for x in ms])),
                count_percent=float(np.mean([x["count_percent"] for x in ms])),
                downstream_lost_percent=float(np.mean([x["downstream_lost_percent"] for x in ms])),
                episode_seconds=float(np.mean([x["episode_seconds"] for x in ms])),
                event_p99_ms=float(np.mean([x["event_p99_ms"] for x in ms])),
                exceed_percent=100.0 * sum(x["exceed_budget"] for x in ms) / max(1, sum(x["decisions"] for x in ms)),
                total_conflict_rows=int(sum(x["conflict_rows"] for x in ms)),
                total_interval_rows=int(sum(x["interval_rows"] for x in ms)),
                total_decisions=int(sum(x["decisions"] for x in ms)),
            ))

    paired = []
    for g, by_seed in sorted(by_group.items()):
        seeds = sorted(by_seed)
        for ctrl in controls:
            if ctrl not in by_seed[seeds[0]]:
                continue
            a = [by_seed[s][treatment]["value_percent"] for s in seeds]
            b = [by_seed[s][ctrl]["value_percent"] for s in seeds]
            st = paired_stats(a, b, percent_decimals=10)
            paired.append(dict(
                group=g, treatment=treatment, control=ctrl, n=len(seeds),
                value_pp=st["mean"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                wtl=st["wtl"],
                p_unadjusted=st["p_wilcoxon"],
            ))
    holm(paired)
    return dict(arms=arms, paired=paired)


def run_tdma(workers: int = 6):
    print("=== Part 2: Unified TDMA Reserved-Uplink Benchmark ===", flush=True)
    t0 = time.perf_counter()
    methods = ("rcr", "no_search", "density", "joint_dr", "dpso", "lyapunov")
    workloads = [
        ("primary_tdma", "coupled_primary", False, False),
        ("edge_limited_tdma", "edge_dominant", False, False),
        ("tight_deadlines_tdma", "tighter_deadlines", False, False),
        ("burst_corr_tdma", "coupled_primary", True, True),
    ]
    jobs = [(wname, pname, b, c, seed, methods)
            for wname, pname, b, c in workloads for seed in GRID_SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_tdma_worker, j) for j in jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if idx % 20 == 0 or idx == len(jobs):
                print(f"  TDMA progress: {idx}/{len(jobs)} streams ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = _summarize_paired(rows, "workload", "rcr", ("no_search", "density", "joint_dr", "dpso", "lyapunov"))
    write_json(OUT_DIR / "tdma_results.json", summary)
    with (OUT_DIR / "tdma_observations.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["workload"], r["seed"], r["method"])))
    for a in summary["arms"]:
        print(f"  {a['group']:20s} {a['method']:10s}: val={a['value_percent']:6.2f}% plan={a['episode_seconds']:5.2f}s ov={a['exceed_percent']:4.2f}%", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Part 3: Tighter-Budget Cut-Family Ablation (30 ms, 50 ms) on edge_dominant
# ---------------------------------------------------------------------------
def _cuts_worker(job):
    budget_ms, seed = job
    budget_s = budget_ms / 1000.0
    prof = next(p for p in model.PROFILES if p.name == "edge_dominant")
    tasks, vehicles = model.generate(seed, prof)
    variants = (
        ("rcr", True, True),
        ("plain", True, False),
        ("tuple", False, False),
    )
    offset = seed % len(variants)
    ordered = variants[offset:] + variants[:offset]
    rows = []
    for name, cc, st in ordered:
        pol = RosrPolicy(seed=seed, seconds=budget_s, beta=0, use_exposure=False,
                         end_to_end_budget=True, enable_search=True,
                         conflict_cuts=cc, strengthen_conflicts=st)
        lat = []
        def tracked(snap):
            ts = time.perf_counter()
            pl = pol(snap)
            lat.append(1000.0 * (time.perf_counter() - ts))
            return pl
        summ, tasks_out, events = model.run_episode(seed, prof, name, tracked)
        audit.check_episode(summ, tasks_out, events)
        audit.audit_action_logs(tasks, vehicles, prof.edge_multiplier, tasks_out, events)
        decisions = pol.decisions
        solves = [d.get("meta", {}).get("solves", 0) for d in decisions if d.get("meta", {}).get("solves", 0) > 0]
        rows.append(dict(
            budget=f"{budget_ms}ms", seed=seed, method=name,
            value_percent=100.0 * summ["value_rate"],
            count_percent=100.0 * summ["count_rate"],
            downstream_lost_percent=100.0 * summ["downstream_lost_value_rate"],
            episode_seconds=sum(lat) / 1000.0,
            decisions=len(lat),
            event_p99_ms=float(np.percentile(lat, 99)),
            exceed_budget=sum(x > budget_ms for x in lat),
            interval_rows=sum(d.get("meta", {}).get("horn_cuts", 0) for d in decisions),
            conflict_rows=sum(d.get("meta", {}).get("no_good_cuts", 0) for d in decisions),
            packing_calls=len(solves),
            total_solves=int(sum(solves)),
        ))
    return rows


def run_tight_cuts(workers: int = 6):
    print("=== Part 3: Tighter-Budget Cut-Family Ablation (30ms, 50ms) ===", flush=True)
    t0 = time.perf_counter()
    jobs = [(b, s) for b in (30, 50) for s in GRID_SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_cuts_worker, j) for j in jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if idx % 20 == 0 or idx == len(jobs):
                print(f"  Cuts progress: {idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "tight_cuts_observations.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["budget"], r["seed"], r["method"])))
    summary = _summarize_paired(rows, "budget", "rcr", ("plain", "tuple"))
    # Add mean solves per packing call
    for a in summary["arms"]:
        sub = [r for r in rows if r["budget"] == a["group"] and r["method"] == a["method"]]
        calls = sum(r["packing_calls"] for r in sub)
        a["mean_solves_per_call"] = sum(r["total_solves"] for r in sub) / max(1, calls)
        a["packing_calls"] = calls
    write_json(OUT_DIR / "tight_cuts_results.json", summary)
    for a in summary["arms"]:
        print(f"  {a['group']:6s} {a['method']:6s}: val={a['value_percent']:6.2f}% plan={a['episode_seconds']:5.2f}s cuts={a['total_conflict_rows']:4d} ov={a['exceed_percent']:5.2f}% solves/call={a['mean_solves_per_call']:.2f}", flush=True)
    for p in summary["paired"]:
        print(f"  paired {p['group']} rcr-{p['control']}: {p['value_pp']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] p_holm={p['p_holm']:.4f}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Part 4: Unified Matched-Snapshot Monolithic MILP Comparison
# ---------------------------------------------------------------------------
def run_mono():
    print("=== Part 4: Unified Matched-Snapshot Monolithic MILP Comparison ===", flush=True)
    t0 = time.perf_counter()
    workloads = [
        ("coupled_primary", 1.5, (16.0, 24.0)),
        ("edge_dominant", 2.5, (16.0, 24.0)),
        ("tighter_deadlines", 1.5, (8.0, 12.0)),
    ]
    orig_ssp = policy_module.solve_set_packing
    summary = {}
    for pname, mult, slack in workloads:
        prof = model.Profile(pname, arrival_rate=1.0, edge_multiplier=mult, slack=slack)
        snaps = []
        ep_records = []
        for idx, seed in enumerate(GRID_SEEDS, 1):
            tasks, vehicles = model.generate(seed, prof)
            pol = RosrPolicy(seed=seed, seconds=0.1, beta=0, use_exposure=False, end_to_end_budget=True)

            def hooked_ssp(s, pool, base_reports, beta=0.0, seconds=0.1, baseline=None, **kw):
                ts = time.perf_counter()
                chosen, sel, meta = orig_ssp(s, pool, base_reports, beta=beta, seconds=seconds, baseline=baseline, **kw)
                lbbd_ms = 1000.0 * (time.perf_counter() - ts)
                raw = mono_mod.run_monolithic_variant(s, pool, base_reports, beta=beta, seconds=seconds, baseline=baseline, use_critical_intervals=False)
                eq6 = mono_mod.run_monolithic_variant(s, pool, base_reports, beta=beta, seconds=seconds, baseline=baseline, use_critical_intervals=True)
                lbbd_to = int(meta.get("stop_reason") in ("budget_exhausted", "time_limited_value_solution"))
                snaps.append(dict(
                    seed=seed, event=s.event_index, budget_ms=1000.0 * seconds,
                    lbbd_ms=lbbd_ms, lbbd_solves=meta.get("solves", 0), lbbd_cuts=meta.get("horn_cuts", 0),
                    lbbd_nogoods=meta.get("no_good_cuts", 0), lbbd_to=lbbd_to,
                    lbbd_vars=meta.get("variables", 0), lbbd_rows=meta.get("constraints", 0),
                    raw=raw, eq6=eq6,
                ))
                return chosen, sel, meta

            policy_module.solve_set_packing = hooked_ssp
            try:
                ep_sum, rows, logs = model.run_episode(seed, prof, "rcr", policy=pol)
            finally:
                policy_module.solve_set_packing = orig_ssp
            audit.check_episode(ep_sum, rows, logs)
            audit.audit_action_logs(tasks, vehicles, prof.edge_multiplier, rows, logs)
            ep_records.append(dict(seed=seed, value_rate=100.0 * float(ep_sum["value_rate"]), planning_ms=float(ep_sum["planning_ms"])))
            if idx % 10 == 0:
                print(f"  mono/{pname}: {idx}/30 seeds ({time.perf_counter()-t0:.1f}s)", flush=True)

        summary[pname] = dict(
            streams=len(GRID_SEEDS),
            snapshots=len(snaps),
            rcr_mean_value_pct=float(np.mean([r["value_rate"] for r in ep_records])),
            lbbd_mean_ms=float(np.mean([x["lbbd_ms"] for x in snaps])),
            lbbd_timeout_rate=float(np.mean([x["lbbd_to"] for x in snaps])),
            lbbd_mean_vars=float(np.mean([x["lbbd_vars"] for x in snaps])),
            lbbd_mean_rows=float(np.mean([x["lbbd_rows"] for x in snaps])),
            mono_prefix_only=dict(
                timeout_rate=float(np.mean([x["raw"]["timed_out"] for x in snaps])),
                mean_total_ms=float(np.mean([x["raw"]["total_ms"] for x in snaps])),
                mean_vars=float(np.mean([x["raw"]["n_vars"] for x in snaps])),
                mean_rows=float(np.mean([x["raw"]["n_rows"] for x in snaps])),
            ),
            mono_eq6=dict(
                timeout_rate=float(np.mean([x["eq6"]["timed_out"] for x in snaps])),
                mean_total_ms=float(np.mean([x["eq6"]["total_ms"] for x in snaps])),
                mean_vars=float(np.mean([x["eq6"]["n_vars"] for x in snaps])),
                mean_rows=float(np.mean([x["eq6"]["n_rows"] for x in snaps])),
            ),
        )
        s_out = summary[pname]
        print(f"  DONE {pname}: snaps={s_out['snapshots']} LBBD={s_out['lbbd_mean_ms']:.1f}ms ({100*s_out['lbbd_timeout_rate']:.2f}% TO) | Mono-Eq6={s_out['mono_eq6']['mean_total_ms']:.1f}ms ({100*s_out['mono_eq6']['timeout_rate']:.1f}% TO) | Mono-Prefix={s_out['mono_prefix_only']['mean_total_ms']:.1f}ms ({100*s_out['mono_prefix_only']['timeout_rate']:.1f}% TO)", flush=True)

    write_json(OUT_DIR / "monolithic_unified_summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("ub", "tdma", "cuts", "mono", "remaining", "all"), default="all")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.part in ("ub", "all"):
        run_ub()
    if args.part in ("cuts", "remaining", "all"):
        run_tight_cuts(args.workers)
    if args.part in ("tdma", "remaining", "all"):
        run_tdma(args.workers)
    if args.part in ("mono", "remaining", "all"):
        run_mono()


if __name__ == "__main__":
    main()
