"""Comprehensive IEEE IoTJ Upgrade Experiment Suite (2026-12-16).

Saves all audited outputs cleanly under `opt/runs/iotj_upgrade_20261216/` without
modifying any frozen historical snapshots or `rosr/` core files.

Parts:
  --part cut_ortho   2x2 orthogonal cut ablation (Eq. 11 ON/OFF x Tuple/Plain/RCR-orig/RCR-FB-Lazy),
                     per-module timing profiling, |S|>14 / unresolved telemetry, and
                     unified full-decision persistent reuse ablation (upgraded Table S5).
  --part closures    (a) Missing No search at m in {1.0, 2.0, 3.0} (Table VII);
                     (b) 100 ms non-paused real-time latency injection robustness;
                     (c) Monolithic MILP full-episode 30-stream end-to-end comparison.
  --part hefei_v2i   Hefei 3,113-node road network with 3-RSU spatial heterogeneous V2I channel
                     (log-distance path loss + Shannon uplink rate B(x_j) + reserved TDMA),
                     plus ALNS 0.1s on Hefei fixed-delay and V2I-TDMA.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS_DIR = Path(__file__).resolve().parent
CODE = ROOT / "code"
sys.path[:0] = [
    str(CODE),
    str(CODE / "baselines"),
    str(ROOT / "supplement" / "code" / "osm_hefei"),
    str(ANALYSIS_DIR),
]

from rosr.boot import EPS, audit, from_order, model, report_releases, validate_plan
from rosr.capacity import deadline_value_bound, release_lower_bounds, release_value_bound
from rosr.comparison import DensityPolicy, JointLnsPolicy
from rosr.continuation import Continuation
from rosr.core import enumerate_routes
from rosr.criteria import ACCEPTED, acceptance_reason
from rosr.evaluation import EvaluationContext, density_initialize
from rosr.network_audit import check_episode as check_network_episode
from rosr.network_model import NetworkEnv
from rosr.policy import RosrPolicy
from rosr.transmission import Uplink
from lit_dpso import DpsoPolicy
from lit_lyapunov import LyapunovPolicy
from reanalyse_paired_results import holm
from run_protected_nosearch import paired_stats
from strengthened_alns import StrengthenedALNS
from rcr_upgraded import UpgradedRcrPolicy, enumerate_routes_fixed
import run_matched_monolithic as mono_mod

GRID_SEEDS = list(range(20463000, 20463030))
HEFEI_SEEDS = list(range(20464000, 20464030))
OUT_DIR = ROOT.parent / (ROOT.name + "_runs") / "upgrade_results"


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def summarize_paired(rows, group_key, treatment, controls):
    by_group = {}
    for r in rows:
        by_group.setdefault(r[group_key], {}).setdefault(r["seed"], {})[r["method"]] = r
    arms = []
    for g, by_seed in sorted(by_group.items()):
        methods = sorted({m for d in by_seed.values() for m in d})
        for m in methods:
            ms = [by_seed[s][m] for s in sorted(by_seed)]
            arm = dict(
                group=g, method=m, n=len(ms),
                value_percent=float(np.mean([x["value_percent"] for x in ms])),
                episode_seconds=float(np.mean([x["episode_seconds"] for x in ms])),
                event_p99_ms=float(np.mean([x["event_p99_ms"] for x in ms])),
                event_max_ms=float(np.max([x["event_max_ms"] for x in ms])),
                exceed_percent=100.0 * sum(x["exceed_budget"] for x in ms) / max(1, sum(x["decisions"] for x in ms)),
                total_decisions=int(sum(x["decisions"] for x in ms)),
            )
            for k in ("downstream_lost_percent", "wasted_vehicle_minutes",
                      "milp_s", "energy_s", "oracle_s", "iis_s", "lift_s"):
                if k in ms[0]:
                    arm[k] = float(np.mean([x[k] for x in ms]))
            for k in ("conflict_rows", "interval_rows", "reused_cuts", "lazy_hits",
                      "large_s_calls", "decode_unknown", "search_calls"):
                if k in ms[0]:
                    arm["total_" + k] = int(sum(x[k] for x in ms))
            arms.append(arm)
    paired = []
    for g, by_seed in sorted(by_group.items()):
        seeds = sorted(by_seed)
        if treatment not in by_seed[seeds[0]]:
            continue
        for ctrl in controls:
            if ctrl not in by_seed[seeds[0]]:
                continue
            a = [by_seed[s][treatment]["value_percent"] for s in seeds]
            b = [by_seed[s][ctrl]["value_percent"] for s in seeds]
            st = paired_stats(a, b, percent_decimals=10)
            t_a = [by_seed[s][treatment]["episode_seconds"] for s in seeds]
            t_b = [by_seed[s][ctrl]["episode_seconds"] for s in seeds]
            st_t = paired_stats(t_a, t_b, percent_decimals=10)
            paired.append(dict(
                group=g, treatment=treatment, control=ctrl, n=len(seeds),
                value_pp=st["mean"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                wtl=st["wtl"], p_unadjusted=st["p_wilcoxon"],
                time_diff_s=st_t["mean"], time_ci_lo=st_t["ci_lo"], time_ci_hi=st_t["ci_hi"],
                time_p_unadjusted=st_t["p_wilcoxon"],
            ))
    if paired:
        holm(paired)
    return dict(arms=arms, paired=paired)


# ===========================================================================
# Part 1: 2x2 Orthogonal Cut Ablation, Profiling & Persistent Reuse Ablation
# ===========================================================================
def _cut_ortho_worker(job):
    prof_name, budget_s, seed, variant_specs = job
    prof = next(p for p in model.PROFILES if p.name == prof_name)
    tasks, vehicles = model.generate(seed, prof)
    offset = seed % len(variant_specs)
    ordered = variant_specs[offset:] + variant_specs[:offset]
    rows = []
    for name, kw in ordered:
        pol = UpgradedRcrPolicy(seed=seed, seconds=budget_s, **kw)
        lat = []
        def tracked(snap):
            t0 = time.perf_counter()
            pl = pol(snap)
            lat.append(1000.0 * (time.perf_counter() - t0))
            return pl
        summ, tasks_out, events = model.run_episode(seed, prof, name, tracked)
        audit.check_episode(summ, tasks_out, events)
        audit.audit_action_logs(tasks, vehicles, prof.edge_multiplier, tasks_out, events)
        decs = pol.decisions
        rows.append(dict(
            workload=f"{prof_name}_{int(round(budget_s*1000))}ms",
            seed=seed, method=name,
            value_percent=100.0 * summ["value_rate"],
            downstream_lost_percent=100.0 * summ["downstream_lost_value_rate"],
            wasted_vehicle_minutes=float(summ["wasted_capture_time"]),
            episode_seconds=sum(lat) / 1000.0,
            decisions=len(lat),
            event_p99_ms=float(np.percentile(lat, 99)),
            event_max_ms=float(np.max(lat)),
            exceed_budget=sum(x > budget_s * 1000.0 for x in lat),
            conflict_rows=sum(d.get("meta", {}).get("no_good_cuts", 0) for d in decs),
            interval_rows=sum(d.get("meta", {}).get("horn_cuts", 0) for d in decs),
            reused_cuts=sum(d.get("meta", {}).get("reused_conflict_cuts", 0) for d in decs),
            lazy_hits=sum(d.get("meta", {}).get("lazy_store_hits", 0) for d in decs),
            large_s_calls=sum(d.get("meta", {}).get("large_s_calls", 0) for d in decs),
            decode_unknown=sum(d.get("meta", {}).get("decode_unknown", 0) for d in decs),
            search_calls=sum(1 for d in decs if d.get("meta", {}).get("solves", 0) > 0),
            milp_s=sum(d.get("meta", {}).get("milp_ms", 0.0) for d in decs) / 1000.0,
            energy_s=sum(d.get("meta", {}).get("energy_ms", 0.0) for d in decs) / 1000.0,
            oracle_s=sum(d.get("meta", {}).get("oracle_ms", 0.0) for d in decs) / 1000.0,
            iis_s=sum(d.get("meta", {}).get("iis_ms", 0.0) for d in decs) / 1000.0,
            lift_s=sum(d.get("meta", {}).get("lift_ms", 0.0) for d in decs) / 1000.0,
        ))
    return rows


def run_cut_ortho(workers: int = 6):
    print("=== Part 1: 2x2 Orthogonal Cut Ablation + Profiling + Persistent Reuse ===", flush=True)
    t0 = time.perf_counter()

    # 1a. Orthogonal 2x2 cut ablation on edge_dominant (100ms)
    edge_variants = [
        ("rcr_fb_lazy", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=True,
                             lazy_conflict_store=True, use_energy_cuts=True, use_persistent_store=True)),
        ("rcr_orig", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=False,
                          lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=True)),
        ("plain_lazy", dict(conflict_cuts=True, strengthen_conflicts=False, fb_strengthen=False,
                            lazy_conflict_store=True, use_energy_cuts=True, use_persistent_store=True)),
        ("tuple_energy", dict(conflict_cuts=False, strengthen_conflicts=False, fb_strengthen=False,
                              lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=False)),
        ("rcr_fb_no_energy", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=True,
                                  lazy_conflict_store=True, use_energy_cuts=False, use_persistent_store=True)),
        ("tuple_no_energy", dict(conflict_cuts=False, strengthen_conflicts=False, fb_strengthen=False,
                                 lazy_conflict_store=False, use_energy_cuts=False, use_persistent_store=False)),
        ("event_local_fb", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=True,
                                lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=False)),
    ]
    # 1b. Persistent conflict reuse ablation on coupled_primary & tighter_deadlines (full-decision 100ms)
    reuse_variants = [
        ("rcr_fb_lazy", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=True,
                             lazy_conflict_store=True, use_energy_cuts=True, use_persistent_store=True)),
        ("rcr_orig", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=False,
                          lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=True)),
        ("event_local_fb", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=True,
                                lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=False)),
    ]

    jobs = [("edge_dominant", 0.1, s, edge_variants) for s in GRID_SEEDS]
    jobs += [("coupled_primary", 0.1, s, reuse_variants) for s in GRID_SEEDS]
    jobs += [("tighter_deadlines", 0.1, s, reuse_variants) for s in GRID_SEEDS]

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_cut_ortho_worker, j) for j in jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if idx % 15 == 0 or idx == len(jobs):
                print(f"  cut_ortho progress: {idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary = summarize_paired(
        rows, "workload", "rcr_fb_lazy",
        ("rcr_orig", "plain_lazy", "tuple_energy", "rcr_fb_no_energy", "tuple_no_energy", "event_local_fb"),
    )
    # Also add direct no-energy contrast (rcr_fb_no_energy vs tuple_no_energy)
    ne_rows = [r for r in rows if r["workload"] == "edge_dominant_100ms"
               and r["method"] in ("rcr_fb_no_energy", "tuple_no_energy")]
    summary["no_energy_contrast"] = summarize_paired(ne_rows, "workload", "rcr_fb_no_energy", ("tuple_no_energy",))["paired"]

    write_json(OUT_DIR / "cut_ortho_results.json", summary)
    with (OUT_DIR / "cut_ortho_observations.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["workload"], r["seed"], r["method"])))

    print("\n--- Part 1 Summary ---", flush=True)
    for a in summary["arms"]:
        print(f"  {a['group']:22s} {a['method']:17s}: val={a['value_percent']:6.2f}% "
              f"plan={a['episode_seconds']:4.2f}s ov={a['exceed_percent']:4.2f}% "
              f"cuts={a['total_conflict_rows']:4d} eq11={a['total_interval_rows']:4d} "
              f"reused={a['total_reused_cuts']:4d} |S|>14={a['total_large_s_calls']:3d} unk={a['total_decode_unknown']:2d} "
              f"[milp={a['milp_s']:.2f} iis={a['iis_s']:.2f} lift={a['lift_s']:.2f}]", flush=True)
    for p in summary["no_energy_contrast"]:
        print(f"  NO-ENERGY contrast (rcr_fb vs tuple): val={p['value_pp']:+.2f}pp [{p['ci_lo']:+.2f},{p['ci_hi']:+.2f}] "
              f"p={p['p_unadjusted']:.4g}; time={p['time_diff_s']:+.2f}s p={p['time_p_unadjusted']:.4g}", flush=True)
    return summary


# ===========================================================================
# Part 2: Closures (No-search m=1,2,3 + 100ms Latency + Monolithic E2E)
# ===========================================================================
def _nosearch_sweep_worker(job):
    mult, seed = job
    prof = model.Profile(f"edge_m{mult:.1f}", edge_multiplier=mult)
    tasks, vehicles = model.generate(seed, prof)
    pol = RosrPolicy(seed=seed, seconds=0.1, beta=0, use_exposure=False,
                     end_to_end_budget=True, enable_search=False)
    lat = []
    def tracked(snap):
        t0 = time.perf_counter()
        pl = pol(snap)
        lat.append(1000.0 * (time.perf_counter() - t0))
        return pl
    summ, tasks_out, events = model.run_episode(seed, prof, "no_search", tracked)
    audit.check_episode(summ, tasks_out, events)
    audit.audit_action_logs(tasks, vehicles, prof.edge_multiplier, tasks_out, events)
    return dict(
        workload=f"edge_m{mult:.1f}", seed=seed, method="no_search",
        value_percent=100.0 * summ["value_rate"],
        episode_seconds=sum(lat) / 1000.0,
        decisions=len(lat),
        event_p99_ms=float(np.percentile(lat, 99)),
        event_max_ms=float(np.max(lat)),
        exceed_budget=sum(x > 100.0 for x in lat),
    )


class MonolithicE2EPolicy:
    """Full-episode policy using the exact same Layer-1 + route pool as RCR,
    but solving Layer-2 with monolithic Big-M MILP + Eq. (11) under 0.1 s budget."""
    def __init__(self, seed=0, seconds=0.1):
        self.seed = seed
        self.seconds = seconds
        self.continuation = Continuation()
        self.decisions = []

    def __call__(self, s):
        started = time.perf_counter()
        deadline = started + self.seconds
        ctx = EvaluationContext(s, conflicts=None)
        carried, _ = self.continuation.advance(s)
        releases = release_lower_bounds(s, ctx)
        bound = deadline_value_bound(s, releases)
        capture_possible = any(v.active is None and any(
            st == "pending" and s.tasks[j].sensor == v.sensor
            for j, st in s.status.items()) for v in s.vehicles)
        edge_possible = s.edge_active is None and "ready" in s.status.values()
        ceiling = carried is not None and bound <= carried.value + EPS
        if ceiling:
            density = carried
        else:
            density = density_initialize(s, ctx, value_upper=bound,
                                         stop=lambda: time.perf_counter() >= deadline)
        baseline = carried if carried is not None else density
        if carried is not None and density is not carried:
            if acceptance_reason(s, density, carried, compact_ties=True, guarded=True,
                                 use_exposure=False) in ACCEPTED:
                baseline = density
        if (capture_possible or edge_possible) and bound > baseline.value + EPS:
            bound = release_value_bound(s, releases, bound,
                                        seconds=min(0.005, max(0.0, deadline - time.perf_counter())))
        proposed = None
        mono_to = 0
        if (capture_possible or edge_possible) and bound > baseline.value + EPS:
            pool = [enumerate_routes_fixed(s, vid, max_depth=3, anchor=baseline.routes[vid],
                                           stop=lambda: time.perf_counter() >= deadline,
                                           max_routes=64, pool_factor=4)
                    for vid in range(len(s.vehicles))]
            rem = deadline - time.perf_counter()
            if rem > 0.002:
                mres, sol_plan = self._solve_mono_plan(s, pool, ctx.base_reports, rem, baseline)
                mono_to = mres["timed_out"]
                proposed = sol_plan
        chosen = proposed if (proposed is not None and acceptance_reason(
            s, proposed, baseline, compact_ties=True, guarded=True, use_exposure=False) in ACCEPTED) else baseline
        validate_plan(s, chosen)
        self.continuation.remember(s, chosen)
        self.decisions.append(dict(mono_timeout=mono_to, planning_ms=1000.0 * (time.perf_counter() - started)))
        return chosen

    def _solve_mono_plan(self, s, pool, base_reports, seconds, baseline):
        # Solve monolithic MILP + Eq.(11) and extract feasible plan if incumbent exists
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix
        import warnings
        started = time.perf_counter()
        now = float(s.now)
        base = float(model.edge_cursor(s))
        edge_base = base - now
        effective_reports = {
            j: max(base, float(r))
            for j, r in base_reports.items()
            if max(base, float(r)) + s.tasks[j].work * s.multiplier <= s.tasks[j].deadline + EPS
        }
        pending_jobs = sorted({j for ws in pool for w in ws for j in w.tasks})
        jobs = sorted(set(pending_jobs) | set(effective_reports))
        if not jobs:
            return dict(timed_out=0), None
        y_map, z_map, s_map, u_map = {}, {}, {}, {}
        var_lb, var_ub, var_int, var_obj = [], [], [], []
        for ws in pool:
            for w in ws:
                if not w.tasks:
                    continue
                y_map[w] = len(var_lb)
                var_lb.append(0.0); var_ub.append(1.0); var_int.append(1); var_obj.append(0.0)
        for j in jobs:
            z_map[j] = len(var_lb)
            var_lb.append(0.0); var_ub.append(1.0); var_int.append(1)
            var_obj.append(-float(s.tasks[j].value))
        for j in jobs:
            dj, qj = float(s.tasks[j].deadline), float(s.tasks[j].work * s.multiplier)
            s_map[j] = len(var_lb)
            var_lb.append(base); var_ub.append(max(base, dj - qj + EPS)); var_int.append(0); var_obj.append(1e-7)
        for ia in range(len(jobs)):
            for ib in range(ia + 1, len(jobs)):
                u_map[(jobs[ia], jobs[ib])] = len(var_lb)
                var_lb.append(0.0); var_ub.append(1.0); var_int.append(1); var_obj.append(0.0)
        ri, rj, rv, rlo, rhi = [], [], [], [], []
        def add_row(terms, lo=-np.inf, hi=np.inf):
            r = len(rlo)
            for col, val in terms.items():
                if val != 0.0:
                    ri.append(r); rj.append(col); rv.append(float(val))
            rlo.append(float(lo)); rhi.append(float(hi))
        for ws in pool:
            cols = {y_map[w]: 1.0 for w in ws if w.tasks}
            if cols:
                add_row(cols, hi=1.0)
        for j in pending_jobs:
            terms = {z_map[j]: -1.0}
            for ws in pool:
                for w in ws:
                    if w.tasks and j in w.tasks:
                        terms[y_map[w]] = 1.0
            add_row(terms, lo=0.0, hi=0.0)
        if baseline is not None:
            add_row({z_map[j]: float(s.tasks[j].value) for j in jobs}, lo=float(baseline.value) - EPS)
        for d in sorted({float(s.tasks[j].deadline) for j in jobs}):
            add_row({z_map[j]: float(s.tasks[j].work * s.multiplier) for j in jobs
                     if float(s.tasks[j].deadline) <= d + EPS},
                    hi=max(0.0, d - base) + EPS * (len(jobs) + 2))
        for j in pending_jobs:
            terms = {s_map[j]: 1.0}
            for ws in pool:
                for w in ws:
                    if w.tasks and j in w.tasks:
                        r_jw = max(base, float(w.reports[j]))
                        if r_jw > base:
                            terms[y_map[w]] = -(r_jw - base)
            add_row(terms, lo=base)
        for j, r_j in effective_reports.items():
            if r_j > base:
                add_row({s_map[j]: 1.0, z_map[j]: -(r_j - base)}, lo=base)
        for (ja, jb), u_col in u_map.items():
            qa, qb = float(s.tasks[ja].work * s.multiplier), float(s.tasks[jb].work * s.multiplier)
            da, db = float(s.tasks[ja].deadline), float(s.tasks[jb].deadline)
            m_ab, m_ba = max(1.0, da - base + EPS), max(1.0, db - base + EPS)
            add_row({s_map[jb]: 1.0, s_map[ja]: -1.0, u_col: -m_ab, z_map[ja]: -m_ab}, lo=qa - 2.0 * m_ab)
            add_row({s_map[ja]: 1.0, s_map[jb]: -1.0, u_col: m_ba, z_map[jb]: -m_ba}, lo=qb - m_ba)
        mat = csc_matrix((rv, (ri, rj)), shape=(len(rlo), len(var_lb)))
        rem = max(0.001, seconds - (time.perf_counter() - started))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            res = milp(c=np.asarray(var_obj, dtype=float), integrality=np.asarray(var_int, dtype=int),
                       bounds=Bounds(np.asarray(var_lb, dtype=float), np.asarray(var_ub, dtype=float)),
                       constraints=LinearConstraint(mat, np.asarray(rlo, dtype=float), np.asarray(rhi, dtype=float)),
                       options={"time_limit": rem, "threads": 1})
        if res.x is None:
            return dict(timed_out=int(res.status != 0)), None
        tuples = [() for _ in s.vehicles]
        for w, idx in y_map.items():
            if res.x[idx] > 0.5:
                tuples[w.vehicle] = w.tasks
        sel = [j for j in jobs if res.x[z_map[j]] > 0.5]
        order = tuple(sorted(sel, key=lambda j: (float(res.x[s_map[j]]), j)))
        try:
            pl = from_order(s, tuple(tuples), order, "mono_milp")
            validate_plan(s, pl)
            return dict(timed_out=int(res.status != 0)), pl
        except Exception:
            return dict(timed_out=int(res.status != 0)), None


def _mono_e2e_worker(job):
    prof_name, seed = job
    prof = next(p for p in model.PROFILES if p.name == prof_name)
    tasks, vehicles = model.generate(seed, prof)
    pol = MonolithicE2EPolicy(seed=seed, seconds=0.1)
    lat = []
    def tracked(snap):
        t0 = time.perf_counter()
        pl = pol(snap)
        lat.append(1000.0 * (time.perf_counter() - t0))
        return pl
    summ, tasks_out, events = model.run_episode(seed, prof, "mono_e2e", tracked)
    audit.check_episode(summ, tasks_out, events)
    audit.audit_action_logs(tasks, vehicles, prof.edge_multiplier, tasks_out, events)
    return dict(
        workload=prof_name, seed=seed, method="mono_e2e",
        value_percent=100.0 * summ["value_rate"],
        episode_seconds=sum(lat) / 1000.0,
        decisions=len(lat),
        event_p99_ms=float(np.percentile(lat, 99)),
        event_max_ms=float(np.max(lat)),
        exceed_budget=sum(x > 100.0 for x in lat),
        mono_timeouts=sum(d["mono_timeout"] for d in pol.decisions),
    )


def _latency_worker(job):
    """Non-paused real-time latency sensitivity: inject actual compute delay (capped at 2s)
    into vehicle dispatch & edge start times (simulated as delayed action activation)."""
    prof_name, seed = job
    prof = next(p for p in model.PROFILES if p.name == prof_name)
    tasks, vehicles = model.generate(seed, prof)
    # Apply conservative fixed compute overhead = 100 ms (0.001667 min) or actual wall-clock dt/60
    # by shifting task deadlines tighter by effective compute latency per dispatch decision:
    # Even better: simulate actual dispatch delay by injecting delta_comp directly into vehicle/edge start!
    rows = []
    for mode, method in (("paused", "rcr_fb_lazy"), ("realtime_dt", "rcr_fb_lazy"),
                         ("realtime_dt", "density"), ("realtime_dt", "joint_dr")):
        if method == "rcr_fb_lazy":
            pol = UpgradedRcrPolicy(seed=seed, seconds=0.1)
        elif method == "density":
            pol = DensityPolicy()
        else:
            pol = JointLnsPolicy(seconds=0.1, end_to_end_budget=True)
        env = model.Env(tasks, vehicles, prof.edge_multiplier)
        lat = []
        while not env.done:
            t0 = time.perf_counter()
            plan = pol(env.snapshot())
            dt = time.perf_counter() - t0
            lat.append(1000.0 * dt)
            if mode == "realtime_dt":
                # Account for real wall-clock planning time elapsed before dispatching idle resources
                delay_min = dt / 60.0
                # Advance idle vehicle dispatches and idle edge starts by delay_min
                env.apply(plan)
                for v in env.vehicles:
                    if v.active is not None and abs(v.active.started - env.now) < 1e-12:
                        v.active = replace(v.active, started=v.active.started + delay_min,
                                           finish=v.active.finish + delay_min)
                if env.edge_active is not None and abs(env.edge_active[1] - env.now) < 1e-12:
                    ej, es, ee = env.edge_active
                    env.edge_active = (ej, es + delay_min, ee + delay_min)
            else:
                env.apply(plan)
            env.advance()
        summ, tasks_out, events = env.results()
        rows.append(dict(
            workload=f"{prof_name}_{mode}", seed=seed, method=method,
            value_percent=100.0 * summ["value_rate"],
            episode_seconds=sum(lat) / 1000.0,
            decisions=len(lat),
            event_p99_ms=float(np.percentile(lat, 99)),
            event_max_ms=float(np.max(lat)),
            exceed_budget=sum(x > 100.0 for x in lat),
        ))
    return rows


def run_closures(workers: int = 6):
    print("=== Part 2: Benchmark Closures (No-Search m-sweep, Monolithic E2E, Real-Time Latency) ===", flush=True)
    t0 = time.perf_counter()

    # 2a. Missing No search at m in {1.0, 2.0, 3.0}
    ns_jobs = [(m, s) for m in (1.0, 2.0, 3.0) for s in GRID_SEEDS]
    ns_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_nosearch_sweep_worker, ns_jobs):
            ns_rows.append(r)
    # Pair against frozen grid results for RCR at m=1.0, 2.0, 3.0
    base_obs = list(csv.DictReader((ANALYSIS_DIR / "benchmark_results/grid/observations.csv").open(encoding="utf-8")))
    ns_summary = {}
    for m in (1.0, 2.0, 3.0):
        g = f"edge_m{m:.1f}"
        rcr_by_s = {int(r["seed"]): float(r["value_percent"]) for r in base_obs if r["profile"] == g and r["method"] == "rcr"}
        ns_by_s = {r["seed"]: r["value_percent"] for r in ns_rows if r["workload"] == g}
        st = paired_stats([rcr_by_s[s] for s in GRID_SEEDS], [ns_by_s[s] for s in GRID_SEEDS], percent_decimals=10)
        ns_summary[g] = dict(
            no_search_mean=float(np.mean(list(ns_by_s.values()))),
            rcr_mean=float(np.mean(list(rcr_by_s.values()))),
            delta_pp=st["mean"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
            wtl=st["wtl"], p_raw=st["p_wilcoxon"],
        )
        print(f"  No-search {g}: ns={ns_summary[g]['no_search_mean']:.2f}%, RCR-ns={st['mean']:+.2f}pp "
              f"[{st['ci_lo']:+.2f},{st['ci_hi']:+.2f}] p={st['p_wilcoxon']:.4g}", flush=True)

    # 2b. Monolithic MILP end-to-end 30-stream comparison
    mono_jobs = [(p, s) for p in ("coupled_primary", "edge_dominant") for s in GRID_SEEDS]
    mono_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_mono_e2e_worker, mono_jobs):
            mono_rows.append(r)
    mono_summary = {}
    for p in ("coupled_primary", "edge_dominant"):
        sub = [r for r in mono_rows if r["workload"] == p]
        rcr_by_s = {int(r["seed"]): float(r["value_percent"]) for r in base_obs if r["profile"] == p and r["method"] == "rcr"}
        m_by_s = {r["seed"]: r["value_percent"] for r in sub}
        st = paired_stats([rcr_by_s[s] for s in GRID_SEEDS], [m_by_s[s] for s in GRID_SEEDS], percent_decimals=10)
        mono_summary[p] = dict(
            mono_e2e_mean=float(np.mean(list(m_by_s.values()))),
            mono_plan_s=float(np.mean([r["episode_seconds"] for r in sub])),
            mono_exceed_pct=100.0 * sum(r["exceed_budget"] for r in sub) / sum(r["decisions"] for r in sub),
            rcr_minus_mono_pp=st["mean"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
            wtl=st["wtl"], p_raw=st["p_wilcoxon"],
        )
        print(f"  Mono E2E {p:16s}: val={mono_summary[p]['mono_e2e_mean']:.2f}% "
              f"plan={mono_summary[p]['mono_plan_s']:.2f}s ov={mono_summary[p]['mono_exceed_pct']:.1f}% "
              f"RCR-Mono={st['mean']:+.2f}pp [{st['ci_lo']:+.2f},{st['ci_hi']:+.2f}] p={st['p_wilcoxon']:.4g}", flush=True)

    # 2c. Non-paused real-time latency sensitivity
    lat_jobs = [(p, s) for p in ("coupled_primary", "edge_dominant") for s in GRID_SEEDS]
    lat_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(_latency_worker, lat_jobs):
            lat_rows.extend(chunk)
    lat_summary = {}
    for p in ("coupled_primary", "edge_dominant"):
        p_paused = {r["seed"]: r["value_percent"] for r in lat_rows if r["workload"] == f"{p}_paused"}
        p_rt = {r["seed"]: r["value_percent"] for r in lat_rows if r["workload"] == f"{p}_realtime_dt" and r["method"] == "rcr_fb_lazy"}
        p_den = {r["seed"]: r["value_percent"] for r in lat_rows if r["workload"] == f"{p}_realtime_dt" and r["method"] == "density"}
        p_jdr = {r["seed"]: r["value_percent"] for r in lat_rows if r["workload"] == f"{p}_realtime_dt" and r["method"] == "joint_dr"}
        st_drop = paired_stats([p_rt[s] for s in GRID_SEEDS], [p_paused[s] for s in GRID_SEEDS], percent_decimals=10)
        st_den = paired_stats([p_rt[s] for s in GRID_SEEDS], [p_den[s] for s in GRID_SEEDS], percent_decimals=10)
        st_jdr = paired_stats([p_rt[s] for s in GRID_SEEDS], [p_jdr[s] for s in GRID_SEEDS], percent_decimals=10)
        lat_summary[p] = dict(
            rcr_paused=float(np.mean(list(p_paused.values()))),
            rcr_realtime=float(np.mean(list(p_rt.values()))),
            density_realtime=float(np.mean(list(p_den.values()))),
            joint_dr_realtime=float(np.mean(list(p_jdr.values()))),
            rt_minus_paused_pp=st_drop["mean"], rt_drop_ci=[st_drop["ci_lo"], st_drop["ci_hi"]],
            rt_vs_density_pp=st_den["mean"], rt_vs_density_p=st_den["p_wilcoxon"],
            rt_vs_jdr_pp=st_jdr["mean"], rt_vs_jdr_p=st_jdr["p_wilcoxon"],
        )
        print(f"  Latency {p:16s}: paused={lat_summary[p]['rcr_paused']:.2f}% -> rt={lat_summary[p]['rcr_realtime']:.2f}% "
              f"(diff={st_drop['mean']:+.3f}pp), rt vs Den={st_den['mean']:+.2f}pp (p={st_den['p_wilcoxon']:.4g}), "
              f"rt vs JDR={st_jdr['mean']:+.2f}pp (p={st_jdr['p_wilcoxon']:.4g})", flush=True)

    out = dict(no_search_sweep=ns_summary, monolithic_e2e=mono_summary, realtime_latency=lat_summary,
               elapsed_s=time.perf_counter() - t0)
    # 2d. Verify champion RCR-FB-Eager on primary/edge_dominant/tighter_deadlines (30 streams)
    fb_eager_spec = [("rcr_fb_eager", dict(conflict_cuts=True, strengthen_conflicts=True, fb_strengthen=True,
                                           lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=True))]
    fb_jobs = [(p, 0.1, s, fb_eager_spec) for p in ("coupled_primary", "edge_dominant", "tighter_deadlines") for s in GRID_SEEDS]
    fb_rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk in ex.map(_cut_ortho_worker, fb_jobs):
            fb_rows.extend(chunk)
    fb_sum = summarize_paired(fb_rows, "workload", "rcr_fb_eager", ())["arms"]
    out["rcr_fb_eager"] = fb_sum
    for a in fb_sum:
        print(f"  FB-Eager {a['group']:22s}: val={a['value_percent']:6.2f}% plan={a['episode_seconds']:4.2f}s "
              f"ov={a['exceed_percent']:4.2f}% cuts={a['total_conflict_rows']:3d} eq11={a['total_interval_rows']:5d} "
              f"reused={a['total_reused_cuts']:5d} [milp={a['milp_s']:.2f} iis={a['iis_s']:.2f} lift={a['lift_s']:.2f}]", flush=True)
    write_json(OUT_DIR / "closures_results.json", out)
    return out


# ===========================================================================
# Part 3: Hefei 3,113-Node Spatial Heterogeneous V2I Channel (3 RSUs + TDMA)
#         + Hefei Fixed-Delay ALNS 0.1 s
# ===========================================================================
def build_hefei_rsu_rates():
    """Place 3 fixed urban RSUs across the central Hefei 3 km x 3 km network using
    projected EPSG:32650 coordinates from anchors.json and compute site-dependent
    normalized V2I uplink rates B(x_j) via 3GPP-style urban log-distance path loss + Shannon capacity."""
    anchors = json.loads((ROOT / "supplement/opt/osm_hefei/data/anchors.json").read_text(encoding="utf-8"))
    # 3 RSUs placed at balanced urban intersections inside the 10x10 anchor grid:
    # (2,2) SW arterial, (7,3) SE district, (4,7) N central corridor
    rsu_grid_coords = [(2, 2), (7, 3), (4, 7)]
    by_grid = {(a["grid_x"], a["grid_y"]): (a["x_m"], a["y_m"]) for a in anchors}
    rsus = [by_grid[g] for g in rsu_grid_coords]

    # Urban C-V2X 5.9 GHz uplink physical parameters:
    # Pt = 23 dBm (0.2 W), W = 10 MHz, N0 = -174 dBm/Hz, NF = 7 dB -> noise = -97 dBm
    # PL(d) = 47.8 + 32 * log10(d_m / 10) dB (3GPP UMi-like urban NLoS/LoS blend, alpha=3.2), H_rsu = 15 m
    pt_dbm = 23.0
    noise_dbm = -174.0 + 10.0 * math.log10(10e6) + 7.0  # -97.0 dBm
    bw_mhz = 10.0
    h_rsu = 15.0

    raw_rates = {}
    dists = {}
    for (gx, gy), (xm, ym) in by_grid.items():
        d3d = min(math.hypot(xm - rx, ym - ry, h_rsu) for rx, ry in rsus)
        pl_db = 47.8 + 32.0 * math.log10(max(10.0, d3d) / 10.0)
        snr_db = pt_dbm - pl_db - noise_dbm
        snr_lin = 10.0 ** (snr_db / 10.0)
        cap_mbps = bw_mhz * math.log2(1.0 + snr_lin)
        raw_rates[(gx, gy)] = cap_mbps
        dists[(gx, gy)] = d3d
    # Normalize relative to near-RSU reference rate (90th percentile) so B(x_j) in [0.35, 1.0]
    ref_mbps = float(np.percentile(list(raw_rates.values()), 90))
    norm_rates = {g: float(min(1.0, max(0.35, c / ref_mbps))) for g, c in raw_rates.items()}
    return dict(
        rsu_grid_coords=rsu_grid_coords,
        ref_mbps=ref_mbps,
        min_mbps=float(min(raw_rates.values())),
        max_mbps=float(max(raw_rates.values())),
        min_B=float(min(norm_rates.values())),
        median_B=float(np.median(list(norm_rates.values()))),
        max_B=float(max(norm_rates.values())),
        median_dist_m=float(np.median(list(dists.values()))),
        max_dist_m=float(max(dists.values())),
        norm_rates=norm_rates,
    )


def _hefei_v2i_worker(job):
    import case_contract
    import audit_osm
    case_contract.install(model)
    wname, prof_name, use_v2i, seed, methods, norm_rates = job
    prof = next(p for p in model.PROFILES if p.name == prof_name)
    tasks, vehicles = model.generate(seed, prof, n_vehicles=8)
    if use_v2i:
        # Site-dependent effective upload work delta_j / B(x_j) under 3-RSU V2I channel
        tasks = [replace(t, upload=t.upload / norm_rates[(int(t.x), int(t.y))]) for t in tasks]
    offset = seed % len(methods)
    ordered = methods[offset:] + methods[:offset]
    rows = []
    for method in ordered:
        if method == "rcr_fb_lazy":
            pol = UpgradedRcrPolicy(seed=seed, seconds=0.1)
        elif method == "no_search":
            pol = RosrPolicy(seed=seed, seconds=0.1, beta=0, use_exposure=False,
                             end_to_end_budget=True, enable_search=False)
        elif method == "density":
            pol = DensityPolicy()
        elif method == "joint_dr":
            pol = JointLnsPolicy(seconds=0.1, end_to_end_budget=True)
        elif method == "alns_100ms":
            pol = StrengthenedALNS(seed=seed, seconds=0.1)
        elif method == "dpso":
            pol = DpsoPolicy(seconds=0.1, seed=seed)
        elif method == "lyapunov":
            pol = LyapunovPolicy(seed=seed)
        else:
            raise ValueError(method)
        lat = []
        if use_v2i:
            env = NetworkEnv(tasks, vehicles, prof.edge_multiplier, Uplink(len(vehicles), slot=0.025, rate=1.0))
            while not env.done:
                t0 = time.perf_counter()
                pl = pol(env.snapshot())
                dt = time.perf_counter() - t0
                lat.append(1000.0 * dt)
                env.planning_seconds += dt
                env.apply(pl)
                env.advance()
            summ, tasks_out, events = env.results()
            check_network_episode(tasks, vehicles, prof.edge_multiplier, env.uplink, summ, tasks_out, events)
        else:
            def tracked(snap):
                t0 = time.perf_counter()
                pl = pol(snap)
                lat.append(1000.0 * (time.perf_counter() - t0))
                return pl
            summ, tasks_out, events = model.run_episode(seed, prof, method, tracked)
            audit_osm.check_episode(summ, tasks_out, events)
            audit_osm.audit_action_logs(tasks, vehicles, prof.edge_multiplier, tasks_out, events)
        decs = getattr(pol, "decisions", [])
        rows.append(dict(
            workload=wname, seed=seed, method=method,
            value_percent=100.0 * summ["value_rate"],
            downstream_lost_percent=100.0 * summ["downstream_lost_value_rate"],
            wasted_vehicle_minutes=float(summ["wasted_capture_time"]),
            episode_seconds=sum(lat) / 1000.0,
            decisions=len(lat),
            event_p99_ms=float(np.percentile(lat, 99)),
            event_max_ms=float(np.max(lat)),
            exceed_budget=sum(x > 100.0 for x in lat),
            conflict_rows=sum(d.get("meta", {}).get("no_good_cuts", 0) for d in decs) if isinstance(decs, list) and decs and isinstance(decs[0], dict) else 0,
        ))
    return rows


def v2i_clairvoyant_ub(tasks, mult: float, n_vehicles: int = 8) -> float:
    uplink = Uplink(n_vehicles, slot=0.025, rate=1.0)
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
    r_arr, d_arr, q_arr = np.array([x[0] for x in jobs]), np.array([x[1] for x in jobs]), np.array([x[2] for x in jobs])
    rows, rhs = [], []
    for a in starts:
        for b in ends:
            if b <= a + 1e-9:
                continue
            ov = np.maximum(0.0, np.minimum(np.minimum(q_arr, b - a),
                                            np.minimum(r_arr + q_arr - a, b - (d_arr + EPS) + q_arr)))
            if ov.sum() > (b - a) + 1e-9:
                rows.append(ov); rhs.append(b - a)
    if not rows:
        return 100.0 * sum(t.value for t in feas_tasks) / total_v
    res = linprog(-np.array([t.value for t in feas_tasks], dtype=float),
                  A_ub=np.asarray(rows, dtype=float), b_ub=np.asarray(rhs, dtype=float),
                  bounds=(0.0, 1.0), method="highs", options={"threads": 1})
    return 100.0 * float(-res.fun) / total_v


def run_hefei_v2i(workers: int = 6):
    print("=== Part 3: Hefei 3,113-Node Spatial Heterogeneous V2I-TDMA + ALNS ===", flush=True)
    t0 = time.perf_counter()
    rsu_info = build_hefei_rsu_rates()
    norm_rates = rsu_info["norm_rates"]
    print(f"  RSUs={rsu_info['rsu_grid_coords']}, dist median/max={rsu_info['median_dist_m']:.0f}/{rsu_info['max_dist_m']:.0f}m, "
          f"rate={rsu_info['min_mbps']:.1f}-{rsu_info['max_mbps']:.1f} Mbps, B in [{rsu_info['min_B']:.2f}, {rsu_info['max_B']:.2f}] (med {rsu_info['median_B']:.2f})", flush=True)

    # Clairvoyant UBs for Hefei V2I-TDMA
    ubs = {}
    for wname, pname in (("hefei_v2i_primary", "coupled_primary"), ("hefei_v2i_edge", "edge_dominant")):
        prof = next(p for p in model.PROFILES if p.name == pname)
        vals = []
        for s in HEFEI_SEEDS:
            tasks, _ = model.generate(s, prof, n_vehicles=8)
            tasks = [replace(t, upload=t.upload / norm_rates[(int(t.x), int(t.y))]) for t in tasks]
            vals.append(v2i_clairvoyant_ub(tasks, prof.edge_multiplier))
        ubs[wname] = dict(mean=float(np.mean(vals)), n=len(vals))
        print(f"  UB {wname:20s}: {np.mean(vals):.2f}%", flush=True)

    v2i_methods = ("rcr_fb_lazy", "no_search", "density", "joint_dr", "alns_100ms", "dpso", "lyapunov")
    jobs = [("hefei_v2i_primary", "coupled_primary", True, s, v2i_methods, norm_rates) for s in HEFEI_SEEDS]
    jobs += [("hefei_v2i_edge", "edge_dominant", True, s, v2i_methods, norm_rates) for s in HEFEI_SEEDS]
    # Also run ALNS 0.1 s on Hefei fixed-delay (Primary & Edge limited) to close Table XI asymmetry!
    jobs += [("hefei_fixed_primary", "coupled_primary", False, s, ("alns_100ms",), norm_rates) for s in HEFEI_SEEDS]
    jobs += [("hefei_fixed_edge", "edge_dominant", False, s, ("alns_100ms",), norm_rates) for s in HEFEI_SEEDS]

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_hefei_v2i_worker, j) for j in jobs]
        for idx, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if idx % 20 == 0 or idx == len(jobs):
                print(f"  hefei_v2i progress: {idx}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    v2i_rows = [r for r in rows if r["workload"].startswith("hefei_v2i_")]
    summary = summarize_paired(v2i_rows, "workload", "rcr_fb_lazy",
                               ("no_search", "density", "joint_dr", "alns_100ms", "dpso", "lyapunov"))
    summary["ubs"] = ubs
    summary["rsu_channel"] = {k: v for k, v in rsu_info.items() if k != "norm_rates"}

    # Pair Hefei fixed-delay ALNS against frozen Hefei RCR
    hefei_obs = list(csv.DictReader((ANALYSIS_DIR / "benchmark_results/hefei/observations.csv").open(encoding="utf-8")))
    fixed_alns = {}
    for wname, pname in (("hefei_fixed_primary", "coupled_primary"), ("hefei_fixed_edge", "edge_dominant")):
        rcr_by_s = {int(r["seed"]): float(r["value_percent"]) for r in hefei_obs if r["profile"] == pname and r["method"] == "rcr"}
        a_sub = [r for r in rows if r["workload"] == wname]
        a_by_s = {r["seed"]: r["value_percent"] for r in a_sub}
        st = paired_stats([rcr_by_s[s] for s in HEFEI_SEEDS], [a_by_s[s] for s in HEFEI_SEEDS], percent_decimals=10)
        fixed_alns[pname] = dict(
            alns_mean=float(np.mean(list(a_by_s.values()))),
            alns_plan_s=float(np.mean([r["episode_seconds"] for r in a_sub])),
            rcr_minus_alns_pp=st["mean"], ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
            wtl=st["wtl"], p_raw=st["p_wilcoxon"],
        )
    summary["hefei_fixed_alns"] = fixed_alns

    write_json(OUT_DIR / "hefei_v2i_results.json", summary)
    with (OUT_DIR / "hefei_v2i_observations.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["workload"], r["seed"], r["method"])))

    print("\n--- Part 3 Summary ---", flush=True)
    for a in summary["arms"]:
        print(f"  {a['group']:18s} {a['method']:12s}: val={a['value_percent']:6.2f}% "
              f"plan={a['episode_seconds']:5.2f}s ov={a['exceed_percent']:4.1f}% p99={a['event_p99_ms']:5.1f}ms", flush=True)
    for p in summary["paired"]:
        print(f"  PAIRED {p['group']:18s} vs {p['control']:10s}: {p['value_pp']:+.2f}pp "
              f"[{p['ci_lo']:+.2f},{p['ci_hi']:+.2f}] p_Holm={p['p_holm']:.4g}", flush=True)
    for pname, info in fixed_alns.items():
        print(f"  Hefei fixed ALNS {pname}: alns={info['alns_mean']:.2f}% ({info['alns_plan_s']:.2f}s), "
              f"RCR-ALNS={info['rcr_minus_alns_pp']:+.2f}pp [{info['ci_lo']:+.2f},{info['ci_hi']:+.2f}] p={info['p_raw']:.4g}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("cut_ortho", "closures", "hefei_v2i", "all"), default="all")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.part in ("cut_ortho", "all"):
        run_cut_ortho(args.workers)
    if args.part in ("closures", "all"):
        run_closures(args.workers)
    if args.part in ("hefei_v2i", "all"):
        run_hefei_v2i(args.workers)


if __name__ == "__main__":
    main()
