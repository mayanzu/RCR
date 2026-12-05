"""Run paired online ALNS comparisons and the isolated RCR Exposure ablation."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "code"
sys.path[:0] = [str(CODE), str(CODE / "baselines"),
                str(ROOT / "supplement/code/osm_hefei")]
from rosr.boot import audit, model
from rosr.policy import RosrPolicy
from reanalyse_paired_results import holm
from run_alns_control import ALNSv2
from run_protected_nosearch import paired_stats
from strengthened_alns import StrengthenedALNS


PROFILES = ("coupled_primary", "edge_dominant", "tighter_deadlines")
BUDGET = {"rcr": 0.1, "rcr_no_exposure": 0.1, "alns_100ms": 0.1, "alns_2s": 2.,
          "alns_old_100ms": 0.1}
COMPARISONS = {
    "alns": (("rcr", "alns_100ms"), ("rcr", "alns_2s")),
    "exposure": (("rcr", "rcr_no_exposure"),),
}


def fingerprint():
    sources = [*CODE.joinpath("rosr").glob("*.py"), *CODE.joinpath("runtime").glob("*.py"),
               ROOT / "supplement/code/osm_hefei/case_contract.py",
               ROOT / "supplement/code/osm_hefei/audit_osm.py",
               ROOT / "supplement/code/analysis/run_alns_control.py",
               ROOT / "supplement/code/analysis/strengthened_alns.py",
               ROOT / "supplement/code/analysis/reanalyse_paired_results.py",
               ROOT / "supplement/code/analysis/run_protected_nosearch.py", Path(__file__)]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(sources)}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def make_policy(method, seed):
    if method.startswith("rcr"):
        return RosrPolicy(seed=seed, end_to_end_budget=True,
                          use_exposure=method != "rcr_no_exposure")
    if method == "alns_old_100ms":
        return ALNSv2(seed, BUDGET[method])
    return StrengthenedALNS(seed, BUDGET[method])


def run_episode(out, network, profile, seed, method, auditor, *, policy_factory=make_policy,
                budgets=BUDGET):
    dest = out / "episodes" / network / profile.name / str(seed) / method
    dest.mkdir(parents=True, exist_ok=True)
    completion = dest / "summary.json"
    if completion.exists():
        if not (dest / "trace.json.gz").exists():
            raise RuntimeError(f"Missing audit trace for {dest}")
        return json.loads(completion.read_text(encoding="utf-8"))
    policy = policy_factory(method, seed)
    tasks, vehicles = model.generate(seed, profile)
    latencies = []

    def tracked(snapshot):
        started = time.perf_counter()
        plan = policy(snapshot)
        latencies.append(1000 * (time.perf_counter() - started))
        return plan

    summary, tasks_out, events = model.run_episode(seed, profile, method, tracked)
    auditor.check_episode(summary, tasks_out, events)
    auditor.audit_action_logs(tasks, vehicles, profile.edge_multiplier, tasks_out, events)
    decisions = getattr(policy, "decisions", [])
    if not decisions:
        decisions = [{} for _ in latencies]
    if len(decisions) != len(latencies):
        raise RuntimeError(f"Expected one decision record per policy call for {dest}")
    losses = sum(d["previous_guaranteed_value"] is not None
                 and d["continuation_status"] in ("valid", "empty")
                 and d["guaranteed_value"] < d["previous_guaranteed_value"] - model.EPS
                 for d in decisions if "guaranteed_value" in d)
    rejected = sum(d.get("meta", {}).get("action_rejections", 0) for d in decisions)
    if losses or (method == "rcr_no_exposure" and rejected):
        raise RuntimeError(f"Ablation changed the continuation contract for {dest}")
    with gzip.open(dest / "trace.json.gz", "wt", encoding="utf-8", compresslevel=3) as stream:
        json.dump({"tasks": tasks_out, "events": events, "decisions": decisions,
                   "event_ms": latencies}, stream, ensure_ascii=False, default=lambda x: x.item())
    payload = dict(
        network=network, profile=profile.name, seed=seed, method=method,
        stream_hash=summary["stream_hash"], audit="PASS", total_value=summary["total_value"],
        completed_value=summary["completed_value"], value_percent=100 * summary["value_rate"],
        downstream_lost_percent=100 * summary["downstream_lost_value_rate"],
        wasted_vehicle_minutes=summary["wasted_capture_time"],
        episode_seconds=sum(latencies) / 1000, decisions=len(latencies),
        exceed_budget=sum(x > 1000 * budgets[method] for x in latencies),
        continuation_losses=losses, exposure_candidate_cuts=rejected,
        guarded_initializations=sum(d.get("density_acceptance") == "continuation_guard" for d in decisions),
        acceptance_counts=dict(Counter(d.get("mode", d.get("stop")) for d in decisions
                                      if "mode" in d or "stop" in d)),
        alns_iterations=sum(d.get("iterations", d.get("iters", 0)) for d in decisions),
        alns_feasible=sum(d.get("feasible", 0) for d in decisions),
        alns_equal_moves=sum(d.get("equal_moves", 0) for d in decisions),
        alns_diverse_events=sum(d.get("distinct_solutions", 0) > 1 for d in decisions),
        alns_improved_events=sum(d["chosen_value"] > d["initial_value"]
                                 for d in decisions if "chosen_value" in d and "initial_value" in d),
        alns_changed_routes=sum(d["chosen_routes"] != d["initial_routes"] for d in decisions
                                if "initial_routes" in d),
        count_percent=100 * summary["count_rate"],
        interval_rows=sum(d.get("meta", {}).get("horn_cuts", 0) for d in decisions),
        conflict_rows=sum(d.get("meta", {}).get("no_good_cuts", 0) for d in decisions),
        event_ms=latencies,
    )
    write_json(completion, payload)
    return payload


def run_pair(job):
    path, network, name, seed, methods = job
    original_travel = model.legacy.travel_time
    auditor = audit
    if network == "hefei":
        import audit_osm
        import case_contract

        case_contract.install(model)
        auditor = audit_osm
    try:
        profile = next(p for p in model.PROFILES if p.name == name)
        # Rotate arm order within each scenario with the offset of the seed.
        shift = seed % len(methods)
        results = [run_episode(path, network, profile, seed, m, auditor)
                   for m in methods[shift:] + methods[:shift]]
        if len({r["stream_hash"] for r in results}) != 1:
            raise RuntimeError(f"Arms did not receive the same task stream for {job}")
        return results
    finally:
        model.legacy.travel_time = original_travel


def paired_effect(rows, treatment, control, field):
    a = [rows[k][treatment][field] for k in sorted(rows)]
    b = [rows[k][control][field] for k in sorted(rows)]
    return paired_stats(a, b, percent_decimals=10)


def aggregate(out, observations, stage, comparisons_by_family=COMPARISONS):
    observations.sort(key=lambda r: (r["network"], r["profile"], r["seed"], r["method"]))
    rows_by_cell, cells = {}, {}
    for trial in observations:
        cell = trial["network"], trial["profile"]
        rows_by_cell.setdefault(cell, {}).setdefault(trial["seed"], {})[trial["method"]] = trial
        cells.setdefault((*cell, trial["method"]), []).append(trial)
    arms, comparisons = [], {}
    for (network, profile, method), rows in sorted(cells.items()):
        latencies = [ms for r in rows for ms in r["event_ms"]]
        arms.append(dict(network=network, profile=profile, method=method, n=len(rows),
                         value_percent=float(np.mean([r["value_percent"] for r in rows])),
                         downstream_lost_percent=float(np.mean([r["downstream_lost_percent"] for r in rows])),
                         episode_seconds=float(np.mean([r["episode_seconds"] for r in rows])),
                         event_p50_ms=float(np.percentile(latencies, 50)),
                         event_p95_ms=float(np.percentile(latencies, 95)),
                         event_p99_ms=float(np.percentile(latencies, 99)),
                         exceed_percent=100 * sum(r["exceed_budget"] for r in rows) / len(latencies),
                         decisions=len(latencies), exposure_cuts=sum(r["exposure_candidate_cuts"] for r in rows),
                         alns_diverse_events=sum(r["alns_diverse_events"] for r in rows),
                         alns_equal_moves=sum(r["alns_equal_moves"] for r in rows),
                         alns_improved_events=sum(r["alns_improved_events"] for r in rows),
                         alns_changed_routes=sum(r["alns_changed_routes"] for r in rows)))
    if stage == "confirm":
        for family, contrasts in comparisons_by_family.items():
            comparisons[family] = tests = []
            for (network, profile), trials in sorted(rows_by_cell.items()):
                for treatment, control in contrasts:
                    if not all({treatment, control} <= arms_by_seed.keys() for arms_by_seed in trials.values()):
                        continue
                    quality = paired_effect(trials, treatment, control, "value_percent")
                    timing = paired_effect(trials, treatment, control, "episode_seconds")
                    loss = paired_effect(trials, treatment, control, "downstream_lost_percent")
                    waste = paired_effect(trials, treatment, control, "wasted_vehicle_minutes")
                    tests.append(dict(network=network, profile=profile, treatment=treatment, control=control,
                                      n=len(trials), value_pp=quality["mean"], ci_lo=quality["ci_lo"],
                                      ci_hi=quality["ci_hi"], wtl=quality["wtl"],
                                      p_unadjusted=quality["p_wilcoxon"], time_s=timing["mean"],
                                      time_ci_lo=timing["ci_lo"], time_ci_hi=timing["ci_hi"],
                                      downstream_loss_pp=loss["mean"], wasted_vehicle_minutes=waste["mean"]))
            holm(tests)
    with (out / "observations.csv").open("w", newline="", encoding="utf-8") as stream:
        compact = [{k: v for k, v in row.items() if k != "event_ms"} for row in observations]
        writer = csv.DictWriter(stream, fieldnames=list(compact[0]))
        writer.writeheader()
        writer.writerows(compact)
    write_json(out / "results.json", dict(stage=stage, observations=len(observations),
                                         arms=arms, paired=comparisons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    count = 1 if args.stage == "pilot" else 30
    grid_start, road_start = (20461000, 20462000) if args.stage == "pilot" else (20463000, 20464000)
    grid_methods = ("rcr", "rcr_no_exposure", "alns_100ms", "alns_2s")
    if args.stage == "pilot":
        grid_methods += ("alns_old_100ms",)
    meta = dict(stage=args.stage, seeds={"grid": [grid_start, grid_start + count - 1],
               "hefei": [road_start, road_start + count - 1]}, profiles=list(PROFILES),
                versions={"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                machine=platform.platform(), workers=args.workers, solver_threads=1, budget_seconds=BUDGET,
                grid_methods=list(grid_methods), hefei_methods=["rcr", "rcr_no_exposure"],
                alns_novelty_patience=96, primary_stat_families=COMPARISONS,
                tolerable_exposure_removal_loss_pp=0.15, sources=fingerprint())
    manifest = out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != json.loads(json.dumps(meta)):
        raise RuntimeError("Destination contains an experiment with different source or protocol.")
    write_json(manifest, meta)
    # Run the shorter road matrix alongside the grid matrix.
    jobs = [(out, network, profile, start + offset, methods)
            for offset in range(count) for profile in PROFILES
            for network, start, methods in (("hefei", road_start, ("rcr", "rcr_no_exposure")),
                                            ("grid", grid_start, grid_methods))]
    observations = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_pair, job): job for job in jobs}
        for number, future in enumerate(as_completed(pending), 1):
            observations.extend(future.result())
            _, network, profile, seed, _ = pending[future]
            print(f"{number}/{len(jobs)} paired and audited: {network} {profile} {seed}", flush=True)
    aggregate(out, observations, args.stage)
    print(f"{len(observations)} audited episodes. Summary: {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
