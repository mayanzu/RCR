"""Run the benchmarked RCR policy and paired controls under a frozen protocol."""
import argparse
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from run_policy_comparison import (
    CODE, ROOT, PROFILES, aggregate, audit, fingerprint, model, np, run_episode,
    scipy, write_json,
)
from lit_dpso import DpsoPolicy
from lit_lyapunov import LyapunovPolicy
from rosr.comparison import DensityPolicy, JointLnsPolicy
from rosr.policy import RosrPolicy
from strengthened_alns import StrengthenedALNS
from value_coalition import ValueCoalitionPolicy

BASELINES = ("density", "joint_dr", "coalition", "dpso", "lyapunov",
             "edge_adapter", "e2e_repack", "vehicle_repack_edf")
ROADS = ("density", "joint_dr", "coalition", "dpso", "no_search")
CUTS = ("tuple", "plain")
ALNS = ("alns_100ms", "alns_2s")
BUDGETS = dict.fromkeys(("rcr", "no_search", *BASELINES, *CUTS, *ALNS), 0.1)
BUDGETS["alns_2s"] = 2.0
COMPARISONS = {
    "reference_and_sweep": [("rcr", method) for method in (*BASELINES, "no_search")],
    "alns": [("rcr", method) for method in ALNS],
    "cuts": [("rcr", method) for method in CUTS],
    "roads": [("rcr", method) for method in ROADS],
}


def make_policy(method, seed):
    if method in ("rcr", "no_search", *CUTS):
        return RosrPolicy(seed=seed, beta=0, use_exposure=False, end_to_end_budget=True,
                          enable_search=method != "no_search", conflict_cuts=method != "tuple",
                          strengthen_conflicts=method != "plain")
    if method in ALNS:
        return StrengthenedALNS(seed, BUDGETS[method])
    if method == "density":
        return DensityPolicy()
    if method == "joint_dr":
        return JointLnsPolicy(end_to_end_budget=True)
    if method == "coalition":
        return ValueCoalitionPolicy(end_to_end_budget=True)
    if method == "dpso":
        return DpsoPolicy(seed=seed)
    if method == "lyapunov":
        return LyapunovPolicy(seed=seed)
    return lambda snapshot: model.make_plan(snapshot, method)


def run_stream(job):
    output, network, profile, seed, methods = job
    original = model.legacy.travel_time
    auditor = audit
    if network == "hefei":
        import audit_osm
        import case_contract

        case_contract.install(model)
        auditor = audit_osm
    try:
        offset = seed % len(methods)
        rows = [
            run_episode(output, network, profile, seed, method, auditor,
                        policy_factory=make_policy, budgets=BUDGETS)
            for method in methods[offset:] + methods[:offset]
        ]
        if len({row["stream_hash"] for row in rows}) != 1:
            raise RuntimeError(f"Unpaired task streams in {network}/{profile.name}/{seed}")
        return rows
    finally:
        model.legacy.travel_time = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, choices=(1, 30), default=30)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.count == 1:
        grid_seed, road_seed = 20465000, 20466000
    else:
        grid_seed, road_seed = 20463000, 20464000

    matrix = []
    for profile in model.PROFILES:
        methods = ("rcr", *BASELINES)
        if profile.name in PROFILES:
            methods += ("no_search", *ALNS, *CUTS)
            matrix.append(("hefei", profile, road_seed, ("rcr", *ROADS)))
        matrix.append(("grid", profile, grid_seed, methods))
    for multiplier in (1.0, 2.0, 3.0):
        profile = model.Profile(f"edge_m{multiplier:.1f}", edge_multiplier=multiplier)
        matrix.append(("grid", profile, grid_seed, ("rcr", "density", "joint_dr")))

    sources = fingerprint()
    for path in (Path(__file__), CODE / "baselines/lit_dpso.py", CODE / "baselines/lit_lyapunov.py",
                 CODE / "baselines/value_coalition.py",
                 *ROOT.glob("supplement/opt/osm_hefei/data/*.npy")):
        sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = dict(
        count=args.count, workers=args.workers, solver_threads=1,
        python=platform.python_version(), scipy=scipy.__version__, numpy=np.__version__,
        machine=platform.platform(),
        policy={"beta": 0, "exposure": False, "budget": "end-to-end soft wall clock"},
        budget_seconds=BUDGETS,
        native_constructors=["density", "lyapunov", "edge_adapter", "e2e_repack", "vehicle_repack_edf"],
        matrix=[dict(network=network, profile=asdict(profile), seed_start=seed,
                     seed_end=seed + args.count - 1, methods=methods)
                for network, profile, seed, methods in matrix],
        sources=sources,
    )
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != json.loads(json.dumps(meta)):
        raise RuntimeError("Destination protocol or sources differ from this run.")
    write_json(manifest, meta)

    jobs = [(output, network, profile, start + offset, methods)
            for offset in range(args.count) for network, profile, start, methods in matrix]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_stream, job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            _, network, profile, seed, _ = futures[future]
            try:
                rows.extend(future.result())
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f"Failed stream: {network}/{profile.name}/{seed}") from exc
            print(f"{done}/{len(jobs)} {network}/{profile.name}/{seed} audited", flush=True)
    families = dict(COMPARISONS)
    # The road and grid controls are distinct families even where method names coincide.
    for network in ("grid", "hefei"):
        subset = output / network
        subset.mkdir(exist_ok=True)
        selected = {"roads": families["roads"]} if network == "hefei" else {
            name: pairs for name, pairs in families.items() if name != "roads"
        }
        aggregate(subset, [row for row in rows if row["network"] == network],
                  "confirm" if args.count == 30 else "pilot", selected)
    print(f"{len(rows)} audited episodes in {output}", flush=True)


if __name__ == "__main__":
    main()
