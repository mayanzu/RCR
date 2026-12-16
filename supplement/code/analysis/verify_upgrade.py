"""Verify exact FB-DP release-floor lifting soundness and v2.1.0 archived upgrade datasets."""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
ANALYSIS = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "code"), str(ANALYSIS)]

from rosr.edge import EdgeOracle
from rcr_upgraded import fb_dp_critical_floors, strengthen_exact_fb

UP_DIR = ANALYSIS / "upgrade_results"
GRID_SEEDS = set(range(20463000, 20463030))
HEFEI_SEEDS = set(range(20464000, 20464030))


def _make_snapshot(a_e: float, durs: dict[int, float], dls: dict[int, float]):
    tasks = {
        j: SimpleNamespace(id=j, work=durs[j], deadline=dls[j], value=1.0)
        for j in durs
    }
    return SimpleNamespace(
        now=a_e,
        edge_active=None,
        multiplier=1.0,
        tasks=tasks,
    )


def verify_fb_dp_soundness(n_cases: int = 300) -> None:
    """Verify exact FB-DP lifting preserves infeasibility across 300 random infeasible instances."""
    rng = random.Random(20261216)
    checked = 0
    lifted_count = 0
    while checked < n_cases:
        k = rng.randint(3, 7)
        a_e = round(rng.uniform(0.0, 4.0), 2)
        releases, durs, dls = {}, {}, {}
        for j in range(k):
            q = round(rng.uniform(0.5, 3.5), 2)
            r = round(a_e + rng.uniform(0.0, 5.0), 2)
            d = round(r + q + rng.uniform(0.0, 5.0), 2)
            releases[j], durs[j], dls[j] = r, q, d
        s = _make_snapshot(a_e, durs, dls)
        oracle = EdgeOracle(s, margin=0.0)
        oracle.stats = Counter()
        if oracle._exact_all(releases) is not None:
            continue
        checked += 1
        # 1. Verify single-coordinate analytical floors from fb_dp_critical_floors
        single_floors = fb_dp_critical_floors(s, releases, margin=0.0)
        for j, fj in single_floors.items():
            if not (a_e - 1e-9 <= fj <= releases[j] + 1e-9):
                raise AssertionError(f"Single floor out of bounds on job {j}: {fj}")
            trial = dict(releases)
            trial[j] = fj
            if oracle._exact_all(trial) is not None:
                raise AssertionError(f"UNSOUND single-coord FB-DP lift on case {checked}, job {j}")
        # 2. Verify sequential multi-coordinate lifting in strengthen_exact_fb
        floors = strengthen_exact_fb(oracle, releases)
        for j in releases:
            if not (a_e - 1e-9 <= floors[j] <= releases[j] + 1e-9):
                raise AssertionError(f"Floor out of bounds on job {j}: {floors[j]} vs [{a_e}, {releases[j]}]")
        if oracle._exact_all(floors) is not None:
            raise AssertionError(f"UNSOUND sequential FB-DP floor lifting on case {checked}: {floors}")
        if any(floors[j] < releases[j] - 1e-6 for j in releases):
            lifted_count += 1
    print(f"FB-DP soundness: {checked}/{n_cases} infeasible instances verified ({lifted_count} strictly lifted, 0 violations)")


def verify_recorded_upgrade_data() -> None:
    """Verify completeness, seed coverage, and summary consistency of v2.1.0 archived runs."""
    # 1. Cut orthogonal & persistent reuse observations
    cut_rows = list(csv.DictReader((UP_DIR / "cut_ortho_observations.csv").open(encoding="utf-8")))
    cut_res = json.loads((UP_DIR / "cut_ortho_results.json").read_text(encoding="utf-8"))
    by_gm: dict[tuple[str, str], list[dict]] = {}
    for r in cut_rows:
        s = int(r["seed"])
        assert s in GRID_SEEDS, f"Unexpected grid seed {s}"
        by_gm.setdefault((r["workload"], r["method"]), []).append(r)
    for arm in cut_res["arms"]:
        key = (arm["group"], arm["method"])
        rows = by_gm[key]
        assert len(rows) == 30, f"Incomplete arm {key}: {len(rows)}"
        mean_v = sum(float(x["value_percent"]) for x in rows) / 30.0
        assert math.isclose(mean_v, arm["value_percent"], rel_tol=1e-9, abs_tol=1e-9), (key, mean_v, arm["value_percent"])
    print(f"cut_ortho: {len(cut_rows)} episode records across {len(cut_res['arms'])} arms verified")

    # 2. Hefei 3-RSU V2I-TDMA observations
    v2i_rows = list(csv.DictReader((UP_DIR / "hefei_v2i_observations.csv").open(encoding="utf-8")))
    v2i_res = json.loads((UP_DIR / "hefei_v2i_results.json").read_text(encoding="utf-8"))
    by_v2i: dict[tuple[str, str], list[dict]] = {}
    for r in v2i_rows:
        s = int(r["seed"])
        assert s in HEFEI_SEEDS, f"Unexpected Hefei seed {s}"
        by_v2i.setdefault((r["workload"], r["method"]), []).append(r)
    for arm in v2i_res["arms"]:
        key = (arm["group"], arm["method"])
        rows = by_v2i[key]
        assert len(rows) == 30, f"Incomplete Hefei V2I arm {key}: {len(rows)}"
        mean_v = sum(float(x["value_percent"]) for x in rows) / 30.0
        assert math.isclose(mean_v, arm["value_percent"], rel_tol=1e-9, abs_tol=1e-9), (key, mean_v, arm["value_percent"])
    print(f"hefei_v2i: {len(v2i_rows)} episode records across {len(v2i_res['arms'])} arms verified")

    # 3. Closures summary integrity
    clos = json.loads((UP_DIR / "closures_results.json").read_text(encoding="utf-8"))
    for req in ("no_search_sweep", "monolithic_e2e", "realtime_latency", "rcr_fb_eager"):
        assert req in clos, f"Missing {req} in closures_results.json"
    assert len(clos["no_search_sweep"]) == 3
    assert len(clos["monolithic_e2e"]) == 2
    assert len(clos["realtime_latency"]) == 2
    assert len(clos["rcr_fb_eager"]) == 3
    print("closures_results.json: no_search_sweep, monolithic_e2e, realtime_latency, rcr_fb_eager verified")


if __name__ == "__main__":
    verify_fb_dp_soundness(300)
    verify_recorded_upgrade_data()
