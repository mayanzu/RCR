"""Recompute paired statistics from the archived episode records."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from run_iotj_additions import GRID_SEEDS, _summarize_paired

DATA = Path(__file__).resolve().parent / "extended_results"
CONTROLS = ("no_search", "density", "joint_dr", "dpso", "lyapunov")


def verify(name, groups, key="workload", controls=CONTROLS):
    with (DATA / f"{name}_observations.csv").open(newline="", encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    identities = set()
    hashes = defaultdict(set)
    for row in rows:
        seed = int(row["seed"])
        group = row[key]
        identity = (group, seed, row["method"])
        if identity in identities or seed not in GRID_SEEDS or row["method"] not in ("rcr", *controls):
            raise ValueError(identity)
        identities.add(identity)
        if key == "workload":
            hashes[group, seed].add(row["stream_hash"])
        for field in ("value_percent", "count_percent", "downstream_lost_percent",
                      "episode_seconds", "event_p99_ms", "exceed_budget", "decisions",
                      "conflict_rows", "interval_rows"):
            row[field] = float(row[field])
    if len(rows) != groups * len(GRID_SEEDS) * (1 + len(controls)) or len({r[key] for r in rows}) != groups:
        raise ValueError(f"Incomplete family {name}")
    if any(len(values) != 1 or "" in values for values in hashes.values()):
        raise ValueError(f"Unpaired task streams in {name}")
    expected = json.loads((DATA / f"{name}_results.json").read_text(encoding="utf8"))
    computed = _summarize_paired(rows, key, "rcr", controls)
    for section, label in (("arms", "method"), ("paired", "control")):
        actual = {(r["group"], r[label]): r for r in computed[section]}
        seen = set()
        for ref in expected[section]:
            idx = ref["group"], ref[label]
            if idx in seen:
                raise ValueError(idx)
            seen.add(idx)
            for field, value in ref.items():
                if field in ("packing_calls", "mean_solves_per_call"):
                    continue
                test = actual[idx][field]
                if test != value and (isinstance(value, str) or not math.isclose(test, value, rel_tol=1e-10, abs_tol=1e-14)):
                    raise ValueError((idx, field, test, value))
        if seen != actual.keys():
            raise ValueError(section)
    print(f"{name}: {len(rows)} episodes, {len(computed['paired'])} contrasts verified")


if __name__ == "__main__":
    verify("tdma", 4)
    verify("tdma_wireless_sens", 3)
    verify("tight_cuts", 2, "budget", ("plain", "tuple"))
