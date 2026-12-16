"""Upgraded RCR solver components (exact FB-DP floor lifting, lazy persistent cut injection,
orthogonal Eq. (11) toggle, Eq. (7) A_e screening, and per-module runtime telemetry).

Leaves the frozen `rosr/` core untouched so `verify_package.py` remains 100% green.
"""
from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from rosr.boot import EPS, model, validate_plan, action_key
from rosr.capacity import (
    deadline_value_bound,
    energy_violations,
    mandatory_overlap,
    release_lower_bounds,
    release_value_bound,
)
from rosr.continuation import ActionArchive, Continuation
from rosr.core import (
    EXACT_EDGE_MAX_JOBS,
    HORN_ROUNDS,
    MAX_DEPTH,
    MAX_ROUTES_PER_VEHICLE,
    POOL_DENSITY_SLOTS,
    POOL_SLACK_SLOTS,
    ROUTE_POOL_FACTOR,
    Route,
    _Builder,
    _horn_terms,
    _release_conflict_cut,
    _selected_plan,
    _violated_intervals,
    route_risk,
)
from rosr.criteria import (
    ACCEPTED,
    acceptance_reason,
    exposure_cost,
    plan_resources,
    release_profile,
    slack_floor,
    sunk_value,
)
from rosr.edge import ConflictStore, EdgeOracle
from rosr.evaluation import EvaluationContext, density_initialize, local_equal_value_probe
from rosr.policy import ALGORITHM_VERSION, DEFAULT_BETA, PolicyStats
from rosr.transmission import route_releases


# ---------------------------------------------------------------------------
# 1. Exact Forward-Backward Subset DP Analytical Release-Floor Lifting
# ---------------------------------------------------------------------------
def fb_dp_critical_floors(s, floors: dict[int, float], margin: float = 0.0,
                          safety_eps: float = 1e-4) -> dict[int, float]:
    """Compute exact tightest single-coordinate release floors via one forward
    and one backward subset DP pass, holding all other coordinates fixed.

    Returns a dict {j: l_j_star} where lowering ONLY job j from floors[j] to
    l_j_star preserves certified nonpreemptive infeasibility of K.
    """
    ids = sorted(floors)
    n = len(ids)
    if n == 0:
        return {}
    base = float(model.edge_cursor(s))
    size = 1 << n
    full = size - 1
    work = [float(s.tasks[j].work * s.multiplier) for j in ids]
    dead = [float(s.tasks[j].deadline - margin) for j in ids]
    ready = [max(base, float(floors[j])) for j in ids]
    bits = [1 << k for k in range(n)]
    inf = float("inf")
    ninf = -inf
    eps_tol = EPS

    # Forward DP: F[mask] = earliest feasible completion time of subset mask
    F = [inf] * size
    F[0] = base
    for mask in range(size):
        cur = F[mask]
        if cur == inf:
            continue
        for k in range(n):
            bit = bits[k]
            if mask & bit:
                continue
            rk = ready[k]
            end = (cur if cur >= rk else rk) + work[k]
            if end <= dead[k] + eps_tol:
                nxt = mask | bit
                if end < F[nxt]:
                    F[nxt] = end

    # If already feasible at current floors, do not lift (soundness guard)
    if F[full] < inf:
        return dict(floors)

    # Backward DP: L[mask] = latest allowed start time of first job in subset mask
    # so every job in mask finishes by its deadline respecting ready[k].
    L = [ninf] * size
    L[0] = inf
    for mask in range(1, size):
        best_l = ninf
        for k in range(n):
            bit = bits[k]
            if not (mask & bit):
                continue
            rem = mask ^ bit
            l_rem = L[rem]
            if l_rem == ninf:
                continue
            uk = (dead[k] if dead[k] <= l_rem else l_rem) - work[k]
            # Use strict margin +eps_tol matching forward feasibility condition
            if ready[k] <= uk + eps_tol and uk > best_l:
                best_l = uk
        L[mask] = best_l

    # Analytical critical release floor per coordinate j (holding others fixed)
    out = {}
    for k in range(n):
        bit = bits[k]
        other = full ^ bit
        crit = ninf
        # Enumerate all predecessor subsets D of other
        sub = other
        while True:
            fd = F[sub]
            if fd < inf:
                after = other ^ sub
                la = L[after]
                if la > ninf:
                    uk = (dead[k] if dead[k] <= la else la) - work[k]
                    if fd <= uk + eps_tol and uk > crit:
                        crit = uk
            if sub == 0:
                break
            sub = (sub - 1) & other
        if crit == ninf:
            # No predecessor/successor split can accommodate job k even at base
            l_star = base
        else:
            # Strictly above critical threshold to remain certified infeasible
            l_star = max(base, crit + safety_eps)
            if l_star > ready[k]:
                l_star = ready[k]
        out[ids[k]] = l_star
    return out


def strengthen_exact_fb(oracle: EdgeOracle, floors: dict[int, float],
                        stop=None, max_passes: int = 4,
                        min_drop: float = 1e-3, safety_eps: float = 1e-4) -> dict[int, float]:
    """Sequential greedy coordinate lifting via exact forward-backward subset DP.

    Each step computes exact single-coordinate critical floors for all j in K
    in O(n 2^n), picks the coordinate with largest drop, updates it, and
    re-checks if another pass can lower remaining coordinates further.
    Every accepted lift is mathematically certified infeasible (and double-checked
    when near numerical boundaries).
    """
    strengthened = {j: max(float(model.edge_cursor(oracle.s)), float(r))
                    for j, r in floors.items()}
    if len(strengthened) <= 1 or len(strengthened) > 8:
        return strengthened
    passes = 0
    for _ in range(max_passes):
        if stop is not None and stop():
            break
        cand = fb_dp_critical_floors(oracle.s, strengthened, margin=oracle.margin,
                                     safety_eps=safety_eps)
        passes += 1
        # Choose coordinate with largest strictly positive drop
        best_j, best_drop = None, min_drop
        for j in sorted(strengthened):
            drop = strengthened[j] - cand[j]
            if drop > best_drop:
                best_drop = drop
                best_j = j
        if best_j is None:
            break
        trial = dict(strengthened)
        trial[best_j] = cand[best_j]
        # Soundness check: verify exact infeasibility (uses memoized exact DP if needed)
        if oracle._exact_all(trial) is None:
            strengthened = trial
        else:
            # Numerical boundary fallback: try midpoint once
            mid = 0.5 * (strengthened[best_j] + cand[best_j])
            trial[best_j] = mid
            if oracle._exact_all(trial) is None:
                strengthened = trial
            else:
                break
    oracle.stats["fb_passes"] += passes
    return strengthened


# ---------------------------------------------------------------------------
# 2. Candidate Route Enumeration with Exact A_e Screening (Fixes Eq. (7) AUD-04)
# ---------------------------------------------------------------------------
def enumerate_routes_fixed(s, vid, max_depth=MAX_DEPTH, max_routes=MAX_ROUTES_PER_VEHICLE,
                           beta=0.0, anchor=(), focus=(), stop=None, pool_factor=ROUTE_POOL_FACTOR):
    """Same as rosr.core.enumerate_routes, except individual feasibility checks
    max(A_e, R_{j,omega}) + q_j <= d_j (fixing Eq. (7) A_e screening omission)."""
    v = s.vehicles[vid]
    base_time, base_loc = model.route_base(s, vid)
    edge_avail = float(model.edge_cursor(s))
    options = []
    for j, st in s.status.items():
        if st != "pending":
            continue
        t = s.tasks[j]
        if t.sensor != v.sensor:
            continue
        leg = model.legacy.travel_time(*base_loc, t.x, t.y, v.speed)
        if base_time + leg < t.release - EPS:
            continue
        finish = base_time + leg + t.service
        if max(edge_avail, finish + t.upload) + t.work * s.multiplier > t.deadline + EPS:
            continue
        options.append((j, leg, finish))
    focus = set(focus)
    options.sort(key=lambda o: (o[0] not in focus, s.tasks[o[0]].deadline, -s.tasks[o[0]].value))

    budget = max_routes * pool_factor
    routes = [Route(vid, (), {}, {}, 0.0, 0.0, base_time)]
    stack = [((), base_time, base_loc, 0.0, {}, {}, 0.0)]
    while stack and len(routes) < budget:
        prefix, cursor, loc, travel, captures, reports, occupancy = stack.pop()
        if prefix and stop is not None and stop():
            break
        if len(prefix) >= max_depth:
            continue
        for j, _, _ in reversed(options):
            if prefix and stop is not None and stop():
                break
            if j in captures:
                continue
            t = s.tasks[j]
            nxt_loc = (t.x, t.y)
            leg = model.legacy.travel_time(*loc, t.x, t.y, v.speed)
            if cursor + leg < t.release - EPS:
                continue
            finish = cursor + leg + t.service
            if max(edge_avail, finish + t.upload) + t.work * s.multiplier > t.deadline + EPS:
                continue
            cap = dict(captures)
            cap[j] = finish
            rep = route_releases(s, vid, cap)
            if any(max(edge_avail, rep[k]) + s.tasks[k].work * s.multiplier > s.tasks[k].deadline + EPS
                   for k in cap):
                continue
            occ = occupancy + leg + t.service
            path = prefix + (j,)
            routes.append(Route(vid, path, cap, rep, travel + leg, occ, finish))
            stack.append((path, finish, nxt_loc, travel + leg, cap, rep, occ))

    def quality(w):
        value = sum(s.tasks[k].value for k in w.tasks)
        return (-value / max(w.occupancy, EPS), -value, w.finish, w.tasks)

    def edge_slack(w):
        return min(s.tasks[k].deadline - max(edge_avail, w.reports[k]) - s.tasks[k].work * s.multiplier
                   for k in w.tasks)

    singles = [w for w in routes if len(w.tasks) == 1]
    rest = [w for w in routes if len(w.tasks) > 1]
    kept = [routes[0]] + singles
    multi_budget = max(0, max_routes - len(kept))
    share = POOL_DENSITY_SLOTS / (POOL_DENSITY_SLOTS + POOL_SLACK_SLOTS)
    density_slots = max(1, int(round(multi_budget * share))) if multi_budget else 0
    kept += sorted(rest, key=quality)[:density_slots]
    seen = {w.tasks for w in kept}
    by_slack = sorted((w for w in rest if w.tasks not in seen),
                      key=lambda w: (edge_slack(w), -sum(s.tasks[k].value for k in w.tasks), w.tasks),
                      reverse=True)
    kept += by_slack[:multi_budget - density_slots]
    if focus:
        seen = {w.tasks for w in kept}
        focused = [w for w in rest if w.tasks not in seen and focus & w.task_set]
        focused.sort(key=lambda w: (sum(w.reports[j] for j in focus & w.task_set)
                                    / len(focus & w.task_set), quality(w)))
        kept += focused[:8]
    anchor = tuple(anchor)
    protected = [anchor]
    if len(anchor) > max_depth:
        protected += [anchor[:k] + anchor[k + 1:] for k in range(len(anchor))]
        protected += [anchor[:k] + (anchor[k + 1], anchor[k]) + anchor[k + 2:]
                      for k in range(len(anchor) - 1)]
    for path in protected:
        if not path or any(w.tasks == path for w in kept):
            continue
        raw = [() for _ in s.vehicles]
        raw[vid] = path
        pred = model.route_predictions(s, raw)
        if pred is not None:
            captures, travel = pred
            reports = route_releases(s, vid, captures)
            if any(max(edge_avail, reports[j]) + s.tasks[j].work * s.multiplier > s.tasks[j].deadline + EPS
                   for j in captures):
                continue
            finish = captures[path[-1]]
            kept.append(Route(vid, path, captures, reports, travel, finish - base_time, finish))
    return kept


# ---------------------------------------------------------------------------
# 3. Upgraded LBBD Master with Lazy Persistent Cuts, FB-DP Lifting & Telemetry
# ---------------------------------------------------------------------------
def solve_set_packing_upgraded(
    s, routes_by_vehicle, report_release, beta=0.0, seconds=0.1,
    baseline=None, strict_value_only=False, conflict_cuts=True,
    conflict_store=None, align_ties=True, use_exposure=False,
    strengthen_conflicts=True, fb_strengthen=True,
    lazy_conflict_store=True, use_energy_cuts=True,
):
    """Upgraded solve_set_packing supporting:
      - lazy_conflict_store: lazy separation of persistent ConflictStore cuts
      - fb_strengthen: exact forward-backward DP analytical floor lifting
      - use_energy_cuts: toggle for Eq. (11) interval capacity cuts (2x2 ablation)
      - full per-module runtime breakdown and |S|>14 / unresolved telemetry
    """
    started = time.perf_counter()
    now, edge_base = s.now, model.edge_cursor(s) - s.now
    edge_avail = float(model.edge_cursor(s))
    b, y = _Builder(), {}
    secondary = {}
    for vid, routes in enumerate(routes_by_vehicle):
        for w in routes:
            y[w] = b.var(("y", vid, w.tasks))
            secondary[y[w]] = w.travel + w.occupancy + sum(r - now for r in w.reports.values())
            if beta:
                secondary[y[w]] += route_risk(s, w, beta)
        b.row({y[w]: 1 for w in routes}, hi=1)

    captured = {}
    for ws in routes_by_vehicle:
        for w in ws:
            for j in w.tasks:
                captured.setdefault(j, []).append(w)
    jobs = sorted(set(captured) | set(report_release))
    z = {j: b.var(("z", j), objective=-s.tasks[j].value) for j in jobs}
    existing_reports = set(report_release)
    retention = {z[j]: s.tasks[j].value for j in jobs if j in existing_reports}
    for j, ws in captured.items():
        b.row({z[j]: 1, **{y[w]: -1 for w in ws}}, lo=0, hi=0)
    for j in jobs:
        if s.tasks[j].deadline - now - s.tasks[j].work * s.multiplier < edge_base - EPS:
            b.row({z[j]: 1}, hi=0)

    effective_reports = {j: max(r, edge_avail) for j, r in report_release.items()}
    oracle = EdgeOracle(s, store=conflict_store if conflict_cuts else None)

    reused_cuts = 0
    active_stored = []
    injected_stored = set()
    if conflict_cuts and conflict_store is not None:
        active_stored = conflict_store.active(s, jobs)
        if not lazy_conflict_store:
            for floors in active_stored:
                _release_conflict_cut(s, b, y, z, routes_by_vehicle, effective_reports, floors)
                reused_cuts += 1

    if baseline is not None:
        b.row({z[j]: s.tasks[j].value for j in jobs}, lo=baseline.value - EPS)

    cuts = nogoods = solves = 0
    lazy_store_hits = 0
    large_s_calls = 0
    stage_solves = Counter()
    t_milp = t_energy = t_oracle = t_iis = t_lift = 0.0

    ret_values = list(retention.values())
    integer_retention = (all(float(v).is_integer() for v in ret_values)
                         and sum(abs(v) for v in ret_values) <= 2**52)
    retention_gap = math.gcd(*(int(v) for v in ret_values)) if ret_values and integer_retention else 1
    resource_bound = sum(max((secondary[y[w]] for w in routes), default=0.0)
                         for routes in routes_by_vehicle)
    encoding = "bounded_integer_retention" if integer_retention else "exact_fractional_fallback"
    conflict_sizes = []
    plan, chosen, selected = None, [], set()
    best = baseline

    def compact(p):
        return (p.travel + sum(p.capture_times[r[-1]] - model.route_base(s, i)[0]
                               for i, r in enumerate(p.routes) if r) + p.wait)

    def rank(p):
        sunk = sum(s.tasks[j].value for j in p.edge_order if j in existing_reports)
        return (-p.value, -sunk, compact(p))

    archive = ActionArchive(s, rank)
    if baseline is not None:
        archive.add(baseline)
    action_rejections = 0
    margin = slack_floor(s, baseline) if baseline is not None else 0.0
    stage = "value"
    status = None
    primary_bound = None
    primary_optimal = False
    tie_mode = False
    tie_rows = 0
    reason = "budget_exhausted"
    separated_intervals = set()

    def stop():
        return time.perf_counter() - started >= seconds

    def align_equal_value():
        old = plan_resources(s, baseline)
        b.row({y[w]: w.travel for ws in routes_by_vehicle for w in ws}, hi=old[0] + EPS)
        b.row({y[w]: w.occupancy for ws in routes_by_vehicle for w in ws}, hi=old[1] + EPS)
        existing = {j for j, st in s.status.items() if st in ("ready", "uploading")}
        b.row({z[j]: s.tasks[j].value for j in jobs if j in existing},
              lo=sunk_value(s, baseline, existing) - EPS)
        lower_sum = {}
        for ws in routes_by_vehicle:
            for w in ws:
                lower_sum[y[w]] = sum(max(edge_avail, w.reports[j]) + s.tasks[j].work * s.multiplier - now
                                      for j in w.tasks)
                vid = w.vehicle
                old_route = baseline.routes[vid]
                old_head = baseline.capture_times[old_route[0]] - now if old_route else 0.0
                if (s.vehicles[vid].active is None and w.tasks
                        and w.captures[w.tasks[0]] - now > old_head + EPS):
                    b.ub[y[w]] = 0.0
                if any(max(edge_avail, w.reports[j]) + s.tasks[j].work * s.multiplier
                       > s.tasks[j].deadline - margin + EPS for j in w.tasks):
                    b.ub[y[w]] = 0.0
        for j, r in effective_reports.items():
            lower_sum[z[j]] = r + s.tasks[j].work * s.multiplier - now
            if r + s.tasks[j].work * s.multiplier > s.tasks[j].deadline - margin + EPS:
                b.ub[z[j]] = 0.0
        b.row(lower_sum, hi=old[2] + EPS)
        return 4

    while solves < 2 * HORN_ROUNDS + 4:
        remaining = seconds - (time.perf_counter() - started)
        if remaining <= 0:
            break
        t0 = time.perf_counter()
        res = b.solve(max(0.001, remaining))
        t_milp += time.perf_counter() - t0
        solves += 1
        stage_solves[stage] += 1
        status = int(res.status)
        if status in (2, 3, 4) or res.x is None:
            reason = "no_solver_incumbent"
            break
        chosen = [w for w, idx in y.items() if res.x[idx] > 0.5]
        selected = {j for j, idx in z.items() if res.x[idx] > 0.5}
        if stage == "value":
            bound = getattr(res, "mip_dual_bound", None)
            primary_bound = None if bound is None else float(-bound)
        if (strict_value_only and baseline is not None and stage == "value"
                and res.status == 0 and -res.fun <= baseline.value + EPS):
            primary_optimal = True
            reason = "pool_value_bound"
            break

        # Lazy persistent conflict separation: O(|active| * |K|) check before energy/oracle
        if conflict_cuts and lazy_conflict_store and active_stored and not tie_mode:
            cur_releases = dict(effective_reports)
            for w in chosen:
                for j, r in w.reports.items():
                    cur_releases[j] = r if r >= edge_avail else edge_avail
            violated_idxs = []
            for idx_st, floors in enumerate(active_stored):
                if idx_st in injected_stored:
                    continue
                if all((j in selected) and (cur_releases[j] >= r - EPS)
                       for j, r in floors.items()):
                    violated_idxs.append(idx_st)
            if violated_idxs:
                for idx_st in violated_idxs[:4]:
                    _release_conflict_cut(s, b, y, z, routes_by_vehicle, effective_reports,
                                          active_stored[idx_st])
                    injected_stored.add(idx_st)
                    reused_cuts += 1
                    lazy_store_hits += 1
                continue

        if use_energy_cuts:
            te0 = time.perf_counter()
            broken = _violated_intervals(s, chosen, selected, effective_reports, edge_base,
                                         margin=margin if tie_mode else 0.0)
            t_energy += time.perf_counter() - te0
            if broken:
                if conflict_cuts and conflict_store is not None and not tie_mode:
                    a, end = broken[0]
                    releases = dict(effective_reports)
                    for w in chosen:
                        releases.update({j: max(edge_avail, r) for j, r in w.reports.items()})
                    floors = {j: releases[j] for j in selected
                              if mandatory_overlap(releases[j] - now, s.tasks[j].deadline - now,
                                                   s.tasks[j].work * s.multiplier, a, end) > 0.0}
                    conflict_store.add(s, floors)
                added = False
                for a, end in broken:
                    key = (tie_mode, round(a, 7), round(end, 7))
                    if key in separated_intervals:
                        continue
                    terms, _ = _horn_terms(s, y, z, routes_by_vehicle, effective_reports, a, end,
                                           margin=margin if tie_mode else 0.0)
                    b.row(terms, hi=end - a + EPS * (len(jobs) + 2))
                    separated_intervals.add(key)
                    cuts += 1
                    added = True
                if added:
                    continue

        if len(selected) > EXACT_EDGE_MAX_JOBS:
            large_s_calls += 1
        to0 = time.perf_counter()
        plan, infeasible = _selected_plan(s, chosen, selected, oracle)
        t_oracle += time.perf_counter() - to0
        if plan is None:
            if not infeasible:
                reason = "decode_unknown"
                break
            if nogoods >= 8:
                reason = "no_good_limit"
                break
            if conflict_cuts:
                releases = dict(effective_reports)
                for w in chosen:
                    releases.update({j: max(edge_avail, r) for j, r in w.reports.items()})
                ti0 = time.perf_counter()
                floors = oracle.minimal_conflict({j: releases[j] for j in selected}, stop=stop)
                t_iis += time.perf_counter() - ti0
                if strengthen_conflicts and len(floors) <= 8 and not stop():
                    tl0 = time.perf_counter()
                    if fb_strengthen:
                        floors = strengthen_exact_fb(oracle, floors, stop=stop)
                    else:
                        floors = oracle.strengthen(floors, stop=stop)
                    t_lift += time.perf_counter() - tl0
                _release_conflict_cut(s, b, y, z, routes_by_vehicle, effective_reports, floors)
                if conflict_store is not None and not tie_mode:
                    conflict_store.add(s, floors)
                conflict_sizes.append(len(floors))
            else:
                literals = [y[w] for w in chosen if w.tasks]
                literals += [z[j] for j in selected if j in report_release]
                b.row({idx: 1 for idx in literals}, hi=len(literals) - 1)
            nogoods += 1
            continue

        validate_plan(s, plan)
        acceptable = (baseline is None or acceptance_reason(
            s, plan, baseline, guarded=True, compact_ties=not strict_value_only,
            use_exposure=use_exposure) in ACCEPTED)
        if acceptable:
            archive.add(plan)
            best = archive.best()
        elif use_exposure and baseline is not None and plan.value > baseline.value + EPS:
            ones = [i for i, x in enumerate(res.x) if x > 0.5]
            zeros = [i for i, x in enumerate(res.x) if x <= 0.5]
            b.row({**{i: 1 for i in ones}, **{i: -1 for i in zeros}}, hi=len(ones) - 1)
            action_rejections += 1
            if action_rejections >= 4:
                reason = "action_guard_limit"
                break
            continue

        if stage == "compact":
            reason = "compact_solution"
            break
        if status != 0:
            reason = "time_limited_value_solution"
            break
        if stage == "value":
            primary_optimal = True
            b.row({z[j]: s.tasks[j].value for j in jobs},
                  lo=plan.value - EPS, hi=plan.value + EPS)
            if align_ties and baseline is not None and abs(plan.value - baseline.value) <= EPS:
                tie_rows = align_equal_value()
                tie_mode = True
                oracle = EdgeOracle(s, margin=margin)
            if integer_retention:
                b.objective = [-retention.get(i, 0.0) / retention_gap
                               + secondary.get(i, 0.0) / (2 * resource_bound + 1)
                               for i in range(len(b.keys))]
                stage = "compact"
            else:
                b.objective = [-retention.get(i, 0.0) for i in range(len(b.keys))]
                stage = "retain"
            continue
        kept = sum(s.tasks[j].value for j in selected if j in existing_reports)
        b.row({z[j]: s.tasks[j].value for j in existing_reports}, lo=kept - EPS)
        scale = max(1.0, sum(secondary.values()))
        b.objective = [secondary.get(i, 0.0) / scale for i in range(len(b.keys))]
        stage = "compact"

    meta = dict(
        mode="route_set_packing_upgraded", status=status, stop_reason=reason,
        certification=("restricted_master_optimal" if action_rejections else "route_pool_value_optimal")
        if primary_optimal else "feasible_or_fallback",
        primary_dual_bound=primary_bound,
        variables=len(b.keys), constraints=len(b.lo), horn_cuts=cuts,
        no_good_cuts=nogoods, solves=solves, plan=best,
        routes_enumerated=sum(len(r) for r in routes_by_vehicle),
        stage_solves=dict(stage_solves), secondary_encoding=encoding,
        resource_bound=resource_bound, solver_threads=1,
        elapsed_seconds=time.perf_counter() - started,
        solver_budget_seconds=seconds, edge_oracle=dict(oracle.stats),
        conflict_sizes=conflict_sizes, selected_jobs=len(selected),
        reused_conflict_cuts=reused_cuts, lazy_store_hits=lazy_store_hits,
        large_s_calls=large_s_calls,
        decode_unknown=int(reason == "decode_unknown"),
        milp_ms=1000.0 * t_milp, energy_ms=1000.0 * t_energy,
        oracle_ms=1000.0 * t_oracle, iis_ms=1000.0 * t_iis, lift_ms=1000.0 * t_lift,
        tie_acceptance_rows=tie_rows,
        action_candidates=len(archive.plans), action_duplicates=archive.duplicates,
        action_rejections=action_rejections,
        pool_sizes=[len(r) for r in routes_by_vehicle],
    )
    return chosen, selected, meta


class UpgradedRcrPolicy:
    """Drop-in upgraded RCR policy with configurable FB-DP lifting, lazy persistent store,
    Eq. (11) toggle, and exact Eq. (7) A_e screening."""

    def __init__(self, beta=0.0, max_depth=3, seconds=0.1, seed=0,
                 compact_ties=True, conflict_cuts=True, urgency_alpha=0.0, slack_price=0.0,
                 pool_routes=64, pool_factor=4, *, use_exposure=False, end_to_end_budget=True,
                 enable_search=True, strengthen_conflicts=True, fb_strengthen=True,
                 lazy_conflict_store=False, use_energy_cuts=True, use_persistent_store=True,
                 fix_eq7=True):
        self.beta, self.max_depth, self.seconds, self.seed = beta, max_depth, seconds, seed
        self.compact_ties, self.conflict_cuts = compact_ties, conflict_cuts
        self.urgency_alpha, self.slack_price = urgency_alpha, slack_price
        self.pool_routes, self.pool_factor = pool_routes, pool_factor
        self.use_exposure = use_exposure
        self.end_to_end_budget = end_to_end_budget
        self.enable_search = enable_search
        self.strengthen_conflicts = strengthen_conflicts
        self.fb_strengthen = fb_strengthen
        self.lazy_conflict_store = lazy_conflict_store
        self.use_energy_cuts = use_energy_cuts
        self.use_persistent_store = use_persistent_store
        self.fix_eq7 = fix_eq7
        self.stats, self.decisions = PolicyStats(), []
        self.conflicts = ConflictStore()
        self.last_now = -float("inf")
        self.last_event = -1
        self.continuation = Continuation()

    def __call__(self, s):
        started = time.perf_counter()
        deadline = started + self.seconds
        initialization_stop = (lambda: time.perf_counter() >= deadline) if self.end_to_end_budget else None
        if s.now < self.last_now or s.event_index < self.last_event:
            self.conflicts = ConflictStore()
            self.continuation = Continuation()
        self.last_now = s.now
        self.last_event = s.event_index
        store = self.conflicts if (self.conflict_cuts and self.use_persistent_store) else None
        ctx = EvaluationContext(s, conflicts=store)
        carried, carry_status = self.continuation.advance(s)
        previous_guaranteed = self.continuation.guaranteed
        bound_started = time.perf_counter()
        releases = release_lower_bounds(s, ctx)
        bound = deadline_value_bound(s, releases)
        bound_seconds = time.perf_counter() - bound_started
        st = self.stats
        capture_possible = any(v.active is None and any(
            status == "pending" and s.tasks[j].sensor == v.sensor
            for j, status in s.status.items()) for v in s.vehicles)
        edge_possible = s.edge_active is None and "ready" in s.status.values()
        ceiling = carried is not None and bound <= carried.value + EPS
        density_rebuild_skipped = False
        if ceiling and (not self.compact_ties or not (capture_possible or edge_possible)):
            density, density_rebuild_skipped = carried, True
        elif ceiling:
            density = local_equal_value_probe(s, ctx, carried)
            density_rebuild_skipped = True
            st.tie_probe_hits += int(density is not None)
            density = carried if density is None else density
        else:
            density = density_initialize(s, ctx, value_upper=bound, stop=initialization_stop,
                                         urgency_alpha=self.urgency_alpha)
        baseline = carried if carried is not None else density
        density_acceptance = None
        if carried is not None and density is not carried:
            density_acceptance = acceptance_reason(
                s, density, carried, compact_ties=self.compact_ties,
                guarded=True, slack_price=self.slack_price, use_exposure=self.use_exposure)
            if density_acceptance in ACCEPTED:
                baseline = density
        initialized = time.perf_counter()
        initialization_seconds = initialized - started - bound_seconds
        if not self.end_to_end_budget:
            deadline = initialized + self.seconds - bound_seconds
        st.events += 1
        st.density_rebuild_skips += int(density_rebuild_skipped)
        st.continuation_kept += int(carried is not None and baseline is carried)
        st.continuation_invalidations += int(carry_status not in ("valid", "empty"))
        st.initialization_seconds += initialization_seconds
        proposed, meta = None, {}
        cheap_bound = bound
        if (capture_possible or edge_possible) and bound > baseline.value + EPS:
            bound = release_value_bound(
                s, releases, bound,
                seconds=min(0.005, self.seconds / 10, max(0.0, deadline - time.perf_counter())))
            st.release_bound_improvements += int(bound < cheap_bound - EPS)
        tie_search = (self.compact_ties and bound <= baseline.value + EPS
                      and density.value >= baseline.value - EPS
                      and action_key(s, density) != action_key(s, baseline))
        st.value_bound_tie_searches += int(tie_search)
        if self.enable_search and (capture_possible or edge_possible) and (bound > baseline.value + EPS or tie_search):
            st.opportunities += 1
            focus = set().union(*(set(fl) for fl in store.active(s))) if store is not None else set()
            enum_fn = enumerate_routes_fixed if self.fix_eq7 else None
            if enum_fn is None:
                from rosr.core import enumerate_routes as enum_fn
            pool = [enum_fn(s, vid, max_depth=self.max_depth, anchor=baseline.routes[vid],
                            focus=focus, stop=lambda: time.perf_counter() >= deadline,
                            max_routes=self.pool_routes, pool_factor=self.pool_factor)
                    for vid in range(len(s.vehicles))]
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                _, _, meta = solve_set_packing_upgraded(
                    s, pool, ctx.base_reports, beta=self.beta,
                    seconds=remaining, baseline=baseline,
                    strict_value_only=not self.compact_ties,
                    conflict_cuts=self.conflict_cuts,
                    conflict_store=store,
                    use_exposure=self.use_exposure,
                    strengthen_conflicts=self.strengthen_conflicts,
                    fb_strengthen=self.fb_strengthen,
                    lazy_conflict_store=self.lazy_conflict_store,
                    use_energy_cuts=self.use_energy_cuts,
                )
                proposed = meta.pop("plan", None)
            else:
                meta = dict(stop_reason="pool_budget", routes_enumerated=sum(map(len, pool)))
        else:
            st.analytic_skips += 1
            meta["stop_reason"] = "search_disabled" if not self.enable_search else (
                "independent_value_bound" if (capture_possible or edge_possible) else "no_action")
        reason = acceptance_reason(s, proposed, baseline, compact_ties=self.compact_ties,
                                   guarded=True, slack_price=self.slack_price,
                                   use_exposure=self.use_exposure)
        chosen = proposed if reason in ACCEPTED else baseline
        validate_plan(s, chosen)
        self.continuation.remember(s, chosen)
        elapsed = time.perf_counter() - started
        st.planning_seconds += elapsed
        st.search_seconds += elapsed - initialization_seconds
        self.decisions.append(dict(
            event=s.event_index, time=s.now, seed=self.seed,
            mode=reason, baseline_value=baseline.value, chosen_value=chosen.value,
            planning_ms=1000.0 * elapsed, initialization_ms=1000.0 * initialization_seconds,
            meta=meta,
        ))
        return chosen
