"""Budgeted ALNS with multiple repairs and the shared routing/scheduling decoder."""
from __future__ import annotations

import math
import random
import time

from rosr.boot import EPS
from rosr.evaluation import EvaluationContext, density_initialize


def solution_key(plan):
    return plan.routes, plan.edge_order


def compactness(plan):
    return plan.travel + sum(end - start for start, end in plan.edge_times.values()) + plan.wait


def better(plan, incumbent):
    if plan.value > incumbent.value + EPS:
        return True
    return abs(plan.value - incumbent.value) <= EPS and compactness(plan) < compactness(incumbent) - EPS


def destroy(snapshot, plan, jobs, operator, rng):
    count = rng.randint(1, min(5, len(jobs)))
    if operator == "random":
        return set(rng.sample(jobs, count))
    if operator == "worst":
        def density(j):
            task = snapshot.tasks[j]
            return task.value / (task.service + task.upload + task.work * snapshot.multiplier)

        return set(sorted(jobs, key=density)[:count])
    route = rng.choice([route for route in plan.routes if route])
    start = rng.randrange(len(route))
    return set(route[start:start + count])


def repair(snapshot, context, routes, pending, operator, rng, stopped):
    plan = context.evaluate(routes)
    if plan is None:
        return None
    if operator == "density":
        return density_initialize(snapshot, context, routes=routes, stop=stopped)
    while not stopped():
        selected, priority = None, None
        included = {j for route in plan.routes for j in route}
        for j in pending:
            if j in included:
                continue
            task = snapshot.tasks[j]
            options = []
            for vid in context.compatible.get(task.sensor, ()):
                base, _ = context.bases[vid]
                shortest_finish = (base + context.reach(j, vid) + task.service
                                   + task.upload + task.work * snapshot.multiplier)
                if shortest_finish > task.deadline + EPS:
                    continue
                route = plan.routes[vid]
                for pos in range(len(route) + 1):
                    if stopped():
                        return selected[1] if selected is not None else plan
                    changed = list(plan.routes)
                    changed[vid] = route[:pos] + (j,) + route[pos:]
                    candidate = context.evaluate(changed)
                    if candidate is None or candidate.value < plan.value - EPS:
                        continue
                    score = candidate.value + 0.35 / (1 + compactness(candidate))
                    if operator == "noisy":
                        score += rng.uniform(-0.75, 0.75)
                    options.append((score, candidate))
            if not options:
                continue
            options.sort(key=lambda item: item[0], reverse=True)
            score, candidate = options[0]
            if operator == "regret2":
                regret = score - options[1][0] if len(options) > 1 else score - plan.value
                key = regret, score
            else:
                key = (score,)
            if priority is None or key > priority:
                selected, priority = (j, candidate), key
        if selected is None:
            return plan
        plan = selected[1]
    return plan


class StrengthenedALNS:
    def __init__(self, seed, seconds, novelty_patience=96):
        self.seed = seed
        self.seconds = seconds
        self.novelty_patience = novelty_patience
        self.decisions = []

    def __call__(self, snapshot):
        started = time.perf_counter()
        deadline = started + self.seconds

        def stopped():
            return time.perf_counter() >= deadline

        context = EvaluationContext(snapshot)
        initial = density_initialize(snapshot, context, stop=stopped)
        current = best = initial
        rng = random.Random((self.seed * 2654435761) ^ snapshot.event_index ^ int(snapshot.now * 1000))
        pending = sorted(j for j, status in snapshot.status.items() if status == "pending")
        destroy_weights = dict.fromkeys(("random", "worst", "segment"), 1.0)
        repair_weights = dict.fromkeys(("density", "noisy", "regret2"), 1.0)
        seen = {solution_key(initial)}
        equal_moves = iterations = feasible = stale = 0
        while not stopped() and stale < self.novelty_patience:
            jobs = [j for route in current.routes for j in route]
            if not jobs:
                break
            remove_op = rng.choices(list(destroy_weights), weights=list(destroy_weights.values()))[0]
            repair_op = rng.choices(list(repair_weights), weights=list(repair_weights.values()))[0]
            dropped = destroy(snapshot, current, jobs, remove_op, rng)
            partial = tuple(tuple(j for j in route if j not in dropped) for route in current.routes)
            candidate = repair(snapshot, context, partial, pending, repair_op, rng, stopped)
            iterations += 1
            stale += 1
            if candidate is None:
                continue
            feasible += 1
            key = solution_key(candidate)
            novel = key not in seen
            if novel:
                seen.add(key)
                stale = 0
            gain = candidate.value - current.value
            fraction = min(1.0, (time.perf_counter() - started) / self.seconds)
            temperature = 1.2 * (0.02 / 1.2)**fraction
            reward = 3.0 if better(candidate, best) else 1.0 if novel else 0.2
            destroy_weights[remove_op] = 0.9 * destroy_weights[remove_op] + 0.1 * reward
            repair_weights[repair_op] = 0.9 * repair_weights[repair_op] + 0.1 * reward
            if better(candidate, best):
                best = candidate
            if gain > EPS or (abs(gain) <= EPS and key != solution_key(current)):
                equal_moves += abs(gain) <= EPS
                current = candidate
            elif gain < -EPS and rng.random() < math.exp(gain / temperature):
                current = candidate
        self.decisions.append(dict(
            event=snapshot.event_index, iterations=iterations, feasible=feasible,
            distinct_solutions=len(seen), equal_moves=equal_moves,
            initial_routes=initial.routes, chosen_routes=best.routes,
            initial_edge_order=initial.edge_order, chosen_edge_order=best.edge_order,
            initial_value=initial.value, chosen_value=best.value,
            stop="wall" if stopped() else "stagnation" if stale >= self.novelty_patience else "no_routes",
        ))
        return best
