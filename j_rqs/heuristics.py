"""Explicit, reproducible heuristics used by the M3 staged-vs-joint comparison.

Everything here is deterministic given the instance and the solver configuration,
and every choice rule is spelled out so the experiment can be reproduced exactly.
"""

from __future__ import annotations

from typing import Mapping

from .cpsat_solver import Scenario, SolverConfig, build_and_solve
from .model import IppsInstance
from .setvalued import pair_cost, usable_pairs


# --------------------------------------------------------------------------------------
# Route-first rules (stage 1 of the "staged" schemes)
# --------------------------------------------------------------------------------------


def _route_min_total_processing(instance: IppsInstance, job) -> str:
    best, best_key = None, None
    for route in job.routes:
        key = sum(min(proc for _, proc in op.times) for op in route.operations)
        if best_key is None or (key, route.route_id) < best_key:
            best_key, best = (key, route.route_id), route.route_id
    return best


def _route_min_operations(instance: IppsInstance, job) -> str:
    return min(job.routes, key=lambda r: (len(r.operations), r.route_id)).route_id


def _route_min_new_capability(instance: IppsInstance, job) -> str:
    """Prefer the route whose operations need the fewest *unopened* capabilities."""

    def key(route) -> tuple[int, int, str]:
        needed = set()
        for op in route.operations:
            if not (set(op.machines) & instance.capability.eligible_machines(op.recipe_id)):
                for machine_id in op.machines:
                    if machine_id in instance.capability.qualifiable_costs(op.recipe_id):
                        needed.add((op.recipe_id, machine_id))
        return (len(needed), len(route.operations), route.route_id)

    return min(job.routes, key=key).route_id


ROUTE_RULES = {
    "min_total_processing": _route_min_total_processing,
    "min_operations": _route_min_operations,
    "min_new_capability": _route_min_new_capability,
}


def route_first_selection(instance: IppsInstance, rule: str) -> dict[int, str]:
    if rule not in ROUTE_RULES:
        raise KeyError(f"unknown route rule {rule!r}; known: {sorted(ROUTE_RULES)}")
    chooser = ROUTE_RULES[rule]
    return {job.job_id: chooser(instance, job) for job in instance.jobs}


# --------------------------------------------------------------------------------------
# Qualification-first rules (stage 1 of the other staged scheme)
# --------------------------------------------------------------------------------------


def _cmax_with_capabilities(
    instance: IppsInstance,
    subset: frozenset,
    config: SolverConfig,
    routes: Mapping[int, str] | None = None,
) -> int | None:
    scenario = Scenario(
        fixed_routes=routes,
        forced_capabilities=subset,
        available_capabilities=subset,
    )
    cost = sum(pair_cost(instance, pair) for pair in subset)
    from .generator import with_budget

    outcome = build_and_solve(with_budget(instance, cost), config, scenario)
    return outcome.objective if outcome.status == "OPTIMAL" else None


def greedy_capability_selection(
    instance: IppsInstance,
    rule: str,
    config: SolverConfig | None = None,
    routes: Mapping[int, str] | None = None,
) -> tuple[frozenset, int | None, int]:
    """Return ``(selected capability set, resulting Cmax, cost)``.

    Rules
    -----
    ``ratio``           exact marginal gain per unit cost, by re-solving the model
                        for every candidate at every step (needs no sharing/routing
                        assumption; this is the rule whose worst case is studied in the
                        M3 erratum);
    ``cheapest_first``  ignore gains, buy the cheapest usable capability until the
                        budget is exhausted;
    ``sharing_aware``   rank by "number of operation slots that the capability can
                        serve" divided by its cost, then buy greedily.
    """
    config = config or SolverConfig(workers=1, random_seed=0)
    budget = instance.budget
    base = _cmax_with_capabilities(instance, frozenset(), config, routes)
    selected: frozenset = frozenset()
    spent = 0
    if base is None:
        return selected, None, 0

    while True:
        candidates = [
            pair for pair in usable_pairs(instance)
            if pair not in selected and spent + pair_cost(instance, pair) <= budget
        ]
        if not candidates:
            break
        if rule == "cheapest_first":
            chosen = min(candidates, key=lambda p: (pair_cost(instance, p), p))
        elif rule == "sharing_aware":
            def service_count(pair):
                recipe_id, machine_id = pair
                total = 0
                for job in instance.jobs:
                    for route in job.routes:
                        for op in route.operations:
                            if op.recipe_id == recipe_id and machine_id in op.machines:
                                total += 1
                return total

            chosen = max(
                candidates,
                key=lambda p: (service_count(p) / pair_cost(instance, p), -pair_cost(instance, p), p),
            )
        elif rule == "ratio":
            current = _cmax_with_capabilities(instance, selected, config, routes)
            best_pair, best_ratio = None, None
            for pair in candidates:
                extended = selected | {pair}
                value = _cmax_with_capabilities(instance, extended, config, routes)
                if value is None:
                    continue
                gain = current - value
                ratio = gain / pair_cost(instance, pair)
                key = (ratio, gain, -pair_cost(instance, pair))
                if best_ratio is None or key > best_ratio:
                    best_ratio, best_pair = key, pair
            if best_pair is None or best_ratio[0] <= 0:
                break
            chosen = best_pair
        else:
            raise KeyError(f"unknown qualification rule {rule!r}")
        selected = selected | {chosen}
        spent += pair_cost(instance, chosen)

    final = _cmax_with_capabilities(instance, selected, config, routes)
    return selected, final, spent
