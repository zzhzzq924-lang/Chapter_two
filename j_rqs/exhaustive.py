"""Path B: exhaustive verifier for tiny J-RQS instances.

This module is an *independent* implementation path from :mod:`j_rqs.cpsat_solver`:

* it enumerates route combinations, then machine assignments, then **every
  permutation of the operations on each machine**, instead of using optional
  interval variables and ``AddNoOverlap``;
* feasibility of a sequence is decided by explicit cycle detection on the
  disjunctive graph, and the makespan by an explicit longest-path (Kahn) pass;
* qualification cost is recomputed from the *set* of used (recipe, machine)
  pairs, so a capability serving several operations is charged exactly once.

Agreement between the two paths is therefore meaningful evidence of correctness
for both.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterator, Mapping, Sequence

from .cpsat_solver import Scenario
from .model import IppsInstance, JointSolution, OperationKey, validate_joint_solution

MAX_TIES_KEPT = 20000


class EnumerationTooLarge(RuntimeError):
    """Raised when the requested enumeration exceeds the configured budget."""


@dataclass(frozen=True, slots=True)
class ExhaustiveConfig:
    max_assignments: int = 2_000_000
    max_sequence_work: int = 4_000_000


@dataclass(frozen=True, slots=True)
class ExhaustiveOutcome:
    status: str  # OPTIMAL | INFEASIBLE | TOO_LARGE
    optimum: int | None
    best_solution: JointSolution | None
    route_combinations: int = 0
    assignments_examined: int = 0
    sequence_orders_examined: int = 0
    feasible_solutions: int = 0
    notes: tuple[str, ...] = ()

    @property
    def is_optimal(self) -> bool:
        return self.status == "OPTIMAL"


def _route_combinations(
    instance: IppsInstance, scenario: Scenario
) -> Iterator[tuple[str, ...]]:
    per_job: list[list[str]] = []
    for job in instance.jobs:
        if scenario.fixed_routes and job.job_id in scenario.fixed_routes:
            per_job.append([scenario.fixed_routes[job.job_id]])
        else:
            per_job.append(list(job.route_ids))
    yield from itertools.product(*per_job)


def _best_machine_order(
    assigned: Sequence[tuple[OperationKey, int, int]],
    job_chains: Mapping[int, Sequence[OperationKey]],
    num_machines: int,
) -> tuple[int | None, dict[int, tuple[OperationKey, ...]]]:
    """Enumerate machine orders; return ``(best makespan, that order)``."""
    by_machine: dict[int, list[OperationKey]] = {m: [] for m in range(1, num_machines + 1)}
    proc: dict[OperationKey, int] = {}
    for key, machine, duration in assigned:
        by_machine[machine].append(key)
        proc[key] = duration

    base_succ: dict[OperationKey, list[OperationKey]] = {key: [] for key in proc}
    base_indeg: dict[OperationKey, int] = {key: 0 for key in proc}
    for chain in job_chains.values():
        for u, v in zip(chain, chain[1:]):
            base_succ[u].append(v)
            base_indeg[v] += 1

    machine_keys = [m for m in range(1, num_machines + 1) if len(by_machine[m]) > 1]
    permutation_space = [list(itertools.permutations(by_machine[m])) for m in machine_keys]
    best_makespan: int | None = None
    best_order: dict[int, tuple[OperationKey, ...]] = {}
    combos = itertools.product(*permutation_space) if machine_keys else [()]
    for combo in combos:
        successors = {k: list(v) for k, v in base_succ.items()}
        indegree = dict(base_indeg)
        for machine, order in zip(machine_keys, combo):
            for u, v in zip(order, order[1:]):
                successors[u].append(v)
                indegree[v] += 1
        ready = [k for k, d in indegree.items() if d == 0]
        earliest = {k: 0 for k in indegree}
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            finish = earliest[node] + proc[node]
            for nxt in successors[node]:
                if earliest[nxt] < finish:
                    earliest[nxt] = finish
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
        if visited != len(proc):
            continue  # cycle -> infeasible machine order
        makespan = max(earliest[k] + proc[k] for k in earliest)
        if best_makespan is None or makespan < best_makespan:
            best_makespan = makespan
            best_order = {
                machine: tuple(order) for machine, order in zip(machine_keys, combo)
            }
    return best_makespan, best_order


def _sequence_work(assigned: Sequence[tuple[OperationKey, int, int]]) -> int:
    counts: dict[int, int] = {}
    for _, machine, _ in assigned:
        counts[machine] = counts.get(machine, 0) + 1
    work = 1
    for size in counts.values():
        for factor in range(2, size + 1):
            work *= factor
    return work


def _build_witness(
    instance: IppsInstance,
    route_of_job: Mapping[int, str],
    assigned: Sequence[tuple[OperationKey, int, int]],
    activated: set[tuple[str, int]],
    best_order: Mapping[int, tuple[OperationKey, ...]],
    makespan: int,
) -> JointSolution:
    """Reconstruct a concrete schedule consistent with the chosen machine order."""
    proc = {key: duration for key, _, duration in assigned}
    successors: dict[OperationKey, list[OperationKey]] = {key: [] for key in proc}
    indegree: dict[OperationKey, int] = {key: 0 for key in proc}
    for job in instance.jobs:
        route = job.route(route_of_job[job.job_id])
        keys = [(job.job_id, route.route_id, op.index) for op in route.operations]
        for u, v in zip(keys, keys[1:]):
            successors[u].append(v)
            indegree[v] += 1
    for order in best_order.values():
        for u, v in zip(order, order[1:]):
            successors[u].append(v)
            indegree[v] += 1
    ready = sorted(k for k, d in indegree.items() if d == 0)
    earliest = {k: 0 for k in indegree}
    while ready:
        node = ready.pop(0)
        finish = earliest[node] + proc[node]
        for nxt in successors[node]:
            if earliest[nxt] < finish:
                earliest[nxt] = finish
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    witness = JointSolution(
        route_of_job=dict(route_of_job),
        activated=frozenset(activated),
        assignment={key: machine for key, machine, _ in assigned},
        starts=earliest,
        reported_makespan=makespan,
        reported_cost=sum(int(instance.qualification_cost(r, m)) for r, m in activated),
        source="exhaustive",
    )
    issues = validate_joint_solution(instance, witness)
    if issues:
        raise AssertionError(
            "exhaustive witness failed self-validation: "
            + "; ".join(f"{i.code}: {i.detail}" for i in issues[:3])
        )
    return witness


def enumerate_optimum(
    instance: IppsInstance,
    config: ExhaustiveConfig | None = None,
    scenario: Scenario | None = None,
    collect_all_at_optimum: bool = False,
) -> tuple[ExhaustiveOutcome, list[JointSolution]]:
    """Exhaustively compute the true optimum of the instance.

    Returns ``(outcome, witnesses_at_optimum)``.  The witness list is capped at
    :data:`MAX_TIES_KEPT` and is only collected when
    ``collect_all_at_optimum`` is true.
    """
    config = config or ExhaustiveConfig()
    scenario = scenario or Scenario()

    optimum: int | None = None
    best_solution: JointSolution | None = None
    ties: list[JointSolution] = []
    route_combos = 0
    assignments_examined = 0
    sequence_orders_examined = 0
    feasible_solutions = 0

    for route_combo in _route_combinations(instance, scenario):
        route_combos += 1
        route_of_job = {job.job_id: route_combo[job.job_id - 1] for job in instance.jobs}
        ops_meta: list[tuple[OperationKey, tuple[tuple[int, int], ...]]] = []
        job_chains: dict[int, list[OperationKey]] = {}
        usable = True
        for job in instance.jobs:
            route = job.route(route_of_job[job.job_id])
            chain: list[OperationKey] = []
            for op in route.operations:
                key: OperationKey = (job.job_id, route.route_id, op.index)
                chain.append(key)
                options = [
                    machine_id for machine_id in op.machines
                    if machine_id in instance.capability.eligible_machines(op.recipe_id)
                    or (
                        machine_id in instance.capability.qualifiable_costs(op.recipe_id)
                        and scenario.is_capability_available(op.recipe_id, machine_id)
                    )
                ]
                if not options:
                    usable = False
                    break
                ops_meta.append((key, tuple((m, op.processing_time(m)) for m in options)))
            if not usable:
                break
            job_chains[job.job_id] = chain
        if not usable:
            continue

        option_lists = [[option for option in meta[1]] for meta in ops_meta]
        total_assignments = 1
        for options in option_lists:
            total_assignments *= len(options)
        if assignments_examined + total_assignments > config.max_assignments:
            raise EnumerationTooLarge(
                f"assignment enumeration would exceed {config.max_assignments} "
                f"(route combo {route_combo} alone needs {total_assignments})"
            )

        for choice in itertools.product(*option_lists):
            assignments_examined += 1
            assigned = [
                (meta[0], machine, duration)
                for meta, (machine, duration) in zip(ops_meta, choice)
            ]
            activated: set[tuple[str, int]] = set(scenario.forced_capabilities)
            for key, machine, _ in assigned:
                job = instance.job(key[0])
                op = job.route(key[1]).operations[key[2] - 1]
                if machine in instance.capability.qualifiable_costs(op.recipe_id):
                    activated.add((op.recipe_id, machine))
            cost = sum(int(instance.qualification_cost(r, m)) for r, m in activated)
            if cost > instance.budget:
                continue
            work = _sequence_work(assigned)
            if sequence_orders_examined + work > config.max_sequence_work:
                raise EnumerationTooLarge(
                    f"sequence enumeration would exceed {config.max_sequence_work}"
                )
            sequence_orders_examined += work
            makespan, best_order = _best_machine_order(
                assigned, job_chains, instance.num_machines
            )
            if makespan is None:
                continue
            feasible_solutions += 1
            improves = optimum is None or makespan < optimum
            if improves:
                optimum = makespan
                ties = []
                best_solution = None
            if makespan == optimum and (improves or collect_all_at_optimum):
                if len(ties) < MAX_TIES_KEPT:
                    witness = _build_witness(
                        instance, route_of_job, assigned, activated, best_order, makespan
                    )
                    ties.append(witness)
                    if best_solution is None:
                        best_solution = witness

    if optimum is None:
        return (
            ExhaustiveOutcome(
                "INFEASIBLE", None, None, route_combos, assignments_examined,
                sequence_orders_examined, 0,
            ),
            [],
        )
    outcome = ExhaustiveOutcome(
        "OPTIMAL", optimum, best_solution, route_combos, assignments_examined,
        sequence_orders_examined, feasible_solutions,
    )
    return outcome, ties
