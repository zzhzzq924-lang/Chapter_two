"""Association analysis for a current recovery-model schedule."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_model import (
    OperationKey,
    RecoveryInstance,
    RecoverySolution,
    format_operation_key,
)
from .recovery_validation import validate_recovery_solution


@dataclass(frozen=True, slots=True)
class CriticalPathAnalysis:
    makespan: int
    critical_operations: tuple[OperationKey, ...]
    critical_jobs: tuple[int, ...]
    critical_machines: tuple[int, ...]
    critical_categories: tuple[str, ...]
    critical_edges: tuple[dict, ...]
    critical_path_count: int
    path_examples: tuple[tuple[OperationKey, ...], ...]
    enumeration_truncated: bool


@dataclass(frozen=True, slots=True)
class MachineAssociation:
    machine_id: int
    processing_load: int
    task_count: int
    utilization: float
    critical_operation_count: int
    critical_load: int
    critical_load_share: float
    competing_jobs: tuple[int, ...]
    competition_pairs: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class QualificationAssociation:
    category_id: str
    machine_id: int
    a: bool
    h: bool
    is_recovered: bool
    potential_jobs: tuple[int, ...]
    potential_operations: int
    actual_jobs: tuple[int, ...]
    actual_operations: int
    potential_only_jobs: tuple[int, ...]

    @property
    def actual_shared(self) -> bool:
        return len(self.actual_jobs) >= 2

    @property
    def potential_shared(self) -> bool:
        return len(self.potential_jobs) >= 2


@dataclass(frozen=True, slots=True)
class BudgetAssociation:
    recovery_limit: int
    active_recovered: tuple[tuple[str, int], ...]
    used_quota: int
    remaining_quota: int
    available_not_recovered: tuple[tuple[str, int], ...]
    active_pair_usage: tuple[dict, ...]
    potential_release_jobs: dict[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class DecisionAssociations:
    critical: CriticalPathAnalysis
    machines: tuple[MachineAssociation, ...]
    qualifications: tuple[QualificationAssociation, ...]
    budget: BudgetAssociation

    def to_dict(self) -> dict:
        return {
            "critical": {
                "makespan": self.critical.makespan,
                "critical_operations": [
                    format_operation_key(*key)
                    for key in self.critical.critical_operations
                ],
                "critical_jobs": list(self.critical.critical_jobs),
                "critical_machines": list(self.critical.critical_machines),
                "critical_categories": list(self.critical.critical_categories),
                "critical_edges": list(self.critical.critical_edges),
                "critical_path_count": self.critical.critical_path_count,
                "path_examples": [
                    [format_operation_key(*key) for key in path]
                    for path in self.critical.path_examples
                ],
                "enumeration_truncated": self.critical.enumeration_truncated,
            },
            "machines": [
                {
                    "machine_id": row.machine_id,
                    "processing_load": row.processing_load,
                    "task_count": row.task_count,
                    "utilization": row.utilization,
                    "critical_operation_count": row.critical_operation_count,
                    "critical_load": row.critical_load,
                    "critical_load_share": row.critical_load_share,
                    "competing_jobs": list(row.competing_jobs),
                    "competition_pairs": [list(pair)
                                          for pair in row.competition_pairs],
                }
                for row in self.machines
            ],
            "qualifications": [
                {
                    "category_id": row.category_id,
                    "machine_id": row.machine_id,
                    "a": row.a,
                    "h": row.h,
                    "is_recovered": row.is_recovered,
                    "potential_jobs": list(row.potential_jobs),
                    "potential_operations": row.potential_operations,
                    "actual_jobs": list(row.actual_jobs),
                    "actual_operations": row.actual_operations,
                    "potential_only_jobs": list(row.potential_only_jobs),
                    "actual_shared": row.actual_shared,
                    "potential_shared": row.potential_shared,
                }
                for row in self.qualifications
            ],
            "budget": {
                "recovery_limit": self.budget.recovery_limit,
                "active_recovered": [list(pair)
                                     for pair in self.budget.active_recovered],
                "used_quota": self.budget.used_quota,
                "remaining_quota": self.budget.remaining_quota,
                "available_not_recovered": [
                    list(pair) for pair in self.budget.available_not_recovered
                ],
                "active_pair_usage": list(self.budget.active_pair_usage),
                "potential_release_jobs": {
                    key: list(value)
                    for key, value in self.budget.potential_release_jobs.items()
                },
            },
        }


def _operation_duration(instance: RecoveryInstance,
                        solution: RecoverySolution,
                        key: OperationKey) -> int:
    job_id, route_id, index = key
    operation = instance.job(job_id).route(route_id).operations[index - 1]
    return operation.processing_time(solution.assignment[key])


def _selected_operations(
    instance: RecoveryInstance, solution: RecoverySolution
) -> list[OperationKey]:
    keys = []
    for job in instance.jobs:
        route_id = solution.route_of_job[job.job_id]
        route = job.route(route_id)
        keys.extend((job.job_id, route_id, op.index)
                    for op in route.operations)
    return keys


def _critical_path(
    instance: RecoveryInstance, solution: RecoverySolution
) -> CriticalPathAnalysis:
    keys = _selected_operations(instance, solution)
    duration = {key: _operation_duration(instance, solution, key)
                for key in keys}
    successors: dict[OperationKey, list[tuple[OperationKey, str]]] = {
        key: [] for key in keys
    }
    indegree = {key: 0 for key in keys}
    for job in instance.jobs:
        route_id = solution.route_of_job[job.job_id]
        route = job.route(route_id)
        for before, after in route.precedence_pairs:
            u = (job.job_id, route_id, before)
            v = (job.job_id, route_id, after)
            successors[u].append((v, "PROCESS"))
            indegree[v] += 1
    by_machine: dict[int, list[OperationKey]] = defaultdict(list)
    for key, machine_id in solution.assignment.items():
        by_machine[int(machine_id)].append(key)
    for machine_id, machine_ops in by_machine.items():
        ordered = sorted(machine_ops,
                         key=lambda key: (solution.starts[key], key))
        for u, v in zip(ordered, ordered[1:]):
            successors[u].append((v, "MACHINE"))
            indegree[v] += 1

    ready = [key for key in keys if indegree[key] == 0]
    topo = []
    while ready:
        node = ready.pop(0)
        topo.append(node)
        for nxt, _kind in successors[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if len(topo) != len(keys):
        raise ValueError("schedule dependency graph contains a cycle")

    makespan = max(
        (int(solution.starts[key]) + duration[key] for key in keys),
        default=0,
    )
    latest_finish: dict[OperationKey, int] = {}
    for node in reversed(topo):
        next_starts = [
            latest_finish[nxt] - duration[nxt]
            for nxt, _kind in successors[node]
        ]
        latest_finish[node] = min(next_starts) if next_starts else makespan
    latest_start = {
        key: latest_finish[key] - duration[key] for key in keys
    }
    critical_ops = tuple(
        key for key in keys
        if int(solution.starts[key]) == latest_start[key]
    )
    critical_set = set(critical_ops)

    critical_edges = []
    critical_successors = {key: [] for key in critical_set}
    critical_predecessors = {key: [] for key in critical_set}
    for u in keys:
        if u not in critical_set:
            continue
        u_end = int(solution.starts[u]) + duration[u]
        for v, kind in successors[u]:
            if (v in critical_set
                    and u_end == int(solution.starts[v])):
                critical_edges.append({
                    "from": format_operation_key(*u),
                    "to": format_operation_key(*v),
                    "type": kind,
                })
                critical_successors[u].append(v)
                critical_predecessors[v].append(u)
    sources = [key for key in critical_ops if not critical_predecessors[key]]
    sinks = [key for key in critical_ops if not critical_successors[key]]

    path_examples: list[tuple[OperationKey, ...]] = []
    limit = 200

    def enumerate_paths(node: OperationKey, path: list[OperationKey]) -> None:
        if len(path_examples) >= limit:
            return
        path = path + [node]
        if not critical_successors[node]:
            path_examples.append(tuple(path))
            return
        for nxt in sorted(critical_successors[node]):
            enumerate_paths(nxt, path)

    for source in sorted(sources):
        enumerate_paths(source, [])

    memo: dict[OperationKey, int] = {}

    def count_paths(node: OperationKey) -> int:
        if node in memo:
            return memo[node]
        if not critical_successors[node]:
            memo[node] = 1
        else:
            memo[node] = sum(count_paths(nxt)
                             for nxt in critical_successors[node])
        return memo[node]

    path_count = sum(count_paths(source) for source in sources)
    critical_jobs = tuple(sorted({key[0] for key in critical_ops}))
    critical_machines = tuple(sorted({
        int(solution.assignment[key]) for key in critical_ops
    }))
    critical_categories = tuple(sorted({
        instance.job(key[0]).route(key[1]).operations[key[2] - 1].category_id
        for key in critical_ops
    }))
    return CriticalPathAnalysis(
        makespan=makespan,
        critical_operations=critical_ops,
        critical_jobs=critical_jobs,
        critical_machines=critical_machines,
        critical_categories=critical_categories,
        critical_edges=tuple(critical_edges),
        critical_path_count=path_count,
        path_examples=tuple(path_examples),
        enumeration_truncated=path_count > len(path_examples),
    )


def _machine_associations(
    instance: RecoveryInstance,
    solution: RecoverySolution,
    critical: CriticalPathAnalysis,
) -> tuple[MachineAssociation, ...]:
    makespan = max(1, critical.makespan)
    loads = {machine.machine_id: 0 for machine in instance.machines}
    counts = {machine.machine_id: 0 for machine in instance.machines}
    jobs_by_machine: dict[int, set[int]] = defaultdict(set)
    critical_by_machine: dict[int, list[OperationKey]] = defaultdict(list)
    durations = {
        key: _operation_duration(instance, solution, key)
        for key in solution.assignment
    }
    for key, machine_id in solution.assignment.items():
        machine_id = int(machine_id)
        loads[machine_id] += durations[key]
        counts[machine_id] += 1
        jobs_by_machine[machine_id].add(key[0])
    for key in critical.critical_operations:
        critical_by_machine[int(solution.assignment[key])].append(key)
    rows = []
    for machine in instance.machines:
        machine_id = machine.machine_id
        competing = tuple(sorted(jobs_by_machine[machine_id]))
        pairs = tuple(sorted({
            (left, right)
            for i, left in enumerate(competing)
            for right in competing[i + 1:]
        }))
        critical_load = sum(durations[key]
                            for key in critical_by_machine[machine_id])
        rows.append(MachineAssociation(
            machine_id=machine_id,
            processing_load=loads[machine_id],
            task_count=counts[machine_id],
            utilization=round(loads[machine_id] / makespan, 6),
            critical_operation_count=len(critical_by_machine[machine_id]),
            critical_load=critical_load,
            critical_load_share=(
                round(critical_load / loads[machine_id], 6)
                if loads[machine_id] else 0.0
            ),
            competing_jobs=competing,
            competition_pairs=pairs,
        ))
    return tuple(sorted(rows, key=lambda row: row.machine_id))


def _qualification_associations(
    instance: RecoveryInstance,
    solution: RecoverySolution,
    graph: ProcessKnowledgeGraph | None,
) -> tuple[QualificationAssociation, ...]:
    all_pairs = set()
    for machine in instance.machines:
        for category_id in machine.basic_categories:
            if (instance.is_currently_qualified(category_id, machine.machine_id)
                    or instance.is_recoverable(
                        category_id, machine.machine_id)):
                all_pairs.add((category_id, machine.machine_id))
    rows = []
    for category_id, machine_id in sorted(all_pairs):
        potential_jobs: set[int] = set()
        potential_operations = 0
        for job in instance.jobs:
            for route in job.routes:
                for operation in route.operations:
                    if (operation.category_id == category_id
                            and machine_id in operation.machines):
                        potential_jobs.add(job.job_id)
                        potential_operations += 1
        actual_ops = [
            key for key, assigned in solution.assignment.items()
            if int(assigned) == machine_id
            and instance.job(key[0]).route(key[1]).operations[
                key[2] - 1].category_id == category_id
        ]
        actual_jobs = {key[0] for key in actual_ops}
        is_recovered = (category_id, machine_id) in solution.recovered
        status = {"a": instance.is_currently_qualified(category_id, machine_id),
                  "h": instance.is_recoverable(category_id, machine_id)}
        if graph is not None:
            graph_status = graph.qualification_status(category_id, machine_id)
            if graph_status.get("state") != "NO_QUALIFICATION_ENTITY":
                status = graph_status
        rows.append(QualificationAssociation(
            category_id=category_id,
            machine_id=machine_id,
            a=bool(status.get("a")),
            h=bool(status.get("h")),
            is_recovered=is_recovered,
            potential_jobs=tuple(sorted(potential_jobs)),
            potential_operations=potential_operations,
            actual_jobs=tuple(sorted(actual_jobs)),
            actual_operations=len(actual_ops),
            potential_only_jobs=tuple(sorted(potential_jobs - actual_jobs)),
        ))
    return tuple(rows)


def _budget_association(
    instance: RecoveryInstance,
    solution: RecoverySolution,
) -> BudgetAssociation:
    active = tuple(sorted(solution.recovered))
    available = tuple(sorted(
        pair for pair in instance.recovery_pairs if pair not in solution.recovered
    ))
    usage_rows = []
    potential_release: dict[str, tuple[int, ...]] = {}
    for category_id, machine_id in active:
        users = sorted({
            key[0] for key, assigned in solution.assignment.items()
            if int(assigned) == machine_id
            and instance.job(key[0]).route(key[1]).operations[
                key[2] - 1].category_id == category_id
        })
        usage_rows.append({
            "category_id": category_id,
            "machine_id": machine_id,
            "jobs": users,
            "operations": sum(
                1 for key, assigned in solution.assignment.items()
                if int(assigned) == machine_id
                and instance.job(key[0]).route(key[1]).operations[
                    key[2] - 1].category_id == category_id
            ),
        })
        releasable = []
        for job_id in users:
            job = instance.job(job_id)
            alt = False
            for route in job.routes:
                if route.route_id == solution.route_of_job[job_id]:
                    continue
                has_pair = any(
                    operation.category_id == category_id
                    and machine_id in operation.machines
                    for operation in route.operations
                )
                if not has_pair and instance.route_has_a_usable_option(route):
                    alt = True
                    break
            if alt:
                releasable.append(job_id)
        potential_release[f"{category_id}@M{machine_id}"] = tuple(releasable)
    return BudgetAssociation(
        recovery_limit=instance.recovery_limit,
        active_recovered=active,
        used_quota=len(active),
        remaining_quota=max(0, instance.recovery_limit - len(active)),
        available_not_recovered=available,
        active_pair_usage=tuple(usage_rows),
        potential_release_jobs=potential_release,
    )


def analyze_decision_associations(
    instance: RecoveryInstance,
    solution: RecoverySolution,
    graph: ProcessKnowledgeGraph | None = None,
) -> DecisionAssociations:
    issues = validate_recovery_solution(instance, solution)
    if issues:
        raise ValueError(
            "cannot analyze an invalid schedule: "
            + "; ".join(issue.code for issue in issues[:5])
        )
    critical = _critical_path(instance, solution)
    machines = _machine_associations(instance, solution, critical)
    qualifications = _qualification_associations(instance, solution, graph)
    budget = _budget_association(instance, solution)
    return DecisionAssociations(
        critical=critical,
        machines=machines,
        qualifications=qualifications,
        budget=budget,
    )
