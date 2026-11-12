"""Deterministic CDR construction for the qualification-recovery model.

This module intentionally contains no CP-SAT call. CDR2, CDR3 and CDR4 share
qualification-budget handling, DAG-ready detection, earliest-feasible machine
insertion and independent validation; only their stated priority rules differ.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

from .recovery_model import (
    OperationKey,
    RecoveryInstance,
    RecoveryOperation,
    RecoveryRoute,
    RecoverySolution,
)
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


Pair = tuple[str, int]


class QualificationStatus(str, Enum):
    """Qualification state of one operation-machine choice."""

    CURRENTLY_QUALIFIED = "CURRENTLY_QUALIFIED"
    RECOVERABLE = "RECOVERABLE"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class CDRResult:
    algorithm: str
    status: str  # FEASIBLE | NO_FEASIBLE_SOLUTION
    solution: RecoverySolution | None
    makespan: int | None
    recovery_count: int | None
    elapsed_s: float
    validation_ok: bool
    violations: tuple[str, ...] = ()
    failure_reason: str | None = None
    backtracks: int = 0
    rule_statistics: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _RoutePlan:
    """A deterministic qualification/machine estimate for one route."""

    added_recovered: frozenset[Pair]
    selected_machines: Mapping[int, int]
    estimated_processing_time: int


@dataclass
class _ScheduleState:
    scheduled: set[OperationKey]
    assignment: dict[OperationKey, int]
    starts: dict[OperationKey, int]
    ends: dict[OperationKey, int]
    recovered: set[Pair]
    machine_load: dict[int, int]
    machine_intervals: dict[int, list[tuple[int, int, OperationKey]]]
    job_intervals: dict[int, list[tuple[int, int, OperationKey]]]


@dataclass(frozen=True, slots=True)
class _ScheduleOutcome:
    state: _ScheduleState
    schedule_nodes: int
    backtracks: int
    operation_decisions: tuple[dict[str, object], ...]
    machine_decisions: tuple[dict[str, object], ...]


@dataclass(frozen=True, slots=True)
class _Construction:
    routes: Mapping[int, str]
    planned_recovered: frozenset[Pair]
    route_decisions: tuple[dict[str, object], ...]
    schedule: _ScheduleOutcome
    route_backtracks: int


class _CDRBuilder:
    def __init__(self, instance: RecoveryInstance, algorithm: str) -> None:
        self.instance = instance
        self.algorithm = algorithm
        self.route_rule = {"CDR2": "SRT", "CDR3": "MRQ", "CDR4": "MRQ"}[algorithm]
        self.operation_rule = {"CDR2": "SPTO", "CDR3": "MOR", "CDR4": "MWKR"}[algorithm]
        self.machine_rule = {"CDR2": "SPTM", "CDR3": "LUM", "CDR4": "ECTM"}[algorithm]
        self.max_nodes = max(20_000, instance.num_jobs * 2_000)

    def _pair_for(
        self, operation: RecoveryOperation, machine_id: int
    ) -> tuple[QualificationStatus, Pair | None]:
        """Classify a candidate without conflating current and unavailable."""
        machine_id = int(machine_id)
        if (machine_id not in operation.machines
                or not self.instance.has_basic_capability(machine_id, operation.category_id)):
            return QualificationStatus.UNAVAILABLE, None
        pair = (operation.category_id, machine_id)
        if self.instance.is_currently_qualified(*pair):
            return QualificationStatus.CURRENTLY_QUALIFIED, None
        if self.instance.is_recoverable(*pair):
            return QualificationStatus.RECOVERABLE, pair
        return QualificationStatus.UNAVAILABLE, None

    def _legal_machines(
        self,
        operation: RecoveryOperation,
        actual_recovered: set[Pair],
    ) -> list[int]:
        result: list[int] = []
        for machine_id in operation.machines:
            status, pair = self._pair_for(operation, machine_id)
            if status is QualificationStatus.CURRENTLY_QUALIFIED:
                result.append(int(machine_id))
            elif (status is QualificationStatus.RECOVERABLE
                  and (pair in actual_recovered
                       or len(actual_recovered) < self.instance.recovery_limit)):
                result.append(int(machine_id))
        return result

    def _route_plan(
        self, route: RecoveryRoute, already_planned: set[Pair]
    ) -> _RoutePlan | None:
        """Use a bounded DP over added recovery pairs for one route.

        MRQ's count is exact for this one route given previously planned global
        pairs. It is not an assertion of global minimum recovery use over every
        multi-job route combination.
        """
        states: dict[frozenset[Pair], tuple[int, tuple[int, ...]]] = {
            frozenset(): (0, ())
        }
        for operation in route.operations:
            next_states: dict[frozenset[Pair], tuple[int, tuple[int, ...]]] = {}
            for added, (total_time, machines) in states.items():
                for machine_id in operation.machines:
                    status, pair = self._pair_for(operation, machine_id)
                    if status is QualificationStatus.UNAVAILABLE:
                        continue
                    next_added = added
                    if (status is QualificationStatus.RECOVERABLE
                            and pair not in already_planned):
                        next_added = frozenset(set(added) | {pair})
                    if len(already_planned | set(next_added)) > self.instance.recovery_limit:
                        continue
                    candidate = (
                        total_time + operation.processing_time(machine_id),
                        machines + (int(machine_id),),
                    )
                    old = next_states.get(next_added)
                    if old is None or candidate < old:
                        next_states[next_added] = candidate
            if not next_states:
                return None
            states = next_states

        choices = []
        for added, (total_time, machines) in states.items():
            if self.route_rule == "SRT":
                key = (total_time, len(added), machines)
            else:
                key = (len(added), total_time, machines)
            choices.append((key, added, total_time, machines))
        _, added, total_time, machines = min(choices, key=lambda row: row[0])
        return _RoutePlan(
            added_recovered=added,
            selected_machines={
                operation.index: machine_id
                for operation, machine_id in zip(route.operations, machines)
            },
            estimated_processing_time=total_time,
        )

    def _route_estimated_time(
        self, route: RecoveryRoute, already_planned: set[Pair]
    ) -> int:
        plan = self._route_plan(route, already_planned)
        return plan.estimated_processing_time if plan is not None else 10**9

    def _rank_routes(
        self, job_id: int, already_planned: set[Pair]
    ) -> list[tuple[RecoveryRoute, _RoutePlan]]:
        rows: list[tuple[tuple[object, ...], RecoveryRoute, _RoutePlan]] = []
        for route in self.instance.job(job_id).routes:
            plan = self._route_plan(route, already_planned)
            if plan is None:
                continue
            if self.route_rule == "SRT":
                key = (plan.estimated_processing_time, len(plan.added_recovered), route.route_id)
            else:
                key = (len(plan.added_recovered), plan.estimated_processing_time, route.route_id)
            rows.append((key, route, plan))
        rows.sort(key=lambda row: row[0])
        return [(route, plan) for _, route, plan in rows]

    def _select_routes(
        self,
        job_index: int,
        routes: dict[int, str],
        planned_recovered: set[Pair],
        path: list[dict[str, object]],
        route_backtracks: int,
    ) -> _Construction | None:
        if job_index > self.instance.num_jobs:
            schedule = self._schedule(routes)
            if schedule is None:
                return None
            return _Construction(
                routes=dict(routes), planned_recovered=frozenset(planned_recovered),
                route_decisions=tuple(path), schedule=schedule,
                route_backtracks=route_backtracks,
            )

        job_id = job_index
        for route, plan in self._rank_routes(job_id, planned_recovered):
            next_recovered = planned_recovered | set(plan.added_recovered)
            decision = {
                "job_id": job_id,
                "route_id": route.route_id,
                "route_rule": self.route_rule,
                "estimated_processing_time": plan.estimated_processing_time,
                "planned_added_recovery_pairs": [list(pair) for pair in sorted(plan.added_recovered)],
                "planned_machine_by_operation": {
                    str(index): machine for index, machine in sorted(plan.selected_machines.items())
                },
            }
            routes[job_id] = route.route_id
            path.append(decision)
            outcome = self._select_routes(
                job_index + 1, routes, next_recovered, path, route_backtracks
            )
            if outcome is not None:
                return outcome
            path.pop()
            routes.pop(job_id, None)
            route_backtracks += 1
        return None

    def _selected_operations(
        self, routes: Mapping[int, str]
    ) -> dict[OperationKey, RecoveryOperation]:
        return {
            (job.job_id, route.route_id, operation.index): operation
            for job in self.instance.jobs
            for route in (job.route(routes[job.job_id]),)
            for operation in route.operations
        }

    def _predecessors(
        self, routes: Mapping[int, str]
    ) -> dict[OperationKey, tuple[OperationKey, ...]]:
        result: dict[OperationKey, tuple[OperationKey, ...]] = {}
        for job in self.instance.jobs:
            route = job.route(routes[job.job_id])
            direct: dict[int, list[int]] = {operation.index: [] for operation in route.operations}
            for before, after in route.precedence_pairs:
                direct[after].append(before)
            for operation in route.operations:
                result[(job.job_id, route.route_id, operation.index)] = tuple(
                    (job.job_id, route.route_id, predecessor)
                    for predecessor in sorted(direct[operation.index])
                )
        return result

    def _operation_estimated_time(
        self, operation: RecoveryOperation
    ) -> int:
        legal = []
        for machine_id in operation.machines:
            status, pair = self._pair_for(operation, machine_id)
            if (status is QualificationStatus.CURRENTLY_QUALIFIED
                    or status is QualificationStatus.RECOVERABLE):
                legal.append(operation.processing_time(machine_id))
        return min(legal) if legal else 10**9

    def _remaining_work(
        self,
        key: OperationKey,
        operations: Mapping[OperationKey, RecoveryOperation],
        scheduled: set[OperationKey],
    ) -> int:
        return sum(
            self._operation_estimated_time(operation)
            for candidate, operation in operations.items()
            if candidate[0] == key[0] and candidate[1] == key[1]
            and candidate not in scheduled
        )

    def _choose_operation(
        self,
        ready: list[OperationKey],
        operations: Mapping[OperationKey, RecoveryOperation],
        scheduled: set[OperationKey],
    ) -> OperationKey:
        if self.operation_rule == "SPTO":
            return min(ready, key=lambda key: (
                self._operation_estimated_time(operations[key]), key
            ))
        if self.operation_rule == "MOR":
            return max(ready, key=lambda key: (
                sum(candidate[0] == key[0] and candidate not in scheduled for candidate in operations),
                -key[0], key[1], -key[2],
            ))
        return max(ready, key=lambda key: (
            self._remaining_work(key, operations, scheduled),
            -key[0], key[1], -key[2],
        ))

    @staticmethod
    def _earliest_feasible_start(
        intervals: list[tuple[int, int, OperationKey]],
        predecessor_ready: int,
        duration: int,
    ) -> int:
        """Return the earliest non-overlapping insertion point after predecessors."""
        start = int(predecessor_ready)
        for occupied_start, occupied_end, _ in sorted(intervals):
            if start + duration <= occupied_start:
                return start
            start = max(start, occupied_end)
        return start

    def _machine_order(
        self,
        operation: RecoveryOperation,
        state: _ScheduleState,
        predecessor_ready: int,
        job_id: int,
    ) -> list[int]:
        candidates = self._legal_machines(operation, state.recovered)

        def start(machine_id: int) -> int:
            occupied = list(state.machine_intervals[machine_id])
            occupied.extend(state.job_intervals.get(job_id, ()))
            return self._earliest_feasible_start(
                occupied, predecessor_ready,
                operation.processing_time(machine_id),
            )

        def needs_new(machine_id: int) -> int:
            status, pair = self._pair_for(operation, machine_id)
            return int(status is QualificationStatus.RECOVERABLE and pair not in state.recovered)

        if self.machine_rule == "SPTM":
            return sorted(candidates, key=lambda machine_id: (
                operation.processing_time(machine_id), needs_new(machine_id), machine_id
            ))
        if self.machine_rule == "LUM":
            return sorted(candidates, key=lambda machine_id: (
                state.machine_load[machine_id],
                start(machine_id) + operation.processing_time(machine_id),
                machine_id,
            ))
        return sorted(candidates, key=lambda machine_id: (
            start(machine_id) + operation.processing_time(machine_id),
            needs_new(machine_id), machine_id,
        ))

    def _schedule(self, routes: Mapping[int, str]) -> _ScheduleOutcome | None:
        operations = self._selected_operations(routes)
        predecessors = self._predecessors(routes)
        state = _ScheduleState(
            scheduled=set(), assignment={}, starts={}, ends={}, recovered=set(),
            machine_load={machine.machine_id: 0 for machine in self.instance.machines},
            machine_intervals={machine.machine_id: [] for machine in self.instance.machines},
            job_intervals={job.job_id: [] for job in self.instance.jobs},
        )
        schedule_nodes = 0
        backtracks = 0
        operation_decisions: list[dict[str, object]] = []
        machine_decisions: list[dict[str, object]] = []

        def visit() -> bool:
            nonlocal schedule_nodes, backtracks
            schedule_nodes += 1
            if schedule_nodes > self.max_nodes:
                return False
            if len(state.scheduled) == len(operations):
                return True
            ready = [
                key for key in operations
                if key not in state.scheduled
                and all(predecessor in state.scheduled for predecessor in predecessors[key])
            ]
            if not ready:
                return False
            key = self._choose_operation(
                ready, operations, state.scheduled
            )
            operation = operations[key]
            predecessor_ready = max(
                (state.ends[predecessor] for predecessor in predecessors[key]), default=0
            )
            operation_decisions.append({
                "operation": list(key), "operation_rule": self.operation_rule,
            })
            operation_log_index = len(operation_decisions) - 1
            for machine_id in self._machine_order(
                operation, state, predecessor_ready, key[0]
            ):
                status, pair = self._pair_for(operation, machine_id)
                if status is QualificationStatus.UNAVAILABLE:
                    continue
                old_recovered = set(state.recovered)
                start = self._earliest_feasible_start(
                    list(state.machine_intervals[machine_id])
                    + list(state.job_intervals.get(key[0], ())), predecessor_ready,
                    operation.processing_time(machine_id),
                )
                end = start + operation.processing_time(machine_id)
                interval = (start, end, key)
                state.scheduled.add(key)
                state.assignment[key] = machine_id
                state.starts[key] = start
                state.ends[key] = end
                state.machine_load[machine_id] += operation.processing_time(machine_id)
                state.machine_intervals[machine_id].append(interval)
                state.machine_intervals[machine_id].sort()
                state.job_intervals[key[0]].append(interval)
                state.job_intervals[key[0]].sort()
                if status is QualificationStatus.RECOVERABLE:
                    state.recovered.add(pair)
                machine_decisions.append({
                    "operation": list(key), "machine_id": machine_id,
                    "machine_rule": self.machine_rule,
                    "qualification_status": status.value,
                    "new_recovery": pair is not None and pair not in old_recovered,
                    "start": start, "finish": end,
                })
                machine_log_index = len(machine_decisions) - 1
                if visit():
                    return True
                backtracks += 1
                state.scheduled.remove(key)
                state.assignment.pop(key)
                state.starts.pop(key)
                state.ends.pop(key)
                state.recovered.clear()
                state.recovered.update(old_recovered)
                state.machine_load[machine_id] -= operation.processing_time(machine_id)
                state.machine_intervals[machine_id].remove(interval)
                state.job_intervals[key[0]].remove(interval)
                del machine_decisions[machine_log_index:]
            del operation_decisions[operation_log_index:]
            return False

        if not visit():
            return None
        return _ScheduleOutcome(
            state=state, schedule_nodes=schedule_nodes, backtracks=backtracks,
            operation_decisions=tuple(operation_decisions),
            machine_decisions=tuple(machine_decisions),
        )

    def run(self) -> CDRResult:
        started = time.perf_counter()
        construction = self._select_routes(1, {}, set(), [], 0)
        elapsed = time.perf_counter() - started
        if construction is None:
            return CDRResult(
                self.algorithm, "NO_FEASIBLE_SOLUTION", None, None, None, elapsed, False,
                failure_reason="route or machine scheduling search exhausted",
            )

        state = construction.schedule.state
        provisional = RecoverySolution(
            route_of_job=dict(construction.routes), recovered=frozenset(state.recovered),
            assignment=dict(state.assignment), starts=dict(state.starts),
            source=f"{self.algorithm}_deterministic_cdr",
        )
        makespan, recovery_count, _ = recompute_recovery_metrics(self.instance, provisional)
        solution = RecoverySolution(
            route_of_job=dict(construction.routes), recovered=frozenset(state.recovered),
            assignment=dict(state.assignment), starts=dict(state.starts),
            reported_makespan=makespan, reported_recovery_count=recovery_count,
            source=f"{self.algorithm}_deterministic_cdr",
        )
        statistics = {
            "route_rule": self.route_rule,
            "operation_rule": self.operation_rule,
            "machine_rule": self.machine_rule,
            "scheduling_strategy": "earliest_feasible_insertion",
            "route_decisions": list(construction.route_decisions),
            "operation_decisions": list(construction.schedule.operation_decisions),
            "machine_decisions": list(construction.schedule.machine_decisions),
            "schedule_nodes": construction.schedule.schedule_nodes,
            "route_backtracks": construction.route_backtracks,
            "schedule_backtracks": construction.schedule.backtracks,
            "backtracks": construction.route_backtracks + construction.schedule.backtracks,
            "planned_recovered_pairs": [list(pair) for pair in sorted(construction.planned_recovered)],
            "actual_recovered_pairs": [list(pair) for pair in sorted(state.recovered)],
            "actual_recovery_matches_route_plan": state.recovered == set(construction.planned_recovered),
            "unplanned_actual_recovered_pairs": [
                list(pair) for pair in sorted(state.recovered - set(construction.planned_recovered))
            ],
        }
        issues = validate_recovery_solution(self.instance, solution)
        if issues:
            return CDRResult(
                self.algorithm, "NO_FEASIBLE_SOLUTION", solution, makespan,
                recovery_count, elapsed, False,
                violations=tuple(f"{issue.code}: {issue.detail}" for issue in issues),
                failure_reason="independent validation failed",
                backtracks=int(statistics["backtracks"]), rule_statistics=statistics,
            )
        return CDRResult(
            self.algorithm, "FEASIBLE", solution, makespan, recovery_count, elapsed, True,
            backtracks=int(statistics["backtracks"]), rule_statistics=statistics,
        )


def construct_cdr(instance: RecoveryInstance, algorithm: str) -> CDRResult:
    """Construct one solution using ``CDR2``, ``CDR3`` or ``CDR4``."""
    normalized = str(algorithm).upper()
    if normalized not in {"CDR2", "CDR3", "CDR4"}:
        raise ValueError("algorithm must be CDR2, CDR3 or CDR4")
    return _CDRBuilder(instance, normalized).run()


def construct_cdr2(instance: RecoveryInstance) -> CDRResult:
    return construct_cdr(instance, "CDR2")


def construct_cdr3(instance: RecoveryInstance) -> CDRResult:
    return construct_cdr(instance, "CDR3")


def construct_cdr4(instance: RecoveryInstance) -> CDRResult:
    return construct_cdr(instance, "CDR4")
