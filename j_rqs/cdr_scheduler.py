"""Deterministic combination dispatching rules for RecoveryInstance.

The CDR implementations are deliberately independent from CP-SAT.  They share
one route/operation/machine scheduling engine and differ only in the three
dispatching rules requested by the experiment protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

from .recovery_model import (
    OperationKey,
    RecoveryInstance,
    RecoveryOperation,
    RecoveryRoute,
    RecoverySolution,
)
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


RuleName = str
Pair = tuple[str, int]


@dataclass(frozen=True, slots=True)
class CDRResult:
    """Outcome of one deterministic rule construction."""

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


@dataclass
class _ScheduleState:
    scheduled: set[OperationKey]
    assignment: dict[OperationKey, int]
    starts: dict[OperationKey, int]
    ends: dict[OperationKey, int]
    recovered: set[Pair]
    machine_available: dict[int, int]
    machine_load: dict[int, int]


class _CDRBuilder:
    def __init__(self, instance: RecoveryInstance, algorithm: str) -> None:
        self.instance = instance
        self.algorithm = algorithm
        self.route_rule = {"CDR2": "SRT", "CDR3": "MRQ", "CDR4": "MRQ"}[algorithm]
        self.operation_rule = {"CDR2": "SPTO", "CDR3": "MOR", "CDR4": "MWKR"}[algorithm]
        self.machine_rule = {"CDR2": "SPTM", "CDR3": "LUM", "CDR4": "ECTM"}[algorithm]
        self.backtracks = 0
        self.schedule_nodes = 0
        self.route_decisions: list[dict[str, object]] = []
        self.operation_decisions: list[dict[str, object]] = []
        self.machine_decisions: list[dict[str, object]] = []
        self.max_nodes = max(20_000, instance.num_jobs * 2_000)

    def _pair_for(self, operation: RecoveryOperation, machine_id: int) -> Pair | None:
        pair = (operation.category_id, int(machine_id))
        if self.instance.is_currently_qualified(*pair):
            return None
        if self.instance.is_recoverable(*pair):
            return pair
        return None

    def _legal_machines(
        self, operation: RecoveryOperation, recovered: set[Pair]
    ) -> list[int]:
        result: list[int] = []
        for machine_id in operation.machines:
            pair = self._pair_for(operation, machine_id)
            if pair is None or pair in recovered or len(recovered) < self.instance.recovery_limit:
                result.append(int(machine_id))
        return result

    def _route_plan(self, route: RecoveryRoute, recovered: set[Pair]) -> tuple[set[Pair], dict[int, int]] | None:
        """Return a deterministic lower-bound plan for route qualification use."""
        added = set(recovered)
        chosen: dict[int, int] = {}
        for operation in route.operations:
            candidates = []
            for machine_id in operation.machines:
                pair = self._pair_for(operation, machine_id)
                if pair is None or pair in added or len(added) < self.instance.recovery_limit:
                    candidates.append((
                        0 if pair is None or pair in added else 1,
                        operation.processing_time(machine_id),
                        int(machine_id),
                        int(machine_id),
                    ))
            if not candidates:
                return None
            _, _, _, machine_id = min(candidates)
            chosen[operation.index] = machine_id
            pair = self._pair_for(operation, machine_id)
            if pair is not None:
                added.add(pair)
            if len(added) > self.instance.recovery_limit:
                return None
        return added - recovered, chosen

    def _route_estimated_time(self, route: RecoveryRoute) -> int:
        total = 0
        for operation in route.operations:
            times = [
                operation.processing_time(machine_id)
                for machine_id in operation.machines
                if self._pair_for(operation, machine_id) is not None
                or self.instance.is_currently_qualified(operation.category_id, machine_id)
            ]
            if not times:
                return 10**9
            total += min(times)
        return total

    def _rank_routes(self, job_id: int, recovered: set[Pair]) -> list[RecoveryRoute]:
        rows = []
        for route in self.instance.job(job_id).routes:
            plan = self._route_plan(route, recovered)
            if plan is None:
                continue
            added, _ = plan
            if self.route_rule == "SRT":
                key = (self._route_estimated_time(route), len(added), route.route_id)
            else:
                key = (len(added), self._route_estimated_time(route), route.route_id)
            rows.append((key, route, added))
        rows.sort(key=lambda row: row[0])
        return [row[1] for row in rows]

    def _select_routes(self, job_index: int, routes: dict[int, str], recovered: set[Pair]) -> tuple[dict[int, str], set[Pair]] | None:
        if job_index > self.instance.num_jobs:
            scheduled = self._schedule(routes)
            if scheduled is not None:
                return routes, scheduled.recovered
            self.backtracks += 1
            return None
        job_id = job_index
        for route in self._rank_routes(job_id, recovered):
            plan = self._route_plan(route, recovered)
            if plan is None:
                continue
            added, _ = plan
            next_recovered = recovered | added
            self.route_decisions.append({
                "job_id": job_id,
                "route_id": route.route_id,
                "added_recovery_pairs": sorted(added),
                "route_rule": self.route_rule,
            })
            routes[job_id] = route.route_id
            outcome = self._select_routes(job_index + 1, routes, next_recovered)
            if outcome is not None:
                return outcome
            routes.pop(job_id, None)
            self.backtracks += 1
        return None

    def _selected_operations(self, routes: Mapping[int, str]) -> dict[OperationKey, RecoveryOperation]:
        result: dict[OperationKey, RecoveryOperation] = {}
        for job in self.instance.jobs:
            route = job.route(routes[job.job_id])
            for operation in route.operations:
                result[(job.job_id, route.route_id, operation.index)] = operation
        return result

    def _predecessors(self, routes: Mapping[int, str]) -> dict[OperationKey, tuple[OperationKey, ...]]:
        result: dict[OperationKey, tuple[OperationKey, ...]] = {}
        for job in self.instance.jobs:
            route = job.route(routes[job.job_id])
            preds: dict[int, list[int]] = {op.index: [] for op in route.operations}
            for before, after in route.precedence_pairs:
                preds[after].append(before)
            for operation in route.operations:
                key = (job.job_id, route.route_id, operation.index)
                result[key] = tuple(
                    (job.job_id, route.route_id, index)
                    for index in sorted(preds[operation.index])
                )
        return result

    def _remaining_work(self, key: OperationKey, operations: Mapping[OperationKey, RecoveryOperation], scheduled: set[OperationKey]) -> int:
        job_id, route_id, _ = key
        return sum(
            self._operation_estimated_time(op)
            for op_key, op in operations.items()
            if op_key[0] == job_id and op_key[1] == route_id and op_key not in scheduled
        )

    def _operation_estimated_time(self, operation: RecoveryOperation) -> int:
        legal = [
            operation.processing_time(machine_id)
            for machine_id in operation.machines
            if self._pair_for(operation, machine_id) is not None
            or self.instance.is_currently_qualified(operation.category_id, machine_id)
        ]
        return min(legal) if legal else 10**9

    def _choose_operation(
        self, ready: list[OperationKey], operations: Mapping[OperationKey, RecoveryOperation], scheduled: set[OperationKey]
    ) -> OperationKey:
        if self.operation_rule == "SPTO":
            return min(ready, key=lambda key: (self._operation_estimated_time(operations[key]), key))
        if self.operation_rule == "MOR":
            return max(ready, key=lambda key: (sum(1 for candidate in operations if candidate[0] == key[0] and candidate not in scheduled), -key[0], -key[2], key[1]))
        return max(ready, key=lambda key: (self._remaining_work(key, operations, scheduled), -key[0], -key[2], key[1]))

    def _machine_order(
        self, operation: RecoveryOperation, key: OperationKey, state: _ScheduleState, pred_ready: int
    ) -> list[int]:
        candidates = self._legal_machines(operation, state.recovered)
        if self.machine_rule == "SPTM":
            return sorted(candidates, key=lambda m: (operation.processing_time(m), 0 if self._pair_for(operation, m) is None or self._pair_for(operation, m) in state.recovered else 1, m))
        if self.machine_rule == "LUM":
            return sorted(candidates, key=lambda m: (state.machine_load[m], max(state.machine_available[m], pred_ready) + operation.processing_time(m), m))
        return sorted(candidates, key=lambda m: (max(state.machine_available[m], pred_ready) + operation.processing_time(m), 0 if self._pair_for(operation, m) is None or self._pair_for(operation, m) in state.recovered else 1, m))

    def _schedule(self, routes: Mapping[int, str]) -> _ScheduleState | None:
        operations = self._selected_operations(routes)
        predecessors = self._predecessors(routes)
        state = _ScheduleState(
            scheduled=set(), assignment={}, starts={}, ends={}, recovered=set(),
            machine_available={machine.machine_id: 0 for machine in self.instance.machines},
            machine_load={machine.machine_id: 0 for machine in self.instance.machines},
        )

        def visit() -> _ScheduleState | None:
            self.schedule_nodes += 1
            if self.schedule_nodes > self.max_nodes:
                return None
            if len(state.scheduled) == len(operations):
                return state
            ready = [
                key for key in operations
                if key not in state.scheduled
                and all(pred in state.scheduled for pred in predecessors[key])
            ]
            if not ready:
                return None
            key = self._choose_operation(ready, operations, state.scheduled)
            operation = operations[key]
            pred_ready = max((state.ends[pred] for pred in predecessors[key]), default=0)
            machines = self._machine_order(operation, key, state, pred_ready)
            self.operation_decisions.append({"operation": list(key), "operation_rule": self.operation_rule})
            for machine_id in machines:
                pair = self._pair_for(operation, machine_id)
                if pair is not None and pair not in state.recovered and len(state.recovered) >= self.instance.recovery_limit:
                    continue
                old = (state.assignment.get(key), state.starts.get(key), state.ends.get(key),
                       set(state.recovered), dict(state.machine_available), dict(state.machine_load))
                start = max(pred_ready, state.machine_available[machine_id])
                end = start + operation.processing_time(machine_id)
                state.scheduled.add(key)
                state.assignment[key] = machine_id
                state.starts[key] = start
                state.ends[key] = end
                state.machine_available[machine_id] = end
                state.machine_load[machine_id] += operation.processing_time(machine_id)
                if pair is not None:
                    state.recovered.add(pair)
                self.machine_decisions.append({"operation": list(key), "machine_id": machine_id, "machine_rule": self.machine_rule, "new_recovery": pair is not None and pair not in old[3]})
                if visit() is not None:
                    return state
                self.backtracks += 1
                state.scheduled.remove(key)
                state.assignment.pop(key, None)
                state.starts.pop(key, None)
                state.ends.pop(key, None)
                state.recovered = old[3]
                state.machine_available = old[4]
                state.machine_load = old[5]
            return None

        return visit()

    def run(self) -> CDRResult:
        import time
        started = time.perf_counter()
        chosen = self._select_routes(1, {}, set())
        elapsed = time.perf_counter() - started
        if chosen is None:
            return CDRResult(
                self.algorithm, "NO_FEASIBLE_SOLUTION", None, None, None, elapsed, False,
                failure_reason="route or machine scheduling search exhausted",
                backtracks=self.backtracks,
                rule_statistics=self._statistics(),
            )
        routes, recovered = chosen
        state = self._schedule(routes)
        if state is None:
            return CDRResult(
                self.algorithm, "NO_FEASIBLE_SOLUTION", None, None, None, elapsed, False,
                failure_reason="final scheduling pass failed",
                backtracks=self.backtracks,
                rule_statistics=self._statistics(),
            )
        provisional = RecoverySolution(
            route_of_job=dict(routes), recovered=frozenset(state.recovered),
            assignment=dict(state.assignment), starts=dict(state.starts),
            source=f"{self.algorithm}_deterministic_cdr",
        )
        makespan, recovery_count, _ = recompute_recovery_metrics(self.instance, provisional)
        solution = RecoverySolution(
            route_of_job=dict(routes), recovered=frozenset(state.recovered),
            assignment=dict(state.assignment), starts=dict(state.starts),
            reported_makespan=makespan,
            reported_recovery_count=recovery_count,
            source=f"{self.algorithm}_deterministic_cdr",
        )
        issues = validate_recovery_solution(self.instance, solution)
        if issues:
            violations = tuple(f"{issue.code}: {issue.detail}" for issue in issues)
            return CDRResult(
                self.algorithm, "NO_FEASIBLE_SOLUTION", solution, makespan,
                recovery_count, elapsed, False, violations=violations,
                failure_reason="independent validation failed", backtracks=self.backtracks,
                rule_statistics=self._statistics(),
            )
        return CDRResult(
            self.algorithm, "FEASIBLE", solution, makespan, recovery_count, elapsed, True,
            backtracks=self.backtracks, rule_statistics=self._statistics(),
        )

    def _statistics(self) -> dict[str, object]:
        return {
            "route_rule": self.route_rule,
            "operation_rule": self.operation_rule,
            "machine_rule": self.machine_rule,
            "route_decisions": list(self.route_decisions),
            "operation_decisions": list(self.operation_decisions),
            "machine_decisions": list(self.machine_decisions),
            "schedule_nodes": self.schedule_nodes,
            "backtracks": self.backtracks,
        }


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
