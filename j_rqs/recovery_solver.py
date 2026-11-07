"""CP-SAT baseline for the canonical qualification-recovery model.

The optimization is strictly lexicographic:

1. minimize makespan;
2. only when makespan is proven optimal, minimize the number of recovered
   machine-process qualifications while keeping that makespan.

Every recovery costs exactly one unit.  A recovery serves all compatible
operations that use the same ``(category, machine)`` pair.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping

from ortools.sat.python import cp_model

from .recovery_model import (
    OperationKey,
    RecoveryInstance,
    RecoverySolution,
    RecoveryViolation,
)
from .recovery_validation import validate_recovery_solution


@dataclass(frozen=True, slots=True)
class RecoverySolverConfig:
    time_limit_s: float | None = None
    workers: int = 1
    random_seed: int = 0
    log_search_progress: bool = False


@dataclass(frozen=True, slots=True)
class RecoveryScenario:
    """Fixed decisions for a single local-repair neighbourhood.

    Non-released jobs keep their incumbent route and machine assignment;
    sequencing may be fixed as well when a strict-local experiment is used.
    Qualification variables are global; a scoped repair may pin a subset of
    them while leaving the selected closure free.
    """

    fixed_routes: Mapping[int, str] | None = None
    released_jobs: frozenset[int] | None = None
    incumbent_routes: Mapping[int, str] | None = None
    incumbent_assignment: Mapping[OperationKey, int] | None = None
    fixed_starts: Mapping[OperationKey, int] | None = None
    # Optional qualification decisions to pin during a scoped repair.  Keys
    # are recoverable (category, machine) pairs and values are 0/1 (or bool).
    # Pairs omitted from this mapping remain free, which lets the selected
    # neighbourhood alter only its qualification closure.
    fixed_recovery: Mapping[tuple[str, int], int | bool] | None = None
    hint_solution: RecoverySolution | None = None


@dataclass(frozen=True, slots=True)
class RecoverySolveOutcome:
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN | PRE_INFEASIBLE
    makespan: int | None
    recovery_count: int | None
    solution: RecoverySolution | None = None
    violations: tuple[RecoveryViolation, ...] = ()
    wall_time_s: float = 0.0
    num_branches: int = 0
    num_conflicts: int = 0
    solver_status_name: str = ""
    notes: tuple[str, ...] = ()
    makespan_optimal: bool = False
    recovery_count_optimal: bool = False
    makespan_bound: float | None = None
    recovery_count_bound: float | None = None
    stage1_status: str = ""
    stage2_status: str = ""

    @property
    def has_feasible(self) -> bool:
        return self.solution is not None and self.status in (
            "OPTIMAL", "FEASIBLE"
        )

    @property
    def is_optimal(self) -> bool:
        return self.status == "OPTIMAL"

    @property
    def cmax_gap_upper(self) -> float | None:
        if (self.makespan is None or self.makespan_bound is None
                or self.makespan == 0):
            return None
        return max(
            0.0,
            (float(self.makespan) - float(self.makespan_bound))
            / float(self.makespan),
        )


def precheck_recovery(
    instance: RecoveryInstance,
    scenario: RecoveryScenario | None = None,
) -> tuple[str, ...]:
    """Proofs of structural infeasibility under the stated recovery limit."""
    reasons: list[str] = []
    scenario = scenario or RecoveryScenario()
    if scenario.fixed_recovery is not None:
        known_pairs = set(instance.recovery_pairs)
        for raw_pair, raw_value in scenario.fixed_recovery.items():
            try:
                pair = (str(raw_pair[0]), int(raw_pair[1]))
                if isinstance(raw_value, bool):
                    value = int(raw_value)
                else:
                    value = int(raw_value)
            except (TypeError, ValueError, IndexError):
                reasons.append(f"invalid fixed recovery decision {raw_pair!r}")
                continue
            if pair not in known_pairs:
                reasons.append(
                    f"fixed recovery pair {pair!r} is not recoverable in instance"
                )
            elif value not in (0, 1) or (
                not isinstance(raw_value, bool)
                and str(raw_value).strip() not in ("0", "1")
            ):
                reasons.append(
                    f"fixed recovery value for {pair!r} must be 0/1"
                )
    allow_recovery = instance.recovery_limit > 0
    for job in instance.jobs:
        allowed_routes = list(job.routes)
        if scenario.fixed_routes and job.job_id in scenario.fixed_routes:
            route_id = scenario.fixed_routes[job.job_id]
            if route_id not in job.route_ids:
                reasons.append(
                    f"J{job.job_id}: fixed route {route_id} is unknown"
                )
                continue
            allowed_routes = [job.route(route_id)]
        elif (scenario.released_jobs is not None
              and job.job_id not in scenario.released_jobs):
            route_id = (scenario.incumbent_routes or {}).get(job.job_id)
            if route_id is None or route_id not in job.route_ids:
                reasons.append(
                    f"J{job.job_id}: non-released job has no valid incumbent route"
                )
                continue
            allowed_routes = [job.route(route_id)]
        viable_routes = [
            route for route in allowed_routes
            if instance.route_has_a_usable_option(
                route, allow_recovery=allow_recovery
            )
        ]
        if not viable_routes:
            reasons.append(
                f"J{job.job_id}: every route has an operation with no currently "
                f"qualified or recoverable machine (B={instance.recovery_limit})"
            )
    return tuple(reasons)


def solve_recovery_instance(
    instance: RecoveryInstance,
    config: RecoverySolverConfig | None = None,
    scenario: RecoveryScenario | None = None,
    *,
    mask: Mapping | None = None,
    mask_audit: dict | None = None,
    diagnostic_force_route: tuple[int, str] | None = None,
) -> RecoverySolveOutcome:
    config = config or RecoverySolverConfig()
    scenario = scenario or RecoveryScenario()
    if diagnostic_force_route is not None:
        if mask is None:
            raise ValueError(
                "diagnostic_force_route requires a non-null variable mask"
            )
        requested_mask_route = mask.get("route_change")
        if requested_mask_route is None:
            raise ValueError(
                "diagnostic_force_route requires mask route_change"
            )
        requested = (int(diagnostic_force_route[0]), str(diagnostic_force_route[1]))
        encoded = tuple(requested_mask_route)
        if encoded != requested:
            raise ValueError(
                "diagnostic_force_route must equal mask route_change"
            )
        released_y = {
            tuple(row.get("model_key", ()))
            for row in mask.get("released_y", [])
        }
        job_id, new_route = requested
        old_route = None
        if scenario.hint_solution is not None:
            old_route = scenario.hint_solution.route_of_job.get(job_id)
        if old_route is None:
            raise ValueError(
                "diagnostic_force_route requires hint_solution current route"
            )
        if (job_id, new_route) not in released_y or (job_id, old_route) not in released_y:
            raise ValueError(
                "diagnostic_force_route requires both old and new y variables released"
            )
    if mask is not None and any(value is not None for value in (
        scenario.fixed_routes, scenario.released_jobs, scenario.fixed_starts,
        scenario.fixed_recovery,
    )):
        raise ValueError("mask cannot be combined with scenario fixing/selected-job closure")
    started = time.perf_counter()
    hard_reasons = precheck_recovery(instance, scenario)
    if hard_reasons:
        return RecoverySolveOutcome(
            status="PRE_INFEASIBLE",
            makespan=None,
            recovery_count=None,
            notes=hard_reasons,
        )

    model = cp_model.CpModel()
    horizon = instance.horizon + 1

    y: dict[tuple[int, str], cp_model.IntVar] = {}
    x: dict[OperationKey, dict[int, cp_model.IntVar]] = {}
    start: dict[OperationKey, cp_model.IntVar] = {}
    end: dict[OperationKey, cp_model.LinearExpr] = {}
    duration: dict[OperationKey, cp_model.LinearExpr] = {}
    interval_by_machine: dict[int, list] = {
        machine.machine_id: [] for machine in instance.machines
    }
    recovery_users: dict[tuple[str, int], list[cp_model.IntVar]] = {}

    for job in instance.jobs:
        for route in job.routes:
            y[(job.job_id, route.route_id)] = model.NewBoolVar(
                f"y_j{job.job_id}_{route.route_id}"
            )
        model.Add(
            sum(y[(job.job_id, route_id)] for route_id in job.route_ids) == 1
        )
        forced_route = None
        if scenario.fixed_routes and job.job_id in scenario.fixed_routes:
            forced_route = scenario.fixed_routes[job.job_id]
        elif (scenario.released_jobs is not None
              and job.job_id not in scenario.released_jobs):
            forced_route = (scenario.incumbent_routes or {}).get(job.job_id)
            if forced_route is None:
                return RecoverySolveOutcome(
                    "PRE_INFEASIBLE", None, None,
                    notes=(f"J{job.job_id}: missing incumbent route",),
                )
        if forced_route is not None:
            if forced_route not in job.route_ids:
                return RecoverySolveOutcome(
                    "PRE_INFEASIBLE", None, None,
                    notes=(f"J{job.job_id}: unknown forced route {forced_route}",),
                )
            for route_id in job.route_ids:
                if route_id != forced_route:
                    model.Add(y[(job.job_id, route_id)] == 0)

    for job in instance.jobs:
        for route in job.routes:
            route_var = y[(job.job_id, route.route_id)]
            for operation in route.operations:
                key: OperationKey = (
                    job.job_id, route.route_id, operation.index
                )
                start[key] = model.NewIntVar(
                    0, horizon,
                    f"s_j{job.job_id}_{route.route_id}_{operation.index}",
                )
                x[key] = {}
                weighted_duration = []
                for machine_id, processing_time in operation.times:
                    assign = model.NewBoolVar(
                        f"x_j{job.job_id}_{route.route_id}_"
                        f"o{operation.index}_m{machine_id}"
                    )
                    x[key][int(machine_id)] = assign
                    weighted_duration.append(int(processing_time) * assign)
                    interval_by_machine[int(machine_id)].append(
                        model.NewOptionalFixedSizeIntervalVar(
                            start[key], int(processing_time), assign,
                            f"iv_j{job.job_id}_{route.route_id}_"
                            f"o{operation.index}_m{machine_id}",
                        )
                    )
                    if instance.is_currently_qualified(
                            operation.category_id, int(machine_id)):
                        pass  # a = 1: no recovery needed
                    elif instance.is_recoverable(
                            operation.category_id, int(machine_id)):
                        recovery_users.setdefault(
                            (operation.category_id, int(machine_id)), []
                        ).append(assign)
                    else:
                        model.Add(assign == 0)
                duration[key] = sum(weighted_duration)
                end[key] = start[key] + duration[key]
                model.Add(sum(x[key].values()) == route_var)

    q: dict[tuple[str, int], cp_model.IntVar] = {}
    for category_id, machine_id in instance.recovery_pairs:
        pair = (category_id, int(machine_id))
        q[pair] = model.NewBoolVar(f"q_{category_id}_m{machine_id}")
        users = recovery_users.get(pair, [])
        if not users:
            model.Add(q[pair] == 0)
        else:
            for assign in users:
                model.Add(assign <= q[pair])
            # A recovered qualification must be used; unused q is dominated.
            model.Add(q[pair] <= sum(users))

    # A knowledge-scoped repair fixes qualification decisions outside the
    # selected jobs' legal closure.  The mapping is deliberately applied
    # after all q/user implications are built, so an inconsistent scope is
    # reported as an infeasible repair and can be explicitly handled by the
    # caller rather than silently widening the neighbourhood.
    if scenario.fixed_recovery is not None:
        for raw_pair, raw_value in scenario.fixed_recovery.items():
            pair = (str(raw_pair[0]), int(raw_pair[1]))
            if pair in q:
                model.Add(q[pair] == int(raw_value))

    model.Add(sum(q.values()) <= instance.recovery_limit)

    # ---- neighbourhood: pin machines of non-released jobs ----------------------------
    if scenario.released_jobs is not None:
        for job in instance.jobs:
            if job.job_id in scenario.released_jobs:
                continue
            route_id = (scenario.incumbent_routes or {}).get(job.job_id)
            if route_id is None:
                continue
            route = job.route(route_id)
            for operation in route.operations:
                key = (job.job_id, route_id, operation.index)
                machine_id = (scenario.incumbent_assignment or {}).get(key)
                if machine_id is None:
                    return RecoverySolveOutcome(
                        "PRE_INFEASIBLE", None, None,
                        notes=(f"{key}: missing incumbent machine assignment",),
                    )
                if int(machine_id) not in x[key]:
                    return RecoverySolveOutcome(
                        "PRE_INFEASIBLE", None, None,
                        notes=(f"{key}: incumbent machine {machine_id} is not an option",),
                    )
                model.Add(x[key][int(machine_id)] == 1)
                fixed_start = (scenario.fixed_starts or {}).get(key)
                if fixed_start is not None:
                    model.Add(start[key] == int(fixed_start))

    for job in instance.jobs:
        for route in job.routes:
            route_var = y[(job.job_id, route.route_id)]
            for before, after in route.precedence_pairs:
                prev_key = (job.job_id, route.route_id, before)
                cur_key = (job.job_id, route.route_id, after)
                model.Add(
                    end[prev_key] <= start[cur_key] + horizon * (1 - route_var)
                )

    for machine_id, intervals in interval_by_machine.items():
        if intervals:
            model.AddNoOverlap(intervals)

    cmax = model.NewIntVar(0, horizon, "cmax")
    for job in instance.jobs:
        for route in job.routes:
            route_var = y[(job.job_id, route.route_id)]
            for operation in route.operations:
                key = (job.job_id, route.route_id, operation.index)
                model.Add(cmax >= end[key] - horizon * (1 - route_var))

    model.Minimize(cmax)

    if mask is not None:
        _apply_variable_mask(model, instance, scenario, mask, y, x, q, mask_audit)
        if diagnostic_force_route is not None:
            job_id, new_route = (
                int(diagnostic_force_route[0]), str(diagnostic_force_route[1])
            )
            old_route = scenario.hint_solution.route_of_job[job_id]
            added_constraints = []
            for key, value in (
                ((job_id, new_route), 1),
                ((job_id, old_route), 0),
            ):
                constraint = model.Add(y[key] == value)
                index = constraint.Index()
                linear = model.Proto().constraints[index].linear
                if (
                    list(linear.vars) != [y[key].Index()]
                    or list(linear.coeffs) != [1]
                    or list(linear.domain) != [value, value]
                ):
                    raise RuntimeError(
                        f"diagnostic route constraint mismatch for y{key}"
                    )
                added_constraints.append({
                    "model_key": list(key),
                    "model_symbol": y[key].Name(),
                    "model_variable_index": y[key].Index(),
                    "value": value,
                    "constraint_index": index,
                    "proto_verified": True,
                })
            if mask_audit is not None:
                mask_audit["diagnostic_force_route"] = {
                    "requested_route": [job_id, new_route],
                    "old_route": old_route,
                    "constraints": added_constraints,
                    "forced_route_constraint_verified": True,
                }

    # ---- optional feasible-incumbent hints ------------------------------------------
    if scenario.hint_solution is not None:
        hint = scenario.hint_solution
        for job in instance.jobs:
            route_id = hint.route_of_job.get(job.job_id)
            if route_id is None or route_id not in job.route_ids:
                continue
            for candidate_route_id in job.route_ids:
                model.AddHint(
                    y[(job.job_id, candidate_route_id)],
                    1 if candidate_route_id == route_id else 0,
                )
            route = job.route(route_id)
            for operation in route.operations:
                key = (job.job_id, route_id, operation.index)
                machine_id = hint.assignment.get(key)
                if machine_id is None:
                    continue
                for option, var in x[key].items():
                    model.AddHint(var, 1 if option == int(machine_id) else 0)
                if key in hint.starts:
                    model.AddHint(start[key], int(hint.starts[key]))
        for pair, var in q.items():
            model.AddHint(var, 1 if pair in hint.recovered else 0)
    solver = _new_solver(config, config.time_limit_s)
    stage1_status_int = solver.Solve(model)
    stage1_status = solver.StatusName(stage1_status_int)
    stage1_wall = time.perf_counter() - started

    stage1_notes: list[str] = []
    if stage1_status_int == cp_model.INFEASIBLE:
        return RecoverySolveOutcome(
            status="INFEASIBLE", makespan=None, recovery_count=None,
            wall_time_s=time.perf_counter() - started,
            num_branches=solver.NumBranches(),
            num_conflicts=solver.NumConflicts(),
            solver_status_name=stage1_status,
            stage1_status=stage1_status,
        )
    if stage1_status_int == cp_model.UNKNOWN:
        bound = _safe_bound(solver)
        return RecoverySolveOutcome(
            status="UNKNOWN", makespan=None, recovery_count=None,
            wall_time_s=time.perf_counter() - started,
            num_branches=solver.NumBranches(),
            num_conflicts=solver.NumConflicts(),
            solver_status_name=stage1_status,
            makespan_bound=bound,
            stage1_status=stage1_status,
            notes=("stage 1 (makespan) did not find a solution",),
        )

    makespan_value = int(round(solver.ObjectiveValue()))
    stage1_bound = _safe_bound(solver)
    makespan_optimal = stage1_status_int == cp_model.OPTIMAL

    if not makespan_optimal:
        solution = _extract_solution(instance, solver, y, x, start, q,
                                     makespan_value)
        violations = validate_recovery_solution(instance, solution)
        return RecoverySolveOutcome(
            status="FEASIBLE",
            makespan=makespan_value,
            recovery_count=solution.recovery_count,
            solution=solution,
            violations=violations,
            wall_time_s=time.perf_counter() - started,
            num_branches=solver.NumBranches(),
            num_conflicts=solver.NumConflicts(),
            solver_status_name=stage1_status,
            notes=(
                "stage 1 returned FEASIBLE, not OPTIMAL; the recovery-count "
                "stage was not run",
            ),
            makespan_optimal=False,
            recovery_count_optimal=False,
            makespan_bound=stage1_bound,
            stage1_status=stage1_status,
        )

    # Strict lexicographic stage 2: freeze the proven-optimal makespan.
    model.Add(cmax <= makespan_value)
    model.Minimize(sum(q.values()))
    remaining = None
    if config.time_limit_s is not None:
        remaining = float(config.time_limit_s) - (time.perf_counter() - started)
        if remaining <= 0.01:
            solution = _extract_solution(instance, solver, y, x, start, q,
                                         makespan_value)
            violations = validate_recovery_solution(instance, solution)
            return RecoverySolveOutcome(
                status="FEASIBLE",
                makespan=makespan_value,
                recovery_count=solution.recovery_count,
                solution=solution,
                violations=violations,
                wall_time_s=time.perf_counter() - started,
                num_branches=solver.NumBranches(),
                num_conflicts=solver.NumConflicts(),
                solver_status_name=stage1_status,
                notes=(
                    "makespan proven optimal, but the total time budget was "
                    "exhausted before the recovery-count stage",
                ),
                makespan_optimal=True,
                recovery_count_optimal=False,
                makespan_bound=stage1_bound,
                stage1_status=stage1_status,
            )

    cost_solver = _new_solver(config, remaining)
    stage2_status_int = cost_solver.Solve(model)
    stage2_status = cost_solver.StatusName(stage2_status_int)
    wall = time.perf_counter() - started

    if stage2_status_int not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        solution = _extract_solution(instance, solver, y, x, start, q,
                                     makespan_value)
        violations = validate_recovery_solution(instance, solution)
        return RecoverySolveOutcome(
            status="FEASIBLE",
            makespan=makespan_value,
            recovery_count=solution.recovery_count,
            solution=solution,
            violations=violations,
            wall_time_s=wall,
            num_branches=solver.NumBranches() + cost_solver.NumBranches(),
            num_conflicts=solver.NumConflicts() + cost_solver.NumConflicts(),
            solver_status_name=stage2_status,
            notes=(
                "makespan proven optimal; recovery-count stage did not return "
                f"a feasible solution ({stage2_status})",
            ),
            makespan_optimal=True,
            recovery_count_optimal=False,
            makespan_bound=stage1_bound,
            recovery_count_bound=_safe_bound(cost_solver),
            stage1_status=stage1_status,
            stage2_status=stage2_status,
        )

    solution = _extract_solution(instance, cost_solver, y, x, start, q,
                                 makespan_value)
    violations = validate_recovery_solution(instance, solution)
    recovery_count = int(round(cost_solver.ObjectiveValue()))
    count_optimal = stage2_status_int == cp_model.OPTIMAL
    return RecoverySolveOutcome(
        status="OPTIMAL" if count_optimal else "FEASIBLE",
        makespan=makespan_value,
        recovery_count=recovery_count,
        solution=solution,
        violations=violations,
        wall_time_s=wall,
        num_branches=solver.NumBranches() + cost_solver.NumBranches(),
        num_conflicts=solver.NumConflicts() + cost_solver.NumConflicts(),
        solver_status_name=stage2_status,
        notes=tuple(stage1_notes),
        makespan_optimal=True,
        recovery_count_optimal=count_optimal,
        makespan_bound=stage1_bound,
        recovery_count_bound=_safe_bound(cost_solver),
        stage1_status=stage1_status,
        stage2_status=stage2_status,
    )


def _apply_variable_mask(model, instance, scenario, mask, y, x, q, audit):
    """Validate full y/x/q coverage before adding explicit Boolean domains.

    Uses the already-created IntVars; does not infer keys from variable names.
    Audit entries reference actual model indices and added constraint indices.
    """
    if mask.get("instance_id") != instance.instance_id:
        raise ValueError("mask instance_id mismatch")
    if mask.get("timing_mode") != "global_resequence":
        raise ValueError("mask requires global_resequence")
    if scenario.hint_solution is None:
        raise ValueError("mask requires incumbent hint for current-value checks")
    incumbent = scenario.hint_solution
    variables = {"y": y, "q": q,
                 "x": {(*key, machine): var for key, options in x.items()
                       for machine, var in options.items()}}
    groups = (("fixed_y", "y", True), ("released_y", "y", False), ("fixed_other_q", "q", True),
              ("fixed_other_x", "x", True), ("released_q", "q", False),
              ("allowed_x", "x", False))
    seen = {kind: set() for kind in variables}
    entries = []
    for field, kind, fixed in groups:
        records = mask.get(field, []) if field == "released_y" else mask.get(field)
        if not isinstance(records, list):
            raise ValueError(f"mask missing list {field}")
        for record in records:
            key = tuple(record["model_key"])
            if key not in variables[kind] or key in seen[kind]:
                raise ValueError(f"missing or duplicate model variable: {kind} {key}")
            seen[kind].add(key)
            var = variables[kind][key]
            if record.get("variable_type") != kind or record.get("model_symbol") != var.Name():
                raise ValueError(f"model key/name mapping mismatch: {kind} {key}")
            if kind == "y":
                current = int(incumbent.route_of_job.get(key[0]) == key[1])
            elif kind == "q":
                current = int(key in incumbent.recovered)
            else:
                current = int(incumbent.assignment.get(key[:3]) == key[3])
                if not fixed and key[3] not in record.get("allowed_machines", []):
                    raise ValueError(f"x outside allowed_machines: {key}")
            if record.get("current_value") != current:
                raise ValueError(f"mask current value mismatch: {kind} {key}")
            values = [record.get("fixed_value")] if fixed else record.get("allowed_values")
            if not isinstance(values, list) or not values or any(type(v) is not int or v not in (0, 1) for v in values):
                raise ValueError(f"invalid Boolean domain: {kind} {key}")
            if not fixed and values != [0, 1]:
                raise ValueError(f"released variable must allow both values: {kind} {key}")
            if current not in values:
                raise ValueError(f"fixed conflict with incumbent: {kind} {key}")
            entries.append((field, kind, key, var, values, current))
    for kind, mapping in variables.items():
        if seen[kind] != set(mapping):
            raise ValueError(f"mask has uncovered {kind} model variables: {set(mapping)-seen[kind]}")
    result = {"status": "APPLIED", "timing_mode": "global_resequence",
              "counts": {field: len(mask[field]) for field, _, _ in groups if field in mask},
              "variables": [], "coverage_exact": True, "closure_bypassed": True}
    for field, kind, key, var, values, current in entries:
        constraint = model.AddLinearConstraint(var, min(values), max(values))
        index = constraint.Index()
        linear = model.Proto().constraints[index].linear
        if list(linear.vars) != [var.Index()] or list(linear.coeffs) != [1] or list(linear.domain) != [min(values), max(values)]:
            raise RuntimeError(f"applied model constraint mismatch: {kind} {key}")
        result["variables"].append({"group": field, "variable_type": kind,
            "model_key": list(key), "model_symbol": var.Name(), "model_variable_index": var.Index(),
            "constraint_index": index, "applied_domain": list(linear.domain), "current_value": current})
    result["model_variable_count"] = len(model.Proto().variables)
    result["model_constraint_count"] = len(model.Proto().constraints)
    result["proto_constraints_verified"] = True
    if audit is not None:
        audit.clear()
        audit.update(result)


def _new_solver(
    config: RecoverySolverConfig, time_limit_s: float | None
) -> cp_model.CpSolver:
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = int(config.workers)
    solver.parameters.random_seed = int(config.random_seed)
    solver.parameters.log_search_progress = bool(config.log_search_progress)
    if time_limit_s is not None:
        solver.parameters.max_time_in_seconds = max(0.01, float(time_limit_s))
    return solver


def _safe_bound(solver: cp_model.CpSolver) -> float | None:
    try:
        return float(solver.BestObjectiveBound())
    except Exception:  # noqa: BLE001
        return None


def _extract_solution(
    instance: RecoveryInstance,
    solver: cp_model.CpSolver,
    y: Mapping[tuple[int, str], cp_model.IntVar],
    x: Mapping[OperationKey, Mapping[int, cp_model.IntVar]],
    start: Mapping[OperationKey, cp_model.IntVar],
    q: Mapping[tuple[str, int], cp_model.IntVar],
    makespan: int,
) -> RecoverySolution:
    route_of_job = {}
    for job in instance.jobs:
        selected = [
            route_id for route_id in job.route_ids
            if solver.Value(y[(job.job_id, route_id)]) == 1
        ]
        if len(selected) != 1:
            raise RuntimeError(
                f"J{job.job_id}: expected one selected route, got {selected}"
            )
        route_of_job[job.job_id] = selected[0]

    assignment: dict[OperationKey, int] = {}
    starts: dict[OperationKey, int] = {}
    for job in instance.jobs:
        route_id = route_of_job[job.job_id]
        route = job.route(route_id)
        for operation in route.operations:
            key = (job.job_id, route_id, operation.index)
            selected_machines = [
                machine_id for machine_id, var in x[key].items()
                if solver.Value(var) == 1
            ]
            if len(selected_machines) != 1:
                raise RuntimeError(
                    f"{key}: expected one machine, got {selected_machines}"
                )
            assignment[key] = int(selected_machines[0])
            starts[key] = int(solver.Value(start[key]))

    recovered = frozenset(
        pair for pair, var in q.items() if solver.Value(var) == 1
    )
    return RecoverySolution(
        route_of_job=route_of_job,
        recovered=recovered,
        assignment=assignment,
        starts=starts,
        reported_makespan=int(makespan),
        reported_recovery_count=len(recovered),
        source="recovery_cpsat",
    )
