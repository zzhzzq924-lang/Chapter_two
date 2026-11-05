"""LEGACY CP-SAT reference model (heterogeneous costs + monetary budget).

The current thesis model is implemented in :mod:`j_rqs.recovery_solver`
(unit recovery cost, recovery-count limit B).  This module is retained only
for historical experiments and compatibility; new code should not use it as
the canonical qualification-recovery model.

Path A: CP-SAT reference model for J-RQS (OR-Tools CP-SAT).

Decision variables
------------------
``y[i][p]``        : job i uses route p (sum over p == 1)
``x[i][p][j][k]``  : operation (i, p, j) is processed on machine k
``q[r][k]``        : machine k is qualified for recipe r (only for qualifiable pairs)
``start[i][p][j]`` : start time

Derived
-------
``dur[i][p][j] = sum_k p_ijk * x[i][p][j][k]``
``end[i][p][j] = start[i][p][j] + dur[i][p][j]``

The route-conditioned activation of precedence, the gating of assignment by
qualification, the machine non-overlap over *present* intervals only, and the
makespan definition restricted to executed operations are all enforced
explicitly (see the module docstring of the stage-2 M2 report for the mapping
to the mathematical formulation).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Mapping

from ortools.sat.python import cp_model

from .model import (
    IppsInstance,
    JointSolution,
    OperationKey,
    SolutionViolation,
    validate_joint_solution,
)


@dataclass(frozen=True, slots=True)
class SolverConfig:
    time_limit_s: float | None = None
    workers: int = 1
    random_seed: int = 0
    log_search_progress: bool = False


@dataclass(frozen=True, slots=True)
class Scenario:
    """Partial fixation used by the staged / fixed-decision comparison schemes."""

    fixed_routes: Mapping[int, str] | None = None
    forced_capabilities: frozenset[tuple[str, int]] = frozenset()
    available_capabilities: frozenset[tuple[str, int]] | None = None
    # --- neighbourhood support -----------------------------------------------------
    # ``released_jobs``: only these jobs may change route/assignment; all other jobs keep
    # their incumbent route and incumbent machine assignment (sequencing stays free, so the
    # schedule is still legally repaired).
    released_jobs: frozenset[int] | None = None
    incumbent_routes: Mapping[int, str] | None = None
    incumbent_assignment: Mapping[tuple[int, str, int], int] | None = None

    def is_capability_available(self, recipe_id: str, machine_id: int) -> bool:
        if self.available_capabilities is None:
            return True
        return (recipe_id, machine_id) in self.available_capabilities


@dataclass(frozen=True, slots=True)
class SolveOutcome:
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN | PRE_* (see precheck)
    objective: int | None
    best_bound: float | None
    solution: JointSolution | None = None
    violations: tuple[SolutionViolation, ...] = ()
    wall_time_s: float = 0.0
    num_branches: int = 0
    num_conflicts: int = 0
    solver_status_name: str = ""
    notes: tuple[str, ...] = ()
    min_cost: int | None = None
    cost_optimal: bool = False

    @property
    def is_optimal(self) -> bool:
        return self.status == "OPTIMAL"

    @property
    def has_feasible(self) -> bool:
        return self.solution is not None and self.status in ("OPTIMAL", "FEASIBLE")

    @property
    def gap_upper(self) -> float | None:
        """Upper bound on the relative optimality gap of ``objective``."""
        if self.objective is None or self.best_bound is None or self.objective == 0:
            return None
        return (float(self.objective) - float(self.best_bound)) / float(self.objective)


def precheck(instance: IppsInstance, scenario: Scenario) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(hard_reasons, warnings)``.

    ``hard_reasons`` are *proofs* of infeasibility under the scenario.
    ``warnings`` are suspicions that the budget may be too small; they are not
    proofs because the underlying estimate is an upper bound.
    """
    hard: list[str] = []
    warnings: list[str] = []

    def op_usable(recipe_id: str, machines: tuple[int, ...]) -> list[int]:
        usable = []
        for machine_id in machines:
            if machine_id in instance.capability.eligible_machines(recipe_id):
                usable.append(machine_id)
            elif (machine_id in instance.capability.qualifiable_costs(recipe_id)
                  and scenario.is_capability_available(recipe_id, machine_id)):
                usable.append(machine_id)
        return usable

    for job in instance.jobs:
        allowed = (
            [job.route(scenario.fixed_routes[job.job_id])]
            if scenario.fixed_routes and job.job_id in scenario.fixed_routes
            else list(job.routes)
        )
        if not allowed:
            hard.append(f"job {job.job_id}: fixed route is not one of its routes")
            continue
        any_possible = False
        for route in allowed:
            if all(op_usable(op.recipe_id, op.machines) for op in route.operations):
                any_possible = True
                break
        if not any_possible:
            hard.append(
                f"job {job.job_id}: no allowed route has a usable machine for every "
                "operation under the given capability availability"
            )

    forced_cost = sum(
        int(instance.qualification_cost(recipe_id, machine_id))
        for recipe_id, machine_id in sorted(scenario.forced_capabilities)
    )
    if forced_cost > instance.budget:
        hard.append(
            f"forced qualifications cost {forced_cost} > budget {instance.budget}"
        )
    if scenario.available_capabilities is not None:
        illegal = sorted(
            (r, k) for r, k in scenario.available_capabilities
            if k not in instance.capability.qualifiable_costs(r)
        )
        if illegal:
            hard.append(f"available_capabilities contains non-qualifiable pairs: {illegal[:5]}")
    estimate = instance.estimate_min_feasible_qualification_cost()
    if estimate is None:
        hard.append("instance is structurally infeasible (some job has no usable route)")
    elif estimate > instance.budget:
        warnings.append(
            f"budget {instance.budget} may be too small: a route-by-route feasibility "
            f"estimate already needs {estimate}"
        )
    return tuple(hard), tuple(warnings)


def build_and_solve(
    instance: IppsInstance,
    config: SolverConfig | None = None,
    scenario: Scenario | None = None,
    minimise_cost: bool = False,
) -> SolveOutcome:
    config = config or SolverConfig()
    scenario = scenario or Scenario()

    hard, warnings = precheck(instance, scenario)
    if hard:
        return SolveOutcome(
            status="PRE_INFEASIBLE", objective=None, best_bound=None,
            notes=tuple(hard) + warnings,
        )

    model = cp_model.CpModel()
    horizon = instance.horizon + 1

    y: dict[tuple[int, str], cp_model.IntVar] = {}
    x: dict[OperationKey, dict[int, cp_model.IntVar]] = {}
    start: dict[OperationKey, cp_model.IntVar] = {}
    end: dict[OperationKey, cp_model.LinearExpr] = {}
    dur: dict[OperationKey, cp_model.LinearExpr] = {}
    q: dict[tuple[str, int], cp_model.IntVar] = {}
    intervals_by_machine: dict[int, list] = {m.machine_id: [] for m in instance.machines}

    # ---- variables -----------------------------------------------------------------------
    for job in instance.jobs:
        for route in job.routes:
            y[(job.job_id, route.route_id)] = model.NewBoolVar(
                f"y_j{job.job_id}_{route.route_id}"
            )
        model.Add(
            sum(y[(job.job_id, rid)] for rid in job.route_ids) == 1
        )
        # neighbourhood: a job outside the released set keeps its incumbent route
        if (scenario.released_jobs is not None
                and job.job_id not in scenario.released_jobs):
            if not scenario.incumbent_routes or job.job_id not in scenario.incumbent_routes:
                return SolveOutcome(
                    "PRE_INFEASIBLE", None, None,
                    notes=(f"job {job.job_id} is not released but no incumbent route was given",))
            keep = scenario.incumbent_routes[job.job_id]
            if keep not in job.route_ids:
                return SolveOutcome(
                    "PRE_INFEASIBLE", None, None,
                    notes=(f"job {job.job_id}: incumbent route {keep} unknown",))
            for rid in job.route_ids:
                if rid != keep:
                    model.Add(y[(job.job_id, rid)] == 0)
        if scenario.fixed_routes and job.job_id in scenario.fixed_routes:
            keep = scenario.fixed_routes[job.job_id]
            if keep not in job.route_ids:
                return SolveOutcome("PRE_INFEASIBLE", None, None,
                                    notes=(f"job {job.job_id}: fixed route {keep} unknown",))
            for rid in job.route_ids:
                if rid != keep:
                    model.Add(y[(job.job_id, rid)] == 0)

    for job in instance.jobs:
        for route in job.routes:
            for op in route.operations:
                key: OperationKey = (job.job_id, route.route_id, op.index)
                start[key] = model.NewIntVar(0, horizon, f"s_{job.job_id}_{route.route_id}_{op.index}")
                terms = []
                x[key] = {}
                for machine_id, proc_time in op.times:
                    var = model.NewBoolVar(
                        f"x_{job.job_id}_{route.route_id}_{op.index}_m{machine_id}"
                    )
                    x[key][machine_id] = var
                    terms.append(proc_time * var)
                    intervals_by_machine[machine_id].append(
                        model.NewOptionalFixedSizeIntervalVar(
                            start[key], proc_time, var,
                            f"iv_{job.job_id}_{route.route_id}_{op.index}_m{machine_id}",
                        )
                    )
                dur[key] = sum(terms)
                end[key] = start[key] + dur[key]
                # every operation is assigned iff its route is selected
                model.Add(sum(x[key].values()) == y[(job.job_id, route.route_id)])

    # ---- neighbourhood: pin the assignment of every non-released job ----------------------
    if scenario.released_jobs is not None:
        for job in instance.jobs:
            if job.job_id in scenario.released_jobs:
                continue
            route_id = (scenario.incumbent_routes or {}).get(job.job_id)
            if route_id is None:
                continue
            route = job.route(route_id)
            for op in route.operations:
                key: OperationKey = (job.job_id, route_id, op.index)
                if not scenario.incumbent_assignment or key not in scenario.incumbent_assignment:
                    return SolveOutcome(
                        "PRE_INFEASIBLE", None, None,
                        notes=(f"job {job.job_id} is not released but its incumbent "
                               f"assignment is missing for {key}",))
                machine_id = int(scenario.incumbent_assignment[key])
                if machine_id not in x[key]:
                    return SolveOutcome(
                        "PRE_INFEASIBLE", None, None,
                        notes=(f"job {job.job_id}: incumbent machine {machine_id} is not an "
                               f"option of {key}",))
                model.Add(x[key][machine_id] == 1)

    # ---- qualification variables ---------------------------------------------------------
    for recipe in instance.recipes:
        for machine_id, cost in sorted(instance.capability.qualifiable_costs(recipe.recipe_id).items()):
            var = model.NewBoolVar(f"q_{recipe.recipe_id}_m{machine_id}")
            q[(recipe.recipe_id, machine_id)] = var
            if not scenario.is_capability_available(recipe.recipe_id, machine_id):
                model.Add(var == 0)
        for recipe_id, machine_id in sorted(scenario.forced_capabilities):
            if (recipe_id, machine_id) in q:
                model.Add(q[(recipe_id, machine_id)] == 1)

    # ---- capability gating ---------------------------------------------------------------
    for job in instance.jobs:
        for route in job.routes:
            for op in route.operations:
                key = (job.job_id, route.route_id, op.index)
                for machine_id, var in x[key].items():
                    if machine_id in instance.capability.qualifiable_costs(op.recipe_id):
                        model.Add(var <= q[(op.recipe_id, machine_id)])

    # ---- budget --------------------------------------------------------------------------
    model.Add(
        sum(
            int(instance.qualification_cost(recipe_id, machine_id)) * var
            for (recipe_id, machine_id), var in q.items()
        )
        <= instance.budget
    )

    # ---- precedence (route-conditioned) --------------------------------------------------
    for job in instance.jobs:
        for route in job.routes:
            ops = route.operations
            route_var = y[(job.job_id, route.route_id)]
            for previous, current in zip(ops, ops[1:]):
                prev_key = (job.job_id, route.route_id, previous.index)
                cur_key = (job.job_id, route.route_id, current.index)
                model.Add(
                    end[prev_key] <= start[cur_key] + horizon * (1 - route_var)
                )

    # ---- machine non-overlap (present intervals only) ------------------------------------
    for machine_id, intervals in intervals_by_machine.items():
        if intervals:
            model.AddNoOverlap(intervals)

    # ---- makespan ------------------------------------------------------------------------
    cmax = model.NewIntVar(0, horizon, "cmax")
    for job in instance.jobs:
        for route in job.routes:
            route_var = y[(job.job_id, route.route_id)]
            for op in route.operations:
                key = (job.job_id, route.route_id, op.index)
                model.Add(cmax >= end[key] - horizon * (1 - route_var))
    model.Minimize(cmax)

    # ---- solve ---------------------------------------------------------------------------
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = int(config.workers)
    solver.parameters.random_seed = int(config.random_seed)
    solver.parameters.log_search_progress = bool(config.log_search_progress)
    if config.time_limit_s is not None:
        solver.parameters.max_time_in_seconds = float(config.time_limit_s)

    started = time.perf_counter()
    status = solver.Solve(model)
    wall = time.perf_counter() - started
    name = solver.StatusName(status)

    # Optional lexicographic second stage: keep the optimal makespan and buy the
    # cheapest set of qualifications that still realises it.  Without this stage the
    # model is free to activate capabilities that no operation uses, because such
    # purchases do not change the makespan objective.
    min_cost: int | None = None
    cost_optimal = False
    makespan_value: int | None = None
    bound_value: float | None = None
    status_for_outcome: str | None = None
    # The lexicographic cost stage is only meaningful once the *makespan* is proven
    # optimal.  Running it after a merely feasible stage-1 result would let a
    # cost-optimal subproblem be reported as an overall OPTIMAL, which is false.
    if minimise_cost and status == cp_model.OPTIMAL:
        best_makespan = int(round(solver.ObjectiveValue()))
        bound_value = float(solver.BestObjectiveBound())
        makespan_value = best_makespan
        model.Add(cmax <= best_makespan)
        model.Minimize(
            sum(
                int(instance.qualification_cost(recipe_id, machine_id)) * var
                for (recipe_id, machine_id), var in q.items()
            )
        )
        cost_solver = cp_model.CpSolver()
        cost_solver.parameters.num_search_workers = int(config.workers)
        cost_solver.parameters.random_seed = int(config.random_seed)
        if config.time_limit_s is not None:
            cost_solver.parameters.max_time_in_seconds = float(config.time_limit_s)
        cost_status = cost_solver.Solve(model)
        if cost_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            solver = cost_solver
            status = cost_status
            name = cost_solver.StatusName(cost_status)
            wall = time.perf_counter() - started
            min_cost = int(round(cost_solver.ObjectiveValue()))
            cost_optimal = cost_status == cp_model.OPTIMAL
        status_for_outcome = "OPTIMAL" if cost_status == cp_model.OPTIMAL else "FEASIBLE"
    elif status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        makespan_value = int(round(solver.ObjectiveValue()))
        bound_value = float(solver.BestObjectiveBound())
        status_for_outcome = "OPTIMAL" if status == cp_model.OPTIMAL else "FEASIBLE"

    if status == cp_model.INFEASIBLE:
        return SolveOutcome("INFEASIBLE", None, None, wall_time_s=wall,
                            solver_status_name=name, notes=warnings)
    if status == cp_model.UNKNOWN:
        bound = None
        try:
            bound = float(solver.BestObjectiveBound())
        except Exception:  # noqa: BLE001
            bound = None
        return SolveOutcome("UNKNOWN", None, bound, wall_time_s=wall,
                            num_branches=solver.NumBranches(),
                            num_conflicts=solver.NumConflicts(),
                            solver_status_name=name, notes=warnings)

    # ---- extract solution ----------------------------------------------------------------
    route_of_job = {
        job.job_id: next(
            rid for rid in job.route_ids if solver.Value(y[(job.job_id, rid)]) == 1
        )
        for job in instance.jobs
    }
    assignment: dict[OperationKey, int] = {}
    starts: dict[OperationKey, int] = {}
    for job in instance.jobs:
        route = job.route(route_of_job[job.job_id])
        for op in route.operations:
            key = (job.job_id, route.route_id, op.index)
            chosen = [
                machine_id for machine_id, var in x[key].items()
                if solver.Value(var) == 1
            ]
            if len(chosen) != 1:
                raise RuntimeError(f"operation {key}: expected exactly one machine, got {chosen}")
            assignment[key] = chosen[0]
            starts[key] = int(solver.Value(start[key]))

    activated = frozenset(
        (recipe_id, machine_id)
        for (recipe_id, machine_id), var in q.items()
        if solver.Value(var) == 1
    )
    solution = JointSolution(
        route_of_job=route_of_job,
        activated=activated,
        assignment=assignment,
        starts=starts,
        reported_makespan=int(makespan_value if makespan_value is not None
                              else round(solver.ObjectiveValue())),
        reported_cost=sum(
            int(instance.qualification_cost(r, k)) for r, k in activated
        ),
        source="cpsat",
    )
    violations = validate_joint_solution(instance, solution)

    return SolveOutcome(
        status=status_for_outcome or "FEASIBLE",
        objective=makespan_value,
        min_cost=min_cost,
        cost_optimal=cost_optimal,
        best_bound=bound_value,
        solution=solution,
        violations=violations,
        wall_time_s=wall,
        num_branches=solver.NumBranches(),
        num_conflicts=solver.NumConflicts(),
        solver_status_name=name,
        notes=warnings,
    )
