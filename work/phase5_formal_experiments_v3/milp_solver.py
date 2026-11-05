"""Independent MILP reference model for the canonical recovery instance.

This module deliberately lives outside :mod:`j_rqs.recovery_solver`.  It uses
``scipy.optimize.milp`` (the SciPy HiGHS backend) and an explicit linear
formulation so that the CP-SAT implementation has an independent check path.

The model has binary route, machine-assignment, qualification and sequencing
variables, integer start times and Cmax.  A two-pass solve enforces the same
lexicographic objective as the canonical CP-SAT model: first Cmax, then the
number of actually used recovery qualifications.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from j_rqs.recovery_model import RecoveryInstance, RecoverySolution
from j_rqs.recovery_validation import validate_recovery_solution


try:  # SciPy vendors HiGHS; this is only for reproducibility metadata.
    import scipy

    SCIPY_VERSION = scipy.__version__
except Exception:  # pragma: no cover - scipy import is required above
    SCIPY_VERSION = "unknown"


@dataclass(frozen=True, slots=True)
class MILPSolverConfig:
    """MILP options.

    ``workers`` is retained for protocol compatibility and metadata.  The
    public SciPy wrapper does not expose a portable worker option; HiGHS uses
    its own deterministic default in this environment.
    """

    time_limit_s: float | None = 60.0
    workers: int = 1
    mip_rel_gap: float = 0.0
    presolve: bool = True
    disp: bool = False

    def __post_init__(self) -> None:
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise ValueError("time_limit_s must be positive or None")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.mip_rel_gap < 0:
            raise ValueError("mip_rel_gap must be non-negative")


@dataclass(frozen=True, slots=True)
class MILPSolveOutcome:
    status: str  # OPTIMAL | FEASIBLE | INFEASIBLE | UNKNOWN
    makespan: int | None
    recovery_count: int | None
    solution: RecoverySolution | None = None
    violations: tuple[Any, ...] = ()
    wall_time_s: float = 0.0
    status_code: int | None = None
    solver_status_name: str = ""
    message: str = ""
    makespan_optimal: bool = False
    recovery_count_optimal: bool = False
    makespan_bound: float | None = None
    recovery_count_bound: float | None = None
    stage1_status: str = ""
    stage2_status: str = ""
    model_stats: dict[str, int] = field(default_factory=dict)
    solver: str = "scipy.optimize.milp/HiGHS"
    solver_version: str = SCIPY_VERSION

    @property
    def has_feasible(self) -> bool:
        return self.solution is not None and self.status in (
            "OPTIMAL", "FEASIBLE"
        )

    @property
    def is_optimal(self) -> bool:
        return self.status == "OPTIMAL"


@dataclass
class _LinearBuilder:
    names: list[str] = field(default_factory=list)
    objective: list[float] = field(default_factory=list)
    lower: list[float] = field(default_factory=list)
    upper: list[float] = field(default_factory=list)
    integrality: list[int] = field(default_factory=list)
    rows: list[dict[int, float]] = field(default_factory=list)
    row_lower: list[float] = field(default_factory=list)
    row_upper: list[float] = field(default_factory=list)

    def add_var(
        self,
        name: str,
        *,
        lower: float = 0.0,
        upper: float = 1.0,
        integer: bool = True,
    ) -> int:
        index = len(self.names)
        self.names.append(name)
        self.objective.append(0.0)
        self.lower.append(float(lower))
        self.upper.append(float(upper))
        self.integrality.append(1 if integer else 0)
        return index

    def add_row(
        self,
        coefficients: dict[int, float],
        *,
        lower: float = -math.inf,
        upper: float = math.inf,
    ) -> None:
        clean = {
            int(index): float(value)
            for index, value in coefficients.items()
            if abs(float(value)) > 1e-12
        }
        self.rows.append(clean)
        self.row_lower.append(float(lower))
        self.row_upper.append(float(upper))

    def matrix(self):
        if not self.rows:
            return coo_matrix((0, len(self.names))).tocsr()
        row_indices: list[int] = []
        col_indices: list[int] = []
        values: list[float] = []
        for row, coefficients in enumerate(self.rows):
            for col, value in coefficients.items():
                row_indices.append(row)
                col_indices.append(col)
                values.append(value)
        return coo_matrix(
            (values, (row_indices, col_indices)),
            shape=(len(self.rows), len(self.names)),
        ).tocsr()


@dataclass
class _BuiltModel:
    builder: _LinearBuilder
    route_vars: dict[tuple[int, str], int]
    assignment_vars: dict[tuple[int, str, int, int], int]
    start_vars: dict[tuple[int, str, int], int]
    qualification_vars: dict[tuple[str, int], int]
    cmax_var: int
    big_m: int
    horizon: int
    model_stats: dict[str, int]


def backend_available() -> bool:
    """Return whether the SciPy HiGHS MILP entry point is importable."""

    return callable(milp)


def _build_model(instance: RecoveryInstance, *, objective: str) -> _BuiltModel:
    if objective not in ("cmax", "recovery"):
        raise ValueError("objective must be 'cmax' or 'recovery'")

    # Every selected route can be serialized job-by-job using the maximum
    # operation duration, so this is a valid upper bound on all start/end
    # values.  Big-M is deliberately larger than H + the largest operation
    # duration, which is enough to relax every conditional row below.
    horizon = int(instance.horizon) + 1
    max_processing = max(
        (
            int(processing_time)
            for job in instance.jobs
            for route in job.routes
            for operation in route.operations
            for _machine, processing_time in operation.times
        ),
        default=1,
    )
    big_m = horizon + max_processing + 1
    builder = _LinearBuilder()

    route_vars: dict[tuple[int, str], int] = {}
    assignment_vars: dict[tuple[int, str, int, int], int] = {}
    start_vars: dict[tuple[int, str, int], int] = {}
    qualification_vars: dict[tuple[str, int], int] = {}

    for category_id, machine_id in instance.recovery_pairs:
        qualification_vars[(category_id, int(machine_id))] = builder.add_var(
            f"q_{category_id}_m{machine_id}", lower=0, upper=1
        )

    for job in instance.jobs:
        for route in job.routes:
            route_vars[(job.job_id, route.route_id)] = builder.add_var(
                f"y_j{job.job_id}_{route.route_id}", lower=0, upper=1
            )
        builder.add_row(
            {
                route_vars[(job.job_id, route.route_id)]: 1.0
                for route in job.routes
            },
            lower=1.0,
            upper=1.0,
        )

    # Create starts and assignments.  Invalid (neither current nor
    # recoverable) machine options remain explicit but are fixed to zero,
    # mirroring the CP-SAT model's x==0 gating.
    recovery_users: dict[tuple[str, int], list[int]] = {
        pair: [] for pair in instance.recovery_pairs
    }
    machine_options: dict[int, list[tuple[tuple[int, str, int], int, int]]] = {
        machine.machine_id: [] for machine in instance.machines
    }
    duration_terms: dict[tuple[int, str, int], dict[int, int]] = {}

    for job in instance.jobs:
        for route in job.routes:
            route_var = route_vars[(job.job_id, route.route_id)]
            for operation in route.operations:
                op_key = (job.job_id, route.route_id, operation.index)
                start_vars[op_key] = builder.add_var(
                    f"s_j{job.job_id}_{route.route_id}_o{operation.index}",
                    lower=0,
                    upper=horizon,
                )
                terms: dict[int, int] = {}
                for machine_id, processing_time in operation.times:
                    pair = (operation.category_id, int(machine_id))
                    usable = (
                        instance.is_currently_qualified(*pair)
                        or instance.is_recoverable(*pair)
                    )
                    assignment_index = builder.add_var(
                        f"x_j{job.job_id}_{route.route_id}_"
                        f"o{operation.index}_m{machine_id}",
                        lower=0,
                        upper=1 if usable else 0,
                    )
                    assignment_vars[
                        (job.job_id, route.route_id, operation.index, int(machine_id))
                    ] = assignment_index
                    terms[assignment_index] = int(processing_time)
                    if usable:
                        machine_options[int(machine_id)].append(
                            (op_key, assignment_index, int(processing_time))
                        )
                    if instance.is_recoverable(*pair):
                        recovery_users.setdefault(pair, []).append(assignment_index)
                        q_index = qualification_vars[pair]
                        builder.add_row(
                            {assignment_index: 1.0, q_index: -1.0},
                            upper=0.0,
                        )
                duration_terms[op_key] = terms
                builder.add_row(
                    {**{index: 1.0 for index in terms}, route_var: -1.0},
                    lower=0.0,
                    upper=0.0,
                )

    # A recoverable qualification is active iff it is used by at least one
    # selected operation.  The <= direction avoids counting unused q values.
    for pair, q_index in qualification_vars.items():
        users = recovery_users.get(pair, [])
        if not users:
            builder.upper[q_index] = 0.0
            continue
        builder.add_row(
            {q_index: 1.0, **{index: -1.0 for index in users}},
            upper=0.0,
        )
    if qualification_vars:
        builder.add_row(
            {index: 1.0 for index in qualification_vars.values()},
            upper=float(instance.recovery_limit),
        )

    # Route-conditioned precedence constraints.
    for job in instance.jobs:
        for route in job.routes:
            route_var = route_vars[(job.job_id, route.route_id)]
            for before, after in route.precedence_pairs:
                before_key = (job.job_id, route.route_id, before)
                after_key = (job.job_id, route.route_id, after)
                coefficients: dict[int, float] = {
                    start_vars[before_key]: 1.0,
                    start_vars[after_key]: -1.0,
                    route_var: float(big_m),
                }
                for index, processing_time in duration_terms[before_key].items():
                    coefficients[index] = coefficients.get(index, 0.0) + float(
                        processing_time
                    )
                builder.add_row(coefficients, upper=float(big_m))

    cmax_var = builder.add_var("Cmax", lower=0, upper=horizon)
    for job in instance.jobs:
        for route in job.routes:
            route_var = route_vars[(job.job_id, route.route_id)]
            for operation in route.operations:
                op_key = (job.job_id, route.route_id, operation.index)
                coefficients: dict[int, float] = {
                    cmax_var: -1.0,
                    start_vars[op_key]: 1.0,
                    route_var: float(big_m),
                }
                for index, processing_time in duration_terms[op_key].items():
                    coefficients[index] = coefficients.get(index, 0.0) + float(
                        processing_time
                    )
                builder.add_row(coefficients, upper=float(big_m))

    # Pairwise disjunctive sequencing on each physical machine.  Each pair is
    # conditional on both assignment variables, so unselected OR branches do
    # not become mandatory operations.
    order_count = 0
    for machine_id, options in machine_options.items():
        for left, right in itertools.combinations(options, 2):
            left_key, left_x, left_p = left
            right_key, right_x, right_p = right
            left_s = start_vars[left_key]
            right_s = start_vars[right_key]
            order = builder.add_var(
                f"z_m{machine_id}_{order_count}", lower=0, upper=1
            )
            order_count += 1
            # z=0 => left before right; z=1 => right before left.
            builder.add_row(
                {
                    left_s: 1.0,
                    right_s: -1.0,
                    left_x: float(big_m),
                    right_x: float(big_m),
                    order: -float(big_m),
                },
                upper=float(2 * big_m - left_p),
            )
            builder.add_row(
                {
                    right_s: 1.0,
                    left_s: -1.0,
                    left_x: float(big_m),
                    right_x: float(big_m),
                    order: float(big_m),
                },
                upper=float(3 * big_m - right_p),
            )

    if objective == "cmax":
        builder.objective[cmax_var] = 1.0
    else:
        for index in qualification_vars.values():
            builder.objective[index] = 1.0

    return _BuiltModel(
        builder=builder,
        route_vars=route_vars,
        assignment_vars=assignment_vars,
        start_vars=start_vars,
        qualification_vars=qualification_vars,
        cmax_var=cmax_var,
        big_m=big_m,
        horizon=horizon,
        model_stats={
            "variables": len(builder.names),
            "constraints": len(builder.rows),
            "binary_or_integer_variables": sum(builder.integrality),
            "sequencing_variables": order_count,
        },
    )


def _run_once(
    model: _BuiltModel,
    config: MILPSolverConfig,
    time_limit_s: float | None,
):
    options: dict[str, Any] = {
        "presolve": bool(config.presolve),
        "disp": bool(config.disp),
    }
    if time_limit_s is not None:
        options["time_limit"] = max(0.01, float(time_limit_s))
    if config.mip_rel_gap is not None:
        options["mip_rel_gap"] = float(config.mip_rel_gap)
    return milp(
        c=np.asarray(model.builder.objective, dtype=float),
        integrality=np.asarray(model.builder.integrality, dtype=np.int8),
        bounds=Bounds(
            np.asarray(model.builder.lower, dtype=float),
            np.asarray(model.builder.upper, dtype=float),
        ),
        constraints=LinearConstraint(
            model.builder.matrix(),
            np.asarray(model.builder.row_lower, dtype=float),
            np.asarray(model.builder.row_upper, dtype=float),
        ),
        options=options,
    )


def _dual_bound(result: Any) -> float | None:
    value = getattr(result, "mip_dual_bound", None)
    try:
        return float(value) if value is not None and np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _public_status(status_code: int, has_solution: bool) -> str:
    """Map HiGHS/SciPy status codes without promoting unknown states.

    SciPy documents 0 as optimal, 1 as iteration/time limit, 2 as
    infeasible, 3 as unbounded and 4 as an unspecified solver error.  A
    time-limited incumbent is a valid FEASIBLE result; the latter two states
    remain UNKNOWN even when HiGHS exposes a partial vector.
    """

    if status_code == 0:
        return "OPTIMAL"
    if status_code == 1 and has_solution:
        return "FEASIBLE"
    if status_code == 2:
        return "INFEASIBLE"
    return "UNKNOWN"


def _extract_solution(
    instance: RecoveryInstance,
    model: _BuiltModel,
    vector: np.ndarray,
) -> RecoverySolution:
    route_of_job: dict[int, str] = {}
    assignment: dict[tuple[int, str, int], int] = {}
    starts: dict[tuple[int, str, int], int] = {}
    for job in instance.jobs:
        selected = [
            route.route_id
            for route in job.routes
            if vector[model.route_vars[(job.job_id, route.route_id)]] >= 0.5
        ]
        if len(selected) != 1:
            raise RuntimeError(f"J{job.job_id}: MILP selected routes={selected}")
        route_id = selected[0]
        route_of_job[job.job_id] = route_id
        route = job.route(route_id)
        for operation in route.operations:
            op_key = (job.job_id, route_id, operation.index)
            starts[op_key] = int(round(vector[model.start_vars[op_key]]))
            selected_machines = [
                machine_id
                for machine_id, _processing_time in operation.times
                if vector[
                    model.assignment_vars[
                        (job.job_id, route_id, operation.index, int(machine_id))
                    ]
                ]
                >= 0.5
            ]
            if len(selected_machines) != 1:
                raise RuntimeError(
                    f"{op_key}: MILP selected machines={selected_machines}"
                )
            assignment[op_key] = int(selected_machines[0])
    recovered = frozenset(
        pair
        for pair, index in model.qualification_vars.items()
        if vector[index] >= 0.5
    )
    ends = [
        starts[key]
        + instance.job(key[0]).route(key[1]).operation(key[2]).processing_time(
            assignment[key]
        )
        for key in assignment
    ]
    return RecoverySolution(
        route_of_job=route_of_job,
        recovered=recovered,
        assignment=assignment,
        starts=starts,
        reported_makespan=max(ends, default=0),
        reported_recovery_count=len(recovered),
        source="milp_highs",
    )


def _base_outcome(
    *,
    status: str,
    result: Any,
    solution: RecoverySolution | None,
    instance: RecoveryInstance,
    model: _BuiltModel,
    started: float,
    makespan_optimal: bool,
    recovery_count_optimal: bool,
    makespan_bound: float | None,
    recovery_count_bound: float | None,
    stage1_status: str,
    stage2_status: str,
) -> MILPSolveOutcome:
    violations = (
        validate_recovery_solution(instance, solution)
        if solution is not None else ()
    )
    if violations and status in ("OPTIMAL", "FEASIBLE"):
        status = "UNKNOWN"
    safe_solution = (
        solution
        if solution is not None and not violations and status in ("OPTIMAL", "FEASIBLE")
        else None
    )
    return MILPSolveOutcome(
        status=status,
        makespan=(safe_solution.reported_makespan if safe_solution is not None else None),
        recovery_count=(
            safe_solution.reported_recovery_count if safe_solution is not None else None
        ),
        solution=safe_solution,
        violations=tuple(violations),
        wall_time_s=time.perf_counter() - started,
        status_code=getattr(result, "status", None),
        solver_status_name=(
            f"SCIPY_STATUS_{getattr(result, 'status', 'NA')}"
        ),
        message=str(getattr(result, "message", "")),
        makespan_optimal=makespan_optimal,
        recovery_count_optimal=recovery_count_optimal,
        makespan_bound=makespan_bound,
        recovery_count_bound=recovery_count_bound,
        stage1_status=stage1_status,
        stage2_status=stage2_status,
        model_stats=model.model_stats,
    )


def solve_milp(
    instance: RecoveryInstance,
    config: MILPSolverConfig | None = None,
) -> MILPSolveOutcome:
    """Solve one canonical instance with independent SciPy/HiGHS MILP."""

    config = config or MILPSolverConfig()
    started = time.perf_counter()
    model = _build_model(instance, objective="cmax")
    # The formal protocol measures end-to-end wall time.  Model construction
    # can be material on the larger Kim instances, so pass only the remaining
    # budget to HiGHS instead of giving each solve stage the full limit.
    first_limit = None
    if config.time_limit_s is not None:
        first_limit = max(
            0.01,
            float(config.time_limit_s) - (time.perf_counter() - started),
        )
    first = _run_once(model, config, first_limit)
    first_status = int(getattr(first, "status", 4))
    first_name = f"SCIPY_STATUS_{first_status}"
    first_solution = None
    if getattr(first, "x", None) is not None:
        try:
            first_solution = _extract_solution(instance, model, np.asarray(first.x))
        except Exception:
            first_solution = None

    if first_status == 2:
        return _base_outcome(
            status="INFEASIBLE", result=first, solution=None,
            instance=instance, model=model, started=started,
            makespan_optimal=False, recovery_count_optimal=False,
            makespan_bound=_dual_bound(first), recovery_count_bound=None,
            stage1_status=first_name, stage2_status="",
        )
    if first_solution is None:
        return _base_outcome(
            status="UNKNOWN", result=first, solution=None,
            instance=instance, model=model, started=started,
            makespan_optimal=False, recovery_count_optimal=False,
            makespan_bound=_dual_bound(first), recovery_count_bound=None,
            stage1_status=first_name, stage2_status="",
        )
    if first_status != 0:
        public_status = _public_status(first_status, True)
        return _base_outcome(
            status=public_status, result=first, solution=first_solution,
            instance=instance, model=model, started=started,
            makespan_optimal=False, recovery_count_optimal=False,
            makespan_bound=_dual_bound(first), recovery_count_bound=None,
            stage1_status=first_name, stage2_status="",
        )

    # Stage 1 is proven.  Freeze Cmax and minimize the number of q variables.
    first_cmax = int(first_solution.reported_makespan)
    model.builder.add_row(
        {model.cmax_var: 1.0}, upper=float(first_cmax)
    )
    model.builder.objective = [0.0 for _ in model.builder.objective]
    for index in model.qualification_vars.values():
        model.builder.objective[index] = 1.0
    remaining = None
    if config.time_limit_s is not None:
        remaining = float(config.time_limit_s) - (time.perf_counter() - started)
        if remaining <= 0.01:
            return _base_outcome(
                status="FEASIBLE", result=first, solution=first_solution,
                instance=instance, model=model, started=started,
                makespan_optimal=True, recovery_count_optimal=False,
                makespan_bound=_dual_bound(first), recovery_count_bound=None,
                stage1_status=first_name, stage2_status="TIME_LIMIT",
            )
    second = _run_once(model, config, remaining)
    second_status = int(getattr(second, "status", 4))
    second_name = f"SCIPY_STATUS_{second_status}"
    second_solution = None
    if getattr(second, "x", None) is not None:
        try:
            second_solution = _extract_solution(
                instance, model, np.asarray(second.x)
            )
        except Exception:
            second_solution = None
    if second_solution is None:
        return _base_outcome(
            status="FEASIBLE", result=second, solution=first_solution,
            instance=instance, model=model, started=started,
            makespan_optimal=True, recovery_count_optimal=False,
            makespan_bound=_dual_bound(first),
            recovery_count_bound=_dual_bound(second),
            stage1_status=first_name, stage2_status=second_name,
        )
    return _base_outcome(
        status="OPTIMAL" if second_status == 0 else "FEASIBLE",
        result=second, solution=second_solution,
        instance=instance, model=model, started=started,
        makespan_optimal=True,
        recovery_count_optimal=(second_status == 0),
        makespan_bound=_dual_bound(first),
        recovery_count_bound=_dual_bound(second),
        stage1_status=first_name,
        stage2_status=second_name,
    )


__all__ = [
    "MILPSolverConfig",
    "MILPSolveOutcome",
    "SCIPY_VERSION",
    "backend_available",
    "solve_milp",
]
