"""Independent feasibility checker for the qualification-recovery model.

The checker is implemented from the semantic definition only; it does not
import the CP-SAT model or any extraction helpers.
"""

from __future__ import annotations

from .recovery_model import (
    OperationKey,
    RecoveryInstance,
    RecoverySolution,
    RecoveryViolation,
    format_operation_key,
)


def recompute_recovery_metrics(
    instance: RecoveryInstance, solution: RecoverySolution
) -> tuple[int, int, set[tuple[str, int]]]:
    """Return (makespan, recovery count, actually used recovered pairs)."""
    ends: list[int] = []
    used_recovered: set[tuple[str, int]] = set()
    for key, machine_id in solution.assignment.items():
        job_id, route_id, index = key
        operation = instance.job(job_id).route(route_id).operations[index - 1]
        start = int(solution.starts[key])
        ends.append(start + operation.processing_time(int(machine_id)))
        if (not instance.is_currently_qualified(
                operation.category_id, int(machine_id))
                and instance.is_recoverable(operation.category_id, int(machine_id))):
            used_recovered.add((operation.category_id, int(machine_id)))
    return (max(ends) if ends else 0, len(solution.recovered), used_recovered)


def validate_recovery_solution(
    instance: RecoveryInstance, solution: RecoverySolution
) -> tuple[RecoveryViolation, ...]:
    issues: list[RecoveryViolation] = []

    def add(code: str, detail: str) -> None:
        issues.append(RecoveryViolation(code, detail))

    expected_jobs = set(range(1, instance.num_jobs + 1))
    if set(solution.route_of_job.keys()) != expected_jobs:
        add(
            "ROUTE_SELECTION_INCOMPLETE",
            f"route keys {sorted(solution.route_of_job)} != jobs "
            f"{sorted(expected_jobs)}",
        )
        return tuple(issues)

    executed: set[OperationKey] = set()
    unknown_route = False
    for job in instance.jobs:
        route_id = solution.route_of_job[job.job_id]
        if route_id not in job.route_ids:
            add(
                "ROUTE_UNKNOWN",
                f"J{job.job_id}: route {route_id} is not in {list(job.route_ids)}",
            )
            unknown_route = True
            continue
        route = job.route(route_id)
        for operation in route.operations:
            executed.add((job.job_id, route_id, operation.index))

    assigned = set(solution.assignment.keys())
    missing = executed - assigned
    extra = assigned - executed
    if missing:
        add(
            "EXECUTED_OPERATION_MISSING",
            "selected operations without assignment: "
            + ", ".join(sorted(format_operation_key(*key) for key in missing)[:8]),
        )
    if extra:
        add(
            "UNSELECTED_OPERATION_ASSIGNED",
            "assignments outside the selected routes: "
            + ", ".join(sorted(format_operation_key(*key) for key in extra)[:8]),
        )

    # Recovery legality and count do not require the timing fields.
    for category_id, machine_id in sorted(solution.recovered):
        if category_id not in {category.category_id
                               for category in instance.categories}:
            add(
                "RECOVERY_UNKNOWN_CATEGORY",
                f"recovery references unknown category {category_id}",
            )
            continue
        if int(machine_id) not in {machine.machine_id for machine in instance.machines}:
            add(
                "RECOVERY_UNKNOWN_MACHINE",
                f"recovery references unknown machine M{machine_id}",
            )
            continue
        if not instance.has_basic_capability(int(machine_id), category_id):
            add(
                "RECOVERY_BASIC_CAPABILITY_MISSING",
                f"({category_id}, M{machine_id}) recovery without basic capability",
            )
        if instance.is_currently_qualified(category_id, int(machine_id)):
            add(
                "RECOVERY_REDUNDANT",
                f"({category_id}, M{machine_id}) is already currently qualified",
            )
        elif not instance.is_recoverable(category_id, int(machine_id)):
            add(
                "RECOVERY_NOT_ALLOWED",
                f"({category_id}, M{machine_id}) is not marked recoverable",
            )
    if len(solution.recovered) > instance.recovery_limit:
        add(
            "RECOVERY_LIMIT_EXCEEDED",
            f"{len(solution.recovered)} recoveries > B={instance.recovery_limit}",
        )
    if (solution.reported_recovery_count is not None
            and int(solution.reported_recovery_count) != len(solution.recovered)):
        add(
            "REPORTED_RECOVERY_COUNT_MISMATCH",
            f"reported {solution.reported_recovery_count}, actual "
            f"{len(solution.recovered)}",
        )

    if unknown_route or missing or extra:
        return tuple(issues)

    end_at: dict[OperationKey, int] = {}
    used_recovered: set[tuple[str, int]] = set()
    for key in sorted(solution.assignment):
        job_id, route_id, index = key
        route = instance.job(job_id).route(route_id)
        operation = route.operations[index - 1]
        machine_id = int(solution.assignment[key])
        if machine_id not in operation.machines:
            add(
                "MACHINE_NOT_AN_OPTION",
                f"{format_operation_key(*key)}: M{machine_id} not in "
                f"{list(operation.machines)}",
            )
            continue
        if not instance.has_basic_capability(machine_id, operation.category_id):
            add(
                "MACHINE_BASIC_CAPABILITY_MISSING",
                f"{format_operation_key(*key)}: M{machine_id} lacks basic capability "
                f"for {operation.category_id}",
            )
            continue
        if instance.is_currently_qualified(operation.category_id, machine_id):
            if (operation.category_id, machine_id) in solution.recovered:
                add(
                    "RECOVERY_REDUNDANT",
                    f"{format_operation_key(*key)}: M{machine_id} is already "
                    "currently qualified",
                )
        elif instance.is_recoverable(operation.category_id, machine_id):
            used_recovered.add((operation.category_id, machine_id))
            if (operation.category_id, machine_id) not in solution.recovered:
                add(
                    "REQUIRED_RECOVERY_NOT_SELECTED",
                    f"{format_operation_key(*key)}: M{machine_id} requires recovery "
                    f"of {operation.category_id}",
                )
        else:
            add(
                "MACHINE_NOT_AUTHORIZED",
                f"{format_operation_key(*key)}: M{machine_id} is neither currently "
                f"qualified nor recoverable for {operation.category_id}",
            )

        if key not in solution.starts:
            add(
                "MISSING_START_TIME",
                f"{format_operation_key(*key)} has no start time",
            )
            continue
        start = int(solution.starts[key])
        if start < 0:
            add(
                "NEGATIVE_START",
                f"{format_operation_key(*key)} starts at {start}",
            )
        end_at[key] = start + operation.processing_time(machine_id)

    for (category_id, machine_id) in sorted(solution.recovered):
        if (category_id, machine_id) not in used_recovered:
            add(
                "RECOVERY_UNUSED",
                f"recovered ({category_id}, M{machine_id}) is not used by any operation",
            )
    if len(end_at) != len(solution.assignment):
        return tuple(issues)

    for job in instance.jobs:
        route_id = solution.route_of_job[job.job_id]
        route = job.route(route_id)
        for before, after in route.precedence_pairs:
            prev_key = (job.job_id, route_id, before)
            cur_key = (job.job_id, route_id, after)
            if end_at[prev_key] > int(solution.starts[cur_key]):
                add(
                    "PRECEDENCE_VIOLATED",
                    f"J{job.job_id}: {format_operation_key(*prev_key)} ends at "
                    f"{end_at[prev_key]} but {format_operation_key(*cur_key)} starts "
                    f"at {solution.starts[cur_key]}",
                )

    # A physical workpiece cannot be processed by two operations at once,
    # independently of whether the route DAG orders those operations.
    by_job: dict[int, list[tuple[int, int, OperationKey, int]]] = {}
    for key, machine_id in solution.assignment.items():
        job_id, _, _ = key
        by_job.setdefault(job_id, []).append(
            (int(solution.starts[key]), end_at[key], key, int(machine_id))
        )
    for job_id, intervals in sorted(by_job.items()):
        ordered = sorted(intervals)
        for left, right in zip(ordered, ordered[1:]):
            if left[1] > right[0]:
                add(
                    "JOB_OPERATION_OVERLAP",
                    f"job_id={job_id}, route_id={left[2][1]}, "
                    f"O{left[2][2]}/M{left[3]} [{left[0]},{left[1]}) and "
                    f"O{right[2][2]}/M{right[3]} "
                    f"[{right[0]},{right[1]}) overlap",
                )

    by_machine: dict[int, list[tuple[int, int, OperationKey]]] = {}
    for key, machine_id in solution.assignment.items():
        by_machine.setdefault(int(machine_id), []).append(
            (int(solution.starts[key]), end_at[key], key)
        )
    for machine_id, intervals in sorted(by_machine.items()):
        ordered = sorted(intervals)
        for left, right in zip(ordered, ordered[1:]):
            if left[1] > right[0]:
                add(
                    "MACHINE_OVERLAP",
                    f"M{machine_id}: {format_operation_key(*left[2])} "
                    f"[{left[0]},{left[1]}) overlaps "
                    f"{format_operation_key(*right[2])} [{right[0]},{right[1]})",
                )

    makespan = max(end_at.values()) if end_at else 0
    if (solution.reported_makespan is not None
            and int(solution.reported_makespan) != makespan):
        add(
            "REPORTED_MAKESPAN_MISMATCH",
            f"reported {solution.reported_makespan}, actual {makespan}",
        )
    return tuple(issues)
