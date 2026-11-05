"""Single-neighbourhood CP-SAT repair around an incumbent schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_solver import (
    RecoveryScenario,
    RecoverySolverConfig,
    RecoverySolveOutcome,
    solve_recovery_instance,
)
from .recovery_validation import validate_recovery_solution


@dataclass(frozen=True, slots=True)
class LocalRepairResult:
    selected_jobs: tuple[int, ...]
    previous_solution: RecoverySolution
    solution: RecoverySolution
    accepted: bool
    fell_back: bool
    outcome: RecoverySolveOutcome
    previous_makespan: int
    new_makespan: int
    previous_recovery_count: int
    new_recovery_count: int
    released_decision_counts: dict
    validation_issues: tuple[str, ...]
    notes: tuple[str, ...] = ()
    repair_scope_mode: str = "global_resequence"
    scope_fallback: bool = False
    scope_fallback_reason: str = ""
    released_qualification_pairs: tuple[tuple[str, int], ...] = ()
    fixed_qualification_pairs: tuple[tuple[str, int], ...] = ()
    actual_decision_changes: Mapping[str, int] | None = None

    def to_dict(self) -> dict:
        return {
            "selected_jobs": list(self.selected_jobs),
            "accepted": self.accepted,
            "fell_back": self.fell_back,
            "repair_status": self.outcome.status,
            "makespan_before": self.previous_makespan,
            "makespan_after": self.new_makespan,
            "makespan_delta": self.new_makespan - self.previous_makespan,
            "recovery_count_before": self.previous_recovery_count,
            "recovery_count_after": self.new_recovery_count,
            "recovery_count_delta": (
                self.new_recovery_count - self.previous_recovery_count
            ),
            "released_decision_counts": self.released_decision_counts,
            "validation_issues": list(self.validation_issues),
            "notes": list(self.notes),
            "repair_scope_mode": self.repair_scope_mode,
            "scope_fallback": self.scope_fallback,
            "scope_fallback_reason": self.scope_fallback_reason,
            "released_qualification_pairs": [
                list(pair) for pair in self.released_qualification_pairs
            ],
            "fixed_qualification_pairs": [
                list(pair) for pair in self.fixed_qualification_pairs
            ],
            "actual_decision_changes": dict(self.actual_decision_changes or {}),
        }


@dataclass(frozen=True, slots=True)
class NeighborhoodCandidate:
    selected_jobs: tuple[int, ...]
    candidate: RecoverySolution | None
    outcome: RecoverySolveOutcome
    validation_issues: tuple[str, ...] = ()
    pinned_decisions_ok: bool = True
    notes: tuple[str, ...] = ()
    repair_scope_mode: str = "global_resequence"
    scope_fallback: bool = False
    scope_fallback_reason: str = ""
    released_qualification_pairs: tuple[tuple[str, int], ...] = ()
    fixed_qualification_pairs: tuple[tuple[str, int], ...] = ()
    actual_decision_changes: Mapping[str, int] | None = None

    @property
    def feasible(self) -> bool:
        return (self.candidate is not None
                and not self.validation_issues
                and self.pinned_decisions_ok)


def _released_decision_counts(
    instance: RecoveryInstance,
    job_ids: tuple[int, ...],
    released_qualification_pairs: tuple[tuple[str, int], ...] | None = None,
) -> dict:
    route_vars = 0
    assignment_vars = 0
    start_vars = 0
    operation_count = 0
    for job_id in job_ids:
        job = instance.job(job_id)
        route_vars += len(job.routes)
        for route in job.routes:
            for operation in route.operations:
                operation_count += 1
                assignment_vars += len(operation.machines)
                start_vars += 1
    return {
        "jobs": len(job_ids),
        "route_choice_variables": route_vars,
        "operation_occurrences": operation_count,
        "assignment_variables": assignment_vars,
        "start_time_variables": start_vars,
        "global_recovery_variables": len(instance.recovery_pairs),
        "released_qualification_variables": (
            len(instance.recovery_pairs)
            if released_qualification_pairs is None
            else len(released_qualification_pairs)
        ),
        "fixed_qualification_variables": (
            0
            if released_qualification_pairs is None
            else max(0, len(instance.recovery_pairs)
                    - len(released_qualification_pairs))
        ),
    }


def released_decision_counts(
    instance: RecoveryInstance,
    job_ids: tuple[int, ...],
    released_qualification_pairs: tuple[tuple[str, int], ...] | None = None,
) -> dict:
    return _released_decision_counts(
        instance, job_ids, released_qualification_pairs
    )


def _lex_key(solution: RecoverySolution) -> tuple[int, int]:
    if solution.reported_makespan is None or solution.reported_recovery_count is None:
        raise ValueError("solution must report makespan and recovery count")
    return (int(solution.reported_makespan),
            int(solution.reported_recovery_count))


def _recoverable_pairs_used_by(
    instance: RecoveryInstance,
    solution: RecoverySolution,
    excluded_jobs: set[int] | None = None,
) -> set[tuple[str, int]]:
    """Return recoverable qualifications used by incumbent route decisions."""
    excluded_jobs = excluded_jobs or set()
    used: set[tuple[str, int]] = set()
    for job in instance.jobs:
        if job.job_id in excluded_jobs:
            continue
        route_id = solution.route_of_job.get(job.job_id)
        if route_id not in job.route_ids:
            continue
        route = job.route(route_id)
        for operation in route.operations:
            key = (job.job_id, route_id, operation.index)
            machine_id = solution.assignment.get(key)
            if machine_id is None:
                continue
            pair = (operation.category_id, int(machine_id))
            if instance.is_recoverable(*pair):
                used.add(pair)
    return used


def _build_knowledge_scope(
    instance: RecoveryInstance,
    incumbent: RecoverySolution,
    job_ids: tuple[int, ...],
) -> tuple[
    tuple[tuple[str, int], ...],
    dict[tuple[str, int], int],
    str,
]:
    """Build a safe qualification closure for a selected-job neighbourhood."""
    valid_pairs = set(instance.recovery_pairs)
    unknown_recovered = set(incumbent.recovered) - valid_pairs
    if unknown_recovered:
        return (), {}, (
            "incumbent has unknown recovered pairs: "
            f"{sorted(unknown_recovered)}"
        )

    selected = set(job_ids)
    candidate_pairs: set[tuple[str, int]] = set()
    for job_id in job_ids:
        job = instance.job(job_id)
        for route in job.routes:
            for operation in route.operations:
                for machine_id in operation.machines:
                    pair = (operation.category_id, int(machine_id))
                    if pair in valid_pairs:
                        candidate_pairs.add(pair)

    unselected_used = _recoverable_pairs_used_by(
        instance, incumbent, excluded_jobs=selected
    )
    # A pinned unselected assignment must keep its qualification active.
    released = candidate_pairs - unselected_used
    fixed: dict[tuple[str, int], int] = {
        pair: 1 for pair in sorted(unselected_used)
    }
    for pair in sorted(valid_pairs - released - set(fixed)):
        fixed[pair] = int(pair in incumbent.recovered)

    incumbent_used = _recoverable_pairs_used_by(instance, incumbent)
    missing_q = incumbent_used - set(incumbent.recovered)
    if missing_q:
        return (), {}, (
            "incumbent assignment uses unrecovered pairs: "
            f"{sorted(missing_q)}"
        )
    return tuple(sorted(released)), fixed, ""


def _decision_changes(
    before: RecoverySolution,
    after: RecoverySolution | None,
    selected_jobs: tuple[int, ...],
) -> dict[str, int]:
    if after is None:
        return {
            "route_changes": 0,
            "assignment_changes": 0,
            "start_changes": 0,
            "recovery_changes": 0,
            "unselected_route_changes": 0,
            "unselected_assignment_changes": 0,
            "unselected_start_changes": 0,
        }
    selected = set(selected_jobs)
    route_diff = {
        job_id for job_id in set(before.route_of_job) | set(after.route_of_job)
        if before.route_of_job.get(job_id) != after.route_of_job.get(job_id)
    }
    assignment_diff = {
        key for key in set(before.assignment) | set(after.assignment)
        if before.assignment.get(key) != after.assignment.get(key)
    }
    start_diff = {
        key for key in set(before.starts) | set(after.starts)
        if before.starts.get(key) != after.starts.get(key)
    }
    return {
        "route_changes": len(route_diff),
        "assignment_changes": len(assignment_diff),
        "start_changes": len(start_diff),
        "recovery_changes": len(set(before.recovered) ^ set(after.recovered)),
        "unselected_route_changes": len(route_diff - selected),
        "unselected_assignment_changes": sum(
            1 for key in assignment_diff if key[0] not in selected
        ),
        "unselected_start_changes": sum(
            1 for key in start_diff if key[0] not in selected
        ),
    }


def generate_neighborhood_candidate(
    instance: RecoveryInstance,
    incumbent: RecoverySolution,
    selected_jobs: list[int] | tuple[int, ...],
    config: RecoverySolverConfig | None = None,
    *,
    local_timing_mode: str = "global_resequence",
    repair_scope_mode: str = "global_resequence",
    mask: Mapping | None = None,
    mask_audit: dict | None = None,
) -> NeighborhoodCandidate:
    if local_timing_mode not in ("global_resequence", "strict_local"):
        raise ValueError(
            "local_timing_mode must be 'global_resequence' or 'strict_local'"
        )
    if repair_scope_mode not in (
        "global_resequence", "knowledge_scoped_repair"
    ):
        raise ValueError(
            "repair_scope_mode must be 'global_resequence' or "
            "'knowledge_scoped_repair'"
        )
    job_ids = tuple(sorted({int(job_id) for job_id in selected_jobs}))
    for job_id in job_ids:
        instance.job(job_id)
    config = config or RecoverySolverConfig()
    scope_fallback = False
    scope_fallback_reason = ""
    released_pairs: tuple[tuple[str, int], ...] = ()
    fixed_pairs: tuple[tuple[str, int], ...] = ()
    fixed_recovery: dict[tuple[str, int], int] | None = None
    if mask is not None and local_timing_mode != "global_resequence":
        raise ValueError("masked repair requires global_resequence")
    if mask is not None:
        incumbent_issues = validate_recovery_solution(instance, incumbent)
        if incumbent_issues:
            raise ValueError(f"invalid masked incumbent: {incumbent_issues}")
        released_pairs = tuple(sorted(tuple(row["model_key"]) for row in mask["released_q"]))
        fixed_pairs = tuple(sorted(tuple(row["model_key"]) for row in mask["fixed_other_q"]))
    elif repair_scope_mode == "knowledge_scoped_repair":
        incumbent_issues = validate_recovery_solution(instance, incumbent)
        if incumbent_issues:
            scope_fallback_reason = (
                "invalid incumbent: "
                + "; ".join(
                    f"{issue.code}: {issue.detail}"
                    for issue in incumbent_issues
                )
            )
        else:
            released_pairs, fixed_recovery, scope_fallback_reason = (
                _build_knowledge_scope(instance, incumbent, job_ids)
            )
        if scope_fallback_reason:
            scope_fallback = True
            released_pairs = ()
            fixed_recovery = None
        else:
            fixed_pairs = tuple(sorted(fixed_recovery or {}))
    scenario = RecoveryScenario(
        released_jobs=frozenset(job_ids),
        incumbent_routes=dict(incumbent.route_of_job),
        incumbent_assignment=dict(incumbent.assignment),
        fixed_starts=(
            dict(incumbent.starts)
            if local_timing_mode == "strict_local" else None
        ),
        fixed_recovery=fixed_recovery,
        hint_solution=incumbent,
    )
    if mask is not None:
        # Exact mask replaces all selected-job closure/scenario pinning.
        scenario = RecoveryScenario(hint_solution=incumbent)
        outcome = solve_recovery_instance(instance, config, scenario, mask=mask, mask_audit=mask_audit)
    else:
        outcome = solve_recovery_instance(instance, config, scenario)
    raw_candidate = outcome.solution
    candidate = raw_candidate
    issues: list[str] = []
    notes: list[str] = []
    pinned_ok = True
    if candidate is None:
        notes.append("repair returned no feasible solution; incumbent retained")
    else:
        issues = [
            f"{issue.code}: {issue.detail}"
            for issue in validate_recovery_solution(instance, candidate)
        ]
        if issues:
            notes.append("independent validator rejected repair; incumbent retained")
            candidate = None
        else:
            for job in instance.jobs:
                if job.job_id in job_ids:
                    continue
                if (candidate.route_of_job[job.job_id]
                        != incumbent.route_of_job[job.job_id]):
                    pinned_ok = False
                    notes.append(f"J{job.job_id}: non-released route changed")
                    break
                route_id = incumbent.route_of_job[job.job_id]
                route = job.route(route_id)
                for operation in route.operations:
                    key = (job.job_id, route_id, operation.index)
                    if candidate.assignment[key] != incumbent.assignment[key]:
                        pinned_ok = False
                        notes.append(
                            f"{key}: non-released machine assignment changed"
                        )
                        break
                if not pinned_ok:
                    break
            if not pinned_ok:
                notes.append("non-released decision changed; candidate rejected")
                candidate = None
    if scope_fallback:
        notes.append(
            "knowledge-scoped repair fell back explicitly to legacy global repair"
        )
    changes = _decision_changes(incumbent, raw_candidate, job_ids)
    return NeighborhoodCandidate(
        selected_jobs=job_ids,
        candidate=candidate,
        outcome=outcome,
        validation_issues=tuple(issues),
        pinned_decisions_ok=pinned_ok,
        notes=tuple(notes),
        repair_scope_mode=repair_scope_mode,
        scope_fallback=scope_fallback,
        scope_fallback_reason=scope_fallback_reason,
        released_qualification_pairs=released_pairs,
        fixed_qualification_pairs=fixed_pairs,
        actual_decision_changes=changes,
    )


def repair_neighborhood(
    instance: RecoveryInstance,
    incumbent: RecoverySolution,
    selected_jobs: list[int] | tuple[int, ...],
    config: RecoverySolverConfig | None = None,
    *,
    local_timing_mode: str = "global_resequence",
    repair_scope_mode: str = "global_resequence",
) -> LocalRepairResult:
    previous_key = _lex_key(incumbent)
    generated = generate_neighborhood_candidate(
        instance, incumbent, selected_jobs, config,
        local_timing_mode=local_timing_mode,
        repair_scope_mode=repair_scope_mode,
    )
    candidate = generated.candidate
    notes = list(generated.notes)
    if not generated.feasible:
        candidate = incumbent
        fell_back = True
        accepted = False
    elif _lex_key(candidate) < previous_key:
        accepted = True
        fell_back = False
    else:
        notes.append("repair did not improve the incumbent")
        candidate = incumbent
        fell_back = True
        accepted = False
    new_key = _lex_key(candidate)
    return LocalRepairResult(
        selected_jobs=generated.selected_jobs,
        previous_solution=incumbent,
        solution=candidate,
        accepted=accepted,
        fell_back=fell_back,
        outcome=generated.outcome,
        previous_makespan=previous_key[0],
        new_makespan=new_key[0],
        previous_recovery_count=previous_key[1],
        new_recovery_count=new_key[1],
        released_decision_counts=_released_decision_counts(
            instance,
            generated.selected_jobs,
            generated.released_qualification_pairs
            if generated.repair_scope_mode == "knowledge_scoped_repair"
            and not generated.scope_fallback else None,
        ),
        validation_issues=generated.validation_issues,
        notes=tuple(notes),
        repair_scope_mode=generated.repair_scope_mode,
        scope_fallback=generated.scope_fallback,
        scope_fallback_reason=generated.scope_fallback_reason,
        released_qualification_pairs=generated.released_qualification_pairs,
        fixed_qualification_pairs=generated.fixed_qualification_pairs,
        actual_decision_changes=generated.actual_decision_changes,
    )
