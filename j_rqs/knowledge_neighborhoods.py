"""Knowledge-guided cross-job neighbourhood selection for single-round repair."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Mapping

from .decision_associations import (
    CriticalPathAnalysis, DecisionAssociations, MachineAssociation,
    _critical_path, _machine_associations,
)
from .recovery_model import RecoveryInstance, RecoverySolution


NEIGHBORHOOD_TYPES = (
    "random",
    "critical_path",
    "bottleneck_machine",
    "qualification_shared",
    "recovery_budget",
    "fusion",
)


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """Configurable association weights; defaults are not claimed optimal."""

    critical_path: float = 1.0
    bottleneck: float = 1.0
    qualification_sharing: float = 1.0
    recovery_budget: float = 1.0
    route_flexibility: float = 1.0


@dataclass(frozen=True, slots=True)
class JobAssociationScore:
    job_id: int
    critical_path: float
    bottleneck: float
    qualification_sharing: float
    recovery_budget: float
    route_flexibility: float
    fusion: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NeighborhoodSelection:
    neighborhood_type: str
    requested_size: int
    selected_jobs: tuple[int, ...]
    scores: tuple[JobAssociationScore, ...]
    reasons: tuple[str, ...]


def _operation_keys_for_job(
    instance: RecoveryInstance, solution: RecoverySolution, job_id: int
):
    route_id = solution.route_of_job[job_id]
    route = instance.job(job_id).route(route_id)
    return [(job_id, route_id, operation.index)
            for operation in route.operations]


def _association_scores(
    instance: RecoveryInstance,
    solution: RecoverySolution,
    associations: DecisionAssociations,
    weights: FusionWeights,
) -> list[JobAssociationScore]:
    machine_by_id = {row.machine_id: row for row in associations.machines}
    max_load = max((row.processing_load for row in associations.machines),
                   default=1)
    critical_jobs = set(associations.critical.critical_jobs)
    critical_counts: dict[int, int] = {}
    for key in associations.critical.critical_operations:
        critical_counts[key[0]] = critical_counts.get(key[0], 0) + 1

    active_usage: dict[int, int] = {}
    release_jobs: set[int] = set()
    for row in associations.budget.active_pair_usage:
        for job_id in row["jobs"]:
            active_usage[job_id] = active_usage.get(job_id, 0) + 1
    for jobs in associations.budget.potential_release_jobs.values():
        release_jobs.update(jobs)

    actual_shared_jobs: dict[int, int] = {}
    potential_shared_jobs: dict[int, int] = {}
    for row in associations.qualifications:
        if row.actual_shared:
            for job_id in row.actual_jobs:
                actual_shared_jobs[job_id] = actual_shared_jobs.get(job_id, 0) + 1
        if row.potential_shared:
            for job_id in row.potential_jobs:
                potential_shared_jobs[job_id] = (
                    potential_shared_jobs.get(job_id, 0) + 1
                )

    rows: list[JobAssociationScore] = []
    for job in instance.jobs:
        keys = _operation_keys_for_job(instance, solution, job.job_id)
        machine_ids = {int(solution.assignment[key]) for key in keys}
        best_machine = max(
            (
                0.5 * machine_by_id[mid].processing_load / max(1, max_load)
                + 0.5 * machine_by_id[mid].critical_load_share
                for mid in machine_ids
            ),
            default=0.0,
        )
        competition_neighbours = {
            other
            for mid in machine_ids
            for other in machine_by_id[mid].competing_jobs
            if other != job.job_id
        }
        critical = float(critical_counts.get(job.job_id, 0))
        if job.job_id in critical_jobs:
            critical += 1.0
        sharing = (
            2.0 * actual_shared_jobs.get(job.job_id, 0)
            + 1.0 * potential_shared_jobs.get(job.job_id, 0)
        )
        budget = (
            2.0 * active_usage.get(job.job_id, 0)
            + 2.0 * (1 if job.job_id in release_jobs else 0)
            + 0.5 * sum(
                1 for pair in associations.budget.available_not_recovered
                if job.job_id in next(
                    (set(row.potential_jobs)
                     for row in associations.qualifications
                     if (row.category_id, row.machine_id) == pair),
                    set(),
                )
            )
        )
        flexibility = (
            len(job.routes) - 1
            + len({
                int(machine_id)
                for route in job.routes
                for operation in route.operations
                for machine_id in operation.machines
            }) / 10.0
        )
        reasons = []
        if critical > 0:
            reasons.append(
                f"critical operations={critical_counts.get(job.job_id, 0)}"
            )
        if best_machine > 0:
            reasons.append(f"bottleneck association={best_machine:.3f}")
        if sharing > 0:
            reasons.append(f"qualification sharing={sharing:.1f}")
        if budget > 0:
            reasons.append(f"recovery-budget association={budget:.1f}")
        if competition_neighbours:
            reasons.append(
                f"resource competitors={len(competition_neighbours)}"
            )
        rows.append(JobAssociationScore(
            job_id=job.job_id,
            critical_path=critical,
            bottleneck=best_machine,
            qualification_sharing=sharing,
            recovery_budget=budget,
            route_flexibility=flexibility,
            fusion=0.0,
            reasons=tuple(reasons),
        ))

    def normalize(field: str) -> dict[int, float]:
        values = [getattr(row, field) for row in rows]
        largest = max(values, default=0.0)
        if largest <= 0:
            return {row.job_id: 0.0 for row in rows}
        return {row.job_id: getattr(row, field) / largest for row in rows}

    normalized = {
        field: normalize(field)
        for field in (
            "critical_path", "bottleneck", "qualification_sharing",
            "recovery_budget", "route_flexibility",
        )
    }
    weighted = []
    for row in rows:
        fusion = (
            weights.critical_path * normalized["critical_path"][row.job_id]
            + weights.bottleneck * normalized["bottleneck"][row.job_id]
            + weights.qualification_sharing
            * normalized["qualification_sharing"][row.job_id]
            + weights.recovery_budget
            * normalized["recovery_budget"][row.job_id]
            + weights.route_flexibility
            * normalized["route_flexibility"][row.job_id]
        )
        weighted.append(JobAssociationScore(
            job_id=row.job_id,
            critical_path=row.critical_path,
            bottleneck=row.bottleneck,
            qualification_sharing=row.qualification_sharing,
            recovery_budget=row.recovery_budget,
            route_flexibility=row.route_flexibility,
            fusion=round(fusion, 6),
            reasons=row.reasons,
        ))
    return weighted


@dataclass(frozen=True)
class _ScheduleView:
    critical: CriticalPathAnalysis
    machines: tuple[MachineAssociation, ...]


def _schedule_only(instance, solution):
    """Same two scheduling scores without qualification or fusion analysis."""
    critical = _critical_path(instance, solution)
    rows = _machine_associations(instance, solution, critical)
    peak = max(1, max(row.processing_load for row in rows))
    scores = []
    for job in instance.jobs:
        jid = job.job_id
        count = sum(key[0] == jid for key in critical.critical_operations)
        load = max((0.5 * row.processing_load / peak + 0.5 * row.critical_load_share
                    for row in rows if jid in row.competing_jobs), default=0.0)
        scores.append(JobAssociationScore(
            jid, float(count + (jid in critical.critical_jobs)), load,
            0.0, 0.0, 0.0, 0.0, (),
        ))
    return _ScheduleView(critical, rows), scores


def select_neighborhood(
    neighborhood_type: str,
    instance: RecoveryInstance,
    solution: RecoverySolution,
    associations: DecisionAssociations | None,
    size: int,
    seed: int = 0,
    weights: FusionWeights | None = None,
) -> NeighborhoodSelection:
    if neighborhood_type not in NEIGHBORHOOD_TYPES:
        raise ValueError(
            f"unknown neighbourhood {neighborhood_type!r}; "
            f"known={NEIGHBORHOOD_TYPES}"
        )
    n = instance.num_jobs
    size = max(1, min(int(size), n))
    rng = random.Random(seed)
    schedule_only = associations is None
    if schedule_only and neighborhood_type == "random":
        selected = tuple(sorted(rng.sample(
            [job.job_id for job in instance.jobs], size
        )))
        return NeighborhoodSelection(
            neighborhood_type, size, selected, tuple(),
            (f"uniform random sample of {size} jobs (knowledge analysis skipped)",),
        )
    if schedule_only:
        if neighborhood_type not in ("critical_path", "bottleneck_machine"):
            raise ValueError("this operator requires knowledge associations")
        associations, scores = _schedule_only(instance, solution)
    else:
        weights = weights or FusionWeights()
        scores = _association_scores(instance, solution, associations, weights)
    score_by_id = {row.job_id: row for row in scores}

    if neighborhood_type == "random":
        selected = tuple(sorted(rng.sample(
            [job.job_id for job in instance.jobs], size
        )))
        return NeighborhoodSelection(
            neighborhood_type, size, selected, tuple(scores),
            (f"uniform random sample of {size} jobs",),
        )

    def ranked(field: str) -> list[int]:
        return [
            row.job_id for row in sorted(
                scores,
                key=lambda row: (-getattr(row, field), row.job_id),
            )
        ]

    selected: list[int] = []
    reasons: list[str] = []

    def add(job_id: int, reason: str) -> None:
        if job_id not in selected and len(selected) < size:
            selected.append(job_id)
            reasons.append(f"J{job_id}: {reason}")

    if neighborhood_type == "critical_path":
        for job_id in sorted(
            associations.critical.critical_jobs,
            key=lambda jid: (-score_by_id[jid].critical_path, jid),
        ):
            add(job_id, "on critical path")
        critical_machines = set(associations.critical.critical_machines)
        competitors = {
            job_id
            for row in associations.machines
            if row.machine_id in critical_machines
            for job_id in row.competing_jobs
        }
        for job_id in sorted(
            competitors,
            key=lambda jid: (-score_by_id[jid].bottleneck,
                             -score_by_id[jid].critical_path, jid),
        ):
            add(job_id, "competes on a critical-path machine")
        for job_id in ranked("critical_path"):
            add(job_id, "highest remaining criticality score")
    elif neighborhood_type == "bottleneck_machine":
        machine_score = {
            row.machine_id: (
                0.5 * row.processing_load
                / max(1, max(m.processing_load for m in associations.machines))
                + 0.5 * row.critical_load_share
            )
            for row in associations.machines
        }
        for machine_id in sorted(machine_score,
                                 key=lambda mid: (-machine_score[mid], mid)):
            row = next(row for row in associations.machines
                       if row.machine_id == machine_id)
            for job_id in sorted(
                row.competing_jobs,
                key=lambda jid: (-score_by_id[jid].bottleneck,
                                 -score_by_id[jid].critical_path, jid),
            ):
                add(job_id, f"competes on bottleneck machine M{machine_id}")
    elif neighborhood_type == "qualification_shared":
        def share_priority(row) -> tuple:
            if row.is_recovered and row.actual_shared:
                return (0, row.category_id, row.machine_id)
            if row.h and row.potential_shared:
                return (1, row.category_id, row.machine_id)
            if row.actual_shared:
                return (2, row.category_id, row.machine_id)
            return (3, row.category_id, row.machine_id)

        shared_rows = sorted(
            associations.qualifications,
            key=share_priority,
        )
        for row in shared_rows:
            if not (row.actual_shared or row.potential_shared):
                continue
            candidates = row.actual_jobs if row.actual_shared else row.potential_jobs
            for job_id in sorted(
                candidates,
                key=lambda jid: (-score_by_id[jid].qualification_sharing,
                                 -score_by_id[jid].critical_path, jid),
            ):
                add(
                    job_id,
                    f"shares {'recovered' if row.is_recovered else 'potential' if row.h else 'current'} "
                    f"qualification {row.category_id}@M{row.machine_id}",
                )
    elif neighborhood_type == "recovery_budget":
        for job_id in sorted(
            active_usage_jobs(associations),
            key=lambda jid: (-score_by_id[jid].recovery_budget,
                             -score_by_id[jid].critical_path, jid),
        ):
            add(job_id, "uses a recovered qualification")
        for job_id in ranked("recovery_budget"):
            add(job_id, "recovery-budget association")
    else:  # fusion
        for job_id in ranked("fusion"):
            add(job_id, "highest weighted multi-association score")

    if schedule_only:
        if len(selected) < size:
            for job_id in ranked("critical_path"):
                add(job_id, "fill by scheduling criticality")
    else:
        for job_id in ranked("fusion"):
            add(job_id, "fill by multi-association score")
    return NeighborhoodSelection(
        neighborhood_type=neighborhood_type,
        requested_size=size,
        selected_jobs=tuple(sorted(selected)),
        scores=tuple(scores),
        reasons=tuple(reasons),
    )


def active_usage_jobs(associations: DecisionAssociations) -> set[int]:
    return {
        job_id
        for row in associations.budget.active_pair_usage
        for job_id in row["jobs"]
    }
