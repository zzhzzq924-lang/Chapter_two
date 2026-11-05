"""Cross-job qualification-sharing metrics and a controlled structure pair."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Mapping

from .recovery_model import (
    OperationKey,
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
    RecoverySolution,
)


@dataclass(frozen=True, slots=True)
class QualificationUse:
    category_id: str
    machine_id: int
    operations: tuple[OperationKey, ...]
    job_ids: tuple[int, ...]

    @property
    def operation_count(self) -> int:
        return len(self.operations)

    @property
    def job_count(self) -> int:
        return len(self.job_ids)

    @property
    def shared_across_jobs(self) -> bool:
        return self.job_count >= 2


@dataclass(frozen=True, slots=True)
class SharingMetrics:
    makespan: int
    recovery_count: int
    budget: int
    activated_usage: tuple[QualificationUse, ...]
    recovered_operations: int
    average_operations_per_activation: float
    average_jobs_per_activation: float
    multi_job_activation_count: int
    budget_utilization: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "makespan": self.makespan,
            "recovery_count": self.recovery_count,
            "budget": self.budget,
            "budget_utilization": self.budget_utilization,
            "recovered_operations": self.recovered_operations,
            "average_operations_per_activation": (
                self.average_operations_per_activation
            ),
            "average_jobs_per_activation": self.average_jobs_per_activation,
            "multi_job_activation_count": self.multi_job_activation_count,
            "activated_usage": [
                {
                    "category_id": row.category_id,
                    "machine_id": row.machine_id,
                    "operation_count": row.operation_count,
                    "job_count": row.job_count,
                    "operations": [list(key) for key in row.operations],
                    "job_ids": list(row.job_ids),
                    "shared_across_jobs": row.shared_across_jobs,
                }
                for row in self.activated_usage
            ],
        }


def compute_sharing_metrics(
    instance: RecoveryInstance,
    solution: RecoverySolution,
) -> SharingMetrics:
    usage: dict[tuple[str, int], set[OperationKey]] = {
        pair: set() for pair in solution.recovered
    }
    for key, machine_id in solution.assignment.items():
        job_id, route_id, operation_index = key
        operation = instance.job(job_id).route(route_id).operation(
            operation_index
        )
        pair = (operation.category_id, int(machine_id))
        if pair in usage:
            usage[pair].add(key)
    rows = []
    for pair in sorted(usage):
        operations = tuple(sorted(usage[pair]))
        rows.append(
            QualificationUse(
                category_id=pair[0],
                machine_id=pair[1],
                operations=operations,
                job_ids=tuple(sorted({key[0] for key in operations})),
            )
        )
    recovery_count = len(solution.recovered)
    recovered_operations = sum(row.operation_count for row in rows)
    return SharingMetrics(
        makespan=(
            int(solution.reported_makespan)
            if solution.reported_makespan is not None else -1
        ),
        recovery_count=recovery_count,
        budget=instance.recovery_limit,
        activated_usage=tuple(rows),
        recovered_operations=recovered_operations,
        average_operations_per_activation=(
            recovered_operations / recovery_count if recovery_count else 0.0
        ),
        average_jobs_per_activation=(
            statistics.mean(row.job_count for row in rows) if rows else 0.0
        ),
        multi_job_activation_count=sum(
            1 for row in rows if row.job_count >= 2
        ),
        budget_utilization=(
            recovery_count / instance.recovery_limit
            if instance.recovery_limit else 0.0
        ),
    )


def create_shared_vs_split_qualification_pair(
    *,
    num_jobs: int = 3,
    recovery_limit: int = 1,
) -> dict[str, RecoveryInstance]:
    """Create an explicit administrative qualification-granularity counterfactual.

    Physical operations, machines, processing times, and legal assignments are
    identical. Only the qualification-category granularity changes.
    """
    if num_jobs < 2:
        raise ValueError("at least two jobs are required")
    if recovery_limit < 1:
        raise ValueError("the structure pair requires a positive recovery limit")

    fast_machine = 2
    slow_machine = 1
    times = ((slow_machine, 10), (fast_machine, 2))

    def build(category_ids: tuple[str, ...], instance_id: str) -> RecoveryInstance:
        categories = tuple(
            ProcessCategory(
                category_id,
                "SYNTHETIC_SHARING_TEST",
                "SAME_PHYSICAL_TASK",
                "controlled qualification-administration category",
            )
            for category_id in category_ids
        )
        machines = tuple(
            RecoveryMachine(
                machine_id,
                f"M{machine_id}",
                frozenset(category_ids),
            )
            for machine_id in (slow_machine, fast_machine)
        )
        jobs = tuple(
            RecoveryJob(
                job_id,
                (
                    RecoveryRoute(
                        "R1",
                        (
                            RecoveryOperation(
                                1,
                                category_ids[(job_id - 1) % len(category_ids)],
                                times,
                                method_id="same-physical-operation",
                                feature_id=f"J{job_id}_SAME_TASK",
                            ),
                        ),
                    ),
                ),
            )
            for job_id in range(1, num_jobs + 1)
        )
        capability = RecoveryCapabilityState(
            currently_qualified={
                category_id: frozenset({slow_machine})
                for category_id in category_ids
            },
            recoverable={
                category_id: frozenset({fast_machine})
                for category_id in category_ids
            },
        )
        return RecoveryInstance(
            instance_id,
            jobs,
            machines,
            categories,
            capability,
            recovery_limit,
            notes=(
                "Controlled qualification-sharing counterfactual. Physical "
                "machines, times and assignments are identical. Split categories "
                "represent an artificial qualification-administration structure."
            ),
            tags=(
                "SYNTHETIC_QUALIFICATION_STRUCTURE_PAIR",
                "PHYSICAL_TASKS_IDENTICAL",
            ),
        )

    shared = build(("cat_shared",), "SHARED_QUALIFICATION_STRUCTURE")
    split_ids = tuple(f"cat_private_j{job_id}" for job_id in range(1, num_jobs + 1))
    split = build(split_ids, "SPLIT_QUALIFICATION_STRUCTURE")
    return {"shared": shared, "split": split}


def compare_sharing_metrics(
    metrics_by_structure: Mapping[str, SharingMetrics],
) -> dict[str, Any]:
    shared = metrics_by_structure.get("shared")
    split = metrics_by_structure.get("split")
    if shared is None or split is None:
        raise ValueError("both shared and split metrics are required")
    return {
        "cmax_difference_shared_minus_split": shared.makespan - split.makespan,
        "recovery_count_difference_shared_minus_split": (
            shared.recovery_count - split.recovery_count
        ),
        "shared_operations_difference": (
            shared.recovered_operations - split.recovered_operations
        ),
        "shared_multi_job_activations": shared.multi_job_activation_count,
        "split_multi_job_activations": split.multi_job_activation_count,
    }
