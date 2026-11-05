"""Omega-style qualification layers for local Hurink and Kim instances."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .benchmark_adapters import parse_fjs_benchmark, parse_ipps_file
from .recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
)


@dataclass(frozen=True, slots=True)
class QualificationBuild:
    instance: RecoveryInstance
    eligible_pairs: tuple[tuple[str, int], ...]
    qualifiable_pairs: tuple[tuple[str, int], ...]
    audit: dict[str, Any]


def _with_budget(
    instance: RecoveryInstance,
    recovery_limit: int,
    instance_id: str,
) -> RecoveryInstance:
    return RecoveryInstance(
        instance_id,
        instance.jobs,
        instance.machines,
        instance.categories,
        instance.capability,
        int(recovery_limit),
        notes=instance.notes,
        tags=instance.tags,
    )


def build_omega_hurink_qualification_layer(
    sdata_path: str | Path,
    flexible_path: str | Path,
    *,
    recovery_limit: int,
    instance_id: str,
) -> QualificationBuild:
    """Map a Hurink flexible file to unique pseudo-recipes over sdata machines."""
    sdata_path = Path(sdata_path)
    flexible_path = Path(flexible_path)
    base = parse_fjs_benchmark(
        sdata_path, instance_id=f"{instance_id}_SDATA"
    )
    flexible = parse_fjs_benchmark(
        flexible_path, instance_id=f"{instance_id}_FLEX"
    )
    if (
        base.num_jobs != flexible.num_jobs
        or base.num_machines != flexible.num_machines
    ):
        raise ValueError("sdata/flexible dimensions differ")

    categories = []
    jobs = []
    current: dict[str, frozenset[int]] = {}
    recoverable: dict[str, frozenset[int]] = {}
    eligible_pairs = []
    qualifiable_pairs = []
    machine_categories: dict[int, set[str]] = {
        machine.machine_id: set() for machine in flexible.machines
    }
    for base_job, flex_job in zip(base.jobs, flexible.jobs):
        if len(base_job.routes) != 1 or len(flex_job.routes) != 1:
            raise ValueError("Hurink adapter requires one fixed route per job")
        base_route = base_job.routes[0]
        flex_route = flex_job.routes[0]
        if len(base_route.operations) != len(flex_route.operations):
            raise ValueError(f"J{base_job.job_id}: operation count mismatch")
        operations = []
        for base_operation, flex_operation in zip(
            base_route.operations, flex_route.operations
        ):
            if len(base_operation.times) != 1:
                raise ValueError(
                    f"J{base_job.job_id}/O{base_operation.index}: "
                    "sdata must contain one machine"
                )
            original_machine, original_time = base_operation.times[0]
            flex_times = dict(flex_operation.times)
            if original_machine not in flex_times:
                raise ValueError(
                    f"J{base_job.job_id}/O{base_operation.index}: "
                    "sdata machine is absent from flexible candidates"
                )
            if flex_times[original_machine] != original_time:
                raise ValueError(
                    f"J{base_job.job_id}/O{base_operation.index}: "
                    "sdata/flexible processing time mismatch"
                )
            category_id = f"omega_j{base_job.job_id}_o{base_operation.index}"
            categories.append(
                ProcessCategory(category_id, "HURINK", "INDEPENDENT_OPERATION")
            )
            current[category_id] = frozenset({original_machine})
            recoverable[category_id] = frozenset(
                machine_id
                for machine_id, _ in flex_operation.times
                if machine_id != original_machine
            )
            eligible_pairs.append((category_id, original_machine))
            qualifiable_pairs.extend(
                (category_id, machine_id)
                for machine_id in recoverable[category_id]
            )
            for machine_id, _ in flex_operation.times:
                machine_categories[machine_id].add(category_id)
            operations.append(
                RecoveryOperation(
                    flex_operation.index,
                    category_id,
                    flex_operation.times,
                    flex_operation.method_id,
                    flex_operation.feature_id,
                )
            )
        jobs.append(
            RecoveryJob(
                flex_job.job_id,
                (
                    RecoveryRoute(
                        "R1",
                        tuple(operations),
                        label=f"J{flex_job.job_id}-Hurink-sdata-anchored",
                    ),
                ),
            )
        )
    machines = tuple(
        RecoveryMachine(
            machine.machine_id,
            machine.name,
            frozenset(machine_categories[machine.machine_id]),
        )
        for machine in flexible.machines
    )
    instance = RecoveryInstance(
        instance_id,
        tuple(jobs),
        machines,
        tuple(categories),
        RecoveryCapabilityState(current, recoverable),
        int(recovery_limit),
        notes=(
            "Omega/Hurink mapping: E is the original sdata machine; "
            "Q is the remaining candidate machines; unique pseudo-recipe "
            "per operation."
        ),
        tags=(
            "PUBLIC_FJSP_ORIGINAL",
            "OMEGA_HURINK_QUALIFICATION",
            "SYNTHETIC_QUALIFICATION_LAYER",
        ),
    )
    return QualificationBuild(
        instance,
        tuple(eligible_pairs),
        tuple(qualifiable_pairs),
        {
            "sdata_path": str(sdata_path),
            "flexible_path": str(flexible_path),
            "operation_count": len(eligible_pairs),
            "eligible_count": len(eligible_pairs),
            "qualifiable_count": len(qualifiable_pairs),
            "all_sdata_machines_matched": True,
            "all_times_preserved": True,
        },
    )


def _median_qualification_state(
    instance: RecoveryInstance,
) -> tuple[RecoveryCapabilityState, tuple[tuple[str, int], ...],
           tuple[tuple[str, int], ...]]:
    category_operations: dict[str, list[tuple[int, tuple[tuple[int, int], ...]]]] = {
        category.category_id: [] for category in instance.categories
    }
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                category_operations[operation.category_id].append(
                    (job.job_id, operation.times)
                )
    current: dict[str, frozenset[int]] = {}
    recoverable: dict[str, frozenset[int]] = {}
    eligible = []
    qualifiable = []
    for category in instance.categories:
        category_id = category.category_id
        rows = category_operations[category_id]
        all_times = [
            processing_time
            for _job_id, options in rows
            for _machine_id, processing_time in options
        ]
        target = statistics.median(all_times)
        machine_times: dict[int, list[int]] = {}
        for _job_id, options in rows:
            for machine_id, processing_time in options:
                machine_times.setdefault(machine_id, []).append(processing_time)
        ranked = sorted(
            (
                abs(statistics.median(values) - target),
                machine_id,
            )
            for machine_id, values in machine_times.items()
        )
        chosen = ranked[0][1]
        current[category_id] = frozenset({chosen})
        recoverable[category_id] = frozenset(
            machine_id for machine_id in machine_times if machine_id != chosen
        )
        eligible.append((category_id, chosen))
        qualifiable.extend(
            (category_id, machine_id)
            for machine_id in recoverable[category_id]
        )
    return (
        RecoveryCapabilityState(current, recoverable),
        tuple(eligible),
        tuple(qualifiable),
    )


def build_ipps_primary_qualification_model(
    path: str | Path,
    *,
    category_mode: str,
    recovery_limit: int,
    instance_id: str,
) -> QualificationBuild:
    """Build independent or machine-set-shared Kim qualification models."""
    parsed = parse_ipps_file(
        path, instance_id=f"{instance_id}_BASE", category_mode="independent"
    )
    used_category_ids = {
        operation.category_id
        for job in parsed.instance.jobs
        for route in job.routes
        for operation in route.operations
    }
    parsed_instance = parsed.instance
    if used_category_ids != {
        category.category_id for category in parsed_instance.categories
    }:
        parsed_instance = RecoveryInstance(
            parsed_instance.instance_id,
            parsed_instance.jobs,
            tuple(
                RecoveryMachine(
                    machine.machine_id,
                    machine.name,
                    machine.basic_categories & used_category_ids,
                )
                for machine in parsed_instance.machines
            ),
            tuple(
                category
                for category in parsed_instance.categories
                if category.category_id in used_category_ids
            ),
            RecoveryCapabilityState(
                {
                    category_id: machines
                    for category_id, machines
                    in parsed_instance.capability.currently_qualified.items()
                    if category_id in used_category_ids
                },
                {
                    category_id: machines
                    for category_id, machines
                    in parsed_instance.capability.recoverable.items()
                    if category_id in used_category_ids
                },
            ),
            parsed_instance.recovery_limit,
            notes=parsed_instance.notes + "; unused parser categories removed",
            tags=parsed_instance.tags,
        )
    capability, eligible, qualifiable = _median_qualification_state(
        parsed_instance
    )
    independent = RecoveryInstance(
        f"{instance_id}_INDEPENDENT",
        parsed_instance.jobs,
        parsed_instance.machines,
        parsed_instance.categories,
        capability,
        int(recovery_limit),
        notes=(
            parsed_instance.notes
            + "; SYNTHETIC_IPPS_QUALIFICATION_MODEL; "
            + "independent per-operation pseudo-categories"
        ),
        tags=parsed_instance.tags
        + (
            "SYNTHETIC_QUALIFICATION_EXTENSION",
            "QUALIFICATION_MODE=independent",
        ),
    )
    instance = independent
    if category_mode == "shared":
        category_info = {}
        for job in independent.jobs:
            for route in job.routes:
                for operation in route.operations:
                    category_info[operation.category_id] = {
                        "times": tuple(sorted(operation.times)),
                        "eligible": tuple(sorted(
                            independent.capability.currently_qualified_machines(
                                operation.category_id
                            )
                        )),
                        "recoverable": tuple(sorted(
                            independent.capability.recoverable_machines(
                                operation.category_id
                            )
                        )),
                    }
        signature_to_category = {}
        category_map = {}
        for old_category, info in sorted(category_info.items()):
            signature = (
                info["eligible"],
                info["recoverable"],
            )
            new_category = signature_to_category.setdefault(
                signature,
                f"ipps_shared_{len(signature_to_category) + 1:03d}",
            )
            category_map[old_category] = new_category
        shared_categories = tuple(
            ProcessCategory(
                category_id,
                "SYNTHETIC_IPPS",
                "EXACT_CAPABILITY_SIGNATURE",
                "shared only under identical candidate machines and E/Q state",
            )
            for category_id in sorted(set(category_map.values()))
        )
        shared_jobs = []
        machine_categories = {
            machine.machine_id: set() for machine in independent.machines
        }
        for job in independent.jobs:
            routes = []
            for route in job.routes:
                operations = []
                for operation in route.operations:
                    category_id = category_map[operation.category_id]
                    operations.append(
                        RecoveryOperation(
                            operation.index,
                            category_id,
                            operation.times,
                            operation.method_id,
                            operation.feature_id,
                        )
                    )
                    for machine_id, _ in operation.times:
                        machine_categories[machine_id].add(category_id)
                routes.append(
                    RecoveryRoute(
                        route.route_id,
                        tuple(operations),
                        route.label,
                        route.precedences,
                    )
                )
            shared_jobs.append(RecoveryJob(job.job_id, tuple(routes)))
        machines = tuple(
            RecoveryMachine(
                machine.machine_id,
                machine.name,
                frozenset(machine_categories[machine.machine_id]),
            )
            for machine in independent.machines
        )
        current = {}
        recoverable = {}
        for category in shared_categories:
            old_members = [
                old for old, new in category_map.items()
                if new == category.category_id
            ]
            first = old_members[0]
            current[category.category_id] = (
                independent.capability.currently_qualified_machines(first)
            )
            recoverable[category.category_id] = (
                independent.capability.recoverable_machines(first)
            )
        instance = RecoveryInstance(
            f"{instance_id}_SHARED",
            tuple(shared_jobs),
            machines,
            shared_categories,
            RecoveryCapabilityState(current, recoverable),
            int(recovery_limit),
            notes=(
                independent.notes
                + "; shared categories only merge identical candidate machine "
                "sets and E/Q states; no physical capability is added"
            ),
            tags=independent.tags
            + (
                "QUALIFICATION_MODE=shared",
                "SHARED_SYNTHETIC_COMPATIBILITY_EXACT_RESOURCE_SIGNATURE",
            ),
        )
        eligible = tuple(
            (category.category_id, next(iter(current[category.category_id])))
            for category in shared_categories
        )
        qualifiable = tuple(
            (category.category_id, machine_id)
            for category in shared_categories
            for machine_id in sorted(recoverable[category.category_id])
        )
    return QualificationBuild(
        instance,
        eligible,
        qualifiable,
        {
            "source_path": str(path),
            "route_counts": {
                str(job_id): count
                for job_id, count in parsed.route_counts.items()
            },
            "join_checks": list(parsed.join_checks),
            "real_operations": parsed.real_operation_count,
            "candidate_options": parsed.candidate_option_count,
            "category_mode": category_mode,
            "category_count": len(instance.categories),
            "eligible_count": len(eligible),
            "qualifiable_count": len(qualifiable),
        },
    )


def build_budget_variants(
    build: QualificationBuild,
    budgets: Iterable[int],
) -> tuple[RecoveryInstance, ...]:
    return tuple(
        _with_budget(
            build.instance,
            budget,
            f"{build.instance.instance_id}_B{budget}",
        )
        for budget in budgets
    )
