"""Master instances, paired A-D variants, and nested flexibility levels."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .phase5_generator import (
    GeneratedPhase5Instance,
    instance_from_dict,
    instance_hash,
    instance_to_dict,
)
from .recovery_model import (
    OperationKey,
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
)


@dataclass(frozen=True, slots=True)
class MasterInstance:
    master_id: str
    instance: RecoveryInstance
    baseline_routes: tuple[tuple[int, str], ...]
    source_type: str
    original_source: str
    extension_notes: str
    generation_seed: int
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.master_id != self.instance.instance_id:
            raise ValueError("master_id must match the underlying instance id")
        baseline = dict(self.baseline_routes)
        if set(baseline) != set(range(1, self.instance.num_jobs + 1)):
            raise ValueError("baseline routes must cover every job exactly once")
        for job in self.instance.jobs:
            route_id = baseline[job.job_id]
            if route_id not in job.route_ids:
                raise ValueError(
                    f"J{job.job_id}: baseline route {route_id} is unknown"
                )
            route = job.route(route_id)
            for operation in route.operations:
                if not any(
                    self.instance.is_currently_qualified(
                        operation.category_id, machine_id
                    )
                    for machine_id in operation.machines
                ):
                    raise ValueError(
                        f"J{job.job_id}/{route_id}/O{operation.index}: "
                        "baseline route is infeasible at B=0"
                    )

    @property
    def baseline_route_map(self) -> dict[int, str]:
        return dict(self.baseline_routes)

    @property
    def instance_hash(self) -> str:
        return instance_hash(self.instance)


@dataclass(frozen=True, slots=True)
class PairedVariant:
    variant_id: str
    master_id: str
    variant_type: str
    instance: RecoveryInstance
    source_type: str
    extension_notes: str
    metadata: Mapping[str, Any]

    @property
    def instance_hash(self) -> str:
        return instance_hash(self.instance)


@dataclass(frozen=True, slots=True)
class NestedFlexibilitySpec:
    level: str
    routes_per_job: int | None
    current_machine_ratio: float
    recoverable_machine_ratio: float
    recovery_limit: int
    recoverable_pair_limit: int | None = None

    def __post_init__(self) -> None:
        if self.routes_per_job is not None and self.routes_per_job < 1:
            raise ValueError("routes_per_job must be positive or None")
        for name, value in (
            ("current_machine_ratio", self.current_machine_ratio),
            ("recoverable_machine_ratio", self.recoverable_machine_ratio),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        if self.recovery_limit < 0:
            raise ValueError("recovery_limit must be >= 0")
        if self.recoverable_pair_limit is not None and self.recoverable_pair_limit < 0:
            raise ValueError("recoverable_pair_limit must be non-negative")


def _route_requires_recoveries(
    instance: RecoveryInstance, route: RecoveryRoute
) -> int:
    count = 0
    for operation in route.operations:
        if not any(
            instance.is_currently_qualified(
                operation.category_id, machine_id
            )
            for machine_id in operation.machines
        ):
            count += 1
    return count


def select_baseline_routes(instance: RecoveryInstance) -> dict[int, str]:
    """Choose deterministic B=0-feasible baseline routes."""
    result = {}
    for job in instance.jobs:
        feasible = [
            route for route in job.routes
            if _route_requires_recoveries(instance, route) == 0
        ]
        if not feasible:
            raise ValueError(
                f"J{job.job_id}: no route is feasible without recovery"
            )
        selected = min(
            feasible,
            key=lambda route: (len(route.operations), route.route_id),
        )
        result[job.job_id] = selected.route_id
    return result


def build_master_from_phase5(
    bundle: GeneratedPhase5Instance,
    *,
    source_type: str = "SYNTHETIC_GENERIC_MACHINING",
    original_source: str = "local phase-five generator",
    extension_notes: str = "controlled pairing over one frozen synthetic master",
) -> MasterInstance:
    return build_master_from_instance(
        bundle.instance,
        source_type=source_type,
        original_source=original_source,
        extension_notes=extension_notes,
        generation_seed=bundle.spec.seed,
        metadata={
            "phase5_spec": asdict(bundle.spec),
            "phase5_statistics": bundle.statistics,
        },
    )


def build_master_from_instance(
    instance: RecoveryInstance,
    *,
    source_type: str,
    original_source: str,
    extension_notes: str,
    generation_seed: int = 0,
    metadata: Mapping[str, Any] | None = None,
) -> MasterInstance:
    baseline = select_baseline_routes(instance)
    return MasterInstance(
        master_id=instance.instance_id,
        instance=instance,
        baseline_routes=tuple(sorted(baseline.items())),
        source_type=source_type,
        original_source=original_source,
        extension_notes=extension_notes,
        generation_seed=generation_seed,
        metadata=metadata or {},
    )


def create_route_qualification_synergy_master(
    num_jobs: int,
    *,
    instance_id: str | None = None,
    seed: int = 0,
) -> MasterInstance:
    """Create a controlled positive route-qualification synergy mechanism.

    The same fast machine is useful only after combining alternative routes
    with recovery. This is a hand-built synthetic mechanism instance.
    """
    if num_jobs < 1:
        raise ValueError("num_jobs must be positive")
    categories = (
        ProcessCategory("cat_base", "SYNTHETIC", "BASE_TASK"),
        ProcessCategory("cat_alt", "SYNTHETIC", "ALT_TASK"),
        ProcessCategory("cat_filler", "SYNTHETIC", "FILLER_TASK"),
    )
    machines = [
        RecoveryMachine(1, "M1_current_base", frozenset({"cat_base"})),
        RecoveryMachine(
            2, "M2_shared_fast", frozenset({"cat_base", "cat_alt"})
        ),
        RecoveryMachine(3, "M3_current_alt", frozenset({"cat_alt"})),
    ]
    machines.extend(
        RecoveryMachine(
            machine_id, f"M{machine_id}_filler", frozenset({"cat_filler"})
        )
        for machine_id in range(4, num_jobs + 3)
    )
    routes = (
        RecoveryRoute(
            "R0",
            (
                RecoveryOperation(
                    1, "cat_base", ((1, 10), (2, 9)),
                    method_id="base-method", feature_id="same-task",
                ),
            ),
        ),
        RecoveryRoute(
            "R1",
            (
                RecoveryOperation(
                    1, "cat_alt", ((3, 9), (2, 6)),
                    method_id="alt-method", feature_id="same-task",
                ),
            ),
        ),
    )
    jobs = [RecoveryJob(1, routes)]
    for job_id in range(2, num_jobs + 1):
        machine_id = job_id + 2
        jobs.append(
            RecoveryJob(
                job_id,
                (
                    RecoveryRoute(
                        "R0",
                        (
                            RecoveryOperation(
                                1,
                                "cat_filler",
                                ((machine_id, 1),),
                                method_id="filler-method",
                                feature_id=f"J{job_id}_FILLER",
                            ),
                        ),
                    ),
                ),
            )
        )
    capability = RecoveryCapabilityState(
        currently_qualified={
            "cat_base": frozenset({1}),
            "cat_alt": frozenset({3}),
            "cat_filler": frozenset(range(4, num_jobs + 3)),
        },
        recoverable={
            "cat_base": frozenset({2}),
            "cat_alt": frozenset({2}),
        },
    )
    instance = RecoveryInstance(
        instance_id or f"SYNERGY_PAIR_J{num_jobs}",
        tuple(jobs),
        tuple(machines),
        categories,
        capability,
        1,
        notes=(
            "Hand-built synthetic mechanism instance for route-qualification "
            "synergy; identical task content across alternatives."
        ),
        tags=("PHASE5B", "SYNTHETIC_JOINT_SYNERGY"),
    )
    return build_master_from_instance(
        instance,
        source_type="SYNTHETIC_JOINT_SYNERGY_MECHANISM",
        original_source="local hand-built mechanism",
        extension_notes=(
            "Positive synergy is expected only when both alternative routes "
            "and shared qualification recovery are enabled."
        ),
        generation_seed=seed,
    )


def _clone_instance(
    instance: RecoveryInstance,
    *,
    instance_id: str,
    jobs: tuple[RecoveryJob, ...],
    capability: RecoveryCapabilityState,
    recovery_limit: int,
    extra_tags: tuple[str, ...],
) -> RecoveryInstance:
    return RecoveryInstance(
        instance_id,
        jobs,
        instance.machines,
        instance.categories,
        capability,
        int(recovery_limit),
        notes=instance.notes,
        tags=tuple(instance.tags) + extra_tags,
    )


def restrict_routes(
    instance: RecoveryInstance,
    route_ids_by_job: Mapping[int, str | Iterable[str]],
    *,
    instance_id: str,
    recovery_limit: int,
    extra_tags: tuple[str, ...] = (),
) -> RecoveryInstance:
    jobs = []
    for job in instance.jobs:
        source = route_ids_by_job[job.job_id]
        requested = (source,) if isinstance(source, str) else tuple(source)
        unknown = set(requested) - set(job.route_ids)
        if unknown:
            raise ValueError(f"J{job.job_id}: unknown routes {sorted(unknown)}")
        ordered = []
        for route_id in requested:
            if route_id not in [route.route_id for route in ordered]:
                ordered.append(job.route(route_id))
        if not ordered:
            raise ValueError(f"J{job.job_id}: no route retained")
        jobs.append(RecoveryJob(job.job_id, tuple(ordered)))
    return _clone_instance(
        instance,
        instance_id=instance_id,
        jobs=tuple(jobs),
        capability=instance.capability,
        recovery_limit=recovery_limit,
        extra_tags=extra_tags,
    )


def create_paired_variants(
    master: MasterInstance,
    *,
    recovery_limit: int | None = None,
) -> dict[str, PairedVariant]:
    """Create A=fixed/no-recovery, B=routes/no-recovery, C=fixed/recovery, D=both."""
    limit = (
        master.instance.recovery_limit
        if recovery_limit is None else int(recovery_limit)
    )
    fixed_routes = master.baseline_route_map
    all_routes = {
        job.job_id: job.route_ids for job in master.instance.jobs
    }
    base_tags = ("PAIRED_EXPERIMENT",)
    variants = {
        "A": restrict_routes(
            master.instance,
            fixed_routes,
            instance_id=f"{master.master_id}_A",
            recovery_limit=0,
            extra_tags=base_tags + ("FIXED_ROUTE", "NO_RECOVERY"),
        ),
        "B": restrict_routes(
            master.instance,
            all_routes,
            instance_id=f"{master.master_id}_B",
            recovery_limit=0,
            extra_tags=base_tags + ("ALL_ROUTES", "NO_RECOVERY"),
        ),
        "C": restrict_routes(
            master.instance,
            fixed_routes,
            instance_id=f"{master.master_id}_C",
            recovery_limit=limit,
            extra_tags=base_tags + ("FIXED_ROUTE", "RECOVERY_ALLOWED"),
        ),
        "D": restrict_routes(
            master.instance,
            all_routes,
            instance_id=f"{master.master_id}_D",
            recovery_limit=limit,
            extra_tags=base_tags + ("ALL_ROUTES", "RECOVERY_ALLOWED"),
        ),
    }
    return {
        key: PairedVariant(
            variant_id=key,
            master_id=master.master_id,
            variant_type=key,
            instance=instance,
            source_type=master.source_type,
            extension_notes=master.extension_notes,
            metadata={
                "baseline_routes": dict(master.baseline_routes),
                "fixed_route": key in ("A", "C"),
                "recovery_enabled": key in ("C", "D"),
                "recovery_limit": instance.recovery_limit,
            },
        )
        for key, instance in variants.items()
    }


def _selected_machines(
    values: Iterable[int],
    ratio: float,
) -> frozenset[int]:
    ordered = tuple(sorted(int(value) for value in values))
    if not ordered or ratio <= 0.0:
        return frozenset()
    count = max(1, int(math.ceil(ratio * len(ordered))))
    return frozenset(ordered[:count])


def build_flexibility_variant(
    master: MasterInstance,
    spec: NestedFlexibilitySpec,
) -> PairedVariant:
    """Build one nested subset of the master's routes, machines, and h options."""
    current: dict[str, frozenset[int]] = {}
    recoverable: dict[str, frozenset[int]] = {}
    all_category_ids = {
        category.category_id for category in master.instance.categories
    }
    for category_id in all_category_ids:
        current[category_id] = _selected_machines(
            master.instance.capability.currently_qualified_machines(category_id),
            spec.current_machine_ratio,
        )
        recoverable[category_id] = _selected_machines(
            master.instance.capability.recoverable_machines(category_id),
            spec.recoverable_machine_ratio,
        )
    if spec.recoverable_pair_limit is not None:
        allowed_pairs = set(
            sorted(
                (category_id, machine_id)
                for category_id, machines in recoverable.items()
                for machine_id in machines
            )[:spec.recoverable_pair_limit]
        )
        recoverable = {
            category_id: frozenset(
                machine_id
                for machine_id in machines
                if (category_id, machine_id) in allowed_pairs
            )
            for category_id, machines in recoverable.items()
        }

    jobs = []
    baseline = master.baseline_route_map
    for job in master.instance.jobs:
        ordered_routes = [job.route(baseline[job.job_id])]
        ordered_routes.extend(
            route for route in job.routes
            if route.route_id != baseline[job.job_id]
        )
        route_limit = (
            len(ordered_routes)
            if spec.routes_per_job is None
            else min(spec.routes_per_job, len(ordered_routes))
        )
        selected_routes = []
        for route in ordered_routes[:route_limit]:
            operations = []
            for operation in route.operations:
                allowed = (
                    current[operation.category_id]
                    | recoverable[operation.category_id]
                )
                times = tuple(
                    (machine_id, processing_time)
                    for machine_id, processing_time in operation.times
                    if machine_id in allowed
                )
                if not times:
                    raise ValueError(
                        f"J{job.job_id}/{route.route_id}/O{operation.index}: "
                        "selected flexibility removes all machines"
                    )
                operations.append(
                    RecoveryOperation(
                        operation.index,
                        operation.category_id,
                        times,
                        operation.method_id,
                        operation.feature_id,
                    )
                )
            selected_routes.append(
                RecoveryRoute(
                    route.route_id,
                    tuple(operations),
                    route.label,
                    route.precedences,
                )
            )
        jobs.append(RecoveryJob(job.job_id, tuple(selected_routes)))

    capability = RecoveryCapabilityState(current, recoverable)
    instance = _clone_instance(
        master.instance,
        instance_id=f"{master.master_id}_FLEX_{spec.level.upper()}",
        jobs=tuple(jobs),
        capability=capability,
        recovery_limit=spec.recovery_limit,
        extra_tags=("NESTED_FLEXIBILITY", f"LEVEL={spec.level}"),
    )
    return PairedVariant(
        variant_id=spec.level,
        master_id=master.master_id,
        variant_type="FLEXIBILITY",
        instance=instance,
        source_type=master.source_type,
        extension_notes=master.extension_notes,
        metadata={
            "flexibility_spec": asdict(spec),
            "actual_routes": sum(
                len(job.routes) for job in instance.jobs
            ),
            "average_candidate_machines": sum(
                len(operation.machines)
                for job in instance.jobs
                for route in job.routes
                for operation in route.operations
            ) / max(
                1,
                sum(
                    len(route.operations)
                    for job in instance.jobs
                    for route in job.routes
                ),
            ),
            "recoverable_pairs": len(instance.recovery_pairs),
        },
    )


def build_nested_flexibility_levels(
    master: MasterInstance,
    levels: tuple[NestedFlexibilitySpec, ...] | None = None,
) -> tuple[PairedVariant, ...]:
    levels = levels or (
        NestedFlexibilitySpec("low", 1, 0.5, 0.0, 0, 0),
        NestedFlexibilitySpec("medium", 2, 1.0, 0.5, 1, 5),
        NestedFlexibilitySpec(
            "high", None, 1.0, 1.0, master.instance.recovery_limit, None
        ),
    )
    return tuple(build_flexibility_variant(master, level) for level in levels)


def _route_map(instance: RecoveryInstance) -> dict[int, set[str]]:
    return {job.job_id: set(job.route_ids) for job in instance.jobs}


def _machine_time_map(
    instance: RecoveryInstance,
) -> dict[tuple[int, str, int], dict[int, int]]:
    return {
        (job.job_id, route.route_id, operation.index): dict(operation.times)
        for job in instance.jobs
        for route in job.routes
        for operation in route.operations
    }


def instance_is_subset(
    child: RecoveryInstance,
    parent: RecoveryInstance,
) -> tuple[bool, tuple[str, ...]]:
    errors = []
    if child.machines != parent.machines:
        errors.append("machine declarations differ")
    if child.categories != parent.categories:
        errors.append("process categories differ")
    child_routes = _route_map(child)
    parent_routes = _route_map(parent)
    for job_id, routes in child_routes.items():
        if not routes <= parent_routes.get(job_id, set()):
            errors.append(f"J{job_id}: route set is not nested")
    child_times = _machine_time_map(child)
    parent_times = _machine_time_map(parent)
    for key, options in child_times.items():
        parent_options = parent_times.get(key, {})
        for machine_id, processing_time in options.items():
            if parent_options.get(machine_id) != processing_time:
                errors.append(
                    f"{key}: machine/time option is not preserved from parent"
                )
    for category_id in {
        category.category_id for category in child.categories
    }:
        if not (
            child.capability.currently_qualified_machines(category_id)
            <= parent.capability.currently_qualified_machines(category_id)
        ):
            errors.append(f"{category_id}: current qualifications are not nested")
        if not (
            child.capability.recoverable_machines(category_id)
            <= parent.capability.recoverable_machines(category_id)
        ):
            errors.append(f"{category_id}: recoverable qualifications are not nested")
    if child.recovery_limit > parent.recovery_limit:
        errors.append("recovery limit is not nested")
    return not errors, tuple(errors)


def validate_paired_variants(
    master: MasterInstance,
    variants: Mapping[str, PairedVariant],
) -> dict[str, Any]:
    errors = []
    a = variants["A"].instance
    b = variants["B"].instance
    c = variants["C"].instance
    d = variants["D"].instance
    baseline = master.baseline_route_map
    for label, instance in (("A", a), ("C", c)):
        if any(
            set(instance.job(job_id).route_ids) != {route_id}
            or instance.job(job_id).route_ids[0] != route_id
            for job_id, route_id in baseline.items()
        ):
            errors.append(f"{label}: baseline routes are not fixed")
    if a.recovery_limit != 0 or b.recovery_limit != 0:
        errors.append("A/B must have B=0")
    if c.recovery_limit != d.recovery_limit:
        errors.append("C/D must have the same recovery limit")
    if _route_map(b) != _route_map(d):
        errors.append("B/D must have the same route domain")
    for label, instance in (("A", a), ("B", b), ("C", c), ("D", d)):
        if instance.machines != master.instance.machines:
            errors.append(f"{label}: machine declarations differ from master")
        if instance.categories != master.instance.categories:
            errors.append(f"{label}: process categories differ from master")
        if instance.capability != master.instance.capability:
            errors.append(f"{label}: qualification state differs from master")
    inclusion = {
        "A_subset_B": instance_is_subset(a, b),
        "A_subset_C": instance_is_subset(a, c),
        "C_subset_D": instance_is_subset(c, d),
        "B_subset_D": instance_is_subset(b, d),
    }
    for label, (ok, details) in inclusion.items():
        if not ok:
            errors.append(f"{label}: {details}")
    return {
        "ok": not errors,
        "errors": errors,
        "inclusions": {
            label: {"ok": result[0], "errors": list(result[1])}
            for label, result in inclusion.items()
        },
        "master_hash": master.instance_hash,
        "variant_hashes": {
            key: variant.instance_hash for key, variant in variants.items()
        },
    }


def duplicate_with_budget(
    master: MasterInstance,
    recovery_limit: int,
    *,
    suffix: str | None = None,
) -> RecoveryInstance:
    variant = restrict_routes(
        master.instance,
        {job.job_id: job.route_ids for job in master.instance.jobs},
        instance_id=f"{master.master_id}_{suffix or f'B{recovery_limit}'}",
        recovery_limit=int(recovery_limit),
        extra_tags=("BUDGET_PAIR", f"B={recovery_limit}"),
    )
    return variant


def rank_recoverable_qualifications(
    instance: RecoveryInstance,
) -> tuple[tuple[tuple[str, int], float], ...]:
    """Deterministic coverage-first, speed-saving-second ranking."""
    scores = []
    for pair in instance.recovery_pairs:
        category_id, machine_id = pair
        potential_jobs: set[int] = set()
        potential_operations = 0
        speed_saving = 0
        for job in instance.jobs:
            for route in job.routes:
                for operation in route.operations:
                    if operation.category_id != category_id:
                        continue
                    if machine_id not in operation.machines:
                        continue
                    potential_jobs.add(job.job_id)
                    potential_operations += 1
                    current_times = [
                        operation.processing_time(other)
                        for other in operation.machines
                        if instance.is_currently_qualified(
                            category_id, other
                        )
                    ]
                    if current_times:
                        speed_saving += max(
                            0,
                            min(current_times) - operation.processing_time(machine_id),
                        )
        score = (
            1000.0 * len(potential_jobs)
            + 10.0 * potential_operations
            + float(speed_saving)
        )
        scores.append((pair, score))
    return tuple(
        sorted(scores, key=lambda row: (-row[1], row[0][0], row[0][1]))
    )


def preconfigure_qualifications(
    instance: RecoveryInstance,
    *,
    budget: int,
    instance_id: str,
) -> tuple[RecoveryInstance, tuple[tuple[str, int], ...]]:
    """Restore a deterministic qualification portfolio before scheduling."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    selected = tuple(
        pair
        for pair, _score in rank_recoverable_qualifications(instance)[:budget]
    )
    selected_set = set(selected)
    current = {
        category.category_id: frozenset(
            set(instance.capability.currently_qualified_machines(
                category.category_id
            ))
            | {
                machine_id
                for selected_category, machine_id in selected_set
                if selected_category == category.category_id
            }
        )
        for category in instance.categories
    }
    recoverable = {
        category.category_id: frozenset(
            set(instance.capability.recoverable_machines(
                category.category_id
            )) - {
                machine_id
                for selected_category, machine_id in selected_set
                if selected_category == category.category_id
            }
        )
        for category in instance.categories
    }
    preconfigured = _clone_instance(
        instance,
        instance_id=instance_id,
        jobs=instance.jobs,
        capability=RecoveryCapabilityState(current, recoverable),
        recovery_limit=0,
        extra_tags=("PRECONFIGURED_QUALIFICATIONS",),
    )
    return preconfigured, selected


def write_master(path: str | Path, master: MasterInstance) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "master_id": master.master_id,
        "instance_hash": master.instance_hash,
        "baseline_routes": {
            str(job_id): route_id
            for job_id, route_id in master.baseline_routes
        },
        "source_type": master.source_type,
        "original_source": master.original_source,
        "extension_notes": master.extension_notes,
        "generation_seed": master.generation_seed,
        "metadata": dict(master.metadata),
        "instance": instance_to_dict(master.instance),
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_master(path: str | Path) -> MasterInstance:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    instance = instance_from_dict(payload["instance"])
    if instance_hash(instance) != payload["instance_hash"]:
        raise ValueError("master instance hash mismatch")
    return MasterInstance(
        master_id=payload["master_id"],
        instance=instance,
        baseline_routes=tuple(
            sorted(
                (int(job_id), route_id)
                for job_id, route_id in payload["baseline_routes"].items()
            )
        ),
        source_type=payload["source_type"],
        original_source=payload["original_source"],
        extension_notes=payload["extension_notes"],
        generation_seed=int(payload["generation_seed"]),
        metadata=payload["metadata"],
    )


def write_variant(path: str | Path, variant: PairedVariant) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "variant_id": variant.variant_id,
        "master_id": variant.master_id,
        "variant_type": variant.variant_type,
        "instance_hash": variant.instance_hash,
        "source_type": variant.source_type,
        "extension_notes": variant.extension_notes,
        "metadata": dict(variant.metadata),
        "instance": instance_to_dict(variant.instance),
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_variant(path: str | Path) -> PairedVariant:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    instance = instance_from_dict(payload["instance"])
    if instance_hash(instance) != payload["instance_hash"]:
        raise ValueError("variant instance hash mismatch")
    return PairedVariant(
        variant_id=payload["variant_id"],
        master_id=payload["master_id"],
        variant_type=payload["variant_type"],
        instance=instance,
        source_type=payload["source_type"],
        extension_notes=payload["extension_notes"],
        metadata=payload["metadata"],
    )


def master_fingerprint(master: MasterInstance) -> str:
    canonical = json.dumps(
        {
            "master_id": master.master_id,
            "instance_hash": master.instance_hash,
            "baseline": list(master.baseline_routes),
            "source_type": master.source_type,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
