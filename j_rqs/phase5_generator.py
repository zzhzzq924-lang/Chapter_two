"""Unified, reproducible instance generator for phase-five experiments.

The generated data are **synthetic generic machining instances**.  They use the
explicit process-class catalogue from :mod:`process_catalogue`; they are not
presented as industrial qualification records or as data contained in a public
IPPS benchmark.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .process_catalogue import MACHINE_TYPE_CLASSES, TYPE_FAMILY_FACTOR
from .recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
)
from .recovery_validation import validate_recovery_solution


@dataclass(frozen=True, slots=True)
class FeatureProcessSpec:
    feature_type: str
    description: str
    plans: tuple[tuple[str, ...], ...]


FEATURE_PROCESS_SPECS: tuple[FeatureProcessSpec, ...] = (
    FeatureProcessSpec(
        "ROT_MEDIUM",
        "cylindrical surface, medium finish",
        (
            ("TURNING/ROT_R",),
            ("TURNING/ROT_R", "TURNING/ROT_S"),
        ),
    ),
    FeatureProcessSpec(
        "ROT_FINE",
        "cylindrical surface, fine finish",
        (
            ("TURNING/ROT_R", "GRINDING/ROT_F"),
            ("TURNING/ROT_R", "TURNING/ROT_S", "GRINDING/ROT_F"),
        ),
    ),
    FeatureProcessSpec(
        "SLOT_MEDIUM",
        "slot, medium finish",
        (
            ("MILLING/SLOT_R",),
            ("MILLING/SLOT_R", "MILLING/SLOT_S"),
            ("MILLING/SLOT_R", "MILLING/SLOT_S", "MILLING/SLOT_F"),
        ),
    ),
    FeatureProcessSpec(
        "FLAT_MEDIUM",
        "plane surface, medium finish",
        (
            ("MILLING/FLAT_R",),
            ("MILLING/FLAT_R", "MILLING/FLAT_S"),
            ("MILLING/FLAT_R", "MILLING/FLAT_F"),
        ),
    ),
    FeatureProcessSpec(
        "HOLE_FINISHED",
        "hole, finished",
        (
            ("DRILLING/HOLE_R", "DRILLING/HOLE_F"),
            ("MILLING/SLOT_R", "DRILLING/HOLE_F"),
        ),
    ),
    FeatureProcessSpec(
        "THREAD",
        "threaded feature",
        (
            ("TURNING/ROT_R", "TURNING/ROT_S", "TURNING/THREAD_F"),
            ("TURNING/ROT_R", "TURNING/THREAD_F"),
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class Phase5GeneratorSpec:
    instance_id: str
    seed: int
    num_jobs: int
    num_machines: int
    routes_per_job: int = 3
    features_per_job: tuple[int, int] = (2, 3)
    sharing_strength: float = 0.5
    current_qualification_ratio: float = 0.5
    recovery_qualification_ratio: float = 0.5
    recovery_limit: int = 2
    precedence_complexity: float = 0.5
    base_time_range: tuple[int, int] = (3, 10)
    time_heterogeneity: float = 0.25
    source: str = "SYNTHETIC_GENERIC_MACHINING"
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.instance_id:
            raise ValueError("instance_id must be non-empty")
        if self.num_jobs < 1:
            raise ValueError("num_jobs must be >= 1")
        if self.num_machines < 5:
            raise ValueError(
                "num_machines must be >= 5 so all process families can be represented"
            )
        if self.routes_per_job < 1:
            raise ValueError("routes_per_job must be >= 1")
        if (len(self.features_per_job) != 2
                or self.features_per_job[0] < 1
                or self.features_per_job[0] > self.features_per_job[1]):
            raise ValueError("features_per_job must be an increasing positive interval")
        for name, value in (
            ("sharing_strength", self.sharing_strength),
            ("current_qualification_ratio", self.current_qualification_ratio),
            ("recovery_qualification_ratio", self.recovery_qualification_ratio),
            ("precedence_complexity", self.precedence_complexity),
            ("time_heterogeneity", self.time_heterogeneity),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        if self.recovery_limit < 0:
            raise ValueError("recovery_limit must be >= 0")
        if (len(self.base_time_range) != 2
                or self.base_time_range[0] <= 0
                or self.base_time_range[0] > self.base_time_range[1]):
            raise ValueError("base_time_range must be a positive increasing interval")


@dataclass(frozen=True, slots=True)
class GeneratedPhase5Instance:
    instance: RecoveryInstance
    spec: Phase5GeneratorSpec
    statistics: dict[str, Any]
    instance_hash: str


def _category_id(class_id: str) -> str:
    family, feature_class = class_id.split("/")
    return f"cat_{family.lower()}_{feature_class.lower()}"


def _machine_types(count: int) -> tuple[str, ...]:
    required = ("LATHE", "MILL", "GRINDER", "DRILL", "MC")
    extra = ("LATHE", "MILL", "MC", "GRINDER", "DRILL")
    return required + tuple(extra[index % len(extra)] for index in range(count - 5))


def _canonical_instance_payload(instance: RecoveryInstance) -> dict[str, Any]:
    return {
        "instance_id": instance.instance_id,
        "jobs": [
            {
                "job_id": job.job_id,
                "routes": [
                    {
                        "route_id": route.route_id,
                        "label": route.label,
                        "operations": [
                            {
                                "index": operation.index,
                                "category_id": operation.category_id,
                                "times": [list(row) for row in operation.times],
                                "method_id": operation.method_id,
                                "feature_id": operation.feature_id,
                            }
                            for operation in route.operations
                        ],
                        "precedences": (
                            [list(row) for row in route.precedences]
                            if route.precedences is not None else None
                        ),
                    }
                    for route in job.routes
                ],
            }
            for job in instance.jobs
        ],
        "machines": [
            {
                "machine_id": machine.machine_id,
                "name": machine.name,
                "basic_categories": sorted(machine.basic_categories),
            }
            for machine in instance.machines
        ],
        "categories": [
            {
                "category_id": category.category_id,
                "family": category.family,
                "feature_class": category.feature_class,
                "description": category.description,
            }
            for category in instance.categories
        ],
        "capability": {
            "currently_qualified": {
                category_id: sorted(machines)
                for category_id, machines
                in sorted(instance.capability.currently_qualified.items())
            },
            "recoverable": {
                category_id: sorted(machines)
                for category_id, machines
                in sorted(instance.capability.recoverable.items())
            },
        },
        "recovery_limit": instance.recovery_limit,
        "notes": instance.notes,
        "tags": list(instance.tags),
    }


def instance_to_dict(instance: RecoveryInstance) -> dict[str, Any]:
    """Serialize a complete instance without losing any algorithmic input."""
    return _canonical_instance_payload(instance)


def instance_from_dict(payload: dict[str, Any]) -> RecoveryInstance:
    jobs = tuple(
        RecoveryJob(
            int(job["job_id"]),
            tuple(
                RecoveryRoute(
                    route["route_id"],
                    tuple(
                        RecoveryOperation(
                            int(operation["index"]),
                            operation["category_id"],
                            tuple(
                                (int(machine_id), int(processing_time))
                                for machine_id, processing_time
                                in operation["times"]
                            ),
                            operation.get("method_id"),
                            operation.get("feature_id"),
                        )
                        for operation in route["operations"]
                    ),
                    route.get("label", ""),
                    (
                        tuple(
                            (int(before), int(after))
                            for before, after in route["precedences"]
                        )
                        if route.get("precedences") is not None else None
                    ),
                )
                for route in job["routes"]
            ),
        )
        for job in payload["jobs"]
    )
    machines = tuple(
        RecoveryMachine(
            int(machine["machine_id"]),
            machine["name"],
            frozenset(machine["basic_categories"]),
        )
        for machine in payload["machines"]
    )
    categories = tuple(
        ProcessCategory(
            category["category_id"],
            category["family"],
            category["feature_class"],
            category.get("description", ""),
        )
        for category in payload["categories"]
    )
    capability = RecoveryCapabilityState(
        currently_qualified={
            category_id: frozenset(int(machine_id) for machine_id in machine_ids)
            for category_id, machine_ids
            in payload["capability"]["currently_qualified"].items()
        },
        recoverable={
            category_id: frozenset(int(machine_id) for machine_id in machine_ids)
            for category_id, machine_ids
            in payload["capability"]["recoverable"].items()
        },
    )
    return RecoveryInstance(
        payload["instance_id"],
        jobs,
        machines,
        categories,
        capability,
        int(payload["recovery_limit"]),
        notes=payload.get("notes", ""),
        tags=tuple(payload.get("tags", [])),
    )


def instance_hash(instance: RecoveryInstance) -> str:
    canonical = json.dumps(
        instance_to_dict(instance),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_instance(path: str | Path, bundle: GeneratedPhase5Instance) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "spec": asdict(bundle.spec),
        "instance_hash": bundle.instance_hash,
        "statistics": bundle.statistics,
        "instance": instance_to_dict(bundle.instance),
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_instance(path: str | Path) -> GeneratedPhase5Instance:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    instance = instance_from_dict(payload["instance"])
    computed = instance_hash(instance)
    if computed != payload["instance_hash"]:
        raise ValueError(
            f"instance hash mismatch: stored {payload['instance_hash']}, got {computed}"
        )
    spec_payload = dict(payload["spec"])
    spec_payload["tags"] = tuple(spec_payload.get("tags", ()))
    spec_payload["features_per_job"] = tuple(spec_payload["features_per_job"])
    spec_payload["base_time_range"] = tuple(spec_payload["base_time_range"])
    return GeneratedPhase5Instance(
        instance=instance,
        spec=Phase5GeneratorSpec(**spec_payload),
        statistics=dict(payload["statistics"]),
        instance_hash=computed,
    )


def _select_machine_ids(
    machine_ids: list[int],
    current_ratio: float,
    recovery_ratio: float,
    rng: random.Random,
) -> tuple[frozenset[int], frozenset[int]]:
    shuffled = list(machine_ids)
    rng.shuffle(shuffled)
    if current_ratio >= 1.0:
        current_count = len(shuffled)
    else:
        current_count = int(round(current_ratio * len(shuffled)))
        if current_ratio > 0.0:
            current_count = max(1, current_count)
    current = frozenset(shuffled[:current_count])
    remaining = shuffled[current_count:]
    if recovery_ratio >= 1.0:
        recovery_count = len(remaining)
    else:
        recovery_count = int(round(recovery_ratio * len(remaining)))
    if not current and recovery_ratio > 0.0:
        recovery_count = max(1, recovery_count)
    return current, frozenset(remaining[:recovery_count])


def generate_phase5_instance(spec: Phase5GeneratorSpec) -> GeneratedPhase5Instance:
    """Generate a legal synthetic IPPS-I instance with recoverable qualifications."""
    rng = random.Random(spec.seed)
    machine_types = _machine_types(spec.num_machines)
    machine_type_by_id = {
        machine_id: machine_type
        for machine_id, machine_type in enumerate(machine_types, start=1)
    }

    compatible_by_class: dict[str, list[int]] = {}
    for class_id in sorted({
        class_id
        for feature in FEATURE_PROCESS_SPECS
        for plan in feature.plans
        for class_id in plan
    }):
        family, feature_class = class_id.split("/")
        compatible_by_class[class_id] = [
            machine_id
            for machine_id, machine_type in machine_type_by_id.items()
            if class_id in MACHINE_TYPE_CLASSES[machine_type]
        ]
        if not compatible_by_class[class_id]:
            raise ValueError(
                f"{spec.instance_id}: no generated machine declares {family}/{feature_class}"
            )

    current_by_class: dict[str, frozenset[int]] = {}
    recoverable_by_class: dict[str, frozenset[int]] = {}
    for class_id, machine_ids in compatible_by_class.items():
        class_rng = random.Random(f"{spec.seed}|qualification|{class_id}")
        current, recovery = _select_machine_ids(
            machine_ids,
            spec.current_qualification_ratio,
            spec.recovery_qualification_ratio,
            class_rng,
        )
        if not current and not recovery:
            raise ValueError(
                f"{class_id}: every qualification option is unavailable; "
                "raise current or recovery qualification ratio"
            )
        current_by_class[class_id] = current
        recoverable_by_class[class_id] = recovery

    categories = tuple(
        ProcessCategory(
            _category_id(class_id),
            class_id.split("/")[0],
            class_id.split("/")[1],
            f"synthetic process class {class_id}",
        )
        for class_id in sorted(compatible_by_class)
    )
    category_by_class = {
        class_id: _category_id(class_id) for class_id in compatible_by_class
    }
    category_ids = {category.category_id for category in categories}
    machines = tuple(
        RecoveryMachine(
            machine_id,
            f"M{machine_id}_{machine_type}",
            frozenset(
                category_by_class[class_id]
                for class_id in MACHINE_TYPE_CLASSES[machine_type]
                if class_id in category_by_class
            ),
        )
        for machine_id, machine_type in machine_type_by_id.items()
    )
    capability = RecoveryCapabilityState(
        currently_qualified={
            category_by_class[class_id]: current
            for class_id, current in current_by_class.items()
        },
        recoverable={
            category_by_class[class_id]: recovery
            for class_id, recovery in recoverable_by_class.items()
        },
    )

    feature_pool_size = max(
        1,
        int(round(
            1.0 + (1.0 - spec.sharing_strength)
            * (len(FEATURE_PROCESS_SPECS) - 1.0)
        )),
    )
    feature_pool = list(FEATURE_PROCESS_SPECS)
    rng.shuffle(feature_pool)
    feature_pool = feature_pool[:feature_pool_size]

    def processing_times(class_id: str, operation_rng: random.Random
                         ) -> tuple[tuple[int, int], ...]:
        usable = sorted(
            current_by_class[class_id] | recoverable_by_class[class_id]
        )
        base = operation_rng.randint(*spec.base_time_range)
        family = class_id.split("/")[0]
        rows = []
        for machine_id in usable:
            machine_type = machine_type_by_id[machine_id]
            factor = TYPE_FAMILY_FACTOR[machine_type][family]
            jitter = 1.0 + spec.time_heterogeneity * operation_rng.uniform(-1.0, 1.0)
            rows.append((
                machine_id,
                max(1, int(round(base * factor * max(0.2, jitter)))),
            ))
        return tuple(rows)

    jobs: list[RecoveryJob] = []
    for job_id in range(1, spec.num_jobs + 1):
        job_rng = random.Random(f"{spec.seed}|job|{job_id}")
        feature_count = job_rng.randint(*spec.features_per_job)
        chosen_features = [
            job_rng.choice(feature_pool) for _ in range(feature_count)
        ]
        feature_plan_spaces: list[list[tuple[str, ...]]] = []
        for feature in chosen_features:
            plans = list(feature.plans)
            job_rng.shuffle(plans)
            feature_plan_spaces.append(plans)

        combinations = list(itertools.product(*feature_plan_spaces))
        job_rng.shuffle(combinations)
        routes: list[RecoveryRoute] = []
        seen_signatures: set[tuple] = set()
        for combination in combinations:
            feature_order = list(range(feature_count))
            job_rng.shuffle(feature_order)
            signature = (
                tuple(chosen_features[index].feature_type for index in feature_order),
                tuple(combination[index] for index in feature_order),
            )
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)

            operations: list[RecoveryOperation] = []
            precedences: list[tuple[int, int]] = []
            first_index: dict[int, int] = {}
            last_index: dict[int, int] = {}
            for feature_index in feature_order:
                feature = chosen_features[feature_index]
                plan = combination[feature_index]
                plan_indices: list[int] = []
                for class_id in plan:
                    operation_index = len(operations) + 1
                    class_rng = random.Random(
                        f"{spec.seed}|job{job_id}|route{len(routes) + 1}|"
                        f"feature{feature_index}|op{operation_index}|{class_id}"
                    )
                    operations.append(
                        RecoveryOperation(
                            operation_index,
                            category_by_class[class_id],
                            processing_times(class_id, class_rng),
                            method_id=">".join(plan),
                            feature_id=f"J{job_id}_F{feature_index + 1}",
                        )
                    )
                    plan_indices.append(operation_index)
                for before, after in zip(plan_indices, plan_indices[1:]):
                    precedences.append((before, after))
                first_index[feature_index] = plan_indices[0]
                last_index[feature_index] = plan_indices[-1]

            for left, right in zip(feature_order, feature_order[1:]):
                edge_rng = random.Random(
                    f"{spec.seed}|job{job_id}|route{len(routes) + 1}|"
                    f"cross{left}-{right}"
                )
                if edge_rng.random() <= spec.precedence_complexity:
                    precedences.append((last_index[left], first_index[right]))

            routes.append(
                RecoveryRoute(
                    f"R{len(routes) + 1}",
                    tuple(operations),
                    label=(
                        f"J{job_id}-synthetic-route-{len(routes) + 1}"
                        f"-cross-density-{spec.precedence_complexity:.2f}"
                    ),
                    precedences=tuple(precedences),
                )
            )
            if len(routes) >= spec.routes_per_job:
                break
        if not routes:
            raise ValueError(f"J{job_id}: no legal route generated")
        jobs.append(RecoveryJob(job_id, tuple(routes)))

    instance = RecoveryInstance(
        spec.instance_id,
        tuple(jobs),
        machines,
        categories,
        capability,
        spec.recovery_limit,
        notes=(
            "synthetic generic machining instance; process classes use explicit "
            "catalogue pairs; no industrial qualification claim"
        ),
        tags=(
            "PHASE5",
            spec.source,
            f"sharing={spec.sharing_strength:.2f}",
            f"precedence={spec.precedence_complexity:.2f}",
            *spec.tags,
        ),
    )

    class_jobs: dict[str, set[int]] = {}
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                class_jobs.setdefault(operation.category_id, set()).add(job.job_id)
    category_usage = {category_id for category_id in category_ids}
    current_pairs = sum(len(values) for values in capability.currently_qualified.values())
    recovery_pairs = sum(len(values) for values in capability.recoverable.values())
    all_pair_count = sum(len(values) for values in compatible_by_class.values())
    operation_occurrences = sum(
        len(route.operations) for job in instance.jobs for route in job.routes
    )
    candidate_machine_counts = [
        len(operation.machines)
        for job in instance.jobs
        for route in job.routes
        for operation in route.operations
    ]
    shared_category_count = sum(
        1 for users in class_jobs.values() if len(users) >= 2
    )
    statistics = {
        "num_jobs": instance.num_jobs,
        "num_machines": instance.num_machines,
        "num_categories": len(instance.categories),
        "num_routes": sum(len(job.routes) for job in instance.jobs),
        "num_operation_occurrences": operation_occurrences,
        "potential_shared_categories": shared_category_count,
        "max_jobs_per_category": max(
            (len(users) for users in class_jobs.values()), default=0
        ),
        "current_qualification_pairs": current_pairs,
        "recoverable_qualification_pairs": recovery_pairs,
        "current_qualification_ratio_actual": (
            current_pairs / all_pair_count if all_pair_count else 0.0
        ),
        "recoverable_qualification_ratio_actual": (
            recovery_pairs / all_pair_count if all_pair_count else 0.0
        ),
        "average_candidate_machines": (
            sum(candidate_machine_counts) / len(candidate_machine_counts)
            if candidate_machine_counts else 0.0
        ),
        "minimum_candidate_machines": (
            min(candidate_machine_counts) if candidate_machine_counts else 0
        ),
        "recovery_limit": instance.recovery_limit,
        "feature_pool_size": feature_pool_size,
        "precedence_edges": sum(
            len(route.precedence_pairs)
            for job in instance.jobs for route in job.routes
        ),
    }
    return GeneratedPhase5Instance(
        instance,
        spec,
        statistics,
        instance_hash(instance),
    )


def validate_generated_instance(bundle: GeneratedPhase5Instance) -> dict[str, Any]:
    """Run structural checks independent of any optimization result."""
    instance = bundle.instance
    errors: list[str] = []
    for job in instance.jobs:
        if not job.routes:
            errors.append(f"J{job.job_id}: no route")
        for route in job.routes:
            if not route.operations:
                errors.append(f"J{job.job_id}/{route.route_id}: no operation")
            for before, after in route.precedence_pairs:
                if before not in {operation.index for operation in route.operations}:
                    errors.append(
                        f"J{job.job_id}/{route.route_id}: unknown predecessor {before}"
                    )
                if after not in {operation.index for operation in route.operations}:
                    errors.append(
                        f"J{job.job_id}/{route.route_id}: unknown successor {after}"
                    )
            for operation in route.operations:
                for machine_id, processing_time in operation.times:
                    if processing_time <= 0:
                        errors.append(
                            f"J{job.job_id}/{route.route_id}/O{operation.index}: "
                            "non-positive processing time"
                        )
                    if not instance.has_basic_capability(
                        machine_id, operation.category_id
                    ):
                        errors.append(
                            f"J{job.job_id}/{route.route_id}/O{operation.index}: "
                            f"M{machine_id} lacks basic capability"
                        )
    for category_id in set(instance.capability.currently_qualified) | set(
        instance.capability.recoverable
    ):
        current = instance.capability.currently_qualified_machines(category_id)
        recovery = instance.capability.recoverable_machines(category_id)
        if current & recovery:
            errors.append(f"{category_id}: current/recoverable overlap")
        for machine_id in current | recovery:
            if not instance.has_basic_capability(machine_id, category_id):
                errors.append(
                    f"{category_id}/M{machine_id}: qualification without basic capability"
                )
    return {
        "ok": not errors,
        "errors": errors,
        "instance_hash": bundle.instance_hash,
        "statistics": bundle.statistics,
    }
