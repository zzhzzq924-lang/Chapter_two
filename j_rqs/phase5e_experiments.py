"""Helpers for the frozen Phase 5E public-benchmark experiment protocol."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .qualification_data_generator import (
    QualificationBuild,
    build_ipps_primary_qualification_model,
    build_omega_hurink_qualification_layer,
)
from .recovery_model import RecoveryInstance


HURINK_ROOT = Path(
    r"D:\河海研究生\大论文\第二章\代码"
    r"\Job_Shop_Scheduling_Benchmark_Environments_and_Instances-main"
    r"\data\fjsp\hurink"
)
IPPS_ROOT = Path(r"D:\河海研究生\大论文\第二章\ipps-drl-main")

# These lists are fixed from benchmark identity and dimensions only. They are
# not selected or removed according to optimisation outcomes.
HURINK_FORMAL_CASES: tuple[tuple[str, str], ...] = (
    ("la01", "rdata"),
    ("la02", "vdata"),
    ("la03", "edata"),
    ("la04", "rdata"),
    ("la05", "vdata"),
    ("la06", "edata"),
    ("la07", "rdata"),
    ("la08", "vdata"),
    ("la09", "edata"),
    ("la10", "rdata"),
)
KIM_FORMAL_IDS: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
KIM_ALGORITHM_IDS: tuple[int, ...] = (1, 2, 3, 5)
KIM_ABLATION_IDS: tuple[int, ...] = (1, 2, 4, 6)
FIXED_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105, 106, 107, 108, 109, 110)
ABLATION_SEEDS: tuple[int, ...] = FIXED_SEEDS[:5]
HURINK_BUDGETS: tuple[int, ...] = (0, 1, 2, 3)
KIM_SHARING_BUDGETS: tuple[int, ...] = (0, 1, 3, 5)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hurink_paths(name: str, family: str) -> tuple[Path, Path]:
    return (
        HURINK_ROOT / "sdata" / f"{name}.fjs",
        HURINK_ROOT / family / f"{name}.fjs",
    )


def kim_path(index: int) -> Path:
    return (
        IPPS_ROOT
        / "data"
        / "test"
        / "kim"
        / "problem"
        / f"problem{index:02d}.ipps"
    )


def ipps_example_path() -> Path:
    return IPPS_ROOT / "data" / "example" / "problem.ipps"


def build_hurink_case(
    name: str,
    family: str,
    recovery_limit: int,
) -> QualificationBuild:
    sdata, flexible = hurink_paths(name, family)
    return build_omega_hurink_qualification_layer(
        sdata,
        flexible,
        recovery_limit=recovery_limit,
        instance_id=f"E1_HURINK_{family.upper()}_{name.upper()}_B{recovery_limit}",
    )


def build_kim_case(
    index: int,
    category_mode: str,
    recovery_limit: int,
) -> QualificationBuild:
    return build_ipps_primary_qualification_model(
        kim_path(index),
        category_mode=category_mode,
        recovery_limit=recovery_limit,
        instance_id=(
            f"KIM{index:02d}_{category_mode.upper()}_B{recovery_limit}"
        ),
    )


def instance_statistics(instance: RecoveryInstance) -> dict[str, Any]:
    routes = [
        route
        for job in instance.jobs
        for route in job.routes
    ]
    operations = [
        operation
        for route in routes
        for operation in route.operations
    ]
    job_category_pairs = {
        (job.job_id, operation.category_id)
        for job in instance.jobs
        for route in job.routes
        for operation in route.operations
    }
    category_jobs: dict[str, set[int]] = {}
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                category_jobs.setdefault(operation.category_id, set()).add(
                    job.job_id
                )
    recovered_categories = {
        category_id
        for category_id, _machine_id in instance.recovery_pairs
    }
    return {
        "jobs": instance.num_jobs,
        "machines": instance.num_machines,
        "routes": len(routes),
        "operation_occurrences": len(operations),
        "unique_job_category_pairs": len(job_category_pairs),
        "categories": len(instance.categories),
        "candidate_machine_options": sum(
            len(operation.times) for operation in operations
        ),
        "average_candidate_machines": (
            sum(len(operation.times) for operation in operations)
            / len(operations)
            if operations else 0.0
        ),
        "currently_qualified_pairs": sum(
            len(instance.capability.currently_qualified_machines(
                category.category_id
            ))
            for category in instance.categories
        ),
        "recoverable_pairs": len(instance.recovery_pairs),
        "recoverable_categories": len(recovered_categories),
        "cross_job_potential_categories": sum(
            1 for jobs in category_jobs.values() if len(jobs) >= 2
        ),
        "max_potential_jobs_per_category": max(
            (len(jobs) for jobs in category_jobs.values()),
            default=0,
        ),
        "recovery_limit": instance.recovery_limit,
    }


def normalized_resource_signature(
    instance: RecoveryInstance,
) -> tuple[tuple[Any, ...], ...]:
    """Return operation-level physical/resource information without category ids."""
    rows = []
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                rows.append((
                    job.job_id,
                    route.route_id,
                    operation.index,
                    operation.times,
                    operation.method_id,
                    operation.feature_id,
                    route.precedence_pairs,
                    tuple(sorted(
                        instance.capability.currently_qualified_machines(
                            operation.category_id
                        )
                    )),
                    tuple(sorted(
                        instance.capability.recoverable_machines(
                            operation.category_id
                        )
                    )),
                ))
    return tuple(rows)


def same_independent_shared_base(
    independent: RecoveryInstance,
    shared: RecoveryInstance,
) -> tuple[bool, tuple[str, ...]]:
    errors: list[str] = []
    if (
        independent.num_jobs,
        independent.num_machines,
    ) != (
        shared.num_jobs,
        shared.num_machines,
    ):
        errors.append("instance dimensions differ")
    if [
        (machine.machine_id, machine.name)
        for machine in independent.machines
    ] != [
        (machine.machine_id, machine.name)
        for machine in shared.machines
    ]:
        errors.append("physical machine identities differ")
    if independent.recovery_limit != shared.recovery_limit:
        errors.append("recovery limits differ")
    if (
        normalized_resource_signature(independent)
        != normalized_resource_signature(shared)
    ):
        errors.append("operation E/Q or candidate resource signature differs")
    return not errors, tuple(errors)


def formal_plan() -> dict[str, Any]:
    return {
        "schema_version": "phase5e-v1",
        "frozen_before_formal_solve": True,
        "instance_selection_rule": (
            "Fixed by benchmark identity, local lossless conversion and "
            "structural dimensions before viewing formal outcomes."
        ),
        "public_sources": {
            "hurink_root": str(HURINK_ROOT),
            "ipps_root": str(IPPS_ROOT),
        },
        "experiment_1_hurink_budget_flexibility": {
            "cases": [
                {"name": name, "family": family}
                for name, family in HURINK_FORMAL_CASES
            ],
            "budgets": list(HURINK_BUDGETS),
            "time_budget_s": {"10_jobs": 60, "15_jobs": 120},
            "workers": 1,
            "seed": 1001,
        },
        "experiment_2_ipps_paired": {
            "kim_ids": list(KIM_FORMAL_IDS),
            "category_mode": "shared",
            "recovery_limit": 3,
            "variants": ["A", "B", "C", "D"],
            "time_budget_s": 60,
            "workers": 1,
            "seed": 1002,
        },
        "experiment_3_sharing": {
            "kim_ids": list(KIM_FORMAL_IDS),
            "structures": ["independent", "shared"],
            "budgets": list(KIM_SHARING_BUDGETS),
            "time_budget_s": 60,
            "workers": 1,
            "seed": 1003,
            "preconfiguration_budget": 3,
        },
        "experiment_4_algorithms": {
            "kim_ids": list(KIM_ALGORITHM_IDS),
            "category_mode": "shared",
            "recovery_limit": 3,
            "algorithms": [
                "CP-SAT",
                "Random-ALNS",
                "Ordinary-ALNS",
                "KG-ALNS",
            ],
            "end_to_end_time_budget_s": 30,
            "initial_time_limit_s": 10,
            "seeds": list(FIXED_SEEDS),
            "workers": 1,
        },
        "experiment_4_ablation": {
            "kim_ids": list(KIM_ABLATION_IDS),
            "category_mode": "shared",
            "recovery_limit": 3,
            "methods": [
                "KG-ALNS",
                "Abl-NoKnowledge",
                "Abl-FixedWeights",
                "Abl-NoQualificationSharing",
                "Abl-NoRecoveryBudget",
                "Abl-NoCriticalPath",
                "Abl-NoBottleneck",
                "Abl-StrictLocal",
            ],
            "end_to_end_time_budget_s": 8,
            "initial_time_limit_s": 3,
            "seeds": list(ABLATION_SEEDS),
            "workers": 1,
        },
        "randomness_policy": (
            "All seeds are fixed before execution; no outcome-based seed or "
            "instance replacement is permitted."
        ),
        "proof_policy": (
            "OPTIMAL/makespan_optimal/recovery_count_optimal are preserved "
            "separately. Timed FEASIBLE/UNKNOWN records remain non-optimal."
        ),
    }


def environment_record() -> dict[str, Any]:
    try:
        import matplotlib
        matplotlib_version = matplotlib.__version__
    except Exception:  # noqa: BLE001
        matplotlib_version = None
    try:
        import ortools
        ortools_version = ortools.__version__
    except Exception:  # noqa: BLE001
        ortools_version = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "ortools": ortools_version,
        "matplotlib": matplotlib_version,
    }


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def deduplicate_records(
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for source in records:
        row = dict(source)
        run_id = str(row["run_id"])
        if run_id in by_id:
            raise ValueError(f"duplicate run_id: {run_id}")
        by_id[run_id] = row
    return [by_id[key] for key in sorted(by_id)]


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("quantile requires values")
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def paired_bootstrap(
    differences: Sequence[float],
    *,
    seed: int = 20261028,
    repetitions: int = 10000,
    confidence: float = 0.95,
) -> dict[str, Any]:
    values = [float(value) for value in differences]
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "ci_low": None,
            "ci_high": None,
        }
    rng = random.Random(seed)
    means = []
    for _ in range(repetitions):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(statistics.mean(sample))
    alpha = (1.0 - confidence) / 2.0
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "ci_low": _quantile(means, alpha),
        "ci_high": _quantile(means, 1.0 - alpha),
        "bootstrap_repetitions": repetitions,
    }


def sign_counts(differences: Sequence[float]) -> dict[str, int]:
    return {
        "positive": sum(value > 0 for value in differences),
        "zero": sum(value == 0 for value in differences),
        "negative": sum(value < 0 for value in differences),
    }


def service_statistics(
    recovery_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    rows = [dict(row) for row in recovery_rows]
    counts = Counter(
        int(row.get("service_job_count", 0)) for row in rows
    )
    return {
        "activated_qualifications": len(rows),
        "recovered_operations": sum(
            int(row.get("operation_count", 0)) for row in rows
        ),
        "multi_job_activation_count": sum(
            int(row.get("service_job_count", 0)) >= 2 for row in rows
        ),
        "multi_job_activation_ratio": (
            sum(
                int(row.get("service_job_count", 0)) >= 2 for row in rows
            ) / len(rows) if rows else 0.0
        ),
        "service_job_count_distribution": {
            str(key): counts[key] for key in sorted(counts)
        },
        "max_service_job_count": max(
            (int(row.get("service_job_count", 0)) for row in rows),
            default=0,
        ),
    }
