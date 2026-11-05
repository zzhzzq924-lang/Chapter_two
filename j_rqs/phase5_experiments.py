"""Phase-five algorithm runners, resumable records, and summary statistics."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .knowledge_neighborhoods import FusionWeights, NEIGHBORHOOD_TYPES
from .kg_alns import KGALNSConfig, run_kg_alns
from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_solver import (
    RecoverySolveOutcome,
    RecoverySolverConfig,
    solve_recovery_instance,
)
from .recovery_validation import validate_recovery_solution


@dataclass(frozen=True, slots=True)
class AlgorithmSpec:
    name: str
    family: str
    enabled_operators: tuple[str, ...] = ()
    adaptive_weights: bool = True
    local_timing_mode: str = "global_resequence"
    fusion_weights: FusionWeights | None = None
    repair_scope_mode: str = "global_resequence"
    adaptive_reward_mode: str = "legacy"
    compute_associations: bool = True

    def __post_init__(self) -> None:
        if self.family not in ("cpsat", "alns"):
            raise ValueError(f"unknown algorithm family {self.family}")
        if self.family == "alns":
            if not self.enabled_operators:
                raise ValueError("ALNS algorithm must enable at least one operator")
            unknown = set(self.enabled_operators) - set(NEIGHBORHOOD_TYPES)
            if unknown:
                raise ValueError(f"unknown operators: {sorted(unknown)}")
            if self.repair_scope_mode not in (
                "global_resequence", "knowledge_scoped_repair"
            ):
                raise ValueError("unknown repair_scope_mode")
            if self.adaptive_reward_mode not in ("legacy", "informative_reward"):
                raise ValueError("unknown adaptive_reward_mode")
            if not self.compute_associations and set(self.enabled_operators) != {"random"}:
                raise ValueError(
                    "compute_associations=False requires enabled_operators=('random',)"
                )

    def configuration(self, protocol: "ExperimentProtocol") -> dict[str, Any]:
        payload = {
            "name": self.name,
            "family": self.family,
            "enabled_operators": list(self.enabled_operators),
            "adaptive_weights": self.adaptive_weights,
            "local_timing_mode": self.local_timing_mode,
            "repair_scope_mode": self.repair_scope_mode,
            "adaptive_reward_mode": self.adaptive_reward_mode,
            "compute_associations": self.compute_associations,
            "fusion_weights": (
                asdict(self.fusion_weights) if self.fusion_weights else None
            ),
            "total_time_limit_s": protocol.total_time_limit_s,
            "max_iterations": protocol.max_iterations,
            "repair_time_limit_s": protocol.repair_time_limit_s,
            "neighborhood_size": protocol.neighborhood_size,
            "weight_update_period": protocol.weight_update_period,
            "reaction_factor": protocol.reaction_factor,
            "initial_temperature_cmax": protocol.initial_temperature_cmax,
            "initial_temperature_recovery": protocol.initial_temperature_recovery,
            "cooling_rate": protocol.cooling_rate,
            "stagnation_threshold": protocol.stagnation_threshold,
        }
        return payload

    def config_hash(self, protocol: "ExperimentProtocol") -> str:
        canonical = json.dumps(
            self.configuration(protocol),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class ExperimentProtocol:
    total_time_limit_s: float = 1.0
    shared_initial_time_limit_s: float = 1.0
    max_iterations: int = 20
    repair_time_limit_s: float = 0.2
    neighborhood_size: int = 3
    weight_update_period: int = 5
    reaction_factor: float = 0.3
    initial_temperature_cmax: float = 10.0
    initial_temperature_recovery: float = 1.0
    cooling_rate: float = 0.97
    stagnation_threshold: int = 8
    workers: int = 1

    def __post_init__(self) -> None:
        if self.total_time_limit_s <= 0:
            raise ValueError("total_time_limit_s must be positive")
        if self.shared_initial_time_limit_s <= 0:
            raise ValueError("shared_initial_time_limit_s must be positive")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be >= 0")
        if self.repair_time_limit_s <= 0:
            raise ValueError("repair_time_limit_s must be positive")
        if self.neighborhood_size < 1:
            raise ValueError("neighborhood_size must be >= 1")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


FULL_OPERATORS = NEIGHBORHOOD_TYPES
GENERAL_OPERATORS = ("random", "critical_path", "bottleneck_machine")

COMPARISON_ALGORITHMS: tuple[AlgorithmSpec, ...] = (
    AlgorithmSpec("CP-SAT", "cpsat"),
    AlgorithmSpec("Random-ALNS", "alns", ("random",)),
    AlgorithmSpec("Ordinary-ALNS", "alns", GENERAL_OPERATORS),
    AlgorithmSpec("KG-ALNS", "alns", FULL_OPERATORS),
)

ABLATION_ALGORITHMS: tuple[AlgorithmSpec, ...] = (
    AlgorithmSpec(
        "Abl-NoKnowledge", "alns", ("random",),
        compute_associations=False,
    ),
    AlgorithmSpec(
        "Abl-FixedWeights",
        "alns",
        FULL_OPERATORS,
        adaptive_weights=False,
    ),
    AlgorithmSpec(
        "Abl-NoQualificationSharing",
        "alns",
        tuple(op for op in FULL_OPERATORS if op != "qualification_shared"),
        fusion_weights=FusionWeights(qualification_sharing=0.0),
    ),
    AlgorithmSpec(
        "Abl-NoRecoveryBudget",
        "alns",
        tuple(op for op in FULL_OPERATORS if op != "recovery_budget"),
        fusion_weights=FusionWeights(recovery_budget=0.0),
    ),
    AlgorithmSpec(
        "Abl-NoCriticalPath",
        "alns",
        tuple(op for op in FULL_OPERATORS if op != "critical_path"),
        fusion_weights=FusionWeights(critical_path=0.0),
    ),
    AlgorithmSpec(
        "Abl-NoBottleneck",
        "alns",
        tuple(op for op in FULL_OPERATORS if op != "bottleneck_machine"),
        fusion_weights=FusionWeights(bottleneck=0.0),
    ),
    AlgorithmSpec(
        "Abl-StrictLocal",
        "alns",
        FULL_OPERATORS,
        local_timing_mode="strict_local",
    ),
)


@dataclass(frozen=True, slots=True)
class SharedInitial:
    solution: RecoverySolution | None
    status: str
    time_s: float
    validation_ok: bool
    issues: tuple[str, ...] = ()
    instance_hash: str = ""


def solution_to_dict(solution: RecoverySolution) -> dict[str, Any]:
    return {
        "route_of_job": {
            str(job_id): route_id
            for job_id, route_id in sorted(solution.route_of_job.items())
        },
        "recovered": [list(pair) for pair in sorted(solution.recovered)],
        "assignment": [
            {
                "job_id": key[0],
                "route_id": key[1],
                "operation_index": key[2],
                "machine_id": machine_id,
            }
            for key, machine_id in sorted(solution.assignment.items())
        ],
        "starts": [
            {
                "job_id": key[0],
                "route_id": key[1],
                "operation_index": key[2],
                "start": start,
            }
            for key, start in sorted(solution.starts.items())
        ],
        "reported_makespan": solution.reported_makespan,
        "reported_recovery_count": solution.reported_recovery_count,
        "source": solution.source,
    }


def solution_from_dict(payload: Mapping[str, Any]) -> RecoverySolution:
    return RecoverySolution(
        route_of_job={
            int(job_id): route_id
            for job_id, route_id in payload["route_of_job"].items()
        },
        recovered=frozenset(
            (pair[0], int(pair[1])) for pair in payload["recovered"]
        ),
        assignment={
            (
                int(row["job_id"]),
                row["route_id"],
                int(row["operation_index"]),
            ): int(row["machine_id"])
            for row in payload["assignment"]
        },
        starts={
            (
                int(row["job_id"]),
                row["route_id"],
                int(row["operation_index"]),
            ): int(row["start"])
            for row in payload["starts"]
        },
        reported_makespan=(
            int(payload["reported_makespan"])
            if payload.get("reported_makespan") is not None else None
        ),
        reported_recovery_count=(
            int(payload["reported_recovery_count"])
            if payload.get("reported_recovery_count") is not None else None
        ),
        source=payload.get("source", ""),
    )


def solution_from_result_payload(payload: Mapping[str, Any]) -> RecoverySolution:
    """Load the compact solution payload stored in an experiment record."""
    normalized = dict(payload)
    if "reported_makespan" not in normalized:
        normalized["reported_makespan"] = normalized.get("makespan")
    if "reported_recovery_count" not in normalized:
        normalized["reported_recovery_count"] = normalized.get(
            "recovery_count"
        )
    return solution_from_dict(normalized)


def solution_metrics(
    instance: RecoveryInstance,
    solution: RecoverySolution,
) -> dict[str, Any]:
    machine_load = {machine.machine_id: 0 for machine in instance.machines}
    recovery_jobs: dict[tuple[str, int], set[int]] = {
        pair: set() for pair in solution.recovered
    }
    recovery_operations: dict[tuple[str, int], int] = {
        pair: 0 for pair in solution.recovered
    }
    for key, machine_id in solution.assignment.items():
        job_id, route_id, operation_index = key
        operation = instance.job(job_id).route(route_id).operation(operation_index)
        machine_load[int(machine_id)] += operation.processing_time(int(machine_id))
        pair = (operation.category_id, int(machine_id))
        if pair in solution.recovered:
            recovery_jobs[pair].add(job_id)
            recovery_operations[pair] += 1
    recovery_rows = [
        {
            "category_id": pair[0],
            "machine_id": pair[1],
            "job_ids": sorted(recovery_jobs[pair]),
            "service_job_count": len(recovery_jobs[pair]),
            "operation_count": recovery_operations[pair],
        }
        for pair in sorted(solution.recovered)
    ]
    return {
        "machine_load": {str(key): value for key, value in sorted(machine_load.items())},
        "max_machine_load": max(machine_load.values(), default=0),
        "mean_machine_load": (
            statistics.mean(machine_load.values()) if machine_load else 0.0
        ),
        "recovery_usage": recovery_rows,
        "shared_recovery_count": sum(
            1 for row in recovery_rows if row["service_job_count"] >= 2
        ),
        "recovery_operation_count": sum(
            row["operation_count"] for row in recovery_rows
        ),
    }


def enrich_records_with_metrics(
    records: Iterable[Mapping[str, Any]],
    instances: Mapping[str, RecoveryInstance],
) -> list[dict[str, Any]]:
    """Fill derived machine/recovery metrics without modifying raw records."""
    enriched = []
    for source in records:
        row = json.loads(json.dumps(source, ensure_ascii=False))
        if (
            row.get("validation_ok")
            and row.get("best_solution")
            and row.get("instance_id") in instances
        ):
            solution = solution_from_result_payload(row["best_solution"])
            row["metrics"] = solution_metrics(
                instances[str(row["instance_id"])], solution
            )
        elif "metrics" not in row:
            row["metrics"] = None
        enriched.append(row)
    return enriched


def write_shared_initial(
    path: str | Path, initial: SharedInitial
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": initial.status,
        "time_s": initial.time_s,
        "validation_ok": initial.validation_ok,
        "issues": list(initial.issues),
        "instance_hash": initial.instance_hash,
        "solution": (
            solution_to_dict(initial.solution)
            if initial.solution is not None else None
        ),
    }
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return target


def load_shared_initial(path: str | Path) -> SharedInitial:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return SharedInitial(
        solution=(
            solution_from_dict(payload["solution"])
            if payload.get("solution") is not None else None
        ),
        status=payload["status"],
        time_s=float(payload["time_s"]),
        validation_ok=bool(payload["validation_ok"]),
        issues=tuple(payload.get("issues", [])),
        instance_hash=payload.get("instance_hash", ""),
    )


def prepare_shared_initial(
    instance: RecoveryInstance,
    protocol: ExperimentProtocol,
    *,
    seed: int = 0,
    instance_hash: str = "",
) -> SharedInitial:
    started = time.perf_counter()
    outcome = solve_recovery_instance(
        instance,
        RecoverySolverConfig(
            time_limit_s=protocol.shared_initial_time_limit_s,
            workers=protocol.workers,
            random_seed=int(seed),
        ),
    )
    elapsed = time.perf_counter() - started
    if outcome.solution is None:
        return SharedInitial(
            None, outcome.status, elapsed, False,
            instance_hash=instance_hash,
        )
    issues = validate_recovery_solution(instance, outcome.solution)
    return SharedInitial(
        outcome.solution if not issues else None,
        outcome.status,
        elapsed,
        not issues,
        tuple(f"{issue.code}: {issue.detail}" for issue in issues),
        instance_hash,
    )


def _solution_payload(solution: RecoverySolution | None) -> dict[str, Any] | None:
    if solution is None:
        return None
    payload = solution_to_dict(solution)
    payload["makespan"] = payload.pop("reported_makespan")
    payload["recovery_count"] = payload.pop("reported_recovery_count")
    return payload


def _outcome_status_record(outcome: RecoverySolveOutcome) -> dict[str, Any]:
    return {
        "status": outcome.status,
        "stage1_status": outcome.stage1_status,
        "stage2_status": outcome.stage2_status,
        "makespan_optimal": outcome.makespan_optimal,
        "recovery_count_optimal": outcome.recovery_count_optimal,
        "makespan_bound": outcome.makespan_bound,
        "recovery_count_bound": outcome.recovery_count_bound,
    }


def make_run_id(
    instance_hash: str,
    algorithm: AlgorithmSpec,
    protocol: ExperimentProtocol,
    seed: int,
    experiment_group: str,
    variant: str = "",
) -> str:
    return "|".join((
        experiment_group,
        instance_hash[:16],
        algorithm.name,
        str(seed),
        f"T{protocol.total_time_limit_s:g}",
        algorithm.config_hash(protocol),
        variant,
    ))


def run_one_experiment(
    instance: RecoveryInstance,
    instance_hash: str,
    instance_statistics: Mapping[str, Any],
    algorithm: AlgorithmSpec,
    protocol: ExperimentProtocol,
    seed: int,
    *,
    experiment_group: str,
    shared_initial: SharedInitial | None = None,
    variant: str = "",
) -> dict[str, Any]:
    """Run one algorithm on one frozen instance and return a traceable record."""
    run_id = make_run_id(
        instance_hash, algorithm, protocol, seed, experiment_group,
        variant,
    )
    common = {
        "run_id": run_id,
        "experiment_group": experiment_group,
        "variant": variant,
        "instance_id": instance.instance_id,
        "instance_hash": instance_hash,
        "instance_source": (
            instance.tags[1] if len(instance.tags) > 1 else "UNKNOWN"
        ),
        "instance_statistics": dict(instance_statistics),
        "algorithm": algorithm.name,
        "algorithm_family": algorithm.family,
        "algorithm_config": algorithm.configuration(protocol),
        "algorithm_config_hash": algorithm.config_hash(protocol),
        "seed": int(seed),
        "time_budget_s": protocol.total_time_limit_s,
    }

    if algorithm.family == "cpsat":
        outcome = solve_recovery_instance(
            instance,
            RecoverySolverConfig(
                time_limit_s=protocol.total_time_limit_s,
                workers=protocol.workers,
                random_seed=int(seed),
            ),
        )
        issues = (
            validate_recovery_solution(instance, outcome.solution)
            if outcome.solution is not None else ()
        )
        valid = outcome.solution is not None and not issues
        return {
            **common,
            "actual_time_s": outcome.wall_time_s,
            "shared_initial_time_s": 0.0,
            "end_to_end_time_s": outcome.wall_time_s,
            "status": outcome.status,
            "solution_status": _outcome_status_record(outcome),
            "proven_optimal": (
                outcome.status == "OPTIMAL"
                and outcome.makespan_optimal
                and outcome.recovery_count_optimal
            ),
            "makespan": outcome.makespan if valid else None,
            "recovery_count": outcome.recovery_count if valid else None,
            "makespan_bound": outcome.makespan_bound,
            "gap_to_bound": outcome.cmax_gap_upper,
            "validation_ok": valid,
            "violations": [
                f"{issue.code}: {issue.detail}" for issue in issues
            ],
            "best_solution": _solution_payload(outcome.solution) if valid else None,
            "metrics": (
                solution_metrics(instance, outcome.solution)
                if valid else None
            ),
            "initial_makespan": None,
            "initial_recovery_count": None,
            "termination_reason": None,
            "trace": [],
            "weight_history": [],
            "operator_stats": {},
        }

    if shared_initial is None or shared_initial.solution is None:
        return {
            **common,
            "actual_time_s": shared_initial.time_s if shared_initial else 0.0,
            "shared_initial_time_s": shared_initial.time_s if shared_initial else 0.0,
            "end_to_end_time_s": shared_initial.time_s if shared_initial else 0.0,
            "status": "NO_FEASIBLE_INITIAL",
            "solution_status": {},
            "proven_optimal": False,
            "makespan": None,
            "recovery_count": None,
            "makespan_bound": None,
            "gap_to_bound": None,
            "validation_ok": False,
            "violations": list(shared_initial.issues) if shared_initial else [
                "shared initial solution unavailable"
            ],
            "best_solution": None,
            "metrics": None,
            "initial_makespan": None,
            "initial_recovery_count": None,
            "termination_reason": "no feasible initial solution",
            "trace": [],
            "weight_history": [],
            "operator_stats": {},
        }

    started = time.perf_counter()
    result = run_kg_alns(
        instance,
        KGALNSConfig(
            total_time_limit_s=protocol.total_time_limit_s,
            max_iterations=protocol.max_iterations,
            initial_time_limit_s=protocol.shared_initial_time_limit_s,
            repair_time_limit_s=protocol.repair_time_limit_s,
            neighborhood_size=protocol.neighborhood_size,
            enabled_operators=algorithm.enabled_operators,
            adaptive_weights=algorithm.adaptive_weights,
            weight_update_period=protocol.weight_update_period,
            reaction_factor=protocol.reaction_factor,
            initial_temperature_cmax=protocol.initial_temperature_cmax,
            initial_temperature_recovery=protocol.initial_temperature_recovery,
            cooling_rate=protocol.cooling_rate,
            stagnation_threshold=protocol.stagnation_threshold,
            fusion_weights=algorithm.fusion_weights,
            seed=int(seed),
            local_timing_mode=algorithm.local_timing_mode,
            repair_scope_mode=algorithm.repair_scope_mode,
            adaptive_reward_mode=algorithm.adaptive_reward_mode,
            compute_associations=algorithm.compute_associations,
        ),
        initial_solution=shared_initial.solution,
    )
    actual_time = time.perf_counter() - started
    best = result.best_solution
    issues = (
        validate_recovery_solution(instance, best)
        if best is not None else ()
    )
    valid = best is not None and not issues
    return {
        **common,
        "actual_time_s": actual_time,
        "shared_initial_time_s": shared_initial.time_s,
        "end_to_end_time_s": actual_time + shared_initial.time_s,
        "status": result.status,
        "solution_status": {
            "initial_status": result.initial_status,
            "initial_proven_optimal": result.initial_proven_optimal,
            "best_proven_optimal": result.best_proven_optimal,
            "best_recovery_count_optimal": result.best_recovery_count_optimal,
        },
        "proven_optimal": bool(
            result.best_proven_optimal
            and result.best_recovery_count_optimal
        ),
        "makespan": best.reported_makespan if valid else None,
        "recovery_count": best.reported_recovery_count if valid else None,
        "makespan_bound": None,
        "gap_to_bound": None,
        "validation_ok": valid,
        "violations": [
            f"{issue.code}: {issue.detail}" for issue in issues
        ],
        "best_solution": _solution_payload(best) if valid else None,
        "metrics": solution_metrics(instance, best) if valid else None,
        "initial_makespan": (
            shared_initial.solution.reported_makespan
            if shared_initial.solution else None
        ),
        "initial_recovery_count": (
            shared_initial.solution.reported_recovery_count
            if shared_initial.solution else None
        ),
        "termination_reason": result.termination_reason,
        "trace": list(result.trace),
        "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats,
    }


def load_completed_run_ids(path: str | Path) -> set[str]:
    target = Path(path)
    if not target.exists():
        return set()
    completed: set[str] = set()
    for line_number, line in enumerate(
        target.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{target}:{line_number}: invalid JSONL record"
            ) from exc
        run_id = payload.get("run_id")
        if not run_id:
            raise ValueError(f"{target}:{line_number}: missing run_id")
        if run_id in completed:
            raise ValueError(
                f"{target}:{line_number}: duplicate run_id {run_id}"
            )
        completed.add(run_id)
    return completed


def append_result_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append and flush one record immediately for interruption-safe resumes."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        record, ensure_ascii=False, sort_keys=True, default=str
    )
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    rows = []
    with target.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{target}:{line_number}: invalid JSONL record"
                ) from exc
    ids = [row.get("run_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{target}: duplicate run_id detected")
    return rows


def _sample_std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) >= 2 else 0.0


def summarize_records(
    records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = [dict(record) for record in records]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(
            (
                str(row["instance_id"]),
                str(row["algorithm"]),
                str(row.get("variant", "")),
            ),
            [],
        ).append(row)

    reference_by_instance: dict[str, dict[str, Any]] = {}
    for instance_id in {str(row["instance_id"]) for row in rows}:
        instance_rows = [
            row for row in rows
            if str(row["instance_id"]) == instance_id
            and row.get("validation_ok")
            and row.get("makespan") is not None
        ]
        proven = [
            row for row in instance_rows if row.get("proven_optimal")
        ]
        reference_pool = proven or instance_rows
        if reference_pool:
            best = min(
                reference_pool,
                key=lambda row: (
                    int(row["makespan"]),
                    int(row.get("recovery_count") or 0),
                ),
            )
            reference_by_instance[instance_id] = {
                "makespan": int(best["makespan"]),
                "recovery_count": int(best.get("recovery_count") or 0),
                "type": (
                    "PROVEN_OPTIMAL"
                    if proven else "BEST_KNOWN_REFERENCE"
                ),
            }

    summaries = []
    for (instance_id, algorithm, variant), group in sorted(grouped.items()):
        successful = [
            row for row in group
            if row.get("validation_ok") and row.get("makespan") is not None
        ]
        cmax_values = [int(row["makespan"]) for row in successful]
        recovery_values = [int(row["recovery_count"] or 0) for row in successful]
        time_values = [float(row["actual_time_s"]) for row in group]
        end_to_end_values = [float(row["end_to_end_time_s"]) for row in group]
        reference = reference_by_instance.get(instance_id)
        gaps = []
        if reference:
            gaps = [
                (value - reference["makespan"]) / reference["makespan"]
                for value in cmax_values
            ]
        best_row = (
            min(successful, key=lambda row: (
                int(row["makespan"]),
                int(row.get("recovery_count") or 0),
            ))
            if successful else None
        )
        worst_row = (
            max(successful, key=lambda row: (
                int(row["makespan"]),
                int(row.get("recovery_count") or 0),
            ))
            if successful else None
        )
        summaries.append({
            "instance_id": instance_id,
            "algorithm": algorithm,
            "variant": variant,
            "runs": len(group),
            "feasible_runs": len(successful),
            "feasible_rate": len(successful) / len(group) if group else 0.0,
            "optimal_runs": sum(bool(row.get("proven_optimal")) for row in group),
            "proven_optimal_rate": (
                sum(bool(row.get("proven_optimal")) for row in group) / len(group)
                if group else 0.0
            ),
            "cmax_mean": statistics.mean(cmax_values) if cmax_values else None,
            "cmax_std": _sample_std(cmax_values) if cmax_values else None,
            "cmax_median": statistics.median(cmax_values) if cmax_values else None,
            "cmax_best": min(cmax_values) if cmax_values else None,
            "cmax_worst": max(cmax_values) if cmax_values else None,
            "recovery_mean": (
                statistics.mean(recovery_values) if recovery_values else None
            ),
            "recovery_std": (
                _sample_std(recovery_values) if recovery_values else None
            ),
            "time_mean_s": statistics.mean(time_values),
            "time_std_s": _sample_std(time_values),
            "end_to_end_mean_s": statistics.mean(end_to_end_values),
            "reference_type": reference["type"] if reference else None,
            "reference_cmax": reference["makespan"] if reference else None,
            "mean_relative_gap": statistics.mean(gaps) if gaps else None,
            "std_relative_gap": _sample_std(gaps) if gaps else None,
            "best_run_id": best_row["run_id"] if best_row else None,
            "worst_run_id": worst_row["run_id"] if worst_row else None,
        })
    return summaries


def write_records_csv(path: str | Path, records: Iterable[Mapping[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_id",
        "experiment_group",
        "variant",
        "instance_id",
        "instance_hash",
        "instance_source",
        "algorithm",
        "seed",
        "time_budget_s",
        "actual_time_s",
        "shared_initial_time_s",
        "end_to_end_time_s",
        "status",
        "proven_optimal",
        "makespan",
        "recovery_count",
        "makespan_bound",
        "gap_to_bound",
        "validation_ok",
        "initial_makespan",
        "initial_recovery_count",
        "termination_reason",
    ]
    rows = list(records)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return target


def write_summary_csv(
    path: str | Path, summaries: Iterable[Mapping[str, Any]]
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = list(summaries)
    if not rows:
        target.write_text("", encoding="utf-8")
        return target
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target
