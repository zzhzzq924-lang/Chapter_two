"""Reproducible 120-run KG-ALNS medium benchmark.

This module is an experiment driver only.  It composes the existing instance
generator, process graph, shared-initial solver, KG-ALNS implementation and
independent validator without changing their algorithms.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from .knowledge_neighborhoods import NEIGHBORHOOD_TYPES
from .kg_alns import KGALNSConfig, KGALNSResult, run_kg_alns
from .phase5_experiments import (
    ExperimentProtocol,
    SharedInitial,
    load_shared_initial,
    prepare_shared_initial,
    solution_from_dict,
    solution_to_dict,
    write_shared_initial,
)
from .phase5_generator import (
    GeneratedPhase5Instance,
    Phase5GeneratorSpec,
    generate_phase5_instance,
    load_instance,
    validate_generated_instance,
    write_instance,
)
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_validation import (
    recompute_recovery_metrics,
    validate_recovery_solution,
)

SCHEMA_VERSION = "KGMediumBenchmark/v1"
SEEDS = (101, 102, 103, 104, 105)
INSTANCE_ROWS = (
    ("M01", 10, 10, 2101), ("M02", 10, 12, 2102),
    ("M03", 12, 10, 2103), ("M04", 12, 12, 2104),
    ("M05", 14, 12, 2105), ("M06", 14, 14, 2106),
    ("M07", 16, 12, 2107), ("M08", 16, 16, 2108),
)
ALGORITHM_ORDER = ("A1_RANDOM", "A2_LEGACY_KG", "A3_FULL_KG_JOINT")
GROUP_DEFINITIONS = {
    "A1_RANDOM": "random operator only; no association analysis; no graph",
    "A2_LEGACY_KG": "all legacy knowledge operators; association analysis; no graph",
    "A3_FULL_KG_JOINT": "legacy operators plus kg_joint; association analysis; frozen graph",
}
FORMAL_PROTOCOL = ExperimentProtocol(
    shared_initial_time_limit_s=20.0,
    total_time_limit_s=60.0,
    max_iterations=10000,
    repair_time_limit_s=2.0,
    workers=1,
    weight_update_period=5,
    reaction_factor=0.3,
    initial_temperature_cmax=10.0,
    initial_temperature_recovery=1.0,
    cooling_rate=0.97,
    stagnation_threshold=10,
)


def instance_specs() -> tuple[Phase5GeneratorSpec, ...]:
    return tuple(
        Phase5GeneratorSpec(
            instance_id=f"KG_MED_{label}", seed=seed,
            num_jobs=jobs, num_machines=machines, routes_per_job=3,
            features_per_job=(2, 3), sharing_strength=0.6,
            current_qualification_ratio=0.55,
            recovery_qualification_ratio=0.65, recovery_limit=3,
            precedence_complexity=0.5, base_time_range=(3, 10),
            time_heterogeneity=0.25,
            source="SYNTHETIC_GENERIC_MACHINING",
            tags=("KG_MEDIUM_BENCHMARK_V1", label),
        )
        for label, jobs, machines, seed in INSTANCE_ROWS
    )


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def solution_hash(solution: RecoverySolution) -> str:
    return canonical_hash(solution_to_dict(solution))


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _ortools_version() -> str:
    try:
        import ortools  # type: ignore
        return str(ortools.__version__)
    except (ImportError, AttributeError):
        return "UNAVAILABLE"


def algorithm_config(algorithm: str, seed: int) -> KGALNSConfig:
    common = dict(
        seed=int(seed), max_iterations=10000, total_time_limit_s=60.0,
        repair_time_limit_s=2.0, adaptive_weights=True,
        weight_update_period=5, reaction_factor=0.3,
        exploration_probability=0.05, initial_temperature_cmax=10.0,
        initial_temperature_recovery=1.0, cooling_rate=0.97,
        stagnation_threshold=10, accept_equal=True,
        local_timing_mode="global_resequence",
        repair_scope_mode="global_resequence",
        adaptive_reward_mode="legacy",
    )
    if algorithm == "A1_RANDOM":
        return KGALNSConfig(
            **common, enabled_operators=("random",),
            compute_associations=False,
        )
    if algorithm == "A2_LEGACY_KG":
        return KGALNSConfig(
            **common, enabled_operators=tuple(NEIGHBORHOOD_TYPES),
            compute_associations=True,
        )
    if algorithm == "A3_FULL_KG_JOINT":
        return KGALNSConfig(
            **common,
            enabled_operators=tuple(NEIGHBORHOOD_TYPES) + ("kg_joint",),
            compute_associations=True, kg_joint_route_policy="alternate",
        )
    raise ValueError(f"unknown algorithm {algorithm}")


def config_payload(config: KGALNSConfig) -> dict[str, Any]:
    payload = asdict(config)
    payload["enabled_operators"] = list(config.enabled_operators)
    if config.initial_operator_weights is not None:
        payload["initial_operator_weights"] = dict(config.initial_operator_weights)
    return payload


def _instance_observed_statistics(instance: RecoveryInstance) -> dict[str, Any]:
    category_jobs: dict[str, set[int]] = {}
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                category_jobs.setdefault(operation.category_id, set()).add(job.job_id)
    return {
        "num_jobs": instance.num_jobs,
        "num_machines": instance.num_machines,
        "num_routes": sum(len(job.routes) for job in instance.jobs),
        "recovery_limit": instance.recovery_limit,
        "recoverable_qualification_pairs": sum(
            len(machines) for machines in instance.capability.recoverable.values()
        ),
        "cross_job_shared_category_count": sum(
            len(jobs) >= 2 for jobs in category_jobs.values()
        ),
    }


def freeze_instance_and_graph(
    output: Path, spec: Phase5GeneratorSpec,
) -> tuple[GeneratedPhase5Instance, ProcessKnowledgeGraph, dict[str, Any]]:
    instance_path = output / "instances" / f"{spec.instance_id}.json"
    graph_path = output / "graphs" / f"{spec.instance_id}.json"
    generated = generate_phase5_instance(spec)
    validation = validate_generated_instance(generated)
    if not validation["ok"]:
        raise ValueError(f"{spec.instance_id}: invalid generated instance: {validation['errors']}")
    write_instance(instance_path, generated)
    loaded = load_instance(instance_path)
    if loaded.instance_hash != generated.instance_hash:
        raise ValueError(f"{spec.instance_id}: instance reload hash mismatch")
    observed = _instance_observed_statistics(loaded.instance)
    expected = {
        "num_jobs": spec.num_jobs, "num_machines": spec.num_machines,
        "num_routes": spec.num_jobs * spec.routes_per_job,
        "recovery_limit": 3,
    }
    for key, value in expected.items():
        if observed[key] != value:
            raise ValueError(
                f"{spec.instance_id}: {key}={observed[key]} expected {value}"
            )
    graph_started = time.perf_counter()
    graph = ProcessKnowledgeGraph.from_recovery_instance(loaded.instance)
    graph_build_time = time.perf_counter() - graph_started
    graph.write_json(graph_path)
    loaded_graph = ProcessKnowledgeGraph.load_json(graph_path)
    if loaded_graph.metadata.get("instance_id") != spec.instance_id:
        raise ValueError(f"{spec.instance_id}: graph instance_id mismatch")
    return loaded, loaded_graph, {
        "instance_id": spec.instance_id,
        "instance_hash": loaded.instance_hash,
        "instance_file_sha256": file_hash(instance_path),
        "instance_path": str(instance_path.as_posix()),
        "graph_file_sha256": file_hash(graph_path),
        "graph_path": str(graph_path.as_posix()),
        "graph_build_time_s": graph_build_time,
        "graph_nodes": len(loaded_graph.nodes),
        "graph_edges": len(loaded_graph.edges),
        "generator_statistics": loaded.statistics,
        "observed_statistics": observed,
    }


def _protocol_payload(input_rows: list[dict[str, Any]]) -> dict[str, Any]:
    configurations = {
        algorithm: config_payload(algorithm_config(algorithm, SEEDS[0]))
        for algorithm in ALGORITHM_ORDER
    }
    for payload in configurations.values():
        payload["seed"] = "PER_RUN_SEED"
    return {
        "schema": SCHEMA_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_baseline": _git_head(),
        "python": sys.version,
        "platform": platform.platform(),
        "ortools": _ortools_version(),
        "seeds": list(SEEDS),
        "run_order": "M01..M08, seed 101..105, A1/A2/A3",
        "expected_runs": 120,
        "shared_initial_protocol": FORMAL_PROTOCOL.as_dict(),
        "algorithm_configurations": configurations,
        "group_definitions": GROUP_DEFINITIONS,
        "instance_specs": [asdict(spec) for spec in instance_specs()],
        "inputs": input_rows,
    }


def _protocol_comparison(payload: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(payload))
    result.pop("created_utc", None)
    return result


def _load_frozen_inputs(
    output: Path, protocol: Mapping[str, Any],
) -> dict[str, tuple[GeneratedPhase5Instance, ProcessKnowledgeGraph, dict[str, Any]]]:
    loaded: dict[str, tuple[GeneratedPhase5Instance, ProcessKnowledgeGraph, dict[str, Any]]] = {}
    for row in protocol["inputs"]:
        instance_path = output / "instances" / f"{row['instance_id']}.json"
        graph_path = output / "graphs" / f"{row['instance_id']}.json"
        if file_hash(instance_path) != row["instance_file_sha256"]:
            raise ValueError(f"{row['instance_id']}: frozen instance file hash mismatch")
        if file_hash(graph_path) != row["graph_file_sha256"]:
            raise ValueError(f"{row['instance_id']}: frozen graph file hash mismatch")
        bundle = load_instance(instance_path)
        graph = ProcessKnowledgeGraph.load_json(graph_path)
        if bundle.instance_hash != row["instance_hash"]:
            raise ValueError(f"{row['instance_id']}: instance semantic hash mismatch")
        if graph.metadata.get("instance_id") != row["instance_id"]:
            raise ValueError(f"{row['instance_id']}: graph instance_id mismatch")
        loaded[row["instance_id"]] = (bundle, graph, dict(row))
    return loaded


def _initial_path(output: Path, instance_id: str, seed: int) -> Path:
    return output / "initial_solutions" / f"{instance_id}_seed{seed}.json"


def obtain_shared_initial(
    output: Path, bundle: GeneratedPhase5Instance, seed: int, *, resume: bool,
) -> tuple[SharedInitial, str | None]:
    path = _initial_path(output, bundle.instance.instance_id, seed)
    if path.exists():
        if not resume:
            raise FileExistsError(f"unexpected existing initial file {path}")
        initial = load_shared_initial(path)
        if initial.instance_hash != bundle.instance_hash:
            raise ValueError(f"{path}: initial instance hash mismatch")
        stored = json.loads(path.read_text(encoding="utf-8"))
        stored_hash = stored.get("solution_sha256")
        actual_hash = solution_hash(initial.solution) if initial.solution else None
        if stored_hash != actual_hash:
            raise ValueError(f"{path}: initial solution hash mismatch")
        if initial.solution is not None:
            _assert_valid_solution(bundle.instance, initial.solution, "shared initial")
        return initial, actual_hash
    initial = prepare_shared_initial(
        bundle.instance, FORMAL_PROTOCOL, seed=seed,
        instance_hash=bundle.instance_hash,
    )
    if initial.solution is not None:
        _assert_valid_solution(bundle.instance, initial.solution, "shared initial")
    write_shared_initial(path, initial)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["solution_sha256"] = (
        solution_hash(initial.solution) if initial.solution else None
    )
    payload["seed"] = int(seed)
    payload["initial_proven_optimal"] = initial.status == "OPTIMAL"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return initial, payload["solution_sha256"]


def _assert_valid_solution(
    instance: RecoveryInstance, solution: RecoverySolution, label: str,
) -> dict[str, Any]:
    issues = validate_recovery_solution(instance, solution)
    recomputed_cmax, recomputed_count, used = recompute_recovery_metrics(
        instance, solution
    )
    errors = [f"{issue.code}: {issue.detail}" for issue in issues]
    if recomputed_cmax != solution.reported_makespan:
        errors.append(
            f"reported makespan {solution.reported_makespan} != {recomputed_cmax}"
        )
    if recomputed_count != solution.reported_recovery_count:
        errors.append(
            f"reported recovery {solution.reported_recovery_count} != {recomputed_count}"
        )
    if errors:
        raise ValueError(f"{label} validation failed: {errors}")
    return {
        "ok": True, "cmax": recomputed_cmax,
        "recovery_count": recomputed_count,
        "used_recovered_pairs": [list(pair) for pair in sorted(used)],
    }


def make_run_id(instance_id: str, seed: int, algorithm: str, config_hash: str) -> str:
    return f"{instance_id}|seed{seed}|{algorithm}|{config_hash[:16]}"


def _trace_counts(trace: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(trace)
    accepted = [row for row in rows if row.get("accepted")]
    changes = {"route_changes": 0, "assignment_changes": 0, "recovery_changes": 0}
    for row in accepted:
        actual = row.get("actual_decision_changes") or {}
        for key in changes:
            value = actual.get(key, 0)
            if isinstance(value, (list, tuple, dict, set)):
                value = len(value)
            changes[key] += int(value or 0)
    kg_rows = [row for row in rows if row.get("operator") == "kg_joint"]
    return {
        "feasible_candidate_count": sum(bool(row.get("candidate_feasible")) for row in rows),
        "accepted_count": len(accepted),
        "best_update_count": sum(bool(row.get("best_updated")) for row in rows),
        "accepted_actual_changes": changes,
        "kg_joint_uses": len(kg_rows),
        "kg_no_legal_action_count": sum(
            row.get("kg_action_status") in {
                "NO_JOINT_ACTION", "NO_SUPPORTED_ACTION", "NO_ROUTE_CANDIDATE",
            }
            for row in kg_rows
        ),
        "kg_mode_a_attempts": sum(row.get("kg_requested_mode") == "A" for row in kg_rows),
        "kg_mode_b_attempts": sum(row.get("kg_requested_mode") == "B" for row in kg_rows),
        "kg_actual_mode_a": sum(row.get("kg_actual_mode") == "A" for row in kg_rows),
        "kg_actual_mode_b": sum(row.get("kg_actual_mode") == "B" for row in kg_rows),
        "kg_mask_audit_statuses": {
            str(status): sum(row.get("kg_mask_audit_status") == status for row in kg_rows)
            for status in sorted({row.get("kg_mask_audit_status") for row in kg_rows if row.get("kg_mask_audit_status")})
        },
    }


def _solution_record(instance: RecoveryInstance, solution: RecoverySolution | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if solution is None:
        return None, None
    validation = _assert_valid_solution(instance, solution, "ALNS solution")
    return solution_to_dict(solution), validation


def run_record(
    bundle: GeneratedPhase5Instance,
    graph: ProcessKnowledgeGraph,
    input_row: Mapping[str, Any],
    initial: SharedInitial,
    initial_sha: str | None,
    seed: int,
    algorithm: str,
    protocol_hash: str,
) -> dict[str, Any]:
    config = algorithm_config(algorithm, seed)
    config_data = config_payload(config)
    config_hash = canonical_hash(config_data)
    common = {
        "schema": SCHEMA_VERSION,
        "record_complete": True,
        "run_id": make_run_id(bundle.instance.instance_id, seed, algorithm, config_hash),
        "protocol_hash": protocol_hash,
        "instance_id": bundle.instance.instance_id,
        "instance_hash": bundle.instance_hash,
        "instance_file_sha256": input_row["instance_file_sha256"],
        "graph_file_sha256": input_row["graph_file_sha256"],
        "initial_solution_sha256": initial_sha,
        "seed": int(seed), "algorithm": algorithm,
        "algorithm_config": config_data, "algorithm_config_hash": config_hash,
        "initial_status": initial.status,
        "initial_time_s": initial.time_s,
        "initial_proven_optimal": initial.status == "OPTIMAL",
        "initial_validation_ok": initial.validation_ok,
        "initial_cmax": initial.solution.reported_makespan if initial.solution else None,
        "initial_recovery_count": initial.solution.reported_recovery_count if initial.solution else None,
    }
    if initial.solution is None:
        return {
            **common, "status": "NO_FEASIBLE_INITIAL",
            "alns_time_s": 0.0, "end_to_end_time_s": initial.time_s,
            "iterations": 0, "termination_reason": "no feasible initial solution",
            "validation_ok": False, "best_cmax": None, "best_recovery_count": None,
            "current_cmax": None, "current_recovery_count": None,
            "best_solution": None, "current_solution": None,
            "best_validation": None, "current_validation": None,
            "improvement": None, "improvement_percent": None,
            "trace_counts": _trace_counts(()), "trace": [],
            "operator_stats": {}, "weight_history": [], "final_weights": {},
            "errors": list(initial.issues),
        }
    started = time.perf_counter()
    result = run_kg_alns(
        bundle.instance, config, initial_solution=initial.solution,
        graph=graph if algorithm == "A3_FULL_KG_JOINT" else None,
    )
    alns_time = time.perf_counter() - started
    best_payload, best_validation = _solution_record(bundle.instance, result.best_solution)
    current_payload, current_validation = _solution_record(bundle.instance, result.current_solution)
    best_cmax = result.best_solution.reported_makespan if result.best_solution else None
    improvement = (
        initial.solution.reported_makespan - best_cmax
        if best_cmax is not None else None
    )
    initial_cmax = initial.solution.reported_makespan
    return {
        **common, "status": result.status,
        "alns_time_s": alns_time,
        "reported_total_time_s": result.total_time_s,
        "end_to_end_time_s": initial.time_s + alns_time,
        "iterations": result.iterations,
        "termination_reason": result.termination_reason,
        "validation_ok": best_validation is not None and current_validation is not None,
        "best_cmax": best_cmax,
        "best_recovery_count": result.best_solution.reported_recovery_count if result.best_solution else None,
        "current_cmax": result.current_solution.reported_makespan if result.current_solution else None,
        "current_recovery_count": result.current_solution.reported_recovery_count if result.current_solution else None,
        "best_solution": best_payload, "current_solution": current_payload,
        "best_validation": best_validation, "current_validation": current_validation,
        "improvement": improvement,
        "improvement_percent": (
            100.0 * improvement / initial_cmax if improvement is not None and initial_cmax else None
        ),
        "trace_counts": _trace_counts(result.trace),
        "trace": list(result.trace), "operator_stats": result.operator_stats,
        "weight_history": list(result.weight_history),
        "final_weights": result.final_weights,
        "errors": list(result.validation_issues),
    }


def read_runs(path: Path, *, protocol_hash: str | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: corrupt JSONL") from exc
            if not row.get("record_complete") or not row.get("run_id"):
                raise ValueError(f"{path}:{line_number}: incomplete run record")
            if protocol_hash and row.get("protocol_hash") != protocol_hash:
                raise ValueError(f"{path}:{line_number}: protocol hash mismatch")
            rows.append(row)
    ids = [row["run_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate run_id")
    return rows


def append_run(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def summarize_runs(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in records:
        groups.setdefault((str(row["instance_id"]), str(row["algorithm"])), []).append(row)
    summaries = []
    for (instance_id, algorithm), group in sorted(groups.items()):
        valid = [row for row in group if row.get("validation_ok") and row.get("best_cmax") is not None]
        cmax = [int(row["best_cmax"]) for row in valid]
        recovery = [int(row["best_recovery_count"]) for row in valid]
        runtime = [float(row["alns_time_s"]) for row in group]
        improvements = [float(row["improvement_percent"]) for row in valid if row.get("improvement_percent") is not None]
        summaries.append({
            "instance_id": instance_id, "algorithm": algorithm,
            "run_count": len(group), "valid_count": len(valid),
            "valid_rate": len(valid) / len(group) if group else None,
            "cmax_mean": statistics.mean(cmax) if cmax else None,
            "cmax_sample_stdev": statistics.stdev(cmax) if len(cmax) >= 2 else (0.0 if cmax else None),
            "cmax_min": min(cmax) if cmax else None,
            "cmax_max": max(cmax) if cmax else None,
            "recovery_mean": statistics.mean(recovery) if recovery else None,
            "actual_runtime_mean_s": statistics.mean(runtime) if runtime else None,
            "improvement_rate_mean_percent": statistics.mean(improvements) if improvements else None,
        })
    return summaries


def paired_comparisons(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_key = {
        (row["instance_id"], int(row["seed"]), row["algorithm"]): row
        for row in records
    }
    result = []
    for instance_id in [f"KG_MED_{row[0]}" for row in INSTANCE_ROWS]:
        for seed in SEEDS:
            a3 = by_key.get((instance_id, seed, "A3_FULL_KG_JOINT"))
            row = {"instance_id": instance_id, "seed": seed}
            for baseline, label in (("A2_LEGACY_KG", "A3_minus_A2"), ("A1_RANDOM", "A3_minus_A1")):
                other = by_key.get((instance_id, seed, baseline))
                valid = bool(a3 and other and a3.get("validation_ok") and other.get("validation_ok") and a3.get("best_cmax") is not None and other.get("best_cmax") is not None)
                row[f"{label}_paired_valid"] = valid
                row[f"{label}_delta_cmax"] = int(other["best_cmax"]) - int(a3["best_cmax"]) if valid else None
                row[f"{label}_delta_recovery"] = int(other["best_recovery_count"]) - int(a3["best_recovery_count"]) if valid else None
            result.append(row)
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _write_final_outputs(output: Path, records: list[dict[str, Any]], protocol_hash: str) -> None:
    summaries = summarize_runs(records)
    pairs = paired_comparisons(records)
    _write_csv(output / "per_instance_summary.csv", summaries)
    _write_csv(output / "paired_comparison.csv", pairs)
    report = {
        "schema": SCHEMA_VERSION, "protocol_hash": protocol_hash,
        "expected_runs": 120, "actual_runs": len(records),
        "unique_run_ids": len({row["run_id"] for row in records}),
        "complete": len(records) == 120,
        "valid_runs": sum(bool(row.get("validation_ok")) for row in records),
        "no_feasible_initial_runs": sum(row.get("status") == "NO_FEASIBLE_INITIAL" for row in records),
        "invalid_run_ids": [row["run_id"] for row in records if row.get("status") != "NO_FEASIBLE_INITIAL" and not row.get("validation_ok")],
        "output_hashes": {
            "runs.jsonl": file_hash(output / "runs.jsonl"),
            "per_instance_summary.csv": file_hash(output / "per_instance_summary.csv"),
            "paired_comparison.csv": file_hash(output / "paired_comparison.csv"),
        },
    }
    (output / "validation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def run_benchmark(output: str | Path, *, resume: bool = False) -> None:
    target = Path(output)
    protocol_path = target / "protocol.json"
    if resume:
        if not protocol_path.exists():
            raise FileNotFoundError("--resume requires an existing protocol.json")
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if protocol.get("schema") != SCHEMA_VERSION:
            raise ValueError("existing protocol schema mismatch")
        frozen = _load_frozen_inputs(target, protocol)
        expected = _protocol_payload([dict(row) for row in protocol["inputs"]])
        expected["git_baseline"] = protocol.get("git_baseline")
        expected["python"] = protocol.get("python")
        expected["platform"] = protocol.get("platform")
        expected["ortools"] = protocol.get("ortools")
        if _protocol_comparison(expected) != _protocol_comparison(protocol):
            raise ValueError("existing output protocol does not match formal protocol")
    else:
        if target.exists():
            raise FileExistsError(f"output already exists; use --resume: {target}")
        target.mkdir(parents=True)
        input_rows = []
        frozen = {}
        for spec in instance_specs():
            bundle, graph, row = freeze_instance_and_graph(target, spec)
            frozen[spec.instance_id] = (bundle, graph, row)
            input_rows.append(row)
        protocol = _protocol_payload(input_rows)
        protocol_path.write_text(
            json.dumps(protocol, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
    protocol_hash = canonical_hash(protocol)
    runs_path = target / "runs.jsonl"
    existing = read_runs(runs_path, protocol_hash=protocol_hash)
    completed = {row["run_id"] for row in existing}
    for label, _, _, _ in INSTANCE_ROWS:
        instance_id = f"KG_MED_{label}"
        bundle, graph, input_row = frozen[instance_id]
        for seed in SEEDS:
            initial, initial_sha = obtain_shared_initial(
                target, bundle, seed, resume=resume,
            )
            for algorithm in ALGORITHM_ORDER:
                config_hash = canonical_hash(config_payload(algorithm_config(algorithm, seed)))
                run_id = make_run_id(instance_id, seed, algorithm, config_hash)
                if run_id in completed:
                    continue
                record = run_record(
                    bundle, graph, input_row, initial, initial_sha,
                    seed, algorithm, protocol_hash,
                )
                append_run(runs_path, record)
                completed.add(run_id)
                print(
                    f"[{len(completed)}/120] {run_id} {record['status']} "
                    f"best={record['best_cmax']}", flush=True,
                )
    records = read_runs(runs_path, protocol_hash=protocol_hash)
    _write_final_outputs(target, records, protocol_hash)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    run_benchmark(args.output, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
