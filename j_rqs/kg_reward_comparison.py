"""Paired legacy/informative-reward KG-ALNS comparison driver."""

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
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from .kg_alns import run_kg_alns
from .kg_medium_benchmark import (
    INSTANCE_ROWS,
    algorithm_config,
    canonical_hash,
    file_hash,
    _assert_valid_solution,
    _solution_record,
    _trace_counts,
)
from .phase5_experiments import load_shared_initial, solution_to_dict
from .phase5_generator import load_instance
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_validation import validate_recovery_solution

SCHEMA = "KGRewardComparison/v1"
SEEDS = (101, 102, 103, 104, 105)
INSTANCE_LABELS = tuple(row[0] for row in INSTANCE_ROWS)
SOURCE = Path("work/phase6_medium_benchmark_v1")


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _solution_hash(solution) -> str:
    return canonical_hash(solution_to_dict(solution))


def _validate_source(source: Path):
    source_protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    instances = {}
    for label in INSTANCE_LABELS:
        instance_id = f"KG_MED_{label}"
        row = next((item for item in source_protocol["inputs"] if item["instance_id"] == instance_id), None)
        if row is None:
            raise ValueError(f"source protocol missing {instance_id}")
        instance_path = source / "instances" / f"{instance_id}.json"
        graph_path = source / "graphs" / f"{instance_id}.json"
        if file_hash(instance_path) != row["instance_file_sha256"]:
            raise ValueError(f"{instance_id}: instance hash mismatch")
        if file_hash(graph_path) != row["graph_file_sha256"]:
            raise ValueError(f"{instance_id}: graph hash mismatch")
        bundle = load_instance(instance_path)
        graph = ProcessKnowledgeGraph.load_json(graph_path)
        if bundle.instance_hash != row["instance_hash"] or graph.metadata.get("instance_id") != instance_id:
            raise ValueError(f"{instance_id}: semantic identity mismatch")
        instances[instance_id] = {"bundle": bundle, "graph": graph, "input": row}

    r1_rows = [json.loads(line) for line in (source / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    r1 = {}
    for row in r1_rows:
        if row.get("algorithm") != "A3_FULL_KG_JOINT":
            continue
        key = (row["instance_id"], int(row["seed"]))
        if key in r1:
            raise ValueError(f"duplicate R1 record {key}")
        if not row.get("validation_ok") or row.get("best_solution") is None:
            raise ValueError(f"invalid R1 record {key}")
        r1[key] = row
    if len(r1) != 40:
        raise ValueError(f"expected 40 valid R1 A3 records, got {len(r1)}")

    for instance_id, data in instances.items():
        for seed in SEEDS:
            initial_path = source / "initial_solutions" / f"{instance_id}_seed{seed}.json"
            initial = load_shared_initial(initial_path)
            if initial.solution is None or not initial.validation_ok:
                raise ValueError(f"{instance_id}/seed{seed}: invalid initial")
            if validate_recovery_solution(data["bundle"].instance, initial.solution):
                raise ValueError(f"{instance_id}/seed{seed}: initial validator failure")
            initial_hash = _solution_hash(initial.solution)
            stored = json.loads(initial_path.read_text(encoding="utf-8"))
            if stored.get("solution_sha256") != initial_hash:
                raise ValueError(f"{instance_id}/seed{seed}: initial file hash mismatch")
            source_rows = [row for row in r1_rows if row.get("instance_id") == instance_id and int(row.get("seed", -1)) == seed]
            if {row.get("initial_solution_sha256") for row in source_rows} != {initial_hash}:
                raise ValueError(f"{instance_id}/seed{seed}: R1 initial hash mismatch")
            for row in source_rows:
                if row.get("algorithm") in {"A1_RANDOM", "A2_LEGACY_KG", "A3_FULL_KG_JOINT"} and row.get("initial_solution_sha256") != initial_hash:
                    raise ValueError(f"{instance_id}/seed{seed}: algorithm initial hashes disagree")
            instances[instance_id][f"initial_{seed}"] = initial

    return source_protocol, instances, r1


def reward_configs(seed: int):
    legacy = algorithm_config("A3_FULL_KG_JOINT", seed)
    informative = replace(legacy, adaptive_reward_mode="informative_reward")
    return legacy, informative


def compare_config_fields(r1_config: Mapping[str, Any], r2_config: Mapping[str, Any]) -> bool:
    """Check the permitted legacy/informative one-field difference."""
    left, right = dict(r1_config), dict(r2_config)
    left.pop("adaptive_reward_mode", None)
    right.pop("adaptive_reward_mode", None)
    return left == right and r1_config.get("adaptive_reward_mode") == "legacy" and r2_config.get("adaptive_reward_mode") == "informative_reward"


def legacy_config_matches(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> bool:
    """Require an R1 source configuration to equal the executed legacy one."""
    return (
        dict(expected) == dict(actual)
        and expected.get("adaptive_reward_mode") == "legacy"
        and actual.get("adaptive_reward_mode") == "legacy"
    )


def _config_payload(config) -> dict[str, Any]:
    """Serialize the actually executed configuration for exact comparison."""
    if hasattr(config, "__dict__"):
        payload = dict(config.__dict__)
    else:
        payload = {
            field: getattr(config, field)
            for field in config.__dataclass_fields__
        }
    if "enabled_operators" in payload:
        payload["enabled_operators"] = list(payload["enabled_operators"])
    if payload.get("initial_operator_weights") is not None:
        payload["initial_operator_weights"] = dict(
            payload["initial_operator_weights"]
        )
    return payload


def _record_informative(bundle, graph, initial, seed, protocol_hash):
    config = reward_configs(seed)[1]
    config_payload = _config_payload(config)
    config_hash = canonical_hash(config_payload)
    run_id = f"{bundle.instance.instance_id}|seed{seed}|R2_INFORMATIVE|{config_hash[:16]}"
    if initial.solution is None:
        raise ValueError(f"{bundle.instance.instance_id}/seed{seed}: no initial solution")
    started = time.perf_counter()
    result = run_kg_alns(bundle.instance, config, initial_solution=initial.solution, graph=graph)
    elapsed = time.perf_counter() - started
    best_payload, best_validation = _solution_record(bundle.instance, result.best_solution)
    current_payload, current_validation = _solution_record(bundle.instance, result.current_solution)
    initial_cmax = initial.solution.reported_makespan
    best_cmax = result.best_solution.reported_makespan if result.best_solution else None
    improvement = initial_cmax - best_cmax if best_cmax is not None else None
    return {
        "schema": SCHEMA, "record_complete": True, "run_id": run_id,
        "protocol_hash": protocol_hash, "instance_id": bundle.instance.instance_id,
        "instance_hash": bundle.instance_hash, "seed": int(seed),
        "algorithm": "R2_INFORMATIVE", "algorithm_config": config_payload,
        "algorithm_config_hash": config_hash,
        "initial_solution_sha256": _solution_hash(initial.solution),
        "initial_cmax": initial_cmax,
        "initial_recovery_count": initial.solution.reported_recovery_count,
        "status": result.status, "validation_ok": best_validation is not None and current_validation is not None,
        "alns_time_s": elapsed, "iterations": result.iterations,
        "termination_reason": result.termination_reason,
        "best_cmax": best_cmax,
        "best_recovery_count": result.best_solution.reported_recovery_count if result.best_solution else None,
        "current_cmax": result.current_solution.reported_makespan if result.current_solution else None,
        "current_recovery_count": result.current_solution.reported_recovery_count if result.current_solution else None,
        "best_solution": best_payload, "current_solution": current_payload,
        "best_validation": best_validation, "current_validation": current_validation,
        "improvement": improvement,
        "improvement_percent": 100.0 * improvement / initial_cmax if improvement is not None and initial_cmax else None,
        "trace_counts": _trace_counts(result.trace), "trace": list(result.trace),
        "operator_stats": result.operator_stats, "weight_history": list(result.weight_history),
        "final_weights": result.final_weights, "errors": list(result.validation_issues),
    }


def _trace_operator_stats(row: Mapping[str, Any], group: str) -> list[dict[str, Any]]:
    trace = row.get("trace", [])
    operators = ("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint")
    result = []

    def actual_route_change_count(entry: Mapping[str, Any]) -> int:
        value = (entry.get("actual_decision_changes") or {}).get("route_changes")
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value or 0)
        if isinstance(value, (list, tuple, set, dict)):
            return int(len(value) > 0)
        return 0

    for operator in operators:
        entries = [item for item in trace if item.get("operator") == operator]
        rewards = [float(item["reward"]) for item in entries if item.get("reward") is not None]
        result.append({
            "run_id": row["run_id"], "instance_id": row["instance_id"], "seed": row["seed"],
            "group": group, "operator": operator, "selection_count": len(entries),
            "feasible_candidate_count": sum(bool(item.get("candidate_feasible")) for item in entries),
            "accepted_count": sum(bool(item.get("accepted")) for item in entries),
            "best_update_count": sum(bool(item.get("best_updated")) for item in entries),
            "kg_mode_a_count": sum(item.get("kg_actual_mode") == "A" for item in entries),
            "kg_mode_b_count": sum(item.get("kg_actual_mode") == "B" for item in entries),
            "requested_route_change_count": sum(bool(item.get("kg_route_change")) for item in entries),
            "actual_route_change_count": sum(actual_route_change_count(item) for item in entries),
            "kg_route_change_count": sum(bool(item.get("kg_route_change")) for item in entries),
            "kg_assignment_change_count": sum((item.get("actual_decision_changes") or {}).get("assignment_changes", 0) > 0 for item in entries),
            "kg_recovery_change_count": sum((item.get("actual_decision_changes") or {}).get("recovery_changes", 0) > 0 for item in entries),
            "same_as_current_count": sum(bool(item.get("candidate_same_as_current")) for item in entries),
            "avg_iteration_time_s": statistics.mean([float(item.get("iteration_time_s", 0.0)) for item in entries]) if entries else None,
            "reward_total": sum(rewards) if rewards else 0.0,
            "reward_types": json.dumps(dict(sorted({str(k): sum(item.get("reward_type") == k for item in entries) for k in {item.get("reward_type") for item in entries if item.get("reward_type") is not None}}.items())), sort_keys=True),
        })
    return result


def _lex_compare(r1, r2):
    if r1.get("best_cmax") is None or r2.get("best_cmax") is None:
        return None
    a = (int(r1["best_cmax"]), int(r1.get("best_recovery_count") or 0))
    b = (int(r2["best_cmax"]), int(r2.get("best_recovery_count") or 0))
    return "R2_WIN" if a > b else "R1_WIN" if a < b else "TIE"


def build_pair_row(r1, r2):
    cmax_diff = int(r1["best_cmax"]) - int(r2["best_cmax"]) if r1.get("best_cmax") is not None and r2.get("best_cmax") is not None else None
    rec_diff = int(r1["best_recovery_count"]) - int(r2["best_recovery_count"]) if r1.get("best_recovery_count") is not None and r2.get("best_recovery_count") is not None else None
    return {"instance_id": r1["instance_id"], "seed": r1["seed"], "r1_run_id": r1["run_id"], "r2_run_id": r2["run_id"],
            "r1_cmax": r1.get("best_cmax"), "r2_cmax": r2.get("best_cmax"), "cmax_diff_r1_minus_r2": cmax_diff,
            "r1_recovery_count": r1.get("best_recovery_count"), "r2_recovery_count": r2.get("best_recovery_count"),
            "recovery_diff_r1_minus_r2": rec_diff, "r1_improvement_percent": r1.get("improvement_percent"),
            "r2_improvement_percent": r2.get("improvement_percent"), "lexicographic_result": _lex_compare(r1, r2),
            "both_valid": bool(r1.get("validation_ok") and r2.get("validation_ok"))}


def validate_unique_run_ids(rows):
    ids = [row.get("run_id") for row in rows]
    if any(not run_id for run_id in ids):
        raise ValueError("run record missing run_id")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate R2 run_id")
    return set(ids)


def _write_csv(path: Path, rows: list[dict[str, Any]]):
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def run_comparison(output: str | Path, *, resume=False):
    target = Path(output)
    if target.exists() and not resume:
        raise FileExistsError(f"output already exists; use --resume: {target}")
    source_protocol, instances, r1 = _validate_source(SOURCE)
    input_hashes = [{"instance_id": value["input"]["instance_id"], "instance_hash": value["input"]["instance_hash"], "instance_file_sha256": value["input"]["instance_file_sha256"], "graph_file_sha256": value["input"]["graph_file_sha256"]} for value in instances.values()]
    protocol = {"schema": SCHEMA, "source": str(SOURCE), "source_protocol_hash": canonical_hash(source_protocol), "source_runs_sha256": file_hash(SOURCE / "runs.jsonl"), "git_baseline": _git_head(), "python": sys.version, "platform": platform.platform(), "seeds": list(SEEDS), "instances": list(INSTANCE_LABELS), "expected_runs": 40, "solver_config": {"total_time_limit_s": 60.0, "repair_time_limit_s": 2.0, "max_iterations": 10000, "workers": 1, "kg_joint_route_policy": "alternate", "adaptive_weights": True, "weight_update_period": 5, "reaction_factor": 0.3, "exploration_probability": 0.05, "cooling_rate": 0.97}, "algorithm_groups": {"R1": "A3_FULL_KG_JOINT / legacy (read-only source records)", "R2": "A3_FULL_KG_JOINT / informative_reward"}, "input_hashes": input_hashes}
    protocol_hash = canonical_hash(protocol)
    protocol["protocol_hash"] = protocol_hash
    if target.exists():
        stored = json.loads((target / "protocol.json").read_text(encoding="utf-8"))
        stored_hash = stored.pop("protocol_hash", None); current_hash = protocol.pop("protocol_hash")
        if stored_hash != current_hash or stored != protocol:
            raise ValueError("existing reward comparison protocol mismatch")
        protocol["protocol_hash"] = current_hash
    else:
        target.mkdir(parents=True)
        (target / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    runs_path = target / "runs_informative.jsonl"
    existing = []
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip(): existing.append(json.loads(line))
    done = validate_unique_run_ids(existing)
    for label in INSTANCE_LABELS:
        instance_id = f"KG_MED_{label}"
        for seed in SEEDS:
            expected_config = dict(r1[(instance_id, seed)]["algorithm_config"])
            legacy, informative = reward_configs(seed)
            legacy_payload = _config_payload(legacy)
            informative_payload = _config_payload(informative)
            if not legacy_config_matches(expected_config, legacy_payload):
                raise ValueError(f"{instance_id}/seed{seed}: R1 config mismatch")
            if not compare_config_fields(legacy_payload, informative_payload):
                raise ValueError(f"{instance_id}/seed{seed}: R1/R2 config mismatch")
            expected_id_prefix = f"{instance_id}|seed{seed}|R2_INFORMATIVE|"
            if any(row["run_id"].startswith(expected_id_prefix) for row in existing):
                continue
            record = _record_informative(instances[instance_id]["bundle"], instances[instance_id]["graph"], instances[instance_id][f"initial_{seed}"], seed, protocol_hash)
            append_jsonl(runs_path, record)
            existing.append(record); done.add(record["run_id"])
            print(f"[{len(existing)}/40] {instance_id} seed{seed} {record['status']}", flush=True)
    validate_unique_run_ids(existing)
    r2 = { (row["instance_id"], int(row["seed"])): row for row in existing }
    if len(r2) != 40:
        raise ValueError(f"expected 40 R2 records, got {len(r2)}")
    pairs = [build_pair_row(r1[key], r2[key]) for key in sorted(r1)]
    op_rows = []
    for key in sorted(r1):
        op_rows.extend(_trace_operator_stats(r1[key], "R1_LEGACY"))
        op_rows.extend(_trace_operator_stats(r2[key], "R2_INFORMATIVE"))
    _write_csv(target / "paired_comparison.csv", pairs)
    _write_csv(target / "operator_statistics.csv", op_rows)
    lex = {key: sum(row["lexicographic_result"] == key for row in pairs) for key in ("R1_WIN", "TIE", "R2_WIN")}
    def agg(group):
        rows = [r1[key] if group == "R1" else r2[key] for key in sorted(r1)]
        vals = [int(x["best_cmax"]) for x in rows if x.get("validation_ok") and x.get("best_cmax") is not None]
        rec = [int(x["best_recovery_count"]) for x in rows if x.get("validation_ok") and x.get("best_recovery_count") is not None]
        imp = [float(x["improvement_percent"]) for x in rows if x.get("improvement_percent") is not None]
        return {"count": len(rows), "valid_count": len(vals), "cmax_mean": statistics.mean(vals) if vals else None, "cmax_sample_stdev": statistics.stdev(vals) if len(vals) > 1 else (0.0 if vals else None), "recovery_mean": statistics.mean(rec) if rec else None, "improvement_percent_mean": statistics.mean(imp) if imp else None, "runtime_mean_s": statistics.mean(float(x.get("alns_time_s", 0.0)) for x in rows), "iterations_mean": statistics.mean(int(x.get("iterations", 0)) for x in rows)}
    summary = {"record_count_r1": len(r1), "record_count_r2": len(r2), "r1": agg("R1"), "r2": agg("R2"), "paired_lexicographic_counts": lex, "output_hashes": {}}
    summary["output_hashes"]["runs_informative.jsonl"] = file_hash(runs_path); summary["output_hashes"]["paired_comparison.csv"] = file_hash(target / "paired_comparison.csv"); summary["output_hashes"]["operator_statistics.csv"] = file_hash(target / "operator_statistics.csv")
    (target / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    validation = {"protocol_hash": protocol_hash, "r1_valid_count": sum(bool(row.get("validation_ok")) for row in r1.values()), "r2_valid_count": sum(bool(row.get("validation_ok")) for row in r2.values()), "pair_count": len(pairs), "all_r2_candidates_independently_valid": all(bool(row.get("validation_ok")) for row in r2.values()), "r2_runs_sha256": file_hash(runs_path)}
    (target / "validation_report.json").write_text(json.dumps(validation, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def append_jsonl(path: Path, row: Mapping[str, Any]):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False)); handle.write("\n"); handle.flush(); os.fsync(handle.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv); run_comparison(args.output, resume=args.resume); return 0


if __name__ == "__main__":
    raise SystemExit(main())
