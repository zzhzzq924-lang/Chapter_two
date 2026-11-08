"""Read-only audit of saved 180-second KG-ALNS comparison runs.

This module never invokes ALNS or CP-SAT.  It reports only fields that are
actually present in the saved JSONL records and explicitly marks missing
iteration-level telemetry.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path


INPUTS = (
    Path("work/kg_alns_comparison_180s_v1/runs.jsonl"),
    Path("work/kg_alns_comparison_180s_extend_v1/runs.jsonl"),
    Path("reports/kg_alns_comparison_180s_v1/README.md"),
    Path("reports/kg_alns_comparison_180s_v1/comparison_results.csv"),
    Path("reports/kg_alns_comparison_180s_v1/experiment_protocol.json"),
    Path("reports/kg_alns_comparison_180s_v1/validation_report.json"),
)
DEFAULT_OUTPUT = Path("reports/kg_alns_search_efficiency_audit_v1")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def load_rows() -> list[dict]:
    rows = []
    for path in INPUTS[:2]:
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if len(rows) != 32:
        raise ValueError(f"expected 32 saved runs, found {len(rows)}")
    return rows


def lex_key(row: dict) -> tuple[int, int]:
    return int(row["cmax"]), int(row["recovery_count"])


def pairwise_kg_random(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        if row["algorithm"] in {"KG-ALNS-B1", "Random-ALNS"}:
            grouped[(row["instance_id"], int(row["seed"]), row["algorithm"])] = row
    result = []
    for instance_seed in sorted({key[:2] for key in grouped}):
        kg = grouped[(*instance_seed, "KG-ALNS-B1")]
        random = grouped[(*instance_seed, "Random-ALNS")]
        kg_key, random_key = lex_key(kg), lex_key(random)
        result.append(
            {
                "instance_id": instance_seed[0],
                "seed": instance_seed[1],
                "kg_cmax": kg["cmax"],
                "kg_recovery_count": kg["recovery_count"],
                "random_cmax": random["cmax"],
                "random_recovery_count": random["recovery_count"],
                "kg_minus_random_cmax": kg["cmax"] - random["cmax"],
                "kg_minus_random_recovery_count": kg["recovery_count"] - random["recovery_count"],
                "lex_result": "KG_WIN" if kg_key < random_key else "RANDOM_WIN" if kg_key > random_key else "TIE",
            }
        )
    return result


def update_statistics(rows: list[dict]) -> dict:
    by_algorithm = {}
    update_events = Counter()
    update_events_by_algorithm = defaultdict(Counter)
    update_drop = Counter()
    checkpoint_values = defaultdict(lambda: defaultdict(list))
    for algorithm in ("KG-ALNS-B1", "Random-ALNS", "Ordinary-ALNS", "CP-SAT"):
        selected = [row for row in rows if row["algorithm"] == algorithm]
        updates = [update for row in selected for update in row.get("best_updates", [])]
        update_events.update(update.get("operator") for update in updates if update.get("operator"))
        update_events_by_algorithm[algorithm].update(update.get("operator") for update in updates if update.get("operator"))
        for row in selected:
            previous = None
            for update in row.get("best_updates", []):
                current = update.get("cmax")
                if previous is not None and current is not None:
                    update_drop[update.get("operator")] += max(0, previous - current)
                if current is not None:
                    previous = current
            for second in ("60", "120", "180"):
                checkpoint = row.get("checkpoints", {}).get(second, {})
                if checkpoint.get("cmax") is not None:
                    checkpoint_values[algorithm][second].append(checkpoint["cmax"])
        by_algorithm[algorithm] = {
            "runs": len(selected),
            "valid_runs": sum(bool(row.get("validation_ok")) for row in selected),
            "mean_cmax": statistics.mean(row["cmax"] for row in selected),
            "mean_recovery_count": statistics.mean(row["recovery_count"] for row in selected),
            "mean_search_time_s": statistics.mean(row["search_time_s"] for row in selected),
            "mean_total_time_s": statistics.mean(row["total_time_s"] for row in selected),
            "mean_iterations": statistics.mean([row["iterations"] for row in selected if row.get("iterations") is not None]) if any(row.get("iterations") is not None for row in selected) else None,
            "best_update_events": len(updates),
            "checkpoint_cmax": {second: (statistics.mean(values) if values else None) for second, values in checkpoint_values[algorithm].items()},
        }
    return {
        "by_algorithm": by_algorithm,
        "best_update_events_by_operator": dict(sorted(update_events.items())),
        "best_update_events_by_algorithm_operator": {algorithm: dict(sorted(counter.items())) for algorithm, counter in sorted(update_events_by_algorithm.items())},
        "known_stepwise_cmax_drop_after_first_update_by_operator": dict(sorted(update_drop.items())),
    }


def availability(rows: list[dict]) -> list[dict]:
    def present(key: str) -> int:
        return sum(key in row and row.get(key) is not None for row in rows)

    fields = [
        ("complete_iteration_trace", "trace", "MISSING", "runs.jsonl没有trace字段；不能重建逐迭代状态"),
        ("operator_calls", "operator_calls", "MISSING", "没有逐次算子调用记录"),
        ("selected_jobs", "selected_jobs", "MISSING", "没有逐次selected_jobs"),
        ("repair_status_per_call", "repair_status", "MISSING", "只有最终status，非逐次修复状态"),
        ("candidate_cmax_per_call", "candidate_cmax", "MISSING", "没有逐次candidate_cmax"),
        ("current_cmax_before_after", "current_cmax_before", "MISSING", "没有当前解前后字段"),
        ("best_updated_per_call", "best_updated", "MISSING", "没有逐次best_updated字段"),
        ("actual_decision_changes", "actual_decision_changes", "MISSING", "没有逐次路线/机器/资格变化字段"),
        ("repair_time_per_call", "repair_time_s", "MISSING", "没有逐次修复耗时"),
        ("selection_time_per_call", "selection_time_s", "MISSING", "没有逐次选择耗时"),
        ("operator_weight", "operator_weight", "MISSING", "没有逐次算子权重"),
        ("operator_probability", "operator_selection_probability", "MISSING", "没有逐次选择概率"),
        ("weight_history", "weight_history", "MISSING", "没有权重历史"),
        ("operator_stats", "operator_stats", "MISSING", "没有算子统计对象"),
        ("best_updates", "best_updates", "AVAILABLE", "每条记录保存best_updates事件"),
        ("checkpoints", "checkpoints", "AVAILABLE", "ALNS保存真实best-so-far检查点；CP-SAT检查点值为N/A"),
        ("iterations", "iterations", "PARTIAL", "ALNS存在；CP-SAT不适用"),
        ("final_run_summary", "cmax", "AVAILABLE", "最终Cmax、恢复数、状态和耗时存在"),
        ("validation_and_budget", "validation_ok", "AVAILABLE", "独立验证标记和恢复资格数量存在"),
        ("input_hashes", "instance_hash", "AVAILABLE", "实例、图谱和初始解哈希存在"),
    ]
    result = []
    for name, key, status, note in fields:
        count = present(key)
        result.append({"data_item": name, "field_or_evidence": key, "status": status, "records_with_field": count, "total_records": len(rows), "notes": note})
    return result


def run(output: Path = DEFAULT_OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    rows = load_rows()
    audit = availability(rows)
    stats = update_statistics(rows)
    pairs = pairwise_kg_random(rows)
    kg_wins = sum(row["lex_result"] == "KG_WIN" for row in pairs)
    random_wins = sum(row["lex_result"] == "RANDOM_WIN" for row in pairs)
    ties = sum(row["lex_result"] == "TIE" for row in pairs)
    protocol = {
        "schema": "KGALNS_SearchEfficiencyAudit/v1",
        "git_baseline": git_head(),
        "read_only": True,
        "algorithms_not_rerun": True,
        "input_files": [{"path": str(path.as_posix()), "sha256": file_sha256(path)} for path in INPUTS if path.exists()],
        "source_run_count": len(rows),
        "source_algorithms": sorted({row["algorithm"] for row in rows}),
        "source_instances": sorted({row["instance_id"] for row in rows}),
        "trace_policy": "Do not infer missing iteration-level data from best_updates or checkpoints.",
        "platform": platform.platform(),
        "python": sys.version,
    }
    summary = {
        "source_run_count": len(rows),
        "trace_complete": False,
        "data_availability_counts": dict(Counter(row["status"] for row in audit)),
        "by_algorithm": stats["by_algorithm"],
        "best_update_events_by_operator": stats["best_update_events_by_operator"],
        "best_update_events_by_algorithm_operator": stats["best_update_events_by_algorithm_operator"],
        "known_stepwise_cmax_drop_after_first_update_by_operator": stats["known_stepwise_cmax_drop_after_first_update_by_operator"],
        "kg_vs_random_pairwise": {"kg_wins": kg_wins, "random_wins": random_wins, "ties": ties, "pairs": pairs},
        "answerability": {
            "neighborhood_overlap": "UNANSWERABLE_TRACE_MISSING",
            "operator_call_rates": "UNANSWERABLE_TRACE_MISSING",
            "operator_original_solution_rates": "UNANSWERABLE_TRACE_MISSING",
            "weight_dynamics": "UNANSWERABLE_WEIGHT_HISTORY_MISSING",
            "final_and_checkpoint_comparison": "AVAILABLE",
            "best_update_event_summary": "AVAILABLE_PARTIAL",
        },
    }
    validation = {
        "all_source_files_present": all(path.exists() for path in INPUTS),
        "source_run_count": len(rows),
        "all_saved_runs_validation_ok": all(bool(row.get("validation_ok")) for row in rows),
        "budget_ok": all(int(row.get("recovery_count", 0)) <= 3 for row in rows),
        "trace_key_present_count": sum("trace" in row for row in rows),
        "input_hashes": protocol["input_files"],
        "generated_output_hashes": {},
    }
    output.mkdir(parents=True)
    with (output / "data_availability_audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (output / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    for name in ("data_availability_audit.csv", "experiment_protocol.json", "diagnostic_summary.json"):
        validation["generated_output_hashes"][name] = file_sha256(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return {"protocol": protocol, "summary": summary, "validation": validation}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args(argv)
    run(Path(args.output))


if __name__ == "__main__":
    main()
