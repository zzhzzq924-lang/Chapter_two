"""First 180-second comparison batch for the four KG-ALNS methods.

The driver is intentionally an experiment adapter.  It reuses the frozen
instances, graphs, and initial solutions from phase6 and runs the existing
solver/ALNS implementations without changing their algorithms.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .kg_alns import KGALNSConfig, run_kg_alns
from .kg_alns_comparison_pilot import (
    ALGORITHMS,
    KEYS,
    _config_payload,
    _load_inputs,
    _record_from_solution,
)
from .kg_medium_benchmark import canonical_hash, file_hash
from .knowledge_neighborhoods import NEIGHBORHOOD_TYPES
from .phase5_experiments import solution_to_dict
from .recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


DEFAULT_OUTPUT = Path("work/kg_alns_comparison_180s_v1")
REPORT_OUTPUT = Path("reports/kg_alns_comparison_180s_v1")
CHECKPOINTS = (60, 120, 180)
RUN_SCHEMA = "KGALNSComparison180/v1"


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _initial_generation_time(state: dict[str, Any]) -> float:
    initial_record = state["data"][f"initial_{state['seed']}"]
    return float(initial_record.time_s)


def _algorithm_config(algorithm: str, seed: int) -> KGALNSConfig:
    common = dict(
        seed=int(seed), total_time_limit_s=180.0, max_iterations=10000,
        initial_time_limit_s=1.0, repair_time_limit_s=2.0,
        adaptive_weights=True, weight_update_period=5, reaction_factor=0.3,
        exploration_probability=0.05, initial_temperature_cmax=10.0,
        initial_temperature_recovery=1.0, cooling_rate=0.97,
        stagnation_threshold=10, accept_equal=True,
        local_timing_mode="global_resequence",
        repair_scope_mode="global_resequence",
        adaptive_reward_mode="informative_reward",
    )
    if algorithm == "Ordinary-ALNS":
        return KGALNSConfig(
            **common,
            enabled_operators=("random", "critical_path", "bottleneck_machine"),
            compute_associations=True,
        )
    if algorithm == "Random-ALNS":
        return KGALNSConfig(
            **common, enabled_operators=("random",), compute_associations=False,
        )
    if algorithm == "KG-ALNS-B1":
        return KGALNSConfig(
            **common,
            enabled_operators=tuple(NEIGHBORHOOD_TYPES) + ("kg_joint",),
            compute_associations=True,
            kg_joint_route_policy="alternate",
            kg_joint_selection_mode="value_ranked",
        )
    raise ValueError(f"unknown algorithm: {algorithm}")


def _lex_compare(left: tuple[int, int] | None, right: tuple[int, int] | None) -> str | None:
    if left is None or right is None:
        return None
    if left < right:
        return "LEFT_WIN"
    if left > right:
        return "RIGHT_WIN"
    return "TIE"


def _best_updates(result, initial) -> list[dict[str, Any]]:
    updates = []
    for entry in result.trace:
        if entry.get("best_updated"):
            updates.append({
                "time_s": float(entry.get("cumulative_time_s", 0.0)),
                "iteration": int(entry.get("iteration", 0)),
                "operator": entry.get("operator"),
                "cmax": entry.get("best_cmax_after"),
                "recovery_count": entry.get("best_recovery_after"),
            })
    return updates


def _checkpoint_from_trace(result, initial, checkpoint_s: int) -> dict[str, Any]:
    """Return best-so-far from real trace timestamps; no interpolation."""
    cmax = initial.reported_makespan
    recovery = initial.reported_recovery_count
    source_time = 0.0
    source_iteration = 0
    for entry in result.trace:
        elapsed = float(entry.get("cumulative_time_s", 0.0))
        if elapsed > checkpoint_s:
            break
        cmax = entry.get("best_cmax_after", cmax)
        recovery = entry.get("best_recovery_after", recovery)
        source_time = elapsed
        source_iteration = int(entry.get("iteration", source_iteration))
    return {
        "cmax": cmax,
        "recovery_count": recovery,
        "source_time_s": source_time,
        "source_iteration": source_iteration,
        "source": "trace_best_so_far",
    }


def _na_checkpoints() -> dict[str, Any]:
    return {
        str(point): {"cmax": None, "recovery_count": None,
                     "source_time_s": None, "source_iteration": None,
                     "source": "N/A_CP_SAT_intermediate_not_exposed"}
        for point in CHECKPOINTS
    }


def _record(state, algorithm, solution, *, status, init_time_s, search_time_s,
            total_time_s, outcome=None, config=None, result=None):
    row = _record_from_solution(
        state["instance"], state, algorithm, solution,
        status=status, init_time_s=init_time_s,
        search_time_s=search_time_s, total_time_s=total_time_s,
        outcome=outcome, config=config or {}, source="new_run",
    )
    row.update({
        "schema": RUN_SCHEMA,
        "initial_generation_time_s": _initial_generation_time(state),
        "iterations": result.iterations if result is not None else None,
        "termination_reason": result.termination_reason if result is not None else None,
        "best_updates": _best_updates(result, state["initial"]) if result is not None else [],
        "checkpoints": {
            str(point): _checkpoint_from_trace(result, state["initial"], point)
            for point in CHECKPOINTS
        } if result is not None else _na_checkpoints(),
        "stage1_status": outcome.stage1_status if outcome is not None else None,
        "stage2_status": outcome.stage2_status if outcome is not None else None,
    })
    return row


def _run_cpsat(state):
    started = time.perf_counter()
    outcome = solve_recovery_instance(
        state["instance"],
        RecoverySolverConfig(time_limit_s=180.0, workers=1,
                             random_seed=state["seed"]),
        RecoveryScenario(hint_solution=state["initial"]),
    )
    elapsed = time.perf_counter() - started
    return _record(
        state, "CP-SAT", outcome.solution, status=outcome.status,
        init_time_s=0.0, search_time_s=elapsed, total_time_s=elapsed,
        outcome=outcome,
        config={"time_limit_s": 180.0, "workers": 1,
                "random_seed": state["seed"], "hint_solution": True},
    )


def _run_alns(state, algorithm):
    config = _algorithm_config(algorithm, state["seed"])
    started = time.perf_counter()
    result = run_kg_alns(
        state["instance"], config, initial_solution=state["initial"],
        graph=state["graph"] if algorithm == "KG-ALNS-B1" else None,
    )
    elapsed = time.perf_counter() - started
    return _record(
        state, algorithm, result.best_solution, status=result.status,
        init_time_s=result.initial_time_s, search_time_s=result.total_time_s,
        total_time_s=elapsed, config=_config_payload(config), result=result,
    )


def _run_id(row):
    return f"{row['instance_id']}|seed{row['seed']}|{row['algorithm']}"


def _pairwise(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["instance_id"], int(row["seed"])), {})[row["algorithm"]] = row
    result = []
    for key, data in sorted(grouped.items()):
        kg = data.get("KG-ALNS-B1")
        item = {"instance_id": key[0], "seed": key[1]}
        for algorithm in ALGORITHMS:
            row = data.get(algorithm)
            item[f"{algorithm}_cmax"] = row.get("cmax") if row else None
            item[f"{algorithm}_recovery_count"] = row.get("recovery_count") if row else None
        if kg and kg.get("cmax") is not None:
            kg_key = (int(kg["cmax"]), int(kg["recovery_count"]))
            for algorithm in ("CP-SAT", "Ordinary-ALNS", "Random-ALNS"):
                base = data.get(algorithm)
                base_key = ((int(base["cmax"]), int(base["recovery_count"]))
                            if base and base.get("cmax") is not None else None)
                item[f"kg_vs_{algorithm}"] = (
                    "KG_WIN" if base_key and kg_key < base_key else
                    "BASELINE_WIN" if base_key and kg_key > base_key else
                    "TIE" if base_key else None
                )
                item[f"kg_cmax_improvement_pct_vs_{algorithm}"] = (
                    (int(base["cmax"]) - int(kg["cmax"])) / int(base["cmax"]) * 100.0
                    if base_key and int(base["cmax"]) else None
                )
        result.append(item)
    return result


def _write_outputs(output: Path, report_output: Path, rows, protocol):
    if not output.exists():
        output.mkdir(parents=True, exist_ok=False)
    (output / "runs.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    flat_fields = [
        "instance_id", "seed", "algorithm", "source", "cmax", "recovery_count",
        "status", "validation_ok", "initial_generation_time_s", "initial_time_s",
        "search_time_s", "total_time_s", "iterations", "termination_reason",
        "makespan_optimal", "recovery_count_optimal", "makespan_bound",
        "recovery_count_bound", "stage1_status", "stage2_status",
    ]
    with (output / "comparison_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=flat_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in flat_fields})
    checkpoint_fields = [
        "instance_id", "seed", "algorithm", "checkpoint_s", "cmax",
        "recovery_count", "source_time_s", "source_iteration", "source",
    ]
    with (output / "convergence_checkpoints.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=checkpoint_fields)
        writer.writeheader()
        for row in rows:
            for point in CHECKPOINTS:
                checkpoint = row["checkpoints"][str(point)]
                writer.writerow({
                    "instance_id": row["instance_id"], "seed": row["seed"],
                    "algorithm": row["algorithm"], "checkpoint_s": point,
                    **checkpoint,
                })
    algorithms = {}
    for algorithm in ALGORITHMS:
        subset = [row for row in rows if row["algorithm"] == algorithm]
        valid = [row for row in subset if row.get("validation_ok")]
        algorithms[algorithm] = {
            "runs": len(subset), "valid": len(valid),
            "mean_cmax": statistics.mean([row["cmax"] for row in valid]) if valid else None,
            "mean_recovery_count": statistics.mean([row["recovery_count"] for row in valid]) if valid else None,
            "mean_search_time_s": statistics.mean([row["search_time_s"] for row in subset]) if subset else None,
            "mean_total_time_s": statistics.mean([row["total_time_s"] for row in subset]) if subset else None,
            "mean_iterations": statistics.mean([row["iterations"] for row in subset if row.get("iterations") is not None]) if any(row.get("iterations") is not None for row in subset) else None,
            "proven_optimal": sum(bool(row.get("makespan_optimal") and row.get("recovery_count_optimal")) for row in subset),
        }
    summary = {"schema": RUN_SCHEMA, "run_count": len(rows), "pairwise": _pairwise(rows), "by_algorithm": algorithms}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {
        "schema": RUN_SCHEMA, "rows": len(rows), "all_valid": all(row.get("validation_ok") for row in rows),
        "all_budget_ok": all(row.get("recovery_count") is None or int(row["recovery_count"]) <= 3 for row in rows),
        "cp_sat_optimal_proof_count": sum(row["algorithm"] == "CP-SAT" and row.get("makespan_optimal") and row.get("recovery_count_optimal") for row in rows),
        "input_hashes": protocol["input_hashes"], "output_hashes": {},
    }
    for name in ("comparison_results.csv", "convergence_checkpoints.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    audit = """# 基线公平性审计\n\n- 四种算法使用相同的实例、种子、冻结初始解、路线空间、机器资格、恢复预算、工序先后、机器互斥和字典序目标。\n- 冻结初始解生成最多使用20秒CP-SAT；其时间单独记录为 `initial_generation_time_s`，不计入本轮180秒搜索/求解预算。\n- CP-SAT使用冻结初始解作为hint；ALNS直接从同一解开始。\n- 本轮CP-SAT与三种ALNS均使用workers=1。ALNS局部修复上限为2秒。\n- Ordinary-ALNS是项目内部三算子基线；Random-ALNS仍使用相同资格恢复变量、预算及局部修复约束。\n- CP-SAT中间可行解在现有两阶段接口中不可可靠取得，60/120/180秒检查点标记为N/A。\n"""
    (output / "baseline_fairness_audit.md").write_text(audit, encoding="utf-8")
    report_output.mkdir(parents=True, exist_ok=False)
    readme = _render_readme(summary, validation, protocol)
    (report_output / "README.md").write_text(readme, encoding="utf-8")
    for name in ("comparison_results.csv", "summary.json", "validation_report.json", "convergence_checkpoints.csv", "baseline_fairness_audit.md"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return summary, validation


def _render_readme(summary, validation, protocol):
    lines = [
        "# KG-ALNS主要对比实验：180秒固定搜索预算", "",
        "本实验比较CP-SAT、项目内部Ordinary-ALNS、Random-ALNS与七算子KG-ALNS B1。第一批仅包含4组实例/种子，共16次运行。", "",
        "## 公平性设置", "",
        "四种方法使用相同冻结初始解、实例、路线空间、机器资格、资格恢复预算、工序先后、机器互斥约束和字典序目标。冻结初始解生成最多20秒CP-SAT，单独记录，不计入180秒搜索预算。CP-SAT使用相同初始解作为hint；ALNS直接从该解开始。", "",
        "## 结果", "",
        "`comparison_results.csv`保存逐运行结果；`convergence_checkpoints.csv`保存真实trace提取的60/120/180秒best-so-far；`summary.json`保存均值和KG-ALNS对基线的逐组字典序比较。", "",
        f"有效性：{validation['all_valid']}；资格预算检查：{validation['all_budget_ok']}；代码基线：`{protocol['git_baseline']}`。", "",
        "CP-SAT中间可行解在现有两阶段接口中不可可靠取得，因此其检查点为N/A，不作插值或拼接。", "",
        "本轮仅完成第一批4组，不自动扩展剩余36组。",
    ]
    return "\n".join(lines) + "\n"


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("180s output already exists; refusing to overwrite")
    _, _, states = _load_inputs()
    rows = []
    for state in states:
        for algorithm in ALGORITHMS:
            if algorithm == "CP-SAT":
                row = _run_cpsat(state)
            else:
                row = _run_alns(state, algorithm)
            row["run_id"] = _run_id(row)
            rows.append(row)
            print(f"completed {row['run_id']} status={row['status']} valid={row['validation_ok']}", flush=True)
    protocol = {
        "schema": RUN_SCHEMA, "git_baseline": _git_head(),
        "source": "work/phase6_medium_benchmark_v1",
        "phase8_b1_reference": "work/phase8_kg_joint_b1_pilot_v3",
        "states": [list(key) for key in KEYS], "algorithms": list(ALGORITHMS),
        "run_count": len(rows), "new_run_count": len(rows),
        "frozen_initial_generation_time_limit_s": 20.0,
        "search_time_limit_s": 180.0, "cp_sat_time_limit_s": 180.0,
        "repair_time_limit_s": 2.0, "max_iterations": 10000, "workers": 1,
        "checkpoint_seconds": list(CHECKPOINTS),
        "initial_solution_policy": "same frozen initial; CP-SAT hint; ALNS direct start",
        "alns_configs": {algorithm: _config_payload(_algorithm_config(algorithm, 101)) for algorithm in ALGORITHMS if algorithm != "CP-SAT"},
        "cp_sat_config": {"time_limit_s": 180.0, "workers": 1, "hint_solution": True},
        "input_hashes": [
            {"instance_id": state["instance_id"], "seed": state["seed"],
             "instance_file_sha256": state["instance_file_sha256"],
             "graph_file_sha256": state["graph_file_sha256"],
             "instance_hash": state["instance_hash"],
             "initial_solution_sha256": canonical_hash(solution_to_dict(state["initial"]))}
            for state in states
        ],
        "python": sys.version, "platform": platform.platform(),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "experiment_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    summary, validation = _write_outputs(output, report_output, rows, protocol)
    (report_output / "experiment_protocol.json").write_bytes(
        (output / "experiment_protocol.json").read_bytes()
    )
    validation["output_hashes"]["experiment_protocol.json"] = file_hash(output / "experiment_protocol.json")
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (report_output / "validation_report.json").write_bytes((output / "validation_report.json").read_bytes())
    return rows, summary, validation


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    args = parser.parse_args(argv)
    run(args.output, args.report_output)


if __name__ == "__main__":
    main()
