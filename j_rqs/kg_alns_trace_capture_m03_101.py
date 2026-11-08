"""Capture the already-produced in-memory KG-ALNS trace for M03/101.

The experiment adapter calls the existing run_kg_alns implementation twice.
It does not alter the search loop, scoring, repair model, or random stream;
all additional work happens after each run has returned.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .kg_alns import run_kg_alns
from .kg_alns_comparison_180s import _algorithm_config
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_to_dict
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


INSTANCE_ID = "KG_MED_M03"
SEED = 101
ALGORITHMS = ("KG-ALNS-B1", "Random-ALNS")
CHECKPOINTS = (60, 120, 180)
DEFAULT_OUTPUT = Path("work/kg_alns_trace_capture_m03_101_v1")
REPORT_OUTPUT = Path("reports/kg_alns_trace_capture_m03_101_v1")
BASE_FIELDS = (
    "iteration", "cumulative_time_s", "operator", "selected_jobs",
    "operator_selection_probability", "operator_weight", "candidate_feasible",
    "repair_status", "candidate_cmax", "candidate_recovery_count",
    "current_cmax_before", "current_cmax_after", "best_cmax_before",
    "best_cmax_after", "best_updated", "candidate_same_as_current",
    "actual_decision_changes", "selection_time_s", "repair_time_s",
    "iteration_time_s", "reward", "reward_type", "accepted",
    "stagnation_triggered",
)
KG_FIELDS = (
    "kg_requested_mode", "kg_actual_mode", "kg_action_status", "kg_released_y",
    "kg_released_x", "kg_released_q", "selected_action_rank",
    "selected_action_score", "selection_strategy", "score_time_s",
    "kg_action_generation_time_s", "kg_mask_generation_time_s",
    "kg_mask_audit_status",
)


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _lex(cmax, recovery):
    if cmax is None or recovery is None:
        return None
    return int(cmax), int(recovery)


def _jaccard(left, right):
    left, right = set(left), set(right)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _change_count(entry, *names):
    changes = entry.get("actual_decision_changes") or {}
    for name in names:
        value = changes.get(name)
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, (int, float)):
            return int(value)
    return 0


def _load_state():
    source_protocol, instances, _ = _validate_source(SOURCE)
    data = instances[INSTANCE_ID]
    initial = data[f"initial_{SEED}"].solution
    instance = data["bundle"].instance
    issues = validate_recovery_solution(instance, initial)
    if issues:
        raise ValueError(f"frozen initial solution failed validation: {issues}")
    if len(initial.recovered) > instance.recovery_limit:
        raise ValueError("frozen initial solution exceeds recovery budget")
    return {
        "source_protocol": source_protocol,
        "instance": instance,
        "graph": data["graph"],
        "initial": initial,
        "instance_hash": data["bundle"].instance_hash,
        "instance_file_sha256": data["input"]["instance_file_sha256"],
        "graph_file_sha256": data["input"]["graph_file_sha256"],
        "instance_path": data["input"]["instance_path"],
        "graph_path": data["input"]["graph_path"],
    }


def _run_one(state, algorithm):
    config = _algorithm_config(algorithm, SEED)
    started = time.perf_counter()
    result = run_kg_alns(
        state["instance"], config,
        initial_solution=state["initial"],
        graph=state["graph"] if algorithm == "KG-ALNS-B1" else None,
    )
    elapsed = time.perf_counter() - started
    best = result.best_solution
    issues = validate_recovery_solution(state["instance"], best) if best else ("missing best solution",)
    return {
        "schema": "KGALNSTraceCaptureM03/v1",
        "run_id": f"{INSTANCE_ID}|seed{SEED}|{algorithm}|trace_capture_v1",
        "instance_id": INSTANCE_ID,
        "seed": SEED,
        "algorithm": algorithm,
        "algorithm_config": dataclasses.asdict(config),
        "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"],
        "initial_solution_sha256": canonical_hash(solution_to_dict(state["initial"])),
        "initial_solution": solution_to_dict(state["initial"]),
        "status": result.status,
        "initial_status": result.initial_status,
        "initial_time_s": result.initial_time_s,
        "iterations": result.iterations,
        "termination_reason": result.termination_reason,
        "total_time_s": result.total_time_s,
        "wall_time_s": elapsed,
        "best_solution": solution_to_dict(best) if best else None,
        "best_objective": list(_lex(best.reported_makespan, best.reported_recovery_count)) if best else None,
        "best_updates": [entry for entry in result.trace if entry.get("best_updated")],
        "best_proven_optimal": result.best_proven_optimal,
        "best_recovery_count_optimal": result.best_recovery_count_optimal,
        "validation_ok": bool(best and not issues),
        "validation_issues": [f"{getattr(i, 'code', 'ERROR')}: {getattr(i, 'detail', i)}" for i in issues],
        "budget_ok": bool(best and len(best.recovered) <= state["instance"].recovery_limit),
        "trace": list(result.trace),
        "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats,
        "final_weights": result.final_weights,
    }


def _operator_stats(row):
    trace = row["trace"]
    grouped = defaultdict(list)
    for entry in trace:
        grouped[entry.get("operator")].append(entry)
    rows = []
    for operator in ("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint"):
        entries = grouped.get(operator, [])
        feasible = [e for e in entries if e.get("candidate_feasible")]
        strict_current = []
        for e in feasible:
            candidate = _lex(e.get("candidate_cmax"), e.get("candidate_recovery_count"))
            current = _lex(e.get("current_cmax_before"), e.get("current_recovery_before"))
            if candidate is not None and current is not None and candidate < current:
                strict_current.append(e)
        best_entries = [e for e in entries if e.get("best_updated")]
        cmax_drop = sum(max(0, int(e.get("best_cmax_before") or 0) - int(e.get("best_cmax_after") or 0)) for e in best_entries)
        recovery_drop = sum(max(0, int(e.get("best_recovery_before") or 0) - int(e.get("best_recovery_after") or 0)) for e in best_entries)
        route_changes = sum(_change_count(e, "route_changes", "routes") for e in entries)
        machine_changes = sum(_change_count(e, "assignment_changes", "machine_changes", "assignments", "machines") for e in entries)
        qualification_changes = sum(_change_count(e, "qualification_changes", "qualifications", "recovery_changes") for e in entries)
        selection = [float(e.get("selection_time_s") or 0.0) for e in entries]
        repair = [float(e.get("repair_time_s") or 0.0) for e in entries]
        iteration = [float(e.get("iteration_time_s") or 0.0) for e in entries]
        rows.append({
            "algorithm": row["algorithm"],
            "operator": operator,
            "calls": len(entries),
            "candidate_feasible": len(feasible),
            "original_solution_returns": sum(bool(e.get("candidate_same_as_current")) for e in entries),
            "strict_improvements_current": len(strict_current),
            "best_updates": len(best_entries),
            "cumulative_best_cmax_drop": cmax_drop,
            "cumulative_best_recovery_drop": recovery_drop,
            # run_kg_alns measures selection_time_s from the start of the
            # selection phase through repair completion.  Keep the original
            # field, but expose the boundary explicitly so it is not read as
            # pure neighbourhood-selection time.
            "average_selection_plus_repair_time_s": statistics.mean(selection) if selection else 0.0,
            "average_selection_time_s": statistics.mean(selection) if selection else 0.0,
            "average_pure_selection_time_s": (
                statistics.mean(max(0.0, s - r) for s, r in zip(selection, repair))
                if selection else 0.0
            ),
            "average_repair_time_s": statistics.mean(repair) if repair else 0.0,
            "average_iteration_time_s": statistics.mean(iteration) if iteration else 0.0,
            "route_changes": route_changes,
            "machine_changes": machine_changes,
            "qualification_changes": qualification_changes,
            "original_solution_rate": (sum(bool(e.get("candidate_same_as_current")) for e in entries) / len(entries)) if entries else None,
            "best_update_rate": (len(best_entries) / len(entries)) if entries else None,
            "mean_best_cmax_drop_per_call": (cmax_drop / len(entries)) if entries else None,
            "kg_mask_calls": sum(operator == "kg_joint" for _ in entries),
            "kg_mean_released_y": statistics.mean([e.get("kg_released_y") or 0 for e in entries]) if operator == "kg_joint" and entries else None,
            "kg_mean_released_x": statistics.mean([e.get("kg_released_x") or 0 for e in entries]) if operator == "kg_joint" and entries else None,
            "kg_mean_released_q": statistics.mean([e.get("kg_released_q") or 0 for e in entries]) if operator == "kg_joint" and entries else None,
            "kg_mean_score_time_s": statistics.mean([float(e.get("score_time_s") or 0.0) for e in entries]) if operator == "kg_joint" and entries else None,
            "kg_mean_action_generation_time_s": statistics.mean([float(e.get("kg_action_generation_time_s") or 0.0) for e in entries]) if operator == "kg_joint" and entries else None,
            "kg_mean_mask_generation_time_s": statistics.mean([float(e.get("kg_mask_generation_time_s") or 0.0) for e in entries]) if operator == "kg_joint" and entries else None,
        })
    return rows


def _overlap_rows(row):
    trace = row["trace"]
    by_operator = defaultdict(list)
    sets = []
    for entry in trace:
        selected = tuple(sorted(int(job) for job in (entry.get("selected_jobs") or [])))
        by_operator[entry.get("operator")].append(selected)
        sets.append((entry.get("operator"), selected))
    rows = []
    for operator in ("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint"):
        values = by_operator.get(operator, [])
        counts = Counter(values)
        rows.append({
            "record_type": "operator_summary", "algorithm": row["algorithm"], "operator_a": operator, "operator_b": "",
            "calls_a": len(values), "calls_b": None, "unique_sets_a": len(counts), "unique_sets_b": None,
            "exact_duplicate_observations": sum(max(0, n - 1) for n in counts.values()),
            "mean_jaccard": None, "adjacent_mean_jaccard": None,
            "kg_mask_scope": "exact_mask" if operator == "kg_joint" else "ordinary_job_neighborhood",
        })
    operators = ("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint")
    for index, left in enumerate(operators):
        for right in operators[index + 1:]:
            pairs = [_jaccard(a, b) for a in by_operator.get(left, []) for b in by_operator.get(right, [])]
            rows.append({
                "record_type": "operator_pair", "algorithm": row["algorithm"], "operator_a": left, "operator_b": right,
                "calls_a": len(by_operator.get(left, [])), "calls_b": len(by_operator.get(right, [])),
                "unique_sets_a": len(set(by_operator.get(left, []))), "unique_sets_b": len(set(by_operator.get(right, []))),
                "exact_duplicate_observations": None, "mean_jaccard": statistics.mean(pairs) if pairs else None,
                "adjacent_mean_jaccard": None, "kg_mask_scope": "pairwise set overlap only",
            })
    adjacent = [_jaccard(sets[i - 1][1], sets[i][1]) for i in range(1, len(sets))]
    rows.append({
        "record_type": "adjacent_iterations", "algorithm": row["algorithm"], "operator_a": "", "operator_b": "",
        "calls_a": len(sets), "calls_b": None, "unique_sets_a": len(set(item[1] for item in sets)), "unique_sets_b": None,
        "exact_duplicate_observations": sum(max(0, n - 1) for n in Counter(item[1] for item in sets).values()),
        "mean_jaccard": None, "adjacent_mean_jaccard": statistics.mean(adjacent) if adjacent else None,
        "kg_mask_scope": "selected_jobs only; not a proof of state repetition",
    })
    return rows


def _weight_rows(row):
    rows = []
    for entry in row["weight_history"]:
        before = entry.get("weights_before") or {}
        after = entry.get("weights_after") or {}
        prob_before = entry.get("selection_probabilities_before") or {}
        prob_after = entry.get("selection_probabilities_after") or {}
        for operator in sorted(set(before) | set(after) | set(prob_before) | set(prob_after)):
            rows.append({
                "algorithm": row["algorithm"], "iteration": entry.get("iteration"), "operator": operator,
                "weight_before": before.get(operator), "weight_after": after.get(operator),
                "probability_before": prob_before.get(operator), "probability_after": prob_after.get(operator),
                "updates": json.dumps(entry.get("updates", []), ensure_ascii=False, sort_keys=True),
            })
    return rows


def _trace_comparison_rows(rows):
    output = []
    for row in rows:
        trace = row["trace"]
        for point in CHECKPOINTS:
            selected = [entry for entry in trace if float(entry.get("cumulative_time_s", 0.0)) <= point]
            if selected:
                last = selected[-1]
                cmax, recovery = last.get("best_cmax_after"), last.get("best_recovery_after")
                source_time, source_iteration = last.get("cumulative_time_s"), last.get("iteration")
            else:
                cmax = row["initial_solution"]["reported_makespan"]
                recovery = row["initial_solution"]["reported_recovery_count"]
                source_time, source_iteration = 0.0, 0
            output.append({"record_type": "checkpoint", "algorithm": row["algorithm"], "checkpoint_s": point, "cmax": cmax, "recovery_count": recovery, "source_time_s": source_time, "source_iteration": source_iteration})
        output.append({"record_type": "final_summary", "algorithm": row["algorithm"], "checkpoint_s": "", "cmax": row["best_objective"][0], "recovery_count": row["best_objective"][1], "source_time_s": row["total_time_s"], "source_iteration": row["iterations"]})
    return output


def _write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_readme(report, protocol, summary):
    kg = summary["runs"]["KG-ALNS-B1"]
    random = summary["runs"]["Random-ALNS"]
    text = f"""# M03/101 KG-ALNS完整搜索Trace补采

本实验只运行 `KG_MED_M03 / seed101` 两次：KG-ALNS B1 与 Random-ALNS。两次使用同一份冻结初始解、180秒搜索上限、2秒局部修复上限、10000次最大迭代和1个CP-SAT worker。除导出内存中的 `result.trace`、`result.weight_history`、`result.operator_stats`、`result.final_weights` 外，没有改动算法逻辑。

## 运行结果

| 算法 | 最终目标 | 迭代数 | Best更新数 | 原解返回数 | 独立验证 | 总时间(s) |
|---|---:|---:|---:|---:|---|---:|
| KG-ALNS B1 | `{tuple(kg['best_objective'])}` | {kg['iterations']} | {kg['best_updates']} | {kg['original_returns']} | {kg['validation_ok']} | {kg['total_time_s']:.3f} |
| Random-ALNS | `{tuple(random['best_objective'])}` | {random['iterations']} | {random['best_updates']} | {random['original_returns']} | {random['validation_ok']} | {random['total_time_s']:.3f} |

两次均从同一冻结初始解开始，初始解SHA-256为 `{protocol['initial_solution_sha256']}`。完整嵌套Trace、权重历史、算子统计和最终权重只保存在本地 `work/kg_alns_trace_capture_m03_101_v1/runs.jsonl`。

## 字段与统计边界

每次迭代的基础字段、`selected_jobs`、奖励、接受状态、当前/Best前后目标、实际决策变化和时间字段均直接来自 `run_kg_alns()` 返回的内存Trace。`kg_joint` 的模式、动作排名/得分、评分时间、动作/掩码生成时间和掩码审计字段也直接保留。

`operator_statistics.csv`按Trace逐次记录统计调用、可行候选、原解返回、当前解严格改善、Best更新、路线/机器/资格变化及时间均值。`neighborhood_overlap.csv`只计算工件集合重复和Jaccard；相同工件集合不等于相同搜索状态，kg_joint的精确掩码单独标记为 `exact_mask`。`weight_dynamics.csv`来自内存权重历史，不根据最终权重反推趋势。`trace_comparison.csv`保存60/120/180秒真实best-so-far检查点及最终汇总。

## 诊断边界

本次是单实例、单种子的Trace补采。即使观察到算子差异，也不能外推到全部32组或整个数据集；随机种子相同也不意味着KG-ALNS与Random-ALNS拥有相同随机轨迹。所有结论仅基于本次两条真实Trace。
"""
    (report / "README.md").write_text(text, encoding="utf-8")


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("trace capture output exists; refusing to overwrite")
    state = _load_state()
    raw_rows = []
    for algorithm in ALGORITHMS:
        raw_rows.append(_run_one(state, algorithm))
    output.mkdir(parents=True)
    (output / "initial_solution.json").write_text(json.dumps(solution_to_dict(state["initial"]), indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    with (output / "runs.jsonl").open("w", encoding="utf-8") as handle:
        for row in raw_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n")
    protocol = {
        "schema": "KGALNSTraceCaptureM03/v1",
        "git_baseline": _git_head(),
        "instance_id": INSTANCE_ID,
        "seed": SEED,
        "algorithms": list(ALGORITHMS),
        "source_protocol": "work/phase6_medium_benchmark_v1/protocol.json",
        "source_instance_path": state["instance_path"],
        "source_graph_path": state["graph_path"],
        "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"],
        "initial_solution_sha256": canonical_hash(solution_to_dict(state["initial"])),
        "initial_objective": [state["initial"].reported_makespan, state["initial"].reported_recovery_count],
        "configs": {algorithm: raw["algorithm_config"] for algorithm, raw in zip(ALGORITHMS, raw_rows)},
        "trace_export": "result.trace/result.weight_history/result.operator_stats/result.final_weights exported after run; no loop logic changed",
        "platform": platform.platform(),
        "python": sys.version,
    }
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    stats_rows = []
    overlap_rows = []
    weight_rows = []
    comparison_rows = _trace_comparison_rows(raw_rows)
    for raw in raw_rows:
        stats_rows.extend(_operator_stats(raw))
        overlap_rows.extend(_overlap_rows(raw))
        weight_rows.extend(_weight_rows(raw))
    summary_runs = {}
    for raw in raw_rows:
        trace = raw["trace"]
        summary_runs[raw["algorithm"]] = {
            "best_objective": raw["best_objective"], "iterations": raw["iterations"],
            "trace_count": len(trace), "weight_history_count": len(raw["weight_history"]),
            "best_updates": sum(bool(e.get("best_updated")) for e in trace),
            "original_returns": sum(bool(e.get("candidate_same_as_current")) for e in trace),
            "validation_ok": raw["validation_ok"], "budget_ok": raw["budget_ok"],
            "total_time_s": raw["total_time_s"],
        }
    kg_key = _lex(raw_rows[0]["best_objective"][0], raw_rows[0]["best_objective"][1])
    random_key = _lex(raw_rows[1]["best_objective"][0], raw_rows[1]["best_objective"][1])
    summary = {
        "schema": "KGALNSTraceCaptureM03Summary/v1",
        "runs": summary_runs,
        "kg_vs_random": "KG_WIN" if kg_key < random_key else "RANDOM_WIN" if kg_key > random_key else "TIE",
        "operator_statistics_source": "trace-derived",
        "neighborhood_overlap_source": "selected_jobs from trace; not state repetition",
        "weight_dynamics_source": "result.weight_history",
        "known_facts": ["Both runs use the same frozen initial solution and source hashes.", "Trace and weight fields are exported after run completion."],
        "hypotheses_not_proven": ["A single M03/101 pair cannot establish dataset-wide causality."],
    }
    (output / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {
        "source_hashes": {"instance": state["instance_file_sha256"], "graph": state["graph_file_sha256"], "instance_hash": state["instance_hash"], "initial_solution": protocol["initial_solution_sha256"]},
        "initial_solution_validation_ok": not bool(validate_recovery_solution(state["instance"], state["initial"])),
        "runs": {}, "generated_output_hashes": {},
    }
    for raw in raw_rows:
        required = set(BASE_FIELDS)
        present = set().union(*(entry.keys() for entry in raw["trace"])) if raw["trace"] else set()
        kg_present = set().union(*(entry.keys() for entry in raw["trace"] if entry.get("operator") == "kg_joint")) if any(entry.get("operator") == "kg_joint" for entry in raw["trace"]) else set()
        validation["runs"][raw["algorithm"]] = {
            "status": raw["status"], "iterations": raw["iterations"], "trace_count": len(raw["trace"]),
            "trace_count_matches_iterations": len(raw["trace"]) == raw["iterations"],
            "base_fields_complete": required.issubset(present),
            "kg_fields_complete": set(KG_FIELDS).issubset(kg_present) if kg_present else None,
            "best_updates_match_trace": len(raw["best_updates"]) == sum(bool(entry.get("best_updated")) for entry in raw["trace"]),
            "validation_ok": raw["validation_ok"], "budget_ok": raw["budget_ok"],
        }
    _write_csv(output / "operator_statistics.csv", stats_rows)
    _write_csv(output / "neighborhood_overlap.csv", overlap_rows)
    _write_csv(output / "weight_dynamics.csv", weight_rows)
    _write_csv(output / "trace_comparison.csv", comparison_rows)
    for name in ("runs.jsonl", "initial_solution.json", "experiment_protocol.json", "diagnostic_summary.json", "operator_statistics.csv", "neighborhood_overlap.csv", "weight_dynamics.csv", "trace_comparison.csv"):
        validation["generated_output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    report_output.mkdir(parents=True)
    _write_readme(report_output, protocol, summary)
    for name in ("operator_statistics.csv", "neighborhood_overlap.csv", "weight_dynamics.csv", "trace_comparison.csv", "diagnostic_summary.json", "experiment_protocol.json", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return raw_rows, summary, validation


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    parser.add_argument("--recompute-existing", action="store_true")
    args = parser.parse_args(argv)
    if args.recompute_existing:
        recompute_existing(args.output, args.report_output)
    else:
        run(args.output, args.report_output)


def recompute_existing(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    """Recompute compact statistics from an existing raw trace only."""
    output, report_output = Path(output), Path(report_output)
    raw_rows = [
        json.loads(line) for line in (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(raw_rows) != 2:
        raise ValueError("expected exactly two existing trace rows")
    stats_rows = []
    overlap_rows = []
    weight_rows = []
    comparison_rows = _trace_comparison_rows(raw_rows)
    for raw in raw_rows:
        stats_rows.extend(_operator_stats(raw))
        overlap_rows.extend(_overlap_rows(raw))
        weight_rows.extend(_weight_rows(raw))
    _write_csv(output / "operator_statistics.csv", stats_rows)
    _write_csv(output / "neighborhood_overlap.csv", overlap_rows)
    _write_csv(output / "weight_dynamics.csv", weight_rows)
    _write_csv(output / "trace_comparison.csv", comparison_rows)
    summary = json.loads((output / "diagnostic_summary.json").read_text(encoding="utf-8"))
    summary["statistics_correction"] = {
        "source": "existing runs.jsonl; no solver rerun",
        "machine_changes_field": "actual_decision_changes.assignment_changes",
        "selection_time_s_interpretation": "run_kg_alns selection_time_s includes repair; pure selection is reported as selection_time_s - repair_time_s",
    }
    (output / "diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    validation = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
    validation["statistics_recomputed_from_existing_trace"] = True
    validation["statistics_correction"] = summary["statistics_correction"]
    for name in ("diagnostic_summary.json", "operator_statistics.csv", "neighborhood_overlap.csv", "weight_dynamics.csv", "trace_comparison.csv"):
        validation["generated_output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    report_output.mkdir(parents=True, exist_ok=True)
    for name in ("operator_statistics.csv", "neighborhood_overlap.csv", "weight_dynamics.csv", "trace_comparison.csv", "diagnostic_summary.json", "experiment_protocol.json", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())


if __name__ == "__main__":
    main()
