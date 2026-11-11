"""Extend the frozen PR#14 B1/B2 check to six new instance/seed pairs."""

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
from pathlib import Path

from .kg_alns import run_kg_alns
from .kg_alns_comparison_180s import _algorithm_config
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_to_dict
from .recovery_validation import validate_recovery_solution


NEW_CASES = (
    ("KG_MED_M01", 101), ("KG_MED_M01", 103),
    ("KG_MED_M03", 103), ("KG_MED_M06", 101),
    ("KG_MED_M06", 103), ("KG_MED_M08", 103),
)
ALL_CASES = (
    ("KG_MED_M01", 101), ("KG_MED_M01", 103),
    ("KG_MED_M03", 101), ("KG_MED_M03", 103),
    ("KG_MED_M06", 101), ("KG_MED_M06", 103),
    ("KG_MED_M08", 101), ("KG_MED_M08", 103),
)
BASELINE_DIRS = (
    Path("work/kg_alns_comparison_180s_v1"),
    Path("work/kg_alns_comparison_180s_extend_v1"),
)
EXISTING_B2 = Path("work/kg_alns_diversity_b2_m03_m08_v1/runs.jsonl")
DEFAULT_OUTPUT = Path("work/kg_alns_diversity_b2_extension_v1")
REPORT_OUTPUT = Path("reports/kg_alns_diversity_b2_extension_v1")
CHECKPOINTS = (60, 120, 180)
ALGORITHMS = ("CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1", "KG-ALNS-B2")


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _config_payload(config):
    value = dataclasses.asdict(config)
    value["enabled_operators"] = list(config.enabled_operators)
    if config.initial_operator_weights is not None:
        value["initial_operator_weights"] = dict(config.initial_operator_weights)
    return value


def _lex(cmax, recovery):
    if cmax is None or recovery is None:
        return None
    return int(cmax), int(recovery)


def _winner(left, right):
    left_key, right_key = _lex(left.get("cmax"), left.get("recovery_count")), _lex(right.get("cmax"), right.get("recovery_count"))
    if left_key is None or right_key is None:
        return None
    return "LEFT_WIN" if left_key < right_key else "RIGHT_WIN" if left_key > right_key else "TIE"


def _load_states():
    source_protocol, instances, _ = _validate_source(SOURCE)
    states = {}
    for instance_id, seed in ALL_CASES:
        data = instances[instance_id]
        initial = data[f"initial_{seed}"].solution
        instance = data["bundle"].instance
        issues = validate_recovery_solution(instance, initial)
        if issues:
            raise ValueError(f"invalid frozen initial solution {instance_id}/{seed}: {issues}")
        states[(instance_id, seed)] = {
            "instance_id": instance_id, "seed": seed, "instance": instance,
            "graph": data["graph"], "initial": initial,
            "instance_hash": data["bundle"].instance_hash,
            "instance_file_sha256": data["input"]["instance_file_sha256"],
            "graph_file_sha256": data["input"]["graph_file_sha256"],
            "initial_solution_sha256": canonical_hash(solution_to_dict(initial)),
        }
    return source_protocol, states


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_baselines(states):
    rows = {}
    for directory in BASELINE_DIRS:
        for row in _read_jsonl(directory / "runs.jsonl"):
            key = (row["instance_id"], int(row["seed"]), row["algorithm"])
            if key in rows:
                raise ValueError(f"duplicate baseline row: {key}")
            rows[key] = row
    expected = set(ALL_CASES)
    for case in expected:
        algorithms = {key[2] for key in rows if key[:2] == case}
        if algorithms != {"CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1"}:
            raise ValueError(f"baseline algorithm coverage mismatch for {case}: {algorithms}")
        state = states[case]
        hashes = {rows[(case[0], case[1], algorithm)].get("initial_solution_sha256") for algorithm in algorithms}
        if hashes != {state["initial_solution_sha256"]}:
            raise ValueError(f"baseline initial hash mismatch for {case}: {hashes}")
        for algorithm in algorithms:
            row = rows[(case[0], case[1], algorithm)]
            if row.get("instance_file_sha256") != state["instance_file_sha256"] or row.get("graph_file_sha256") != state["graph_file_sha256"]:
                raise ValueError(f"baseline input hash mismatch for {case}/{algorithm}")
            if not row.get("validation_ok") or int(row.get("recovery_count") or 0) > state["instance"].recovery_limit:
                raise ValueError(f"baseline validation/budget failure for {case}/{algorithm}")
    return rows


def _load_existing_b2(states):
    rows = {}
    for row in _read_jsonl(EXISTING_B2):
        if row.get("mode") != "B1" and row.get("mode") != "B2":
            continue
        key = (row["instance_id"], int(row["seed"]), row.get("mode"))
        if key in rows:
            raise ValueError(f"duplicate existing B2 row: {key}")
        if key[:2] not in {("KG_MED_M03", 101), ("KG_MED_M08", 101)}:
            continue
        state = states[key[:2]]
        if row.get("initial_solution_sha256") != state["initial_solution_sha256"]:
            raise ValueError(f"existing B1/B2 initial hash mismatch: {key}")
        if not row.get("validation_ok") or not row.get("budget_ok"):
            raise ValueError(f"existing B1/B2 validation failure: {key}")
        rows[key] = row
    required = {("KG_MED_M03", 101, "B1"), ("KG_MED_M03", 101, "B2"), ("KG_MED_M08", 101, "B1"), ("KG_MED_M08", 101, "B2")}
    if set(rows) != required:
        raise ValueError(f"existing PR14 coverage mismatch: {set(rows)}")
    return rows


def _source_for_entry(entry):
    operator = entry.get("operator")
    if operator == "kg_joint":
        return "kg_joint_exact_mask"
    if operator == "random":
        return "random_operator"
    if entry.get("diversity_triggered"):
        strategy = entry.get("diversity_reselection_strategy")
        return "random_fallback" if strategy == "random_fallback" else "knowledge_resampled"
    return "knowledge_direct"


def _run_one(state, mode):
    config = dataclasses.replace(
        _algorithm_config("KG-ALNS-B1", state["seed"]),
        diversity_control_enabled=(mode == "B2"),
    )
    started = time.perf_counter()
    result = run_kg_alns(state["instance"], config, initial_solution=state["initial"], graph=state["graph"])
    elapsed = time.perf_counter() - started
    trace = []
    for original in result.trace:
        entry = dict(original)
        entry["selected_operator"] = entry.get("operator")
        entry["actual_neighborhood_source"] = _source_for_entry(entry)
        trace.append(entry)
    best = result.best_solution
    issues = validate_recovery_solution(state["instance"], best) if best else ("missing best",)
    return {
        "schema": "KGALNSDiversityExtension/v1",
        "run_id": f"{state['instance_id']}|seed{state['seed']}|{mode}",
        "instance_id": state["instance_id"], "seed": state["seed"], "mode": mode,
        "algorithm": f"KG-ALNS-{mode}", "algorithm_config": _config_payload(config),
        "instance_hash": state["instance_hash"], "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"], "initial_solution_sha256": state["initial_solution_sha256"],
        "initial_objective": [state["initial"].reported_makespan, state["initial"].reported_recovery_count],
        "initial_solution": solution_to_dict(state["initial"]), "status": result.status,
        "iterations": result.iterations, "termination_reason": result.termination_reason,
        "initial_time_s": result.initial_time_s, "search_time_s": result.total_time_s,
        "total_time_s": elapsed, "best_solution": solution_to_dict(best) if best else None,
        "best_objective": [best.reported_makespan, best.reported_recovery_count] if best else None,
        "best_updates": [entry for entry in trace if entry.get("best_updated")],
        "validation_ok": bool(best and not issues),
        "validation_issues": [f"{getattr(i, 'code', 'ERROR')}: {getattr(i, 'detail', i)}" for i in issues],
        "budget_ok": bool(best and len(best.recovered) <= state["instance"].recovery_limit),
        "trace": trace, "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats, "final_weights": result.final_weights,
    }


def _comparison_row(row, source):
    return {
        "instance_id": row["instance_id"], "seed": int(row["seed"]), "algorithm": row["algorithm"], "source": source,
        "cmax": row.get("best_objective", [row.get("cmax"), None])[0] if row.get("best_objective") is not None else row.get("cmax"),
        "recovery_count": row.get("best_objective", [None, row.get("recovery_count")])[1] if row.get("best_objective") is not None else row.get("recovery_count"),
        "iterations": row.get("iterations"), "best_updates": len(row.get("best_updates") or []),
        "original_solution_rate": (
            sum(bool(e.get("candidate_same_as_current")) for e in row.get("trace", [])) / len(row["trace"])
            if row.get("trace") else None
        ),
        "unique_job_sets": len({tuple(sorted(e.get("selected_jobs") or [])) for e in row.get("trace", [])}) if row.get("trace") else None,
        "diversity_trigger_count": sum(bool(e.get("diversity_triggered")) for e in row.get("trace", [])) if row.get("trace") else 0,
        "initial_solution_sha256": row.get("initial_solution_sha256"),
        "validation_ok": row.get("validation_ok"), "budget_ok": row.get("budget_ok", True),
        "total_time_s": row.get("total_time_s"),
    }


def _checkpoints(rows):
    output = []
    for row in rows:
        trace = row.get("trace") or []
        for point in CHECKPOINTS:
            available = [entry for entry in trace if float(entry.get("cumulative_time_s", 0.0)) <= point]
            if available:
                entry = available[-1]
                cmax, recovery = entry.get("best_cmax_after"), entry.get("best_recovery_after")
                source_time, source_iteration = entry.get("cumulative_time_s"), entry.get("iteration")
            else:
                cmax = row.get("initial_objective", [None, None])[0]
                recovery = row.get("initial_objective", [None, None])[1]
                source_time, source_iteration = 0.0, 0
            output.append({"instance_id": row["instance_id"], "seed": row["seed"], "algorithm": row["algorithm"], "checkpoint_s": point, "cmax": cmax, "recovery_count": recovery, "source_time_s": source_time, "source_iteration": source_iteration, "source": "trace_best_so_far"})
    return output


def _source_stats(rows):
    out = []
    for row in rows:
        grouped = {}
        for entry in row.get("trace", []):
            source = entry.get("actual_neighborhood_source") or _source_for_entry(entry)
            item = grouped.setdefault(source, {"calls": 0, "feasible": 0, "best_updates": 0, "strict_current_improvements": 0, "original_returns": 0})
            item["calls"] += 1
            item["feasible"] += int(bool(entry.get("candidate_feasible")))
            item["best_updates"] += int(bool(entry.get("best_updated")))
            item["original_returns"] += int(bool(entry.get("candidate_same_as_current")))
            candidate = _lex(entry.get("candidate_cmax"), entry.get("candidate_recovery_count"))
            current = _lex(entry.get("current_cmax_before"), entry.get("current_recovery_before"))
            item["strict_current_improvements"] += int(candidate is not None and current is not None and candidate < current)
        for source, item in sorted(grouped.items()):
            mode = row.get("mode") or ("B2" if row.get("algorithm") == "KG-ALNS-B2" else "B1")
            out.append({"instance_id": row["instance_id"], "seed": row["seed"], "mode": mode, "source": source, **item})
    return out


def _write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _build_summary(comparison_rows):
    pairs = []
    for case in ALL_CASES:
        group = [row for row in comparison_rows if (row["instance_id"], int(row["seed"])) == case]
        by_alg = {row["algorithm"]: row for row in group}
        b1, b2, random = by_alg["KG-ALNS-B1"], by_alg["KG-ALNS-B2"], by_alg["Random-ALNS"]
        pairs.append({
            "instance_id": case[0], "seed": case[1],
            "b1_cmax": b1.get("cmax"), "b1_recovery_count": b1.get("recovery_count"),
            "b2_cmax": b2.get("cmax"), "b2_recovery_count": b2.get("recovery_count"),
            "b1_vs_b2": _winner(b1, b2), "b2_vs_random": _winner(b2, random),
            "b2_cmax_improvement_pct_vs_random": ((int(random["cmax"]) - int(b2["cmax"])) / int(random["cmax"]) * 100.0) if random.get("cmax") and b2.get("cmax") is not None else None,
        })
    aggregate = {}
    for algorithm in ALGORITHMS:
        vals = [row for row in comparison_rows if row["algorithm"] == algorithm and row.get("validation_ok")]
        aggregate[algorithm] = {
            "runs": len(vals),
            "mean_cmax": statistics.mean([int(row["cmax"]) for row in vals]) if vals else None,
            "mean_recovery_count": statistics.mean([int(row["recovery_count"]) for row in vals]) if vals else None,
            "mean_total_time_s": statistics.mean([float(row["total_time_s"]) for row in vals if row.get("total_time_s") is not None]) if any(row.get("total_time_s") is not None for row in vals) else None,
        }
    # Keep the labels tied to the compared algorithms.  LEFT_WIN means the
    # left-hand algorithm in _winner (B1 or B2 respectively) won; it must not
    # be reported as a generic "KG_WIN" because that reverses the B1/B2 pair
    # interpretation for readers of the extension report.
    b1wins = {"B1_WIN": 0, "B2_WIN": 0, "TIE": 0}
    b2wins = {"B2_WIN": 0, "RANDOM_WIN": 0, "TIE": 0}
    for pair in pairs:
        b1wins["B1_WIN" if pair["b1_vs_b2"] == "LEFT_WIN" else "B2_WIN" if pair["b1_vs_b2"] == "RIGHT_WIN" else "TIE"] += 1
        b2wins["B2_WIN" if pair["b2_vs_random"] == "LEFT_WIN" else "RANDOM_WIN" if pair["b2_vs_random"] == "RIGHT_WIN" else "TIE"] += 1
    return {"schema": "KGALNSDiversityExtensionSummary/v1", "pair_count": len(pairs), "pairs": pairs, "aggregate": aggregate, "b1_vs_b2": b1wins, "b2_vs_random": b2wins}


def _readable_pair_result(value, left, right):
    return {"LEFT_WIN": left, "RIGHT_WIN": right, "TIE": "平局"}.get(value, value)


def rebuild_summary(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    """Rebuild summary/report metadata from persisted rows without solver calls."""
    output, report_output = Path(output), Path(report_output)
    comparison_rows = list(csv.DictReader((output / "comparison_results.csv").open(encoding="utf-8", newline="")))
    summary = _build_summary(comparison_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (report_output / "summary.json").write_bytes((output / "summary.json").read_bytes())
    validation = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
    validation["output_hashes"]["summary.json"] = file_hash(output / "summary.json")
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (report_output / "validation_report.json").write_bytes((output / "validation_report.json").read_bytes())
    return summary


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("extension output exists; refusing to overwrite")
    source_protocol, states = _load_states()
    baseline_rows = _load_baselines(states)
    existing_b2 = _load_existing_b2(states)
    new_rows = []
    for case in NEW_CASES:
        state = states[case]
        for mode in ("B1", "B2"):
            new_rows.append(_run_one(state, mode))
    combined = []
    for case in ALL_CASES:
        for algorithm in ("CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1"):
            combined.append(_comparison_row(baseline_rows[(case[0], case[1], algorithm)], "PR10_historical"))
        if case in {("KG_MED_M03", 101), ("KG_MED_M08", 101)}:
            combined.append(_comparison_row(existing_b2[(case[0], case[1], "B2")], "PR14_existing"))
        else:
            combined.append(_comparison_row(next(row for row in new_rows if (row["instance_id"], int(row["seed"]), row["mode"]) == (case[0], case[1], "B2")), "new_run"))
    protocol = {
        "schema": "KGALNSDiversityExtension/v1", "git_baseline": _git_head(),
        "new_cases": [list(case) for case in NEW_CASES], "all_cases": [list(case) for case in ALL_CASES],
        "modes": ["B1", "B2"], "total_new_runs": len(new_rows),
        "existing_pr14_runs_reused": 2, "baseline_source_dirs": [str(path) for path in BASELINE_DIRS],
        "existing_pr14_source": str(EXISTING_B2), "source_protocol_sha256": file_hash(SOURCE / "protocol.json"),
        "source_protocol_hash": canonical_hash(source_protocol),
        "fixed_parameters": {"total_time_limit_s": 180.0, "repair_time_limit_s": 2.0, "workers": 1, "max_iterations": 10000, "seed_scope": "per_case", "seeds": sorted({case[1] for case in ALL_CASES})},
        "input_hashes": [{k: states[case][k] for k in ("instance_id", "seed", "instance_hash", "instance_file_sha256", "graph_file_sha256", "initial_solution_sha256")} for case in ALL_CASES],
        "baseline_note": "CP-SAT/Ordinary-ALNS/Random-ALNS and historical B1 rows are read-only PR10 records; they are not rerun in this extension.",
        "python": sys.version, "platform": platform.platform(),
    }
    comparison_rows = combined
    source_inputs = list(new_rows)
    for case in ALL_CASES:
        source_inputs.append(baseline_rows[(case[0], case[1], "KG-ALNS-B1")])
    source_inputs.extend(existing_b2.values())
    source_rows = _source_stats(source_inputs)
    summary = _build_summary(comparison_rows)
    output.mkdir(parents=True)
    (output / "runs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n" for row in new_rows), encoding="utf-8")
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    _write_csv(output / "comparison_results.csv", comparison_rows)
    _write_csv(output / "convergence_checkpoints.csv", _checkpoints(new_rows + [existing_b2[("KG_MED_M03", 101, "B2")], existing_b2[("KG_MED_M08", 101, "B2")]]))
    _write_csv(output / "neighborhood_source_statistics.csv", source_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {
        "schema": "KGALNSDiversityExtensionValidation/v1", "new_run_count": len(new_rows),
        "new_runs_all_validation_ok": all(row["validation_ok"] for row in new_rows),
        "new_runs_all_budget_ok": all(row["budget_ok"] for row in new_rows),
        "existing_pr14_rows_reused": len(existing_b2) == 4,
        "baseline_rows_validated": len(baseline_rows) == 32,
        "baseline_comparable_initial_hashes": True,
        "baseline_source_read_only": True, "output_hashes": {},
    }
    for name in ("runs.jsonl", "experiment_protocol.json", "comparison_results.csv", "convergence_checkpoints.csv", "neighborhood_source_statistics.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    report_output.mkdir(parents=True)
    readme = [
        "# KG-ALNS B2邻域多样性扩展验证", "",
        "本实验在PR #14冻结机制下新增6组实例/种子，各执行B1和B2一次，共12次新运行；M03/101和M08/101复用PR #14已有B1/B2结果，不重新运行。PR #10的CP-SAT、Ordinary-ALNS、Random-ALNS及历史B1记录只读引用。", "",
        "## 八组B1/B2结果", "",
        "| 实例/种子 | B1目标 | B2目标 | B1→B2 | B2 vs Random | B2不同集合 | B2触发 |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for pair in summary["pairs"]:
        readme.append(f"| {pair['instance_id']}/{pair['seed']} | ({pair['b1_cmax']},{pair['b1_recovery_count']}) | ({pair['b2_cmax']},{pair['b2_recovery_count']}) | {_readable_pair_result(pair['b1_vs_b2'], 'B1胜', 'B2胜')} | {_readable_pair_result(pair['b2_vs_random'], 'B2胜', 'Random胜')} | {next(r['unique_job_sets'] for r in comparison_rows if r['instance_id']==pair['instance_id'] and int(r['seed'])==pair['seed'] and r['algorithm']=='KG-ALNS-B2')} | {next(r['diversity_trigger_count'] for r in comparison_rows if r['instance_id']==pair['instance_id'] and int(r['seed'])==pair['seed'] and r['algorithm']=='KG-ALNS-B2')} |")
    readme += ["", "## 八组四算法对比", "", "| 实例/种子 | CP-SAT | Ordinary-ALNS | Random-ALNS | KG-ALNS B2 |", "|---|---:|---:|---:|---:|"]
    for case in ALL_CASES:
        group = {r["algorithm"]: r for r in comparison_rows if (r["instance_id"], int(r["seed"])) == case}
        readme.append(f"| {case[0]}/{case[1]} | ({group['CP-SAT']['cmax']},{group['CP-SAT']['recovery_count']}) | ({group['Ordinary-ALNS']['cmax']},{group['Ordinary-ALNS']['recovery_count']}) | ({group['Random-ALNS']['cmax']},{group['Random-ALNS']['recovery_count']}) | ({group['KG-ALNS-B2']['cmax']},{group['KG-ALNS-B2']['recovery_count']}) |")
    readme += ["", f"八组平均Cmax：CP-SAT {summary['aggregate']['CP-SAT']['mean_cmax']:.3f}，Ordinary-ALNS {summary['aggregate']['Ordinary-ALNS']['mean_cmax']:.3f}，Random-ALNS {summary['aggregate']['Random-ALNS']['mean_cmax']:.3f}，KG-ALNS B2 {summary['aggregate']['KG-ALNS-B2']['mean_cmax']:.3f}。", f"B1/B2字典序胜负：B1胜{summary['b1_vs_b2']['B1_WIN']}、B2胜{summary['b1_vs_b2']['B2_WIN']}、平{summary['b1_vs_b2']['TIE']}；B2/Random：B2胜{summary['b2_vs_random']['B2_WIN']}、Random胜{summary['b2_vs_random']['RANDOM_WIN']}、平{summary['b2_vs_random']['TIE']}。", "", "## 说明", "", "四算法表中的基线来自PR #10历史180秒记录，不是与本轮B2同批重跑。字典序目标先比较Cmax，再比较恢复资格数；本扩展的八组结果不构成统计显著性结论。`neighborhood_source_statistics.csv`区分知识算子直接执行、知识重选和随机回退。", "", "B2若在更多固定组上改善，只能说明该开关值得进入更大规模验证；本轮不自动运行其余正式实验。"]
    (report_output / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    for name in ("comparison_results.csv", "convergence_checkpoints.csv", "neighborhood_source_statistics.csv", "summary.json", "experiment_protocol.json", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return new_rows, summary, validation


def rebuild_source_statistics(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    """Rebuild source attribution from existing traces without solver calls."""
    output, report_output = Path(output), Path(report_output)
    _, states = _load_states()
    baselines = _load_baselines(states)
    existing = _load_existing_b2(states)
    new_rows = _read_jsonl(output / "runs.jsonl")
    source_inputs = list(new_rows)
    for case in ALL_CASES:
        source_inputs.append(baselines[(case[0], case[1], "KG-ALNS-B1")])
    source_inputs.extend(existing.values())
    _write_csv(output / "neighborhood_source_statistics.csv", _source_stats(source_inputs))
    validation = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
    validation["source_statistics_rebuilt_without_solver"] = True
    validation["output_hashes"]["neighborhood_source_statistics.csv"] = file_hash(output / "neighborhood_source_statistics.csv")
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    for name in ("neighborhood_source_statistics.csv", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    parser.add_argument("--rebuild-source-statistics", action="store_true")
    parser.add_argument("--rebuild-summary", action="store_true")
    args = parser.parse_args(argv)
    if args.rebuild_summary:
        rebuild_summary(args.output, args.report_output)
    elif args.rebuild_source_statistics:
        rebuild_source_statistics(args.output, args.report_output)
    else:
        run(args.output, args.report_output)


if __name__ == "__main__":
    main()

