"""Four-state comparison pilot for CP-SAT, Ordinary-ALNS, Random-ALNS and B1 KG-ALNS.

The B1 rows are read from the frozen phase8 pilot.  Only missing baseline rows
are executed.  All algorithms start from the same frozen initial solution.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from .kg_alns import KGALNSConfig, run_kg_alns
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_from_dict, solution_to_dict
from .recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


KEYS = (("KG_MED_M01", 101), ("KG_MED_M01", 103),
        ("KG_MED_M08", 101), ("KG_MED_M08", 103))
PILOT = Path("work/phase8_kg_joint_b1_pilot_v3")
DEFAULT_OUTPUT = Path("work/kg_alns_comparison_pilot_v1")
REPORT_OUTPUT = Path("reports/kg_alns_comparison_pilot_v1")
ALGORITHMS = ("CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1")


def _git_head() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                              text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _config_payload(config):
    payload = dataclasses.asdict(config)
    payload["enabled_operators"] = list(config.enabled_operators)
    if config.initial_operator_weights is not None:
        payload["initial_operator_weights"] = dict(config.initial_operator_weights)
    return payload


def _lex(row):
    return (row.get("cmax"), row.get("recovery_count"))


def _load_inputs():
    source_protocol, instances, _ = _validate_source(SOURCE)
    pilot_protocol = json.loads((PILOT / "protocol.json").read_text(encoding="utf-8"))
    if pilot_protocol.get("git_baseline") != "0676a47bc1ff5ff6491154286a5e90cb7c131e97":
        raise ValueError("B1-v3 baseline SHA mismatch")
    pilot_rows = {
        (row["instance_id"], int(row["seed"])): row
        for row in (json.loads(line) for line in (PILOT / "pilot_runs.jsonl").read_text(encoding="utf-8").splitlines())
    }
    states = []
    for instance_id, seed in KEYS:
        data = instances[instance_id]
        row = pilot_rows[(instance_id, seed)]
        best = solution_from_dict(row["best_solution"])
        issues = validate_recovery_solution(data["bundle"].instance, best)
        if issues or not row.get("validation_ok"):
            raise ValueError(f"invalid B1 best solution: {instance_id}/{seed}: {issues}")
        if len(best.recovered) > data["bundle"].instance.recovery_limit:
            raise ValueError(f"B1 recovery budget exceeded: {instance_id}/{seed}")
        states.append({
            "instance_id": instance_id, "seed": seed, "data": data,
            "instance": data["bundle"].instance, "graph": data["graph"],
            "initial": data[f"initial_{seed}"].solution, "kg_row": row,
            "kg_best": best,
            "instance_hash": data["bundle"].instance_hash,
            "instance_file_sha256": data["input"]["instance_file_sha256"],
            "graph_file_sha256": data["input"]["graph_file_sha256"],
        })
    return source_protocol, pilot_protocol, states


def _record_from_solution(instance, state, algorithm, solution, *, status,
                          init_time_s, search_time_s, total_time_s,
                          outcome=None, config=None, source="new_run"):
    issues = validate_recovery_solution(instance, solution) if solution else ()
    valid = solution is not None and not issues
    cmax = recovery = None
    if valid:
        cmax, recovery, _ = recompute_recovery_metrics(instance, solution)
    return {
        "instance_id": state["instance_id"], "seed": state["seed"],
        "algorithm": algorithm, "source": source,
        "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"],
        "initial_solution_sha256": canonical_hash(solution_to_dict(state["initial"])),
        "cmax": cmax, "recovery_count": recovery,
        "lexicographic_objective": [cmax, recovery] if valid else None,
        "status": status, "validation_ok": valid,
        "violations": [f"{i.code}: {i.detail}" for i in issues],
        "initial_time_s": init_time_s, "search_time_s": search_time_s,
        "total_time_s": total_time_s,
        "makespan_optimal": bool(outcome.makespan_optimal) if outcome else None,
        "recovery_count_optimal": bool(outcome.recovery_count_optimal) if outcome else None,
        "makespan_bound": outcome.makespan_bound if outcome else None,
        "recovery_count_bound": outcome.recovery_count_bound if outcome else None,
        "candidate_found": bool(solution),
        "algorithm_config": config or {},
        "best_solution": solution_to_dict(solution) if valid else None,
    }


def _run_cpsat(state):
    started = time.perf_counter()
    outcome = solve_recovery_instance(
        state["instance"], RecoverySolverConfig(time_limit_s=60.0, workers=1,
                                                random_seed=state["seed"]),
        RecoveryScenario(hint_solution=state["initial"]),
    )
    elapsed = time.perf_counter() - started
    return _record_from_solution(
        state["instance"], state, "CP-SAT", outcome.solution,
        status=outcome.status, init_time_s=0.0, search_time_s=elapsed,
        total_time_s=elapsed, outcome=outcome,
        config={"time_limit_s": 60.0, "workers": 1,
                "random_seed": state["seed"], "hint_solution": True},
    )


def _run_alns(state, algorithm):
    if algorithm == "Ordinary-ALNS":
        operators = ("random", "critical_path", "bottleneck_machine")
        compute_associations = True
    else:
        operators = ("random",)
        compute_associations = False
    config = KGALNSConfig(
        seed=state["seed"], total_time_limit_s=60.0, max_iterations=10000,
        initial_time_limit_s=1.0, repair_time_limit_s=2.0,
        adaptive_weights=True, weight_update_period=5, reaction_factor=0.3,
        exploration_probability=0.05, initial_temperature_cmax=10.0,
        initial_temperature_recovery=1.0, cooling_rate=0.97,
        stagnation_threshold=10, accept_equal=True,
        local_timing_mode="global_resequence", repair_scope_mode="global_resequence",
        adaptive_reward_mode="informative_reward", enabled_operators=operators,
        compute_associations=compute_associations,
    )
    started = time.perf_counter()
    result = run_kg_alns(state["instance"], config,
                         initial_solution=state["initial"], graph=None)
    elapsed = time.perf_counter() - started
    return _record_from_solution(
        state["instance"], state, algorithm, result.best_solution,
        status=result.status, init_time_s=result.initial_time_s,
        search_time_s=result.total_time_s, total_time_s=elapsed,
        config=_config_payload(config), source="new_run",
    )


def _reuse_kg(state):
    row = state["kg_row"]
    best = state["kg_best"]
    issues = validate_recovery_solution(state["instance"], best)
    return _record_from_solution(
        state["instance"], state, "KG-ALNS-B1", best,
        status=row.get("status", "COMPLETED"), init_time_s=0.0,
        search_time_s=row.get("alns_time_s"), total_time_s=row.get("alns_time_s"),
        config=row.get("algorithm_config", {}), source="reused_phase8_b1_v3",
    )


def _pairwise(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["instance_id"], row["seed"]), {})[row["algorithm"]] = row
    result = []
    for key, data in sorted(grouped.items()):
        kg = data["KG-ALNS-B1"]
        item = {"instance_id": key[0], "seed": key[1], "kg_cmax": kg["cmax"], "kg_recovery_count": kg["recovery_count"]}
        for alg in ("CP-SAT", "Ordinary-ALNS", "Random-ALNS"):
            base = data[alg]
            if kg["cmax"] is None or base["cmax"] is None:
                result[f"kg_vs_{alg}"] = None
                item[f"kg_vs_{alg}"] = None
                continue
            diff = (int(base["cmax"]), int(base["recovery_count"])) > (int(kg["cmax"]), int(kg["recovery_count"]))
            equal = (int(base["cmax"]), int(base["recovery_count"])) == (int(kg["cmax"]), int(kg["recovery_count"]))
            item[f"kg_vs_{alg}"] = "KG_WIN" if diff else "TIE" if equal else "BASELINE_WIN"
            item[f"kg_cmax_improvement_pct_vs_{alg}"] = ((int(base["cmax"]) - int(kg["cmax"])) / int(base["cmax"]) * 100.0) if int(base["cmax"]) else None
        result.append(item)
    return result


def _load_saved_rows(path: Path):
    rows = list(csv.DictReader((path / "comparison_results.csv").open(encoding="utf-8")))
    nullable_int = {"cmax", "recovery_count", "makespan_bound", "recovery_count_bound"}
    bool_fields = {"validation_ok", "candidate_found", "makespan_optimal", "recovery_count_optimal"}
    for row in rows:
        for field in nullable_int:
            if row.get(field) in (None, "", "None"):
                row[field] = None
            elif field in row:
                row[field] = int(float(row[field]))
        for field in bool_fields:
            row[field] = str(row.get(field, "")).lower() == "true"
        for field in ("seed",):
            row[field] = int(row[field])
        for field in ("initial_time_s", "search_time_s", "total_time_s"):
            if row.get(field) not in (None, "", "None"):
                row[field] = float(row[field])
    return rows


def finalize_existing(output: str | Path = DEFAULT_OUTPUT,
                      report_output: str | Path = REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    rows = _load_saved_rows(output)
    if len(rows) != 16:
        raise ValueError(f"expected 16 saved comparison rows, got {len(rows)}")
    protocol = json.loads((output / "experiment_protocol.json").read_text(encoding="utf-8"))
    _, _, states = _load_inputs()
    pairs = _pairwise(rows)
    summary = {"run_count": len(rows), "new_run_count": sum(r["source"] == "new_run" for r in rows), "reused_run_count": sum(r["source"] != "new_run" for r in rows), "pairwise": pairs, "by_algorithm": {alg: {"runs": sum(r["algorithm"] == alg for r in rows), "valid": sum(r["algorithm"] == alg and r["validation_ok"] for r in rows), "cmax": [r["cmax"] for r in rows if r["algorithm"] == alg], "recovery_count": [r["recovery_count"] for r in rows if r["algorithm"] == alg], "total_time_s": [r["total_time_s"] for r in rows if r["algorithm"] == alg], "proven_optimal": sum(bool(r["algorithm"] == alg and r.get("makespan_optimal") and r.get("recovery_count_optimal")) for r in rows)} for alg in ALGORITHMS}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {"rows": len(rows), "all_valid": all(r["validation_ok"] for r in rows), "input_states": len(states), "all_budget_ok": all(r["recovery_count"] is None or r["recovery_count"] <= s["instance"].recovery_limit for r in rows for s in states if s["instance_id"] == r["instance_id"]), "source_phase8_rows_valid": all(bool(s["kg_row"].get("validation_ok")) for s in states), "output_hashes": {}}
    for name in ("experiment_protocol.json", "comparison_results.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    (output / "baseline_fairness_audit.md").write_text(render_audit(protocol, states), encoding="utf-8")
    if report_output.exists():
        raise FileExistsError("report output already exists")
    report_output.mkdir(parents=True)
    (report_output / "README.md").write_text(render_readme(summary, validation, protocol), encoding="utf-8")
    for name in ("comparison_results.csv", "experiment_protocol.json", "summary.json", "validation_report.json", "baseline_fairness_audit.md"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return rows, summary, validation


def run(output: str | Path = DEFAULT_OUTPUT, report_output: str | Path = REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("comparison pilot output already exists")
    source_protocol, pilot_protocol, states = _load_inputs()
    rows = []
    for state in states:
        rows.append(_reuse_kg(state))
        rows.append(_run_cpsat(state))
        rows.append(_run_alns(state, "Ordinary-ALNS"))
        rows.append(_run_alns(state, "Random-ALNS"))
    output.mkdir(parents=True)
    protocol = {
        "schema": "KGALNSComparisonPilot/v1", "git_baseline": _git_head(),
        "source_phase6": str(SOURCE.as_posix()), "source_phase6_protocol_sha256": file_hash(SOURCE / "protocol.json"),
        "source_phase7_protocol_sha256": file_hash(Path("work/phase7_reward_comparison_v1/protocol.json")),
        "source_phase8_b1_protocol_sha256": file_hash(PILOT / "protocol.json"),
        "source_phase8_b1_runs_sha256": file_hash(PILOT / "pilot_runs.jsonl"),
        "states": [list(key) for key in KEYS], "algorithms": list(ALGORITHMS),
        "new_runs": 12, "reused_runs": 4,
        "frozen_initial_generation_time_limit_s": 20.0,
        "run_time_limit_s": 60.0, "repair_time_limit_s": 2.0, "workers": 1,
        "initial_solution_policy": "same frozen initial solution; CP-SAT receives it as hint; ALNS receives it directly",
        "cp_sat_config": {"time_limit_s": 60.0, "workers": 1, "random_seed": "per state seed", "hint": True},
        "alns_configs": {"Ordinary-ALNS": rows[2]["algorithm_config"], "Random-ALNS": rows[3]["algorithm_config"]},
        "rows": len(rows), "input_hashes": [{"instance_id": s["instance_id"], "instance_file_sha256": s["instance_file_sha256"], "graph_file_sha256": s["graph_file_sha256"], "initial_solution_sha256": canonical_hash(solution_to_dict(s["initial"]))} for s in states],
    }
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    fields = list(rows[0])
    with (output / "comparison_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    pairs = _pairwise(rows)
    summary = {"run_count": len(rows), "new_run_count": sum(r["source"] == "new_run" for r in rows), "reused_run_count": sum(r["source"] != "new_run" for r in rows), "pairwise": pairs, "by_algorithm": {alg: {"runs": sum(r["algorithm"] == alg for r in rows), "valid": sum(r["algorithm"] == alg and r["validation_ok"] for r in rows), "cmax": [r["cmax"] for r in rows if r["algorithm"] == alg], "recovery_count": [r["recovery_count"] for r in rows if r["algorithm"] == alg], "total_time_s": [r["total_time_s"] for r in rows if r["algorithm"] == alg], "proven_optimal": sum(bool(r["algorithm"] == alg and r.get("makespan_optimal") and r.get("recovery_count_optimal")) for r in rows)} for alg in ALGORITHMS}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {"rows": len(rows), "all_valid": all(r["validation_ok"] for r in rows), "input_states": len(states), "all_budget_ok": all(r["recovery_count"] is None or r["recovery_count"] <= s["instance"].recovery_limit for r in rows for s in states if s["instance_id"] == r["instance_id"]), "source_phase8_rows_valid": all(bool(s["kg_row"].get("validation_ok")) for s in states), "output_hashes": {}}
    for name in ("experiment_protocol.json", "comparison_results.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    audit = render_audit(protocol, states)
    (output / "baseline_fairness_audit.md").write_text(audit, encoding="utf-8")
    report_output.mkdir(parents=True)
    readme = render_readme(summary, validation, protocol)
    (report_output / "README.md").write_text(readme, encoding="utf-8")
    for name in ("comparison_results.csv", "experiment_protocol.json", "summary.json", "validation_report.json", "baseline_fairness_audit.md"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return rows, summary, validation


def render_audit(protocol, states):
    return f"""# 基线公平性审计\n\n- 本预检使用四个固定状态：{', '.join(f'{s['instance_id']}/{s['seed']}' for s in states)}。\n- 冻结初始解生成阶段的 CP-SAT 上限为 20 秒；该成本已在历史阶段生成并单独记录，本轮不重复生成。\n- 本轮每个新基线使用同一冻结初始解；CP-SAT 将其作为 hint，ALNS 直接将其作为 current/best 起点。\n- 每个新运行的搜索/求解上限为60秒，CP-SAT workers=1，ALNS局部修复上限2秒。\n- `Ordinary-ALNS` 是项目内部 `GENERAL_OPERATORS=(random, critical_path, bottleneck_machine)` 的简化基线，不是外部文献算法复现。\n- `KG-ALNS-B1` 直接复用 phase8 B1-v3 已完成结果，不重复运行。\n- phase6/phase7 的旧结果配置存在 legacy/informative 和六算子/七算子差异，因此不将其不加审计地替代当前四组对比结果。\n- 所有算法共享实例路线空间、机器资格、恢复预算、工序先后、机器互斥和字典序目标。\n\n基准代码：`{protocol['git_baseline']}`。\n"""


def render_readme(summary, validation, protocol):
    lines = ["# KG-ALNS正式对比实验：四组小规模预检", "", "## 实验目的", "", "比较 CP-SAT、项目内部 Ordinary-ALNS、Random-ALNS 与已验证 B1 版本七算子 KG-ALNS。本文轮只做四组预检，不开展消融、Top3 或 B2 实验。", "", "## 时间与公平性", "", "冻结初始解生成阶段使用过20秒 CP-SAT；该成本不被伪装为60秒搜索，报告中单独列出。四种方法均从同一冻结初始解出发；CP-SAT使用该解作为hint，ALNS直接使用该解作为起点。新运行求解/搜索上限60秒，workers=1。", "", "## 结果文件", "", "`comparison_results.csv` 每行对应一个算法/实例/种子运行；`summary.json` 保存逐组配对与按算法汇总；`baseline_fairness_audit.md` 记录配置和口径审计。", "", f"代码基线：`{protocol['git_baseline']}`。", "", "## 当前验证状态", "", f"共记录 {summary['run_count']} 条结果，其中新增运行 {summary['new_run_count']} 条、复用 B1-v3 {summary['reused_run_count']} 条；独立验证：{'通过' if validation['all_valid'] else '未全部通过'}。", "", "Ordinary-ALNS 仅表示本项目内部三类通用邻域算子基线，不声称为外部文献复现。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(); parser.add_argument("--output", default=str(DEFAULT_OUTPUT)); parser.add_argument("--report-output", default=str(REPORT_OUTPUT)); parser.add_argument("--finalize-existing", action="store_true"); args = parser.parse_args(argv)
    if args.finalize_existing:
        finalize_existing(args.output, args.report_output)
    else:
        run(args.output, args.report_output)


if __name__ == "__main__":
    main()
