"""Controlled B1/B2 diversity-switch validation for M03/101 and M08/101."""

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
from .kg_alns_trace_capture_m03_101 import _operator_stats
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_to_dict
from .recovery_validation import validate_recovery_solution


CASES = (("KG_MED_M03", 101), ("KG_MED_M08", 101))
MODES = ("B1", "B2")
DEFAULT_OUTPUT = Path("work/kg_alns_diversity_b2_m03_m08_v1")
REPORT_OUTPUT = Path("reports/kg_alns_diversity_b2_m03_m08_v1")


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _config_payload(config):
    payload = dataclasses.asdict(config)
    payload["enabled_operators"] = list(config.enabled_operators)
    if config.initial_operator_weights is not None:
        payload["initial_operator_weights"] = dict(config.initial_operator_weights)
    return payload


def _load_states():
    source_protocol, instances, _ = _validate_source(SOURCE)
    states = []
    for instance_id, seed in CASES:
        data = instances[instance_id]
        initial = data[f"initial_{seed}"].solution
        instance = data["bundle"].instance
        issues = validate_recovery_solution(instance, initial)
        if issues:
            raise ValueError(f"invalid frozen initial solution {instance_id}/{seed}: {issues}")
        states.append({
            "instance_id": instance_id,
            "seed": seed,
            "data": data,
            "instance": instance,
            "graph": data["graph"],
            "initial": initial,
            "instance_hash": data["bundle"].instance_hash,
            "instance_file_sha256": data["input"]["instance_file_sha256"],
            "graph_file_sha256": data["input"]["graph_file_sha256"],
            "initial_solution_sha256": canonical_hash(solution_to_dict(initial)),
        })
    return source_protocol, states


def _run_one(state, mode):
    base = _algorithm_config("KG-ALNS-B1", state["seed"])
    config = dataclasses.replace(
        base,
        diversity_control_enabled=(mode == "B2"),
    )
    started = time.perf_counter()
    result = run_kg_alns(
        state["instance"], config,
        initial_solution=state["initial"], graph=state["graph"],
    )
    elapsed = time.perf_counter() - started
    best = result.best_solution
    issues = validate_recovery_solution(state["instance"], best) if best else ("missing best",)
    return {
        "schema": "KGALNSDiversityB2/v1",
        "run_id": f"{state['instance_id']}|seed{state['seed']}|{mode}",
        "instance_id": state["instance_id"], "seed": state["seed"],
        "mode": mode, "algorithm": f"KG-ALNS-{mode}",
        "algorithm_config": _config_payload(config),
        "instance_hash": state["instance_hash"],
        "instance_file_sha256": state["instance_file_sha256"],
        "graph_file_sha256": state["graph_file_sha256"],
        "initial_solution_sha256": state["initial_solution_sha256"],
        "initial_objective": [state["initial"].reported_makespan, state["initial"].reported_recovery_count],
        "initial_solution": solution_to_dict(state["initial"]),
        "status": result.status, "iterations": result.iterations,
        "termination_reason": result.termination_reason,
        "initial_time_s": result.initial_time_s,
        "search_time_s": result.total_time_s,
        "total_time_s": elapsed,
        "best_solution": solution_to_dict(best) if best else None,
        "best_objective": [best.reported_makespan, best.reported_recovery_count] if best else None,
        "best_updates": [entry for entry in result.trace if entry.get("best_updated")],
        "validation_ok": bool(best and not issues),
        "validation_issues": [f"{getattr(i, 'code', 'ERROR')}: {getattr(i, 'detail', i)}" for i in issues],
        "budget_ok": bool(best and len(best.recovered) <= state["instance"].recovery_limit),
        "trace": list(result.trace),
        "weight_history": list(result.weight_history),
        "operator_stats": result.operator_stats,
        "final_weights": result.final_weights,
    }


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


def _comparison_row(row):
    trace = row["trace"]
    selected = [tuple(sorted(int(job) for job in (entry.get("selected_jobs") or []))) for entry in trace]
    triggers = [entry for entry in trace if entry.get("diversity_triggered")]
    return {
        "instance_id": row["instance_id"], "seed": row["seed"], "mode": row["mode"],
        "cmax": row["best_objective"][0] if row["best_objective"] else None,
        "recovery_count": row["best_objective"][1] if row["best_objective"] else None,
        "initial_cmax": row["initial_objective"][0],
        "initial_recovery_count": row["initial_objective"][1],
        "iterations": row["iterations"], "best_updates": len(row["best_updates"]),
        "original_solution_returns": sum(bool(e.get("candidate_same_as_current")) for e in trace),
        "original_solution_rate": (
            sum(bool(e.get("candidate_same_as_current")) for e in trace) / len(trace)
            if trace else None
        ),
        "unique_job_sets": len(set(selected)),
        "diversity_trigger_count": len(triggers),
        "diversity_resampled_count": sum(
            bool(e.get("diversity_resampled_jobs") and
                 e.get("diversity_resampled_jobs") != e.get("diversity_original_jobs"))
            for e in triggers
        ),
        "total_time_s": row["total_time_s"],
        "validation_ok": row["validation_ok"], "budget_ok": row["budget_ok"],
    }


def _diversity_rows(row):
    return [{
        "instance_id": row["instance_id"], "seed": row["seed"], "mode": row["mode"],
        "iteration": entry.get("iteration"), "operator": entry.get("operator"),
        "state_signature": entry.get("diversity_state_signature"),
        "original_jobs": json.dumps(entry.get("diversity_original_jobs"), ensure_ascii=False),
        "resampled_jobs": json.dumps(entry.get("diversity_resampled_jobs"), ensure_ascii=False),
        "strategy": entry.get("diversity_reselection_strategy"),
        "repair_status": entry.get("repair_status"),
        "candidate_same_as_current": entry.get("candidate_same_as_current"),
        "best_updated": entry.get("best_updated"),
    } for entry in row["trace"] if entry.get("diversity_triggered")]


def _weight_rows(row):
    output = []
    for entry in row["weight_history"]:
        before, after = entry.get("weights_before") or {}, entry.get("weights_after") or {}
        for operator in sorted(set(before) | set(after)):
            output.append({
                "instance_id": row["instance_id"], "seed": row["seed"], "mode": row["mode"],
                "iteration": entry.get("iteration"), "operator": operator,
                "weight_before": before.get(operator), "weight_after": after.get(operator),
            })
    return output


def _readme(report, summary, protocol):
    rows = summary["runs"]
    lines = [
        "# KG-ALNS B2停滞感知邻域多样性最小验证", "",
        "本实验在固定冻结初始解、180秒搜索预算、2秒局部修复和相同随机种子下，比较B1（开关关闭）与B2（开关开启）。B2仅针对普通知识工件邻域，在相同完整状态下重复且返回原解时进行有限重选；kg_joint、评分、精确掩码、CP-SAT模型和自适应权重参数均未修改。", "",
        "## 结果", "",
        "| 实例/种子 | 模式 | Cmax | 恢复数 | 迭代 | Best更新 | 原解返回率 | 不同工件集合 | 触发次数 | 验证 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['instance_id']}/{row['seed']} | {row['mode']} | {row['cmax']} | {row['recovery_count']} | {row['iterations']} | {row['best_updates']} | {row['original_solution_rate']:.2%} | {row['unique_job_sets']} | {row['diversity_trigger_count']} | {row['validation_ok']} |"
        )
    lines += [
        "", "## 边界", "",
        "本轮仅包含M03/101和M08/101各一组B1/B2运行，不具有统计显著性。完整Trace仅保存在本地work目录；GitHub目录仅保存精简统计。若B2出现变化，只能作为该固定状态下的机制证据，不能外推到全部实例。", "",
        f"代码基线：`{protocol['git_baseline']}`。输入实例、图谱和冻结初始解哈希见 `experiment_protocol.json`。",
    ]
    (report / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("B2 output exists; refusing to overwrite")
    source_protocol, states = _load_states()
    rows = []
    for state in states:
        for mode in MODES:
            rows.append(_run_one(state, mode))
    protocol = {
        "schema": "KGALNSDiversityB2/v1", "git_baseline": _git_head(),
        "cases": [[instance_id, seed] for instance_id, seed in CASES],
        "modes": list(MODES), "source_phase6": str(SOURCE.as_posix()),
        "source_protocol_sha256": file_hash(SOURCE / "protocol.json"),
        "config_inheritance": "PR10 180-second KG-ALNS B1 config; only diversity_control_enabled differs",
        "source_protocol_hash": canonical_hash(source_protocol),
        "python": sys.version, "platform": platform.platform(),
        "inputs": [{k: state[k] for k in ("instance_id", "seed", "instance_hash", "instance_file_sha256", "graph_file_sha256", "initial_solution_sha256")} for state in states],
    }
    comparisons = [_comparison_row(row) for row in rows]
    operator_rows = []
    for row in rows:
        operator_rows.extend(_operator_stats({**row, "algorithm": row["algorithm"]}))
    diversity_rows = []
    weight_rows = []
    for row in rows:
        diversity_rows.extend(_diversity_rows(row))
        weight_rows.extend(_weight_rows(row))
    output.mkdir(parents=True)
    (output / "runs.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n" for row in rows),
        encoding="utf-8",
    )
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    _write_csv(output / "comparison_results.csv", comparisons)
    _write_csv(output / "operator_statistics.csv", operator_rows)
    _write_csv(output / "diversity_events.csv", diversity_rows)
    _write_csv(output / "weight_dynamics.csv", weight_rows)
    summary = {
        "schema": "KGALNSDiversityB2Summary/v1", "run_count": len(rows),
        "runs": comparisons,
        "paired": [{
            "instance_id": instance_id, "seed": seed,
            "B1": next(r for r in comparisons if r["instance_id"] == instance_id and r["seed"] == seed and r["mode"] == "B1"),
            "B2": next(r for r in comparisons if r["instance_id"] == instance_id and r["seed"] == seed and r["mode"] == "B2"),
        } for instance_id, seed in CASES],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {
        "schema": "KGALNSDiversityB2Validation/v1", "run_count": len(rows),
        "all_validation_ok": all(row["validation_ok"] for row in rows),
        "all_budget_ok": all(row["budget_ok"] for row in rows),
        "same_initial_solution_per_case": all(
            len({r["initial_solution_sha256"] for r in rows if r["instance_id"] == instance_id}) == 1
            for instance_id, _ in CASES
        ),
        "config_difference_only_diversity_switch": all(
            {k: v for k, v in rows[i]["algorithm_config"].items() if k != "diversity_control_enabled"}
            == {k: v for k, v in rows[i + 1]["algorithm_config"].items() if k != "diversity_control_enabled"}
            for i in (0, 2)
        ),
        "output_hashes": {},
    }
    for name in ("runs.jsonl", "experiment_protocol.json", "comparison_results.csv", "operator_statistics.csv", "diversity_events.csv", "weight_dynamics.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    report_output.mkdir(parents=True)
    _readme(report_output, summary, protocol)
    for name in ("comparison_results.csv", "operator_statistics.csv", "diversity_events.csv", "weight_dynamics.csv", "summary.json", "experiment_protocol.json", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return rows, summary, validation


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    args = parser.parse_args(argv)
    run(args.output, args.report_output)


if __name__ == "__main__":
    main()
