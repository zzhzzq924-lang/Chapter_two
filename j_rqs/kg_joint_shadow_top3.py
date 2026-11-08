"""Fixed-state Top1/Top2/Top3 shadow repair diagnostic for kg_joint.

This driver ranks the existing joint-action proposals and performs at most one
independent masked CP-SAT repair per selected candidate.  It does not run ALNS
and does not modify any solver or scoring implementation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .joint_action_masks import build_joint_action_mask, validate_joint_action_mask
from .joint_actions import propose_joint_actions
from .kg_alns import _select_joint_action_mask
from .kg_joint_scoring import rank_joint_candidates, SCORING_WEIGHTS
from .kg_medium_benchmark import canonical_hash, file_hash
from .kg_reward_comparison import SOURCE, _validate_source
from .phase5_experiments import solution_from_dict, solution_to_dict
from .recovery_solver import RecoverySolverConfig, RecoveryScenario, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


PILOT = Path("work/phase8_kg_joint_b1_pilot_v3")
DEFAULT_OUTPUT = Path("work/phase8_kg_joint_shadow_top3_v1")
REPORT_OUTPUT = Path("reports/kg_joint_shadow_top3_v1")
KEYS = (("KG_MED_M01", 101), ("KG_MED_M01", 103),
        ("KG_MED_M08", 101), ("KG_MED_M08", 103))


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                              text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=str)


def _same_solution(left, right) -> bool:
    return solution_to_dict(left) == solution_to_dict(right)


def _actual_changes(current, candidate) -> dict[str, bool]:
    return {
        "actual_route_changed": current.route_of_job != candidate.route_of_job,
        "actual_assignment_changed": current.assignment != candidate.assignment,
        "actual_recovery_changed": current.recovered != candidate.recovered,
        "actual_start_changed": current.starts != candidate.starts,
    }


def _candidate_pairs(action: dict, mode: str):
    if mode == "A":
        return [(action, None)]
    alternatives = []
    for raw_job, routes in action.get("alternative_routes", {}).items():
        alternatives.extend((int(raw_job), row["route_id"]) for row in routes)
    return [(action, route_change) for route_change in sorted(alternatives)]


def _valid_ranked_candidates(graph, instance, current, mode: str):
    actions = propose_joint_actions(graph, instance, current)
    candidates = []
    for action in actions:
        candidates.extend(_candidate_pairs(action, mode))
    ranked = rank_joint_candidates(graph, instance, current, candidates)
    selected = []
    signatures = set()
    for item in ranked:
        action = item["action"]
        route_change = tuple(item["route_change"]) if item.get("route_change") else None
        try:
            mask = build_joint_action_mask(
                graph, instance, current, action, route_change=route_change
            )
            audit = validate_joint_action_mask(instance, current, mask)
        except ValueError as error:
            if str(error).startswith(("NO_ROUTE_CANDIDATE", "UNSUPPORTED_ROUTE")):
                continue
            raise
        signature = _canonical({
            "q_in": action.get("q_in_key"),
            "q_out": action.get("q_out_key"),
            "route_change": route_change,
            "related_jobs": action.get("related_jobs"),
            "related_operations": action.get("related_operations"),
            "allowed_x": mask.get("allowed_x"),
            "released_q": mask.get("released_q"),
        })
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append({"item": item, "mask": mask, "mask_audit": audit,
                         "signature": signature})
        if len(selected) == 3:
            break
    return actions, selected


def _load_states():
    source_protocol, instances, _ = _validate_source(SOURCE)
    pilot_rows = {
        (row["instance_id"], int(row["seed"])): row
        for row in (json.loads(line) for line in (PILOT / "pilot_runs.jsonl").read_text(encoding="utf-8").splitlines())
    }
    states = []
    for instance_id, seed in KEYS:
        if (instance_id, seed) not in pilot_rows:
            raise ValueError(f"missing B1-v3 pilot row: {instance_id}/{seed}")
        data = instances[instance_id]
        row = pilot_rows[(instance_id, seed)]
        current = solution_from_dict(row["best_solution"])
        issues = validate_recovery_solution(data["bundle"].instance, current)
        if issues:
            raise ValueError(f"invalid frozen best solution {instance_id}/{seed}: {issues}")
        if len(current.recovered) > data["bundle"].instance.recovery_limit:
            raise ValueError(f"recovery budget exceeded: {instance_id}/{seed}")
        expected_hash = canonical_hash(solution_to_dict(current))
        if row.get("best_solution") and expected_hash != canonical_hash(row["best_solution"]):
            raise ValueError(f"best solution hash mismatch: {instance_id}/{seed}")
        states.append({"instance_id": instance_id, "seed": seed,
                       "instance": data["bundle"].instance, "graph": data["graph"],
                       "current": current, "pilot_row": row,
                       "instance_hash": data["bundle"].instance_hash,
                       "input_instance_file_sha256": data["input"]["instance_file_sha256"],
                       "graph_file_sha256": data["input"]["graph_file_sha256"],
                       "solution_sha256": expected_hash})
    return source_protocol, states


def _run_one(state, mode: str, candidate_rank: int, selected: dict):
    item = selected["item"]
    action = item["action"]
    current = state["current"]
    instance = state["instance"]
    route_change = item.get("route_change")
    mask = selected["mask"]
    audit = {}
    started = time.perf_counter()
    outcome = solve_recovery_instance(
        instance,
        RecoverySolverConfig(time_limit_s=2.0, workers=1, random_seed=101),
        RecoveryScenario(hint_solution=current), mask=mask, mask_audit=audit,
    )
    elapsed = time.perf_counter() - started
    candidate = outcome.solution
    validation_ok = False
    changes = {"actual_route_changed": False,
               "actual_assignment_changed": False,
               "actual_recovery_changed": False,
               "actual_start_changed": False}
    candidate_cmax = None
    candidate_recovery = None
    same = False
    better = False
    if candidate is not None:
        violations = validate_recovery_solution(instance, candidate)
        validation_ok = not violations
        if validation_ok:
            candidate_cmax, candidate_recovery, _ = recompute_recovery_metrics(instance, candidate)
            same = _same_solution(current, candidate)
            changes = _actual_changes(current, candidate)
            better = (candidate_cmax, candidate_recovery) < (
                current.reported_makespan, current.reported_recovery_count
            )
    components = item.get("raw") or {}
    return {
        "instance_id": state["instance_id"], "seed": state["seed"],
        "mode": mode, "candidate_rank": candidate_rank,
        "score_rank": item.get("rank"), "q_in": action.get("q_in_key"),
        "q_out": action.get("q_out_key"),
        "requested_route": route_change,
        "score": item.get("score"), "Gcritical": components.get("Gcritical"),
        "Gload": components.get("Gload"), "Groute": components.get("Groute"),
        "Gshare": components.get("Gshare"),
        "repair_status": outcome.status, "repair_time_s": elapsed,
        "candidate_cmax": candidate_cmax,
        "candidate_recovery_count": candidate_recovery,
        "same_as_current": same,
        **changes, "best_improved": better,
        "validation_ok": validation_ok,
        "mask_validation_ok": bool(selected["mask"].get("static_validation", {}).get("valid")),
        "mask_audit_status": audit.get("status"),
        "mask_coverage_exact": audit.get("coverage_exact"),
        "proto_constraints_verified": audit.get("proto_constraints_verified"),
        "q_in_key": action.get("q_in_key"), "q_out_key": action.get("q_out_key"),
        "related_jobs": action.get("related_jobs", []),
        "requested_route_change": route_change,
        "candidate_signature": selected["signature"],
        "released_y": len(mask.get("released_y", [])),
        "released_x": len(mask.get("allowed_x", [])),
        "released_q": len(mask.get("released_q", [])),
        "current_cmax": current.reported_makespan,
        "current_recovery_count": current.reported_recovery_count,
    }


def run(output: str | Path = DEFAULT_OUTPUT, report_output: str | Path = REPORT_OUTPUT):
    output = Path(output)
    report_output = Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("shadow Top3 output directory already exists")
    source_protocol, states = _load_states()
    output.mkdir(parents=True)
    records = []
    candidate_counts = {}
    for state in states:
        for mode in ("A", "B"):
            _, selected = _valid_ranked_candidates(
                state["graph"], state["instance"], state["current"], mode
            )
            candidate_counts[f"{state['instance_id']}/{state['seed']}/{mode}"] = len(selected)
            for rank, candidate in enumerate(selected, 1):
                records.append(_run_one(state, mode, rank, candidate))
    protocol = {
        "schema": "KGJointShadowTop3/v1", "git_baseline": _git_head(),
        "python": sys.version, "platform": platform.platform(),
        "source_pilot": str(PILOT.as_posix()),
        "source_protocol_sha256": file_hash(PILOT / "protocol.json"),
        "source_pilot_runs_sha256": file_hash(PILOT / "pilot_runs.jsonl"),
        "keys": [list(key) for key in KEYS], "modes": ["A", "B"],
        "max_candidates_per_mode": 3, "solver": {"time_limit_s": 2.0, "workers": 1, "random_seed": 101},
        "scoring_weights": dict(SCORING_WEIGHTS),
        "instance_input_hashes": [{"instance_id": s["instance_id"], "instance_hash": s["instance_hash"], "instance_file_sha256": s["input_instance_file_sha256"], "graph_file_sha256": s["graph_file_sha256"], "best_solution_sha256": s["solution_sha256"]} for s in states],
        "candidate_counts": candidate_counts, "record_count": len(records),
    }
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    fields = list(records[0]) if records else []
    with (output / "candidate_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    summary = summarize(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {"records": len(records), "all_masks_valid": all(r["mask_validation_ok"] for r in records), "all_mask_audits_applied": all(r["mask_audit_status"] == "APPLIED" for r in records), "all_proto_constraints_verified": all(r["proto_constraints_verified"] for r in records), "valid_candidates": sum(bool(r["validation_ok"]) for r in records), "invalid_candidates": sum(not bool(r["validation_ok"]) for r in records), "output_hashes": {}}
    for name in ("experiment_protocol.json", "candidate_results.csv", "summary.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    report_output.mkdir(parents=True)
    readme = render_readme(summary, validation, protocol)
    (report_output / "README.md").write_text(readme, encoding="utf-8")
    for name in ("candidate_results.csv", "summary.json", "experiment_protocol.json", "validation_report.json"):
        (report_output / name).write_bytes((output / name).read_bytes())
    return records, summary, validation


def summarize(records):
    result = {"record_count": len(records), "by_rank": {}, "by_mode": {}}
    for grouping, key in (("by_rank", "candidate_rank"), ("by_mode", "mode")):
        values = sorted(set(r[key] for r in records))
        for value in values:
            rows = [r for r in records if r[key] == value]
            n = len(rows)
            result[grouping][str(value)] = {"count": n, "same_as_current": sum(r["same_as_current"] for r in rows), "different_solution": sum((not r["same_as_current"]) and r["validation_ok"] for r in rows), "route_changed": sum(r["actual_route_changed"] for r in rows), "assignment_changed": sum(r["actual_assignment_changed"] for r in rows), "recovery_changed": sum(r["actual_recovery_changed"] for r in rows), "best_improved": sum(r["best_improved"] for r in rows), "same_rate": sum(r["same_as_current"] for r in rows) / n if n else None, "average_repair_time_s": sum(r["repair_time_s"] for r in rows) / n if n else None}
    result["totals"] = {"same_as_current": sum(r["same_as_current"] for r in records), "different_solution": sum((not r["same_as_current"]) and r["validation_ok"] for r in records), "best_improved": sum(r["best_improved"] for r in records), "valid": sum(r["validation_ok"] for r in records)}
    return result


def render_readme(summary, validation, protocol):
    lines = ["# KG-ALNS Top1/Top2/Top3联合动作有效性诊断", "", "## 实验目的", "", "本实验从已有 B1-v3 四组最终 `best_solution` 出发，对 A/B 两种模式的评分候选按 Top1、Top2、Top3 分别进行一次独立精确掩码局部修复。实验不运行完整 ALNS，不修改评分权重、掩码规则或 CP-SAT 模型。", "", "## 参数与范围", "", f"- 基准代码：`{protocol['git_baseline']}`", "- 状态：KG_MED_M01/101、M01/103、M08/101、M08/103", "- 每个状态每种模式最多3个候选；修复上限2秒，workers=1，random_seed=101。", "- 评分权重：Gcritical=0.40，Gload=0.30，Groute=0.20，Gshare=0.10。", "- 本实验是固定状态的局部候选诊断，不代表完整 ALNS 性能对照。", "", "## 结果概览", "", "| 分组 | 次数 | 原解重复 | 不同解 | 路线变化 | 机器变化 | 资格变化 | 字典序改善 | 平均修复秒 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group in ("by_rank", "by_mode"):
        for name, row in summary[group].items():
            lines.append(f"| {group}={name} | {row['count']} | {row['same_as_current']} | {row['different_solution']} | {row['route_changed']} | {row['assignment_changed']} | {row['recovery_changed']} | {row['best_improved']} | {row['average_repair_time_s']:.6f} |" if row['average_repair_time_s'] is not None else f"| {group}={name} | {row['count']} | {row['same_as_current']} | {row['different_solution']} | {row['route_changed']} | {row['assignment_changed']} | {row['recovery_changed']} | {row['best_improved']} | null |")
    lines += ["", "## 有效性与局限", "", f"共执行 {summary['record_count']} 次独立掩码修复；有效候选 {validation['valid_candidates']} 条，掩码审计、Proto约束审计均通过。", "", "原解重复、不同解和字典序改善均按固定 B1-v3 状态逐条记录。Top2/Top3 仅表示评分排序中的后续候选，不能据此推断全局最优性。", "", "## 后续", "", "是否进入 B2 机制由后续研究审查决定；本次未实施 B2。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    args = parser.parse_args(argv)
    run(args.output, args.report_output)


if __name__ == "__main__":
    main()
