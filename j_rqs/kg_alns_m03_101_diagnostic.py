"""Controlled M03/101 stagnation diagnosis for KG-ALNS.

Only the frozen initial state and the recorded 180-second final best state are
used.  The historical run did not persist a complete per-iteration solution
trace, so this adapter never reconstructs intermediate schedules from Cmax.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .decision_associations import analyze_decision_associations
from .joint_actions import propose_joint_actions
from .joint_action_masks import build_joint_action_mask, validate_joint_action_mask
from .kg_alns import _requested_joint_mode, _select_joint_action_mask
from .kg_alns_comparison_180s import _config_payload
from .kg_medium_benchmark import canonical_hash, file_hash
from .knowledge_neighborhoods import NEIGHBORHOOD_TYPES, select_neighborhood
from .phase5_experiments import load_shared_initial, solution_from_dict, solution_to_dict
from .phase5_generator import load_instance
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_local_repair import generate_neighborhood_candidate, released_decision_counts
from .recovery_solver import RecoveryScenario, RecoverySolverConfig
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from .kg_reward_comparison import SOURCE, _validate_source


INSTANCE_ID = "KG_MED_M03"
SEED = 101
EXTENSION_DIR = Path("work/kg_alns_comparison_180s_extend_v1")
DEFAULT_OUTPUT = Path("work/kg_alns_m03_101_diagnostic_v1")
REPORT_OUTPUT = Path("reports/kg_alns_m03_101_diagnostic_v1")
OPERATORS = ("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion", "kg_joint")


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _solution_diff(before, after):
    if after is None:
        return {"route_changes": None, "machine_changes": None, "qualification_changes": None, "start_changes": None, "same_as_current": False}
    routes = sum(before.route_of_job.get(j) != after.route_of_job.get(j) for j in set(before.route_of_job) | set(after.route_of_job))
    machines = sum(before.assignment.get(k) != after.assignment.get(k) for k in set(before.assignment) | set(after.assignment))
    qualifications = len(set(before.recovered) ^ set(after.recovered))
    starts = sum(before.starts.get(k) != after.starts.get(k) for k in set(before.starts) | set(after.starts))
    same = routes == machines == qualifications == starts == 0
    return {"route_changes": routes, "machine_changes": machines, "qualification_changes": qualifications, "start_changes": starts, "same_as_current": same}


def _lex_key(solution):
    return (int(solution.reported_makespan), int(solution.reported_recovery_count)) if solution is not None else None


def _scope_from_mask(mask):
    counts = mask.get("static_validation", {}).get("counts", {})
    return {
        "release_mode": "exact_mask",
        "scope_source": "runtime_mask_static_validation",
        "released_route_count": counts.get("released_y"),
        "released_x_count": counts.get("allowed_x"),
        "released_q_count": counts.get("released_q"),
        "fixed_route_count": counts.get("fixed_y"),
        "fixed_x_count": counts.get("fixed_other_x"),
        "fixed_q_count": counts.get("fixed_other_q"),
        "released_route_ids": [row["model_key"] for row in mask.get("released_y", [])],
        "released_x_ids": [row["model_key"] for row in mask.get("allowed_x", [])],
        "released_q_ids": [row["model_key"] for row in mask.get("released_q", [])],
        "fixed_route_ids": [row["model_key"] for row in mask.get("fixed_y", [])],
    }


def _scope_from_ordinary(instance, selected_jobs):
    counts = released_decision_counts(instance, tuple(selected_jobs), None)
    route_ids = [[job.job_id, route.route_id] for job in instance.jobs if job.job_id in selected_jobs for route in job.routes]
    x_ids = [[job.job_id, route.route_id, op.index, machine] for job in instance.jobs if job.job_id in selected_jobs for route in job.routes for op in route.operations for machine in op.machines]
    return {
        "release_mode": "ordinary_job_neighborhood",
        "scope_source": "released_decision_counts_and_instance_routes",
        "released_route_count": counts["route_choice_variables"],
        "released_x_count": counts["assignment_variables"],
        "released_q_count": counts["global_recovery_variables"],
        "fixed_route_count": None,
        "fixed_x_count": None,
        "fixed_q_count": 0,
        "released_route_ids": route_ids,
        "released_x_ids": x_ids,
        "released_q_ids": "ALL_RECOVERY_VARIABLES",
        "fixed_route_ids": "NOT_EXPOSED",
    }


def _load_state_bundle():
    source_protocol, instances, _ = _validate_source(SOURCE)
    data = instances[INSTANCE_ID]
    initial_record = data[f"initial_{SEED}"]
    initial = initial_record.solution
    if initial is None or validate_recovery_solution(data["bundle"].instance, initial):
        raise ValueError("S0 initial solution is missing or invalid")
    run_rows = [json.loads(line) for line in (EXTENSION_DIR / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    target = next(row for row in run_rows if row.get("instance_id") == INSTANCE_ID and int(row.get("seed")) == SEED and row.get("algorithm") == "KG-ALNS-B1")
    if target.get("best_solution") is None:
        raise ValueError("M03/101 KG-ALNS best solution is missing")
    final = solution_from_dict(target["best_solution"])
    if _lex_key(final) != (58, 3):
        raise ValueError(f"unexpected S1 objective: {_lex_key(final)}")
    if validate_recovery_solution(data["bundle"].instance, final):
        raise ValueError("S1 final best solution is invalid")
    return {
        "source_protocol": source_protocol,
        "instance": data["bundle"].instance,
        "graph": data["graph"],
        "initial": initial,
        "final": final,
        "initial_record": initial_record,
        "run_row": target,
        "instance_file_sha256": data["input"]["instance_file_sha256"],
        "graph_file_sha256": data["input"]["graph_file_sha256"],
        "instance_hash": data["bundle"].instance_hash,
    }


def _selection_record(state_id, state, operator, selection, seed, *, scope, mask=None, action=None, mode=None, selection_status="SELECTED"):
    selected = list(selection.selected_jobs) if selection is not None else []
    return {
        "state_id": state_id, "operator": operator, "mode": mode,
        "selection_seed": seed, "selection_status": selection_status,
        "selected_jobs": json.dumps(selected), "selected_job_count": len(selected),
        "selection_reasons": json.dumps(list(selection.reasons) if selection else [], ensure_ascii=False),
        "route_adjustment_range": json.dumps(scope.get("released_route_ids"), ensure_ascii=False),
        "machine_adjustment_range": json.dumps(scope.get("released_x_ids"), ensure_ascii=False),
        "qualification_freedom": scope.get("released_q_count"),
        "released_route_count": scope.get("released_route_count"),
        "released_x_count": scope.get("released_x_count"),
        "released_q_count": scope.get("released_q_count"),
        "fixed_route_count": scope.get("fixed_route_count"),
        "fixed_x_count": scope.get("fixed_x_count"),
        "fixed_q_count": scope.get("fixed_q_count"),
        "release_mode": scope.get("release_mode"), "scope_source": scope.get("scope_source"),
        "q_in": action.get("q_in") if action else None, "q_out": action.get("q_out") if action else None,
        "route_change": json.dumps(mask.get("route_change") if mask else None),
        "mask_valid": mask.get("static_validation", {}).get("valid") if mask else None,
        "neighborhood_time_s": None,
    }


def _repair_row(state_id, state, candidate_id, operator, selected_jobs, *, scope, mask, action, mode, repair_seconds, solver_seed, selection_meta):
    instance, incumbent = state["instance"], state["solution"]
    audit = {}
    started = time.perf_counter()
    try:
        generated = generate_neighborhood_candidate(
            instance, incumbent, selected_jobs,
            RecoverySolverConfig(time_limit_s=repair_seconds, workers=1, random_seed=solver_seed),
            local_timing_mode="global_resequence",
            repair_scope_mode="knowledge_scoped_repair" if mask is not None else "global_resequence",
            mask=mask, mask_audit=audit if mask is not None else None,
        )
        elapsed = time.perf_counter() - started
        outcome = generated.outcome
        candidate = generated.candidate
        issues = validate_recovery_solution(instance, candidate) if candidate is not None else ()
        diff = _solution_diff(incumbent, candidate)
        key = _lex_key(candidate)
        incumbent_key = _lex_key(incumbent)
        strict_better = key is not None and key < incumbent_key
        return {
            "candidate_id": candidate_id, "state_id": state_id, "operator": operator, "mode": mode,
            "selected_jobs": json.dumps(list(selected_jobs)), "selected_job_count": len(selected_jobs),
            "q_in": action.get("q_in") if action else None, "q_out": action.get("q_out") if action else None,
            "requested_route": json.dumps(mask.get("route_change") if mask else None),
            "solver_status": outcome.status, "makespan_optimal": outcome.makespan_optimal,
            "recovery_count_optimal": outcome.recovery_count_optimal, "candidate_found": candidate is not None,
            "candidate_cmax": candidate.reported_makespan if candidate else None,
            "candidate_recovery_count": candidate.reported_recovery_count if candidate else None,
            "solver_time_s": outcome.wall_time_s, "wall_time_s": elapsed,
            "makespan_bound": outcome.makespan_bound, "recovery_count_bound": outcome.recovery_count_bound,
            "stage1_status": outcome.stage1_status, "stage2_status": outcome.stage2_status,
            "actual_route_changed": diff["route_changes"], "actual_machine_changed": diff["machine_changes"],
            "actual_qualification_changed": diff["qualification_changes"], "actual_start_changed": diff["start_changes"],
            "same_as_current": diff["same_as_current"], "strict_lexicographic_improvement": strict_better,
            "validation_ok": candidate is not None and not issues,
            "validation_issues": json.dumps([f"{i.code}: {i.detail}" for i in issues]),
            "mask_used": mask is not None, "mask_audit_status": audit.get("status"),
            "mask_counts": json.dumps(scope.get("released_route_count")) if mask is None else json.dumps(mask.get("static_validation", {}).get("counts", {}), sort_keys=True),
            "scope_mode": scope.get("release_mode"), "scope_source": scope.get("scope_source"),
            "selection_metadata": json.dumps(selection_meta or {}, ensure_ascii=False, sort_keys=True),
            "repair_seconds": repair_seconds, "solver_seed": solver_seed,
        }
    except Exception as error:  # preserve raw diagnostic failure
        return {
            "candidate_id": candidate_id, "state_id": state_id, "operator": operator, "mode": mode,
            "selected_jobs": json.dumps(list(selected_jobs)), "selected_job_count": len(selected_jobs),
            "q_in": action.get("q_in") if action else None, "q_out": action.get("q_out") if action else None,
            "requested_route": json.dumps(mask.get("route_change") if mask else None),
            "solver_status": "EXCEPTION", "makespan_optimal": None, "recovery_count_optimal": None,
            "candidate_found": False, "candidate_cmax": None, "candidate_recovery_count": None,
            "solver_time_s": None, "wall_time_s": time.perf_counter() - started,
            "makespan_bound": None, "recovery_count_bound": None, "stage1_status": None, "stage2_status": None,
            "actual_route_changed": None, "actual_machine_changed": None, "actual_qualification_changed": None, "actual_start_changed": None,
            "same_as_current": None, "strict_lexicographic_improvement": None, "validation_ok": False,
            "validation_issues": json.dumps([repr(error)]), "mask_used": mask is not None,
            "mask_audit_status": audit.get("status"), "mask_counts": json.dumps(scope.get("released_route_count")),
            "scope_mode": scope.get("release_mode"), "scope_source": scope.get("scope_source"),
            "selection_metadata": json.dumps(selection_meta or {}, ensure_ascii=False, sort_keys=True),
            "repair_seconds": repair_seconds, "solver_seed": solver_seed,
        }


def _prepare_candidates(bundle):
    instance, graph = bundle["instance"], bundle["graph"]
    candidates = []
    scope_rows = []
    candidate_index = 0
    base_size = max(1, min(instance.num_jobs, int(math.ceil(instance.num_jobs / 3))))
    for state_id, solution in (("S0", bundle["initial"]), ("S1", bundle["final"])):
        associations = analyze_decision_associations(instance, solution, graph)
        for operator in ("critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion"):
            started = time.perf_counter()
            selection = select_neighborhood(operator, instance, solution, associations, size=base_size, seed=SEED)
            elapsed = time.perf_counter() - started
            scope = _scope_from_ordinary(instance, selection.selected_jobs)
            selection_row = _selection_record(state_id, {"solution": solution}, operator, selection, SEED, scope=scope)
            selection_row["neighborhood_time_s"] = elapsed
            scope_rows.append(selection_row)
            candidates.append((f"C{candidate_index:03d}", state_id, solution, operator, tuple(selection.selected_jobs), scope, None, None, None, {"selection_reasons": list(selection.reasons)}))
            candidate_index += 1
        for extra, random_seed in enumerate((SEED, 202, 303, 404)):
            started = time.perf_counter()
            selection = select_neighborhood("random", instance, solution, associations, size=base_size, seed=random_seed)
            elapsed = time.perf_counter() - started
            scope = _scope_from_ordinary(instance, selection.selected_jobs)
            selection_row = _selection_record(state_id, {"solution": solution}, "random", selection, random_seed, scope=scope)
            selection_row["candidate_label"] = "primary" if extra == 0 else f"random_extra_{extra}"
            selection_row["neighborhood_time_s"] = elapsed
            scope_rows.append(selection_row)
            candidates.append((f"C{candidate_index:03d}", state_id, solution, "random", tuple(selection.selected_jobs), scope, None, None, None, {"selection_reasons": list(selection.reasons), "random_seed": random_seed}))
            candidate_index += 1
        actions = propose_joint_actions(graph, instance, solution)
        for mode, attempt in (("A", 0), ("B", 1)):
            metadata = {}
            try:
                selected_action, mask, route_change, status = _select_joint_action_mask(
                    graph, instance, solution, actions, attempt=attempt,
                    requested_mode=mode, selection_mode="value_ranked",
                    associations=associations, selection_metadata=metadata,
                )
                if selected_action is None:
                    scope = {"release_mode": "exact_mask", "scope_source": "selection_failed", "released_route_count": None, "released_x_count": None, "released_q_count": None, "fixed_route_count": None, "fixed_x_count": None, "fixed_q_count": None, "released_route_ids": [], "released_x_ids": [], "released_q_ids": [], "fixed_route_ids": []}
                    scope_rows.append(_selection_record(state_id, {"solution": solution}, "kg_joint", None, attempt, scope=scope, mode=mode, selection_status=status))
                    continue
                validate_joint_action_mask(instance, solution, mask)
                scope = _scope_from_mask(mask)
                selection = type("Selection", (), {"selected_jobs": tuple(selected_action["related_jobs"]), "reasons": (f"{selected_action.get('q_in')} / {selected_action.get('q_out')}",)})()
                selection_row = _selection_record(state_id, {"solution": solution}, "kg_joint", selection, attempt, scope=scope, mask=mask, action=selected_action, mode=mode, selection_status=status)
                selection_row["neighborhood_time_s"] = metadata.get("score_time_s", 0.0)
                selection_row["selected_action_rank"] = metadata.get("selected_action_rank")
                selection_row["selection_strategy"] = metadata.get("selection_strategy")
                scope_rows.append(selection_row)
                candidates.append((f"C{candidate_index:03d}", state_id, solution, "kg_joint", tuple(selected_action["related_jobs"]), scope, mask, selected_action, mode, metadata))
                candidate_index += 1
            except Exception as error:
                scope_rows.append({"state_id": state_id, "operator": "kg_joint", "mode": mode, "selection_status": "EXCEPTION", "selection_error": repr(error), "selected_jobs": "[]", "selected_job_count": 0})
    return candidates, scope_rows


def _write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(output=DEFAULT_OUTPUT, report_output=REPORT_OUTPUT):
    output, report_output = Path(output), Path(report_output)
    if output.exists() or report_output.exists():
        raise FileExistsError("diagnostic output exists; refusing to overwrite")
    bundle = _load_state_bundle()
    states = {"S0": {**bundle, "solution": bundle["initial"]}, "S1": {**bundle, "solution": bundle["final"]}}
    candidates, scope_rows = _prepare_candidates(bundle)
    repair_rows = []
    for candidate_id, state_id, solution, operator, selected_jobs, scope, mask, action, mode, metadata in candidates:
        state = states[state_id]
        repair_rows.append(_repair_row(state_id, state, candidate_id, operator, selected_jobs, scope=scope, mask=mask, action=action, mode=mode, repair_seconds=2.0, solver_seed=700000 + int(candidate_id[1:]), selection_meta=metadata))
        if mask is not None:
            ordinary_scope = _scope_from_ordinary(bundle["instance"], selected_jobs)
            repair_rows.append(_repair_row(state_id, state, candidate_id + "_ORD", operator + "_ordinary_same_jobs", selected_jobs, scope=ordinary_scope, mask=None, action=action, mode=mode, repair_seconds=2.0, solver_seed=700000 + int(candidate_id[1:]), selection_meta=metadata))
    primary_ids = {item[0] for item in candidates}
    eligible = [row for row in repair_rows if row["candidate_id"] in primary_ids and row["repair_seconds"] == 2.0 and not row.get("strict_lexicographic_improvement") and not (row.get("makespan_optimal") and row.get("recovery_count_optimal"))]
    eligible = eligible[:8]
    time_rows = []
    for row in eligible:
        candidate = next(item for item in candidates if item[0] == row["candidate_id"])
        _, state_id, _, operator, selected_jobs, scope, mask, action, mode, metadata = candidate
        ten = _repair_row(state_id, states[state_id], row["candidate_id"], operator, selected_jobs, scope=scope, mask=mask, action=action, mode=mode, repair_seconds=10.0, solver_seed=row["solver_seed"], selection_meta=metadata)
        time_rows.append({"candidate_id": row["candidate_id"], "state_id": state_id, "operator": operator, "mode": mode, "two_second_status": row["solver_status"], "two_second_cmax": row["candidate_cmax"], "two_second_recovery_count": row["candidate_recovery_count"], "two_second_time_s": row["solver_time_s"], "two_second_makespan_optimal": row["makespan_optimal"], "two_second_recovery_count_optimal": row["recovery_count_optimal"], "ten_second_status": ten["solver_status"], "ten_second_cmax": ten["candidate_cmax"], "ten_second_recovery_count": ten["candidate_recovery_count"], "ten_second_time_s": ten["solver_time_s"], "ten_second_makespan_optimal": ten["makespan_optimal"], "ten_second_recovery_count_optimal": ten["recovery_count_optimal"], "ten_second_strict_improvement": ten["strict_lexicographic_improvement"], "ten_second_validation_ok": ten["validation_ok"]})
    output.mkdir(parents=True)
    protocol = {
        "schema": "KGALNS_M03_101_Diagnostic/v1", "git_baseline": _git_head(),
        "instance_id": INSTANCE_ID, "seed": SEED, "source_extension_dir": str(EXTENSION_DIR.as_posix()),
        "trace_available": False, "trace_note": "Historical extension record preserves best_updates/checkpoints but not complete intermediate current solutions; no intermediate states were reconstructed.",
        "states": {state_id: {"objective": list(_lex_key(state["solution"])), "solution_sha256": canonical_hash(solution_to_dict(state["solution"]))} for state_id, state in states.items()},
        "solver_2s": {"time_limit_s": 2.0, "workers": 1}, "solver_10s": {"time_limit_s": 10.0, "workers": 1},
        "operators": list(OPERATORS), "random_seeds": [SEED, 202, 303, 404], "max_10s_diagnostics": 8,
        "input_hashes": {"instance_file_sha256": bundle["instance_file_sha256"], "graph_file_sha256": bundle["graph_file_sha256"], "instance_hash": bundle["instance_hash"], "initial_solution_sha256": canonical_hash(solution_to_dict(bundle["initial"])), "final_solution_sha256": canonical_hash(solution_to_dict(bundle["final"]))},
        "platform": platform.platform(), "python": sys.version,
    }
    (output / "experiment_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    _write_csv(output / "candidate_comparison.csv", repair_rows)
    _write_csv(output / "solver_time_comparison.csv", time_rows)
    _write_csv(output / "neighborhood_scope_analysis.csv", scope_rows)
    summary = {
        "state_objectives": {state_id: list(_lex_key(state["solution"])) for state_id, state in states.items()},
        "candidate_count_2s": len(repair_rows), "primary_candidate_count": len(candidates), "ten_second_count": len(time_rows),
        "valid_2s_candidates": sum(bool(row.get("validation_ok")) for row in repair_rows),
        "strict_improvements_2s": sum(bool(row.get("strict_lexicographic_improvement")) for row in repair_rows),
        "strict_improvements_10s": sum(bool(row.get("ten_second_strict_improvement")) for row in time_rows),
        "same_as_current_2s": sum(bool(row.get("same_as_current")) for row in repair_rows),
        "selection_failures": sum(row.get("selection_status") in {"NO_SUPPORTED_ACTION", "NO_ROUTE_CANDIDATE", "EXCEPTION"} for row in scope_rows),
        "trace_available": False,
    }
    (output / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    validation = {
        "state_validation": {state_id: not bool(validate_recovery_solution(bundle["instance"], state["solution"])) for state_id, state in states.items()},
        "state_hashes": protocol["states"], "all_2s_validation_ok": all(bool(row.get("validation_ok")) for row in repair_rows),
        "all_10s_validation_ok": all(bool(row.get("ten_second_validation_ok")) for row in time_rows),
        "budget_limit": bundle["instance"].recovery_limit,
        "output_hashes": {},
    }
    for name in ("candidate_comparison.csv", "solver_time_comparison.csv", "neighborhood_scope_analysis.csv", "diagnostic_summary.json", "experiment_protocol.json"):
        validation["output_hashes"][name] = file_hash(output / name)
    (output / "validation_report.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return bundle, repair_rows, time_rows, summary, validation


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report-output", default=str(REPORT_OUTPUT))
    args = parser.parse_args(argv)
    bundle, rows, time_rows, summary, validation = run(args.output, args.report_output)
    report = Path(args.report_output)
    report.mkdir(parents=True, exist_ok=False)
    readme = f"""# M03/101 KG-ALNS搜索停滞诊断

本实验只研究 `KG_MED_M03 / seed101`，不运行完整ALNS，不修改正式七算子算法。

## 固定状态

- S0：冻结初始解，目标 `{tuple(summary['state_objectives']['S0'])}`。
- S1：180秒实验最终Best，目标 `{tuple(summary['state_objectives']['S1'])}`。
- 两个状态均通过独立验证。历史记录未保存完整逐迭代当前解，因此本实验不重建中间状态。

## 实验记录

本次记录了两状态下六类知识/通用算子、kg_joint A/B模式，以及每状态3个独立随机邻域。`neighborhood_scope_analysis.csv`区分普通工件邻域与精确掩码释放范围；`candidate_comparison.csv`保存2秒修复结果；`solver_time_comparison.csv`保存最多8个候选的2秒/10秒对照。

2秒候选修复记录数：{summary['candidate_count_2s']}；严格字典序改善数：{summary['strict_improvements_2s']}；10秒诊断数：{summary['ten_second_count']}；10秒额外严格改善数：{summary['strict_improvements_10s']}。

## 证据边界

若同一邻域2秒未改善而10秒改善，才记录为求解时间证据；FEASIBLE或UNKNOWN不能证明邻域不存在更优解。普通邻域与精确掩码只有在释放集合实际比较后才能判断，不能仅依据selected_jobs数量下结论。所有候选均重新独立验证；输入状态和输出哈希见 `validation_report.json`。
"""
    (report / "README.md").write_text(readme, encoding="utf-8")
    for name in ("candidate_comparison.csv", "solver_time_comparison.csv", "neighborhood_scope_analysis.csv", "diagnostic_summary.json", "experiment_protocol.json", "validation_report.json"):
        (report / name).write_bytes((Path(args.output) / name).read_bytes())


if __name__ == "__main__":
    main()
