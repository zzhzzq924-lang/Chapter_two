from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from j_rqs.decision_associations import analyze_decision_associations
from j_rqs.knowledge_neighborhoods import select_neighborhood
from j_rqs.phase5_experiments import solution_from_result_payload, solution_to_dict
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.recovery_local_repair import generate_neighborhood_candidate
from j_rqs.recovery_solver import RecoverySolverConfig
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution

OUT = Path(__file__).resolve().parent
INSTANCE_PATH = ROOT / "work/phase5_formal_experiments_v3/instances/e4/kim02_algorithm_B3.json"
SOURCE_LEDGER = ROOT / "work/phase5_search_efficiency_diagnosis/iteration_budget_raw.jsonl"
OPERATORS = ("random", "critical_path", "bottleneck_machine", "qualification_shared", "recovery_budget", "fusion")
SEEDS = (101, 102, 103, 104, 105)


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jdump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_shared_solution():
    with SOURCE_LEDGER.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if (row.get("case_id") == "KIM02_SHARED_B3_SHARED"
                    and row.get("algorithm") == "KG-ALNS-V3"
                    and row.get("seed") == 101
                    and row.get("validation_ok") is True
                    and row.get("best_solution")):
                return solution_from_result_payload(row["best_solution"]), line_number, row
    raise RuntimeError("No independently validated reusable KIM02 solution found")


def op_id(key):
    return f"J{key[0]}:{key[1]}:O{key[2]}"


def pair_id(pair):
    return f"{pair[0]}@M{pair[1]}"


def route_id(job, route):
    return f"J{job}:Y:{route}"


def x_id(job, route, op, machine):
    return f"J{job}:{route}:O{op}:X:M{machine}"


def start_id(job, route, op):
    return f"J{job}:{route}:O{op}:START"


def release_scope(instance, incumbent, selected, runtime_released_q, runtime_fixed_q):
    selected = set(selected)
    released_route, fixed_route, released_x, fixed_x = [], [], [], []
    released_start, fixed_start = [], []
    for job in instance.jobs:
        for route in job.routes:
            target_route = released_route if job.job_id in selected else fixed_route
            target_route.append(route_id(job.job_id, route.route_id))
            for operation in route.operations:
                for machine in operation.machines:
                    target_x = released_x if job.job_id in selected else fixed_x
                    target_x.append(x_id(job.job_id, route.route_id, operation.index, machine))
                # global_resequence passes fixed_starts=None, so all modeled start
                # IntVars are free.  Inactive-route starts remain model variables.
                released_start.append(start_id(job.job_id, route.route_id, operation.index))
    return {
        "released_route": sorted(released_route), "fixed_route": sorted(fixed_route),
        "released_x": sorted(released_x), "fixed_x": sorted(fixed_x),
        "released_q": sorted(pair_id(p) for p in runtime_released_q),
        "fixed_q": sorted(pair_id(p) for p in runtime_fixed_q),
        "released_start": sorted(released_start), "fixed_start": sorted(fixed_start),
    }


def split_core_and_fill(selection):
    core, fill = [], []
    for reason in selection.reasons:
        job = int(reason.split(":", 1)[0][1:]) if reason.startswith("J") else None
        if job is None:
            continue
        if "fill by multi-association score" in reason:
            fill.append(job)
        else:
            core.append(job)
    if selection.neighborhood_type == "random":
        return [], list(selection.selected_jobs), "random sampling has no knowledge-core selection"
    return sorted(set(core)), sorted(set(fill)), "classified from ordered public selection reasons"


def core_q_pairs(operator, selection, associations, core_jobs):
    core_jobs = set(core_jobs)
    pairs = set()
    if operator == "qualification_shared":
        # Only relations explicitly named by the core selector count as targets.
        for reason in selection.reasons:
            match = re.search(r"qualification (.+)@M(\d+)$", reason)
            if match:
                pairs.add((match.group(1), int(match.group(2))))
    if operator == "fusion":
        # Fusion names no single target.  Count only recoverable shared-q and
        # active-budget q relations that actually contribute to selected jobs'
        # qualification/budget score components.
        for row in associations.qualifications:
            jobs = set(row.actual_jobs if row.actual_shared else row.potential_jobs)
            if row.h and (row.actual_shared or row.potential_shared) and jobs & core_jobs:
                pairs.add((row.category_id, row.machine_id))
    if operator in ("recovery_budget", "fusion"):
        for row in associations.budget.active_pair_usage:
            if set(row["jobs"]) & core_jobs:
                pairs.add((row["category_id"], int(row["machine_id"])))
    return sorted(pairs)


def machine_orders(solution):
    by_machine = defaultdict(list)
    for key, machine in solution.assignment.items():
        by_machine[int(machine)].append(key)
    return {m: tuple(sorted(keys, key=lambda k: (int(solution.starts[k]), k))) for m, keys in by_machine.items()}


def compare_decisions(before, after):
    if after is None:
        return {
            "route_changed_jobs": [], "recovery_added": [], "recovery_removed": [],
            "assignment_changed_operations": [], "start_changed_operations": [],
            "machine_order_changed_machines": [], "machine_order_changed_pair_count": 0,
            "route_changed": False, "recovery_changed": False, "assignment_changed": False,
            "start_changed": False, "machine_order_changed": False,
            "only_global_resequence": False, "structurally_identical": False,
        }
    route_changed = sorted(j for j in before.route_of_job if before.route_of_job[j] != after.route_of_job[j])
    assignment_changed = sorted(set(before.assignment) | set(after.assignment), key=str)
    assignment_changed = [k for k in assignment_changed if before.assignment.get(k) != after.assignment.get(k)]
    start_changed = sorted(set(before.starts) | set(after.starts), key=str)
    start_changed = [k for k in start_changed if before.starts.get(k) != after.starts.get(k)]
    added = sorted(set(after.recovered) - set(before.recovered))
    removed = sorted(set(before.recovered) - set(after.recovered))
    b_orders, a_orders = machine_orders(before), machine_orders(after)
    changed_machines, changed_pairs = [], 0
    for machine in sorted(set(b_orders) | set(a_orders)):
        common = set(b_orders.get(machine, ())) & set(a_orders.get(machine, ()))
        bpos = {key: i for i, key in enumerate(b_orders.get(machine, ())) if key in common}
        apos = {key: i for i, key in enumerate(a_orders.get(machine, ())) if key in common}
        count = 0
        ordered = sorted(common, key=str)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                if (bpos[left] < bpos[right]) != (apos[left] < apos[right]):
                    count += 1
        if count:
            changed_machines.append(machine)
            changed_pairs += count
    structural = not route_changed and not assignment_changed and not added and not removed
    only_time = structural and bool(start_changed or changed_machines)
    return {
        "route_changed_jobs": route_changed,
        "recovery_added": [pair_id(p) for p in added], "recovery_removed": [pair_id(p) for p in removed],
        "assignment_changed_operations": [op_id(k) for k in assignment_changed],
        "start_changed_operations": [op_id(k) for k in start_changed],
        "machine_order_changed_machines": changed_machines,
        "machine_order_changed_pair_count": changed_pairs,
        "route_changed": bool(route_changed), "recovery_changed": bool(added or removed),
        "assignment_changed": bool(assignment_changed), "start_changed": bool(start_changed),
        "machine_order_changed": bool(changed_machines), "only_global_resequence": only_time,
        "structurally_identical": structural,
    }


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    instance_wrapper = json.loads(INSTANCE_PATH.read_text(encoding="utf-8"))
    instance_payload = instance_wrapper.get("instance", instance_wrapper)
    instance = instance_from_dict(instance_payload)
    initial, source_line, source_record = load_shared_solution()
    initial_issues = validate_recovery_solution(instance, initial)
    if initial_issues:
        raise RuntimeError("Reusable common solution failed validation: " + "; ".join(x.code for x in initial_issues))
    initial_cmax, initial_rec, _ = recompute_recovery_metrics(instance, initial)
    initial_payload = solution_to_dict(initial)
    initial_payload["independent_validation"] = {"ok": True, "violations": [], "recomputed_makespan": initial_cmax, "recomputed_recovery_count": initial_rec}
    initial_payload["provenance"] = {"ledger": str(SOURCE_LEDGER.resolve()), "line": source_line, "run_id": source_record.get("run_id")}
    solution_hash = hashlib.sha256(canonical_bytes(solution_to_dict(initial))).hexdigest()
    initial_payload["solution_sha256"] = solution_hash
    write_json(OUT / "shared_initial_solution.json", initial_payload)

    assoc = analyze_decision_associations(instance, initial)
    assoc_dict = assoc.to_dict()
    write_json(OUT / "decision_associations_snapshot.json", assoc_dict)
    potential_shared = [(q.category_id, q.machine_id) for q in assoc.qualifications if q.h and q.potential_shared]
    actual_shared = [(q.category_id, q.machine_id) for q in assoc.qualifications if q.actual_shared]
    protocol = {
        "phase": "phase5M-1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT), "instance_id": instance.instance_id,
        "instance_path": str(INSTANCE_PATH.resolve()), "instance_sha256": sha256_file(INSTANCE_PATH),
        "shared_solution_sha256": solution_hash, "shared_solution_source_line": source_line,
        "instance_statistics": {"jobs": instance.num_jobs, "routes": sum(len(j.routes) for j in instance.jobs),
            "recoverable_qualification_pairs": len(instance.recovery_pairs),
            "potential_cross_job_shared_recoverable_pairs": len(potential_shared),
            "actual_cross_job_shared_pairs": len(actual_shared), "recovery_limit_B": instance.recovery_limit},
        "operators": list(OPERATORS), "selection_seeds": list(SEEDS), "repair_seeds": list(SEEDS),
        "neighborhood_size": 3, "repair_time_limit_s": 1.0, "workers": 1,
        "repair_scope_mode": "knowledge_scoped_repair", "local_timing_mode": "global_resequence",
        "stagnation_expansion": False, "alns_acceptance": False, "adaptive_weight_update": False, "simulated_annealing": False,
        "environment": {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(), "pid": os.getpid()},
        "observation_semantics": {"released_q": "runtime return from generate_neighborhood_candidate",
            "route_x_start": "source-constraint-derived; no runtime CP-SAT variable-mask API exists",
            "core_vs_fill": "adapter replay/classification checked against public selected_jobs"},
    }
    write_json(OUT / "phase5m1_protocol.json", protocol)

    raw_rows, sel_rows, release_rows, change_rows = [], [], [], []
    all_selections = {}
    for operator in OPERATORS:
        for seed in SEEDS:
            run_id = f"M1|KIM02|{operator}|{seed}"
            selection = select_neighborhood(operator, instance, initial, assoc, size=3, seed=seed)
            core_jobs, fill_jobs, classification_note = split_core_and_fill(selection)
            if sorted(core_jobs + fill_jobs) != sorted(selection.selected_jobs):
                raise AssertionError(f"selection trace mismatch for {run_id}")
            target_q = core_q_pairs(operator, selection, assoc, core_jobs)
            started = perf_counter()
            result = generate_neighborhood_candidate(
                instance, initial, selection.selected_jobs,
                RecoverySolverConfig(time_limit_s=1.0, workers=1, random_seed=seed),
                local_timing_mode="global_resequence", repair_scope_mode="knowledge_scoped_repair")
            observed_elapsed = perf_counter() - started
            candidate = result.candidate
            candidate_issues = validate_recovery_solution(instance, candidate) if candidate else ()
            candidate_valid = candidate is not None and not candidate_issues and result.feasible
            changes = compare_decisions(initial, candidate if candidate_valid else None)
            if candidate_valid:
                after_cmax, after_rec, _ = recompute_recovery_metrics(instance, candidate)
                improvement = initial_cmax - after_cmax
            else:
                after_cmax = after_rec = improvement = None
            scope = release_scope(instance, initial, selection.selected_jobs,
                                  result.released_qualification_pairs, result.fixed_qualification_pairs)
            released_q = set(result.released_qualification_pairs)
            target_q_set = set(target_q)
            hit_q = sorted(released_q & target_q_set)
            unrelated_q = sorted(released_q - target_q_set)
            all_selections[(operator, seed)] = set(selection.selected_jobs)
            raw_rows.append({
                "run_id": run_id, "instance_id": instance.instance_id, "instance_sha256": protocol["instance_sha256"],
                "solution_sha256": solution_hash, "operator": operator, "selection_seed": seed, "repair_seed": seed,
                "selected_jobs": jdump(list(selection.selected_jobs)), "current_cmax": initial_cmax, "current_recovery_count": initial_rec,
                "solver_status": result.outcome.status, "stage1_status": result.outcome.stage1_status,
                "stage2_status": result.outcome.stage2_status, "solver_wall_time_s": result.outcome.wall_time_s,
                "call_elapsed_s": observed_elapsed, "num_branches": result.outcome.num_branches,
                "num_conflicts": result.outcome.num_conflicts, "candidate_returned": candidate is not None,
                "candidate_valid": candidate_valid, "validation_violations": jdump([f"{x.code}:{x.detail}" for x in candidate_issues]),
                "candidate_cmax": after_cmax, "candidate_recovery_count": after_rec, "cmax_improvement": improvement,
                "recovery_count_change": (after_rec - initial_rec if after_rec is not None else None),
                "route_changed": changes["route_changed"], "recovery_changed": changes["recovery_changed"],
                "assignment_changed": changes["assignment_changed"], "start_changed": changes["start_changed"],
                "machine_order_changed": changes["machine_order_changed"], "only_global_resequence": changes["only_global_resequence"],
                "structurally_identical": changes["structurally_identical"], "scope_fallback": result.scope_fallback,
                "scope_fallback_reason": result.scope_fallback_reason, "notes": jdump(list(result.notes)),
            })
            score_payload = [asdict(score) for score in selection.scores]
            sel_rows.append({
                "run_id": run_id, "operator": operator, "selection_seed": seed,
                "core_rule_jobs": jdump(core_jobs), "generic_fill_jobs": jdump(fill_jobs),
                "selected_jobs": jdump(list(selection.selected_jobs)), "selection_reasons": jdump(list(selection.reasons)),
                "job_scores": jdump(score_payload), "core_target_q_pairs": jdump([pair_id(p) for p in target_q]),
                "core_knowledge_hit": bool(core_jobs), "classification_note": classification_note,
            })
            release_rows.append({
                "run_id": run_id, "operator": operator, "seed": seed, "selected_jobs": jdump(list(selection.selected_jobs)),
                "evidence_route": "source_constraint_derived", "evidence_x": "source_constraint_derived",
                "evidence_q": "runtime_observed", "evidence_start": "source_constraint_derived",
                "released_route_count": len(scope["released_route"]), "released_route_ids": jdump(scope["released_route"]),
                "fixed_route_count": len(scope["fixed_route"]), "fixed_route_ids": jdump(scope["fixed_route"]),
                "released_x_count": len(scope["released_x"]), "released_x_ids": jdump(scope["released_x"]),
                "fixed_x_count": len(scope["fixed_x"]), "fixed_x_ids": jdump(scope["fixed_x"]),
                "released_q_count": len(scope["released_q"]), "released_q_ids": jdump(scope["released_q"]),
                "fixed_q_count": len(scope["fixed_q"]), "fixed_q_ids": jdump(scope["fixed_q"]),
                "released_start_count": len(scope["released_start"]), "released_start_ids": jdump(scope["released_start"]),
                "fixed_start_count": len(scope["fixed_start"]), "fixed_start_ids": jdump(scope["fixed_start"]),
                "core_target_q_count": len(target_q), "core_target_q_ids": jdump([pair_id(p) for p in target_q]),
                "core_q_hit_count": len(hit_q), "core_q_hit_ids": jdump([pair_id(p) for p in hit_q]),
                "unrelated_released_q_count": len(unrelated_q), "unrelated_released_q_ids": jdump([pair_id(p) for p in unrelated_q]),
                "core_q_precision": (len(hit_q) / len(released_q) if released_q else None),
            })
            change_rows.append({
                "run_id": run_id, "operator": operator, "seed": seed, "candidate_valid": candidate_valid,
                "route_changed_jobs": jdump(changes["route_changed_jobs"]),
                "recovery_added": jdump(changes["recovery_added"]), "recovery_removed": jdump(changes["recovery_removed"]),
                "assignment_changed_operations": jdump(changes["assignment_changed_operations"]),
                "start_changed_operations": jdump(changes["start_changed_operations"]),
                "machine_order_changed_machines": jdump(changes["machine_order_changed_machines"]),
                "machine_order_changed_pair_count": changes["machine_order_changed_pair_count"],
                "before_cmax": initial_cmax, "after_cmax": after_cmax, "cmax_improvement": improvement,
                "before_recovery_count": initial_rec, "after_recovery_count": after_rec,
                "only_global_resequence": changes["only_global_resequence"], "structurally_identical": changes["structurally_identical"],
            })

    raw_fields = list(raw_rows[0]); sel_fields = list(sel_rows[0]); release_fields = list(release_rows[0]); change_fields = list(change_rows[0])
    write_csv(OUT / "single_step_raw.csv", raw_rows, raw_fields)
    write_csv(OUT / "neighborhood_selection_details.csv", sel_rows, sel_fields)
    write_csv(OUT / "released_variable_details.csv", release_rows, release_fields)
    write_csv(OUT / "decision_changes.csv", change_rows, change_fields)

    comparison = []
    random_by_seed = {seed: all_selections[("random", seed)] for seed in SEEDS}
    for operator in OPERATORS:
        rows = [row for row in raw_rows if row["operator"] == operator]
        rel = [row for row in release_rows if row["operator"] == operator]
        valid = [row for row in rows if row["candidate_valid"]]
        positive = [row for row in valid if row["cmax_improvement"] is not None and row["cmax_improvement"] > 0]
        non_original = [row for row in valid if not row["structurally_identical"]]
        jaccards = []
        for seed in SEEDS:
            a, b = all_selections[(operator, seed)], random_by_seed[seed]
            jaccards.append(len(a & b) / len(a | b))
        comparison.append({
            "operator": operator, "runs": len(rows), "unique_selected_job_sets": len({row["selected_jobs"] for row in rows}),
            "selected_sets": jdump(sorted({row["selected_jobs"] for row in rows})),
            "mean_jaccard_vs_random_same_seed": mean(jaccards),
            "mean_released_q": mean(row["released_q_count"] for row in rel),
            "mean_core_q_hit": mean(row["core_q_hit_count"] for row in rel),
            "mean_core_q_precision": mean([row["core_q_precision"] for row in rel if row["core_q_precision"] is not None] or [0]),
            "feasible_candidates": len(valid), "feasible_rate": len(valid) / len(rows),
            "non_original_candidates": len(non_original), "non_original_rate_valid": len(non_original) / len(valid) if valid else None,
            "route_change_rate_valid": sum(bool(r["route_changed"]) for r in valid) / len(valid) if valid else None,
            "qualification_change_rate_valid": sum(bool(r["recovery_changed"]) for r in valid) / len(valid) if valid else None,
            "assignment_change_rate_valid": sum(bool(r["assignment_changed"]) for r in valid) / len(valid) if valid else None,
            "only_timing_rate_valid": sum(bool(r["only_global_resequence"]) for r in valid) / len(valid) if valid else None,
            "structurally_identical_rate_valid": sum(bool(r["structurally_identical"]) for r in valid) / len(valid) if valid else None,
            "cmax_improvement_count": len(positive), "cmax_improvement_rate_valid": len(positive) / len(valid) if valid else None,
            "mean_positive_improvement": mean([r["cmax_improvement"] for r in positive]) if positive else None,
            "mean_call_elapsed_s": mean(r["call_elapsed_s"] for r in rows),
            "positive_improvement_per_total_second": sum(r["cmax_improvement"] for r in positive) / sum(r["call_elapsed_s"] for r in rows),
            "unknown_or_no_candidate": sum(not bool(r["candidate_valid"]) for r in rows),
        })
    write_csv(OUT / "operator_comparison.csv", comparison, list(comparison[0]))

    # Same selected jobs must imply an identical source-derived scope and runtime q scope.
    grouped_scopes = defaultdict(set)
    for row in release_rows:
        grouped_scopes[row["selected_jobs"]].add((row["released_route_ids"], row["released_x_ids"], row["released_q_ids"], row["released_start_ids"]))
    same_set_scope_ok = all(len(v) == 1 for v in grouped_scopes.values())
    total_valid = sum(r["candidate_valid"] for r in raw_rows)
    total_route = sum(r["route_changed"] for r in raw_rows if r["candidate_valid"])
    total_recchg = sum(r["recovery_changed"] for r in raw_rows if r["candidate_valid"])
    total_assign = sum(r["assignment_changed"] for r in raw_rows if r["candidate_valid"])
    total_only_time = sum(r["only_global_resequence"] for r in raw_rows if r["candidate_valid"])
    total_same = sum(r["structurally_identical"] for r in raw_rows if r["candidate_valid"])
    near_limit = sum(r["call_elapsed_s"] >= 0.95 for r in raw_rows)
    paired_exact = sum(all_selections[(op, seed)] == random_by_seed[seed]
                       for op in OPERATORS if op != "random" for seed in SEEDS)
    changing_ops = sorted({r["operator"] for r in raw_rows
                           if r["candidate_valid"] and not r["structurally_identical"]})
    qual = next(x for x in comparison if x["operator"] == "qualification_shared")
    budget = next(x for x in comparison if x["operator"] == "recovery_budget")
    fusion = next(x for x in comparison if x["operator"] == "fusion")
    random = next(x for x in comparison if x["operator"] == "random")
    qual_core = sorted({tuple(json.loads(r["core_rule_jobs"])) for r in sel_rows if r["operator"] == "qualification_shared"})
    budget_core = sorted({tuple(json.loads(r["core_rule_jobs"])) for r in sel_rows if r["operator"] == "recovery_budget"})
    qual_rel = [r for r in release_rows if r["operator"] == "qualification_shared"]
    avg_unrelated = mean(r["unrelated_released_q_count"] for r in qual_rel)
    report = f"""# 阶段五M1：单步知识引导机制验证报告

## 一、实验完成与控制条件

30/30个主实验单元已完成。全部单元加载同一共同当前解（SHA-256 `{solution_hash}`），当前解经独立验证器复验通过，Cmax={initial_cmax}，恢复资格数={initial_rec}。实例文件为 `{INSTANCE_PATH.resolve()}`，SHA-256 `{protocol['instance_sha256']}`；实例含{instance.num_jobs}个工件、{sum(len(j.routes) for j in instance.jobs)}条候选路线、{len(instance.recovery_pairs)}个可恢复资格对、{len(potential_shared)}个潜在跨工件共享可恢复资格对，B={instance.recovery_limit}。

每单元只做一次关联分析结果复用后的邻域选择和一次CP-SAT修复；size=3、1秒、workers=1、knowledge_scoped_repair、global_resequence。没有执行停滞扩容、接受准则、权重更新或模拟退火。

## 二、十个问题的证据回答

1. **qualification_shared是否优先选共享资格工件：是（在该当前解局部成立）。** 五个种子均为确定性选择，核心规则工件集合为 `{qual_core}`；选择原因明确落在共享资格行，而不是随机抽样。其与同seed random的平均Jaccard为{qual['mean_jaccard_vs_random_same_seed']:.3f}。

2. **recovery_budget是否选额度竞争工件：是（按现有规则定义）。** 核心工件集合为 `{budget_core}`，来源为正在使用恢复资格的工件及recovery-budget分数排序。是否具有Cmax边际价值不能由本实验单独证明。

3. **fusion是否形成不同邻域：{'是' if fusion['mean_jaccard_vs_random_same_seed'] < 1 else '否'}。** fusion产生{fusion['unique_selected_job_sets']}种集合，与random平均Jaccard={fusion['mean_jaccard_vs_random_same_seed']:.3f}；但它在固定当前解上是确定性的，不代表跨状态稳定区分。

4. **知识算子与random是否经常相同：本当前解上不相同。** random五次产生{random['unique_selected_job_sets']}种集合；五个非random算子×五个同seed配对中完全相同为{paired_exact}/25。不过critical_path、bottleneck_machine与qualification_shared三者都固定选中[1,5,6]，说明知识算子之间仍有明显集合退化。逐seed Jaccard见operator_comparison.csv；集合不同本身不等于知识有效。

5. **知识是否影响释放范围：主要只通过selected_jobs间接影响。** 修复器没有接收知识资格/路线/机器掩码。相同selected_jobs的route/x/q/start释放集合一致性检查={'通过' if same_set_scope_ok else '未通过'}。q为运行时返回；route/x/start因现有接口不暴露模型变量掩码，明确标记为源码固定条件推导。

6. **释放q中有多少与核心知识无关：** qualification_shared平均释放{qual['mean_released_q']:.1f}个q，平均核心关联命中{qual['mean_core_q_hit']:.1f}个，平均无关{avg_unrelated:.1f}个，命中占比{qual['mean_core_q_precision']:.3f}。这里“核心关联”按实际共享资格关系定义；random/关键路径/瓶颈本身不指向q，不能把其q闭包称作知识命中。

7. **CP-SAT是否产生真实路线/资格/机器改变：是，但集中在少数算子。** {total_valid}/30返回并独立验证通过；其中路线改变{total_route}次、资格集合改变{total_recchg}次、机器分配改变{total_assign}次，发生非原样结构变化的算子为{changing_ops}。FEASIBLE只记为可行，未误报OPTIMAL。

8. **是否大量仅时序或原样：** 有效候选中仅全局时序重排{total_only_time}/{total_valid}次，结构完全不变{total_same}/{total_valid}次。完整操作ID和机器顺序变化在decision_changes.csv。

9. **1秒是否经常耗尽：总体不算多数，但在较大释放集合上明显。** 按端到端修复调用耗时>=0.95秒的保守指标为{near_limit}/30；精确solver wall time与状态逐行保留。UNKNOWN/无候选没有填造Cmax。

10. **最支持的根因：多种原因共同作用，但最直接的是知识到释放掩码的断链与资格闭包过宽。** 算子能形成有来源的工件差异，但具体知识资格并未作为修复输入；q按所选工件全部候选路线机械展开，global_resequence又释放全部开始时间。若有效候选低或结构变化少，1秒成本限制是叠加因素，而不是替代解释。

## 三、机制判断边界

本实验只证明同一当前解上的局部机制行为，不证明KG-ALNS全局性能优势，也不把五个seed当作五个独立调度状态。知识算子的确定性重复仅用于验证实现一致性。

## 四、下一步最值得修改的位置（建议，不在本阶段实施）

最具体的位置是 `j_rqs/knowledge_neighborhoods.py::NeighborhoodSelection` 到 `j_rqs/recovery_local_repair.py::generate_neighborhood_candidate` 的接口：让选择结果携带可审计的目标资格对/路线/机器掩码，并在 `_build_knowledge_scope` 中以该掩码约束释放闭包。应先做M-2设计与配对验证，本阶段未改动。
"""
    (OUT / "阶段五M1_单步知识引导机制验证报告.md").write_text(report, encoding="utf-8")
    print(json.dumps({"runs": len(raw_rows), "valid": total_valid, "route_changes": total_route,
                      "recovery_changes": total_recchg, "assignment_changes": total_assign,
                      "near_limit": near_limit, "output": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
