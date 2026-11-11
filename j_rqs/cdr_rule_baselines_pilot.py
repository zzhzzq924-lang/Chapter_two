"""Pilot driver for the deterministic CDR2/CDR3/CDR4 rule baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .cdr_scheduler import CDRResult, construct_cdr
from .phase5_experiments import solution_to_dict
from .phase5_generator import instance_hash, load_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


INSTANCE_LABELS = ("M03", "M06", "M08")
ALGORITHMS = ("CDR2", "CDR3", "CDR4")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _result_row(label: str, result: CDRResult, instances: dict[str, Any]) -> dict[str, Any]:
    solution = result.solution
    metrics = None
    if solution is not None:
        metrics = recompute_recovery_metrics(instances[label], solution)
    stats = dict(result.rule_statistics)
    return {
        "algorithm": result.algorithm,
        "instance_id": label,
        "num_jobs": instances[label].num_jobs,
        "num_machines": instances[label].num_machines,
        "status": result.status,
        "route_rule": stats.get("route_rule"),
        "operation_rule": stats.get("operation_rule"),
        "machine_rule": stats.get("machine_rule"),
        "selected_routes": json.dumps(solution.route_of_job if solution else {}, sort_keys=True),
        "machine_assignment": json.dumps(
            {f"J{k[0]}:{k[1]}:O{k[2]}": v for k, v in sorted(solution.assignment.items())}
            if solution else {}, sort_keys=True,
        ),
        "recovered": json.dumps([list(pair) for pair in sorted(solution.recovered)] if solution else []),
        "cmax": result.makespan,
        "recovery_count": result.recovery_count,
        "elapsed_s": result.elapsed_s,
        "validation_ok": result.validation_ok,
        "backtracks": result.backtracks,
        "schedule_nodes": stats.get("schedule_nodes", 0),
        "failure_reason": result.failure_reason or "",
        "rule_decision_stats": json.dumps(stats, sort_keys=True),
        "solution": solution_to_dict(solution) if solution else None,
        "metrics": metrics,
    }


def run_pilot(output: str | Path) -> dict[str, Any]:
    output = Path(output)
    report_dir = Path("reports/cdr_rule_baselines_pilot_v1")
    if output.exists() or report_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing output: {output} or {report_dir}"
        )
    output.mkdir(parents=True)
    report_dir.mkdir(parents=True)
    input_dir = Path("work/phase6_medium_benchmark_v1/instances")
    instances = {}
    input_hashes = {}
    for label in INSTANCE_LABELS:
        path = input_dir / f"KG_MED_{label}.json"
        bundle = load_instance(path)
        if bundle.instance_hash != instance_hash(bundle.instance):
            raise ValueError(f"{label}: instance canonical hash mismatch")
        instances[label] = bundle.instance
        input_hashes[label] = {
            "path": str(path),
            "file_sha256": _sha256(path),
            "instance_hash": bundle.instance_hash,
        }

    rows: list[dict[str, Any]] = []
    repeatability: list[dict[str, Any]] = []
    for label in INSTANCE_LABELS:
        for algorithm in ALGORITHMS:
            first = construct_cdr(instances[label], algorithm)
            second = construct_cdr(instances[label], algorithm)
            first_solution = solution_to_dict(first.solution) if first.solution else None
            second_solution = solution_to_dict(second.solution) if second.solution else None
            repeatability.append({
                "instance_id": label,
                "algorithm": algorithm,
                "same_status": first.status == second.status,
                "same_solution": first_solution == second_solution,
            })
            rows.append(_result_row(label, first, instances))

    fieldnames = [
        "instance_id", "algorithm", "num_jobs", "num_machines", "status",
        "route_rule", "operation_rule", "machine_rule", "selected_routes",
        "machine_assignment", "recovered", "cmax", "recovery_count", "elapsed_s",
        "validation_ok", "backtracks", "schedule_nodes", "failure_reason",
        "rule_decision_stats",
    ]
    for target in (output / "pilot_results.csv", report_dir / "pilot_results.csv"):
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row[name] for name in fieldnames})

    protocol = {
        "schema": "CDRRuleBaselinesPilot/v1",
        "algorithms": list(ALGORITHMS),
        "instances": list(INSTANCE_LABELS),
        "deterministic": True,
        "uses_cpsat": False,
        "recovery_limit_source": "RecoveryInstance.recovery_limit",
        "input_hashes": input_hashes,
        "git_head": _git_head(),
        "python": sys.version,
        "platform": platform.platform(),
        "repeatability_check": repeatability,
        "notes": "Pure dispatching-rule construction; not a 180-second ALNS comparison.",
    }
    for target in (output / "experiment_protocol.json", report_dir / "experiment_protocol.json"):
        target.write_text(json.dumps(protocol, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    validation_rows = []
    for row in rows:
        instance = instances[row["instance_id"]]
        result_solution = row["solution"]
        if result_solution is None:
            validation_rows.append({"instance_id": row["instance_id"], "algorithm": row["algorithm"], "validation_ok": False, "issues": [row["failure_reason"]]})
            continue
        from .phase5_experiments import solution_from_dict
        solution = solution_from_dict(result_solution)
        issues = validate_recovery_solution(instance, solution)
        cmax, recovery_count, used = recompute_recovery_metrics(instance, solution)
        validation_rows.append({
            "instance_id": row["instance_id"], "algorithm": row["algorithm"],
            "validation_ok": not issues,
            "issues": [f"{issue.code}: {issue.detail}" for issue in issues],
            "recomputed_cmax": cmax,
            "reported_cmax": solution.reported_makespan,
            "recomputed_recovery_count": recovery_count,
            "reported_recovery_count": solution.reported_recovery_count,
            "used_recovered_pairs": [list(pair) for pair in sorted(used)],
            "budget_ok": recovery_count <= instance.recovery_limit,
        })
    validation = {
        "run_count": len(rows),
        "expected_run_count": 9,
        "all_validation_ok": all(item["validation_ok"] for item in validation_rows),
        "all_budget_ok": all(item.get("budget_ok", False) for item in validation_rows),
        "repeatability_ok": all(item["same_status"] and item["same_solution"] for item in repeatability),
        "rows": validation_rows,
        "input_hashes": input_hashes,
    }
    for target in (output / "validation_report.json", report_dir / "validation_report.json"):
        target.write_text(json.dumps(validation, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    feasible = [row for row in rows if row["validation_ok"]]
    summary = {
        "run_count": len(rows),
        "feasible_count": len(feasible),
        "failure_count": len(rows) - len(feasible),
        "by_algorithm": {
            algorithm: {
                "feasible_count": sum(row["algorithm"] == algorithm and row["validation_ok"] for row in rows),
                "cmax": [row["cmax"] for row in rows if row["algorithm"] == algorithm],
                "recovery_count": [row["recovery_count"] for row in rows if row["algorithm"] == algorithm],
                "elapsed_s": [row["elapsed_s"] for row in rows if row["algorithm"] == algorithm],
            } for algorithm in ALGORITHMS
        },
        "repeatability": repeatability,
    }
    for target in (output / "summary.json", report_dir / "summary.json"):
        target.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    definitions = """# CDR规则定义\n\n- **SRT**：按路线全部工序在合法机器上的最短加工时间总和排序，资格不可行或预算不可满足的路线淘汰。\n- **MRQ**：按相对于当前全局恢复集合所需新增资格对数量升序排序，再按估计加工时间和路线ID排序。\n- **SPTO**：就绪工序中最短预计加工时间优先。\n- **MOR**：就绪工序所属工件的剩余未调度工序数量最多优先。\n- **MWKR**：就绪工件的剩余预计加工工作量最大优先。\n- **SPTM**：合法机器中加工时间最短优先；并列时优先无需新增恢复资格，再按机器ID。\n- **LUM**：累计已分配加工负载最低优先；负载相同时比较预计完成时间，再按机器ID。\n- **ECTM**：使 `max(机器可用时间, 前驱完成时间)+加工时间` 最小的机器优先；并列时优先无需新增恢复资格，再按机器ID。\n- **QBR**：资格按全局 `(category_id, machine_id)` 集合共享管理；当前有效资格直接使用，可恢复资格在 `|Q|<=B` 时加入，其他机器禁止使用。\n\n三种CDR使用同一DAG就绪判断、最早开始时间、机器互斥管理、有限回溯和独立验证器；差异仅为路线、工序、机器规则。CDR不调用CP-SAT。\n"""
    (report_dir / "algorithm_definitions.md").write_text(definitions, encoding="utf-8")
    (report_dir / "code_audit.md").write_text(
        """# 代码审查记录\n\n复用 `j_rqs/recovery_model.py` 的 RecoveryInstance、RecoverySolution、OperationKey 和 RecoveryRoute.precedence_pairs；复用 `j_rqs/recovery_validation.py` 的独立验证器及指标重算。\n\n现有 `recovery_solver.py`、`recovery_local_repair.py` 均为CP-SAT求解/局部修复模块，本CDR路径没有调用它们。新增 `j_rqs/cdr_scheduler.py` 提供统一的纯规则构造器，`j_rqs/cdr_rule_baselines_pilot.py` 负责M03/M06/M08的9次初步验证。\n\n路线、机器和资格均来自RecoveryInstance；没有读取知识图谱、冻结初始解，也没有修改输入实例。\n""", encoding="utf-8")
    readme = """# CDR2/CDR3/CDR4规则基线初步验证\n\n本目录验证三种确定性组合调度规则：CDR2（SRT+SPTO+SPTM）、CDR3（MRQ+MOR+LUM）和CDR4（MRQ+MWKR+ECTM）。它们针对与KG-ALNS B2相同的RecoveryInstance，联合决定路线、机器、资格恢复和开始时间，以字典序目标 `(Cmax, recovery_count)` 构造可行解。\n\n本轮只运行 KG_MED_M03、KG_MED_M06、KG_MED_M08 三个实例，共9次规则构造；每个实例/算法重复构造一次用于确定性一致性检查。CDR是纯规则构造算法，不调用CP-SAT，不使用冻结初始解，也不应将其毫秒级构造时间直接解释为180秒ALNS预算下的求解效率。\n\n## 结果\n\n详见 `pilot_results.csv`、`validation_report.json` 和 `summary.json`。所有成功行均通过独立验证器，并检查恢复预算。\n\n## 规则与约束\n\n详见 `algorithm_definitions.md`。统一构造器复用RecoveryRoute.precedence_pairs处理一般DAG，按最早合法开始时间排程，并在资格预算导致后续不可行时使用有界确定性回溯。\n"""
    (report_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/cdr_rule_baselines_pilot_v1")
    args = parser.parse_args()
    print(json.dumps(run_pilot(args.output), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
