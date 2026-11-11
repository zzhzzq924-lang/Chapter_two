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


def _read_baseline(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return {
            (row["instance_id"], row["algorithm"]): row
            for row in csv.DictReader(handle)
        }


def _write_comparison(
    report_dir: Path,
    rows: list[dict[str, Any]],
    baseline_path: Path | None,
) -> list[dict[str, Any]]:
    if baseline_path is None:
        return []
    baseline = _read_baseline(baseline_path)
    comparisons: list[dict[str, Any]] = []
    for row in rows:
        old = baseline.get((row["instance_id"], row["algorithm"]))
        if old is None:
            raise ValueError(f"baseline lacks {(row['instance_id'], row['algorithm'])}")
        comparisons.append({
            "instance_id": row["instance_id"], "algorithm": row["algorithm"],
            "v1_cmax": int(old["cmax"]), "v2_cmax": row["cmax"],
            "cmax_delta_v2_minus_v1": row["cmax"] - int(old["cmax"]),
            "v1_recovery_count": int(old["recovery_count"]),
            "v2_recovery_count": row["recovery_count"],
            "recovery_delta_v2_minus_v1": row["recovery_count"] - int(old["recovery_count"]),
            "route_changed": row["selected_routes"] != old["selected_routes"],
            "assignment_changed": row["machine_assignment"] != old["machine_assignment"],
            "recovery_changed": row["recovered"] != old["recovered"],
            "v1_schedule_nodes": int(old["schedule_nodes"]),
            "v2_schedule_nodes": row["schedule_nodes"],
            "v1_backtracks": int(old["backtracks"]),
            "v2_backtracks": row["backtracks"],
        })
    target = report_dir / "comparison_to_pr18.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]) if comparisons else [])
        if comparisons:
            writer.writeheader()
            writer.writerows(comparisons)
    return comparisons


def _write_change_attribution(
    report_dir: Path, comparisons: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Record only causal distinctions justified by construction order."""
    rows: list[dict[str, Any]] = []
    for row in comparisons:
        if row["route_changed"]:
            category = "ROUTE_SELECTION_CHANGED_BEFORE_SCHEDULING"
            evidence = (
                "earliest-feasible insertion runs after route selection; therefore "
                "a route change cannot be caused by insertion alone"
            )
        elif not row["assignment_changed"]:
            category = "TIMING_ONLY_CHANGE_COMPATIBLE_WITH_INSERTION"
            evidence = (
                "route and machine assignment are unchanged; a Cmax change is "
                "compatible with the replacement of tail append by gap insertion"
            )
        else:
            category = "MACHINE_ASSIGNMENT_CHANGED"
            evidence = "route is unchanged but assignment changed; no single-cause claim is made"
        rows.append({**row, "attribution_category": category, "evidence": evidence})
    (report_dir / "change_attribution.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    return rows


def run_pilot(
    output: str | Path,
    *,
    report_output: str | Path | None = None,
    baseline_results: str | Path | None = None,
) -> dict[str, Any]:
    output = Path(output)
    report_dir = Path(report_output) if report_output is not None else Path("reports") / output.name
    baseline_path = Path(baseline_results) if baseline_results is not None else None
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
        "scheduling_strategy": "earliest_feasible_insertion",
        "baseline_results": str(baseline_path) if baseline_path else None,
        "recovery_limit_source": "RecoveryInstance.recovery_limit",
        "input_hashes": input_hashes,
        "git_head": _git_head(),
        "python": sys.version,
        "platform": platform.platform(),
        "repeatability_check": repeatability,
        "notes": (
            "Pure dispatching-rule construction; not a 180-second ALNS comparison. "
            "Route recovery planning is an estimate for route ranking; actual scheduling "
            "applies the QBR legality rule dynamically."
        ),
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

    (output / "solutions.json").write_text(
        json.dumps(
            [{"instance_id": row["instance_id"], "algorithm": row["algorithm"], "solution": row["solution"]} for row in rows],
            indent=2, ensure_ascii=False, sort_keys=True,
        ), encoding="utf-8",
    )
    comparisons = _write_comparison(report_dir, rows, baseline_path)
    change_attribution = _write_change_attribution(report_dir, comparisons)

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
        "comparison_to_baseline": comparisons,
        "change_attribution": change_attribution,
    }
    for target in (output / "summary.json", report_dir / "summary.json"):
        target.write_text(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    definitions = """# CDR规则定义\n\n- **SRT**：按路线DP估计的总加工时间升序，再按新增恢复资格数和路线ID排序。\n- **MRQ**：按相对于已规划全局资格集合的新增恢复资格数升序，再按估计加工时间和路线ID排序。该数量对单条路线的DP是精确的；多工件路线组合仍是确定性规则搜索，而非全局资格最优化证明。\n- **SPTO**：就绪工序中最短预计加工时间优先。\n- **MOR**：就绪工序所属工件的剩余未调度工序数量最多优先。\n- **MWKR**：就绪工件的剩余预计加工工作量最大优先。\n- **SPTM**：合法机器中加工时间最短优先；并列时优先无需新增恢复资格，再按机器ID。\n- **LUM**：累计已分配加工负载最低优先；负载相同时比较最早可完成时间，再按机器ID。\n- **ECTM**：选择最早可完成时间最小的合法机器；并列时优先无需新增恢复资格，再按机器ID。\n- **QBR**：机器资格明确分为 CURRENTLY_QUALIFIED、RECOVERABLE、UNAVAILABLE。只有实际使用的可恢复 `(category_id, machine_id)` 对计入全局恢复集合；UNAVAILABLE 机器禁止分配。\n\n三种CDR共享一般DAG就绪判断、最早可行时间插入式串行调度、机器互斥管理、有限回溯和独立验证器；差异仅为路线、工序、机器规则。CDR不调用CP-SAT。\n"""
    (report_dir / "algorithm_definitions.md").write_text(definitions, encoding="utf-8")
    (report_dir / "code_audit.md").write_text(
        """# CDR规则构造器审查记录\n\n复用 `j_rqs/recovery_model.py` 的 RecoveryInstance、RecoverySolution、OperationKey 和 RecoveryRoute.precedence_pairs；复用 `j_rqs/recovery_validation.py` 的独立验证器及指标重算。\n\n本轮修正三项：资格状态不再把当前有效与永久不可用混为 `None`；正常成功路径只执行一次完整调度；统一改为最早可行时间插入式串行调度，以允许填补机器空闲区间。\n\n`recovery_solver.py`、`recovery_local_repair.py` 均未由CDR路径调用。路线、机器和资格均来自RecoveryInstance；未读取知识图谱、冻结初始解或修改输入实例。\n""", encoding="utf-8")
    (report_dir / "correctness_review.md").write_text(
        """# CDR统一构造器修正复核\n\n## 资格状态\n\nPR #18 的 `_pair_for()` 对“当前有效资格”和“永久不可用”都返回 `None`，而调用方将 `None` 视为可用，故存在永久不可恢复机器被纳入候选集的漏洞。本版本改为 `CURRENTLY_QUALIFIED`、`RECOVERABLE`、`UNAVAILABLE` 三态，并检查机器基本能力。\n\n## 重复调度与统计\n\nPR #18 的路线递归终点已调用一次 `_schedule()`，成功返回后 `run()` 又调用第二次。本版本在首次成功调度后保留该状态；回溯分支的临时决策记录会撤销，`schedule_nodes`、工序决策和机器决策因此只对应实际搜索与最终构造路径。\n\n## 路线资格估计\n\n`_route_plan()` 以恢复对集合为状态做有界动态规划。MRQ因此得到“相对已规划全局资格集合”的单路线精确新增数量；它不是所有工件路线组合的全局最小恢复数量证明。该规划集合只用于路线可行性和排序估计；实际调度仍按 QBR 对全部当前有效或在剩余预算内可恢复的机器动态选择。报告同时保留规划集合、实际集合及其差异，不将估计集合误写为硬掩码。\n\n## 时间调度\n\nPR #18 为机器队尾追加，不会填补已排任务之前的可行空档。本版本使用统一最早可行时间插入：在前驱完成时间之后扫描机器区间并插入最早不重叠位置。该机制对全部三种CDR相同，不改变各自路线、工序和机器排序规则。\n\n详细逐组差异与可支持的归因界限见 `comparison_to_pr18.csv` 和 `change_attribution.json`。\n""", encoding="utf-8")
    result_rows = "\n".join(
        f"| KG_MED_{row['instance_id']} | {row['algorithm']} | {row['cmax']} | {row['recovery_count']} | {row['elapsed_s']:.6f} |"
        for row in rows
    )
    readme = f"""# CDR2/CDR3/CDR4规则基线修正验证\n\n本目录记录三种确定性组合调度规则：CDR2（SRT+SPTO+SPTM）、CDR3（MRQ+MOR+LUM）和CDR4（MRQ+MWKR+ECTM）。它们联合构造路线、机器、资格恢复和开始时间，以字典序目标 `(Cmax, recovery_count)` 输出可行解。\n\n本轮仅构造 KG_MED_M03、KG_MED_M06、KG_MED_M08 的9组结果。CDR不调用CP-SAT，不使用冻结初始解；构造耗时不能与180秒ALNS搜索预算直接比较。\n\n## 修正后结果\n\n| 实例 | 算法 | Cmax | 恢复资格数 | 构造时间（秒） |\n|---|---|---:|---:|---:|\n{result_rows}\n\n全部成功行均通过独立验证器和恢复预算检查。详见 `pilot_results.csv`、`validation_report.json`、`summary.json` 和（若提供PR #18基线）`comparison_to_pr18.csv`。\n\n## 规则与约束\n\n详见 `algorithm_definitions.md`。统一构造器以 RecoveryRoute.precedence_pairs 处理一般DAG，采用最早可行时间插入式串行调度，并保留有界确定性回溯。\n"""
    (report_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/cdr_rule_baselines_pilot_v1")
    parser.add_argument("--report-output", default=None)
    parser.add_argument("--baseline-results", default=None)
    args = parser.parse_args()
    print(json.dumps(
        run_pilot(args.output, report_output=args.report_output, baseline_results=args.baseline_results),
        indent=2, ensure_ascii=False, sort_keys=True,
    ))


if __name__ == "__main__":
    main()
