"""Run and summarize the frozen CDR2/CDR3/CDR4 rule baselines on 8 instances.

The driver deliberately does not import a solver or any ALNS implementation.
M03/M06/M08 results are read-only reused from the PR #19 pilot; the remaining
five instances are constructed once per rule.  Full solutions and rule traces
stay in ``work`` while the report directory contains compact, paper-friendly
tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .cdr_scheduler import CDRResult, construct_cdr
from .phase5_experiments import solution_from_dict, solution_to_dict
from .phase5_generator import instance_hash, load_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution


INSTANCE_LABELS = tuple(f"M{index:02d}" for index in range(1, 9))
ALGORITHMS = ("CDR2", "CDR3", "CDR4")
REUSED_INSTANCES = {"M03", "M06", "M08"}
FROZEN_COMMIT = "bcd6f62bf25258b42a6ca8ac6b06db151a7459a9"
PR19_WORK = Path("work/cdr_rule_baselines_pilot_v3")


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


def _git_is_ancestor(ancestor: str, descendant: str) -> bool:
    try:
        return subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            check=False,
        ).returncode == 0
    except OSError:
        return False


def _json_write(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _issue_strings(issues: tuple[Any, ...] | list[Any]) -> list[str]:
    return [f"{issue.code}: {issue.detail}" for issue in issues]


def _metrics(instance: Any, solution: Any) -> tuple[int, int, dict[tuple[str, int], set[Any]]]:
    return recompute_recovery_metrics(instance, solution)


def _validate(instance: Any, result: CDRResult) -> dict[str, Any]:
    if result.solution is None:
        return {
            "validation_ok": False,
            "budget_ok": False,
            "issues": [result.failure_reason or "NO_SOLUTION"],
            "recomputed_cmax": None,
            "recomputed_recovery_count": None,
        }
    issues = validate_recovery_solution(instance, result.solution)
    cmax, recovery_count, _ = _metrics(instance, result.solution)
    return {
        "validation_ok": not issues,
        "budget_ok": recovery_count <= instance.recovery_limit,
        "issues": _issue_strings(issues),
        "recomputed_cmax": cmax,
        "recomputed_recovery_count": recovery_count,
        "reported_cmax": result.solution.reported_makespan,
        "reported_recovery_count": result.solution.reported_recovery_count,
    }


def _result_record(
    label: str,
    algorithm: str,
    result: CDRResult,
    instance: Any,
    *,
    record_type: str,
    deterministic_ok: bool,
    source_commit: str,
) -> dict[str, Any]:
    validation = _validate(instance, result)
    solution = result.solution
    stats = dict(result.rule_statistics)
    if solution is not None:
        cmax, recovery_count, used = _metrics(instance, solution)
    else:
        cmax, recovery_count, used = None, None, set()
    return {
        "instance_id": label,
        "algorithm": algorithm,
        "num_jobs": instance.num_jobs,
        "num_machines": instance.num_machines,
        "status": result.status,
        "cmax": cmax,
        "recovery_count": recovery_count,
        "elapsed_s": result.elapsed_s,
        "validation_ok": validation["validation_ok"],
        "budget_ok": validation["budget_ok"],
        "issues": validation["issues"],
        "recomputed_cmax": validation["recomputed_cmax"],
        "recomputed_recovery_count": validation["recomputed_recovery_count"],
        "failure_reason": result.failure_reason,
        "backtracks": result.backtracks,
        "schedule_nodes": stats.get("schedule_nodes", 0),
        "route_backtracks": stats.get("route_backtracks", 0),
        "schedule_backtracks": stats.get("schedule_backtracks", 0),
        "route_decisions": stats.get("route_decisions", []),
        "operation_decisions": stats.get("operation_decisions", []),
        "machine_decisions": stats.get("machine_decisions", []),
        "planned_recovered_pairs": stats.get("planned_recovered_pairs", []),
        "actual_recovered_pairs": stats.get("actual_recovered_pairs", [list(pair) for pair in sorted(used)]),
        "unplanned_actual_recovered_pairs": stats.get("unplanned_actual_recovered_pairs", []),
        "actual_recovery_matches_route_plan": stats.get("actual_recovery_matches_route_plan"),
        "route_of_job": solution.route_of_job if solution else {},
        "assignment": {
            f"J{key[0]}:{key[1]}:O{key[2]}": machine
            for key, machine in sorted(solution.assignment.items())
        } if solution else {},
        "starts": {
            f"J{key[0]}:{key[1]}:O{key[2]}": start
            for key, start in sorted(solution.starts.items())
        } if solution else {},
        "solution": solution_to_dict(solution) if solution else None,
        "record_type": record_type,
        "source_commit": source_commit,
        "deterministic_ok": deterministic_ok,
    }


def _load_instances(input_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    instances: dict[str, Any] = {}
    hashes: dict[str, Any] = {}
    for label in INSTANCE_LABELS:
        path = input_dir / f"KG_MED_{label}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing instance file: {path}")
        bundle = load_instance(path)
        canonical = instance_hash(bundle.instance)
        if canonical != bundle.instance_hash:
            raise ValueError(f"{label}: instance canonical hash mismatch")
        instances[label] = bundle.instance
        hashes[label] = {
            "path": str(path),
            "file_sha256": _sha256(path),
            "instance_hash": bundle.instance_hash,
            "num_jobs": bundle.instance.num_jobs,
            "num_machines": bundle.instance.num_machines,
            "recovery_limit": bundle.instance.recovery_limit,
        }
    return instances, hashes


def _load_pr19_results(instances: dict[str, Any], hashes: dict[str, Any]) -> list[dict[str, Any]]:
    protocol_path = PR19_WORK / "experiment_protocol.json"
    solutions_path = PR19_WORK / "solutions.json"
    validation_path = PR19_WORK / "validation_report.json"
    results_path = PR19_WORK / "pilot_results.csv"
    for path in (protocol_path, solutions_path, validation_path, results_path):
        if not path.is_file():
            raise FileNotFoundError(f"PR #19 raw result is missing: {path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("algorithms") != list(ALGORITHMS):
        raise ValueError("PR #19 algorithm set does not match frozen CDR set")
    if set(protocol.get("instances", [])) != REUSED_INSTANCES:
        raise ValueError("PR #19 instance set is not exactly M03/M06/M08")
    if not _git_is_ancestor(str(protocol.get("git_head", "")), FROZEN_COMMIT):
        raise ValueError("PR #19 source commit is not an ancestor of the frozen commit")
    for label in REUSED_INSTANCES:
        old = protocol.get("input_hashes", {}).get(label, {})
        if old.get("file_sha256") != hashes[label]["file_sha256"] or old.get("instance_hash") != hashes[label]["instance_hash"]:
            raise ValueError(f"PR #19 input hash mismatch for {label}")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if not validation.get("all_validation_ok") or not validation.get("all_budget_ok") or not validation.get("repeatability_ok"):
        raise ValueError("PR #19 validation report is not fully successful")
    solutions_payload = json.loads(solutions_path.read_text(encoding="utf-8"))
    solution_map = {
        (row["instance_id"], row["algorithm"]): row["solution"]
        for row in solutions_payload
    }
    rows: list[dict[str, Any]] = []
    with results_path.open("r", newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    if len(csv_rows) != 9:
        raise ValueError(f"PR #19 pilot row count is {len(csv_rows)}, expected 9")
    for row in csv_rows:
        label, algorithm = row["instance_id"], row["algorithm"]
        if label not in REUSED_INSTANCES or algorithm not in ALGORITHMS:
            raise ValueError(f"unexpected PR #19 row: {label}/{algorithm}")
        payload = solution_map.get((label, algorithm))
        if payload is None:
            raise ValueError(f"PR #19 solution is missing for {label}/{algorithm}")
        solution = solution_from_dict(payload)
        issues = validate_recovery_solution(instances[label], solution)
        cmax, recovery_count, used = recompute_recovery_metrics(instances[label], solution)
        if issues or recovery_count > instances[label].recovery_limit:
            raise ValueError(f"PR #19 solution failed fresh validation for {label}/{algorithm}")
        if cmax != int(row["cmax"]) or recovery_count != int(row["recovery_count"]):
            raise ValueError(f"PR #19 metrics mismatch for {label}/{algorithm}")
        record = {
            "instance_id": label,
            "algorithm": algorithm,
            "num_jobs": instances[label].num_jobs,
            "num_machines": instances[label].num_machines,
            "status": row["status"],
            "cmax": cmax,
            "recovery_count": recovery_count,
            "elapsed_s": float(row["elapsed_s"]),
            "validation_ok": True,
            "budget_ok": True,
            "issues": [],
            "recomputed_cmax": cmax,
            "recomputed_recovery_count": recovery_count,
            "failure_reason": None,
            "backtracks": int(row["backtracks"]),
            "schedule_nodes": int(row["schedule_nodes"]),
            "route_backtracks": None,
            "schedule_backtracks": None,
            "route_decisions": [],
            "operation_decisions": [],
            "machine_decisions": [],
            "planned_recovered_pairs": [],
            "actual_recovered_pairs": [list(pair) for pair in sorted(used)],
            "unplanned_actual_recovered_pairs": [],
            "actual_recovery_matches_route_plan": None,
            "route_of_job": solution.route_of_job,
            "assignment": {
                f"J{key[0]}:{key[1]}:O{key[2]}": machine
                for key, machine in sorted(solution.assignment.items())
            },
            "starts": {
                f"J{key[0]}:{key[1]}:O{key[2]}": start
                for key, start in sorted(solution.starts.items())
            },
            "solution": payload,
            "record_type": "PR19_REUSED",
            "source_commit": protocol.get("git_head"),
            "deterministic_ok": True,
        }
        rows.append(record)
    return rows


def _key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["instance_id"]), str(row["algorithm"])


def _read_existing(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("validation_ok") and row.get("budget_ok"):
                rows[_key(row)] = row
    return rows


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_result_for_construction(label: str, algorithm: str, instance: Any, source_commit: str) -> dict[str, Any]:
    first = construct_cdr(instance, algorithm)
    second = construct_cdr(instance, algorithm)
    first_payload = solution_to_dict(first.solution) if first.solution else None
    second_payload = solution_to_dict(second.solution) if second.solution else None
    deterministic_ok = first.status == second.status and first_payload == second_payload
    if not deterministic_ok:
        raise RuntimeError(f"determinism check failed for {label}/{algorithm}")
    return _result_record(
        label, algorithm, first, instance,
        record_type="NEW_CONSTRUCTION",
        deterministic_ok=deterministic_ok,
        source_commit=source_commit,
    )


def _machine_stats(instance: Any, row: dict[str, Any]) -> list[dict[str, Any]]:
    loads = {machine.machine_id: 0 for machine in instance.machines}
    counts = {machine.machine_id: 0 for machine in instance.machines}
    for key, machine_id in row["assignment"].items():
        job_id, route_id, op_id = key[1:].split(":")
        operation = instance.job(int(job_id)).route(route_id).operation(int(op_id[1:]))
        loads[int(machine_id)] += operation.processing_time(int(machine_id))
        counts[int(machine_id)] += 1
    values = list(loads.values())
    avg = statistics.mean(values) if values else 0.0
    max_load = max(values, default=0)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    cmax = row["cmax"] if row["cmax"] is not None else 0
    output = []
    for machine_id in sorted(loads):
        output.append({
            "instance_id": row["instance_id"],
            "algorithm": row["algorithm"],
            "machine_id": machine_id,
            "processing_load": loads[machine_id],
            "operation_count": counts[machine_id],
            "average_machine_load": avg,
            "max_machine_load": max_load,
            "machine_load_stddev": stdev,
            "max_to_average_load_ratio": (max_load / avg) if avg else None,
            "machine_idle_time_to_cmax": cmax - loads[machine_id],
        })
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def _lexicographic(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["cmax"]), int(row["recovery_count"])


def run_experiment(
    output: str | Path = "work/cdr_rule_baselines_8instances_v1",
    report_output: str | Path = "reports/cdr_rule_baselines_8instances_v1",
) -> dict[str, Any]:
    output = Path(output)
    report_output = Path(report_output)
    output.mkdir(parents=True, exist_ok=True)
    report_output.mkdir(parents=True, exist_ok=True)
    input_dir = Path("work/phase6_medium_benchmark_v1/instances")
    instances, hashes = _load_instances(input_dir)
    rows_by_key = _read_existing(output / "raw_results.jsonl")
    for row in _load_pr19_results(instances, hashes):
        rows_by_key.setdefault(_key(row), row)
    source_commit = _git_head()
    raw_path = output / "raw_results.jsonl"
    if not raw_path.is_file():
        for row in (rows_by_key[key] for key in sorted(rows_by_key)):
            _append_jsonl(raw_path, row)
    for label in INSTANCE_LABELS:
        for algorithm in ALGORITHMS:
            key = (label, algorithm)
            if key in rows_by_key and rows_by_key[key].get("validation_ok") and rows_by_key[key].get("budget_ok"):
                continue
            if label in REUSED_INSTANCES:
                raise RuntimeError(f"cannot reconstruct missing PR #19 row {label}/{algorithm}")
            row = _load_result_for_construction(label, algorithm, instances[label], source_commit)
            if not row["validation_ok"] or not row["budget_ok"]:
                raise RuntimeError(f"new construction failed validation for {label}/{algorithm}: {row['issues']}")
            rows_by_key[key] = row
            _append_jsonl(raw_path, row)
    rows = [rows_by_key[(label, algorithm)] for label in INSTANCE_LABELS for algorithm in ALGORITHMS]
    _json_write(output / "solutions.json", [
        {"instance_id": row["instance_id"], "algorithm": row["algorithm"], "record_type": row["record_type"], "solution": row["solution"]}
        for row in rows
    ])
    _json_write(output / "raw_results.json", rows)
    protocol = {
        "schema": "CDRRuleBaselines8Instances/v1",
        "frozen_algorithm_commit": FROZEN_COMMIT,
        "execution_commit": source_commit,
        "algorithms": list(ALGORITHMS),
        "instances": list(INSTANCE_LABELS),
        "reused_pr19_instances": sorted(REUSED_INSTANCES),
        "new_construction_instances": [label for label in INSTANCE_LABELS if label not in REUSED_INSTANCES],
        "uses_cpsat": False,
        "uses_alns": False,
        "scheduling_strategy": "earliest_feasible_insertion",
        "input_directory": str(input_dir),
        "input_hashes": hashes,
        "python": sys.version,
        "platform": platform.platform(),
        "deterministic_repeat_check": "one immediate repeat per new construction; reused rows rely on PR19 report",
        "notes": "Descriptive rule-baseline experiment only; no cross-algorithm comparison is included.",
    }
    _json_write(output / "experiment_protocol.json", protocol)
    _json_write(report_output / "experiment_protocol.json", protocol)

    long_fields = ["instance_id", "algorithm", "num_jobs", "num_machines", "status", "cmax", "recovery_count", "elapsed_s", "validation_ok", "budget_ok", "backtracks", "schedule_nodes", "route_backtracks", "schedule_backtracks", "record_type", "source_commit"]
    _write_csv(output / "run_results.csv", rows, long_fields)
    pivot_rows = []
    for label in INSTANCE_LABELS:
        row: dict[str, Any] = {"instance_id": label, "num_jobs": instances[label].num_jobs, "num_machines": instances[label].num_machines}
        for algorithm in ALGORITHMS:
            source = rows_by_key[(label, algorithm)]
            row[f"{algorithm}_Cmax"] = source["cmax"]
            row[f"{algorithm}_Recovery"] = source["recovery_count"]
            row[f"{algorithm}_Time"] = source["elapsed_s"]
        pivot_rows.append(row)
    pivot_fields = ["instance_id", "num_jobs", "num_machines"] + [f"{algorithm}_{metric}" for algorithm in ALGORITHMS for metric in ("Cmax", "Recovery", "Time")]
    _write_csv(report_output / "comparison_results.csv", pivot_rows, pivot_fields)

    validation_rows = []
    for row in rows:
        instance = instances[row["instance_id"]]
        solution = solution_from_dict(row["solution"]) if row["solution"] else None
        issues = validate_recovery_solution(instance, solution) if solution else ()
        cmax, recovery_count, _ = recompute_recovery_metrics(instance, solution) if solution else (None, None, set())
        validation_rows.append({
            "instance_id": row["instance_id"], "algorithm": row["algorithm"],
            "record_type": row["record_type"], "validation_ok": not issues and solution is not None,
            "budget_ok": solution is not None and recovery_count <= instance.recovery_limit,
            "issues": _issue_strings(issues), "reported_cmax": row["cmax"], "recomputed_cmax": cmax,
            "reported_recovery_count": row["recovery_count"], "recomputed_recovery_count": recovery_count,
            "deterministic_ok": row["deterministic_ok"],
        })
    validation = {
        "run_count": len(rows), "expected_run_count": 24,
        "new_run_count": sum(row["record_type"] == "NEW_CONSTRUCTION" for row in rows),
        "reused_run_count": sum(row["record_type"] == "PR19_REUSED" for row in rows),
        "all_validation_ok": all(row["validation_ok"] for row in validation_rows),
        "all_budget_ok": all(row["budget_ok"] for row in validation_rows),
        "all_deterministic_checks_ok": all(row["deterministic_ok"] for row in validation_rows),
        "rows": validation_rows,
        "input_hashes": hashes,
    }
    _json_write(output / "validation_report.json", validation)
    _json_write(report_output / "validation_report.json", validation)

    load_rows = [entry for row in rows for entry in _machine_stats(instances[row["instance_id"]], row)]
    load_fields = ["instance_id", "algorithm", "machine_id", "processing_load", "operation_count", "average_machine_load", "max_machine_load", "machine_load_stddev", "max_to_average_load_ratio", "machine_idle_time_to_cmax"]
    _write_csv(report_output / "machine_load_analysis.csv", load_rows, load_fields)

    instance_stats = []
    summary_by_algorithm: dict[str, Any] = {}
    for algorithm in ALGORITHMS:
        algorithm_rows = [row for row in rows if row["algorithm"] == algorithm]
        feasible = [row for row in algorithm_rows if row["validation_ok"] and row["budget_ok"]]
        cmax_values = [row["cmax"] for row in feasible]
        recovery_values = [row["recovery_count"] for row in feasible]
        times = [row["elapsed_s"] for row in feasible]
        best = min(feasible, key=_lexicographic) if feasible else None
        worst = max(feasible, key=_lexicographic) if feasible else None
        summary_by_algorithm[algorithm] = {
            "success_rate": len(feasible) / len(algorithm_rows) if algorithm_rows else 0.0,
            "mean_cmax": statistics.mean(cmax_values) if cmax_values else None,
            "mean_recovery_count": statistics.mean(recovery_values) if recovery_values else None,
            "mean_elapsed_s": statistics.mean(times) if times else None,
            "min_cmax": min(cmax_values) if cmax_values else None,
            "max_cmax": max(cmax_values) if cmax_values else None,
            "best_instance": best["instance_id"] if best else None,
            "worst_instance": worst["instance_id"] if worst else None,
        }
    for label in INSTANCE_LABELS:
        by_algorithm = {algorithm: rows_by_key[(label, algorithm)] for algorithm in ALGORITHMS}
        best = min((row for row in by_algorithm.values() if row["validation_ok"]), key=_lexicographic, default=None)
        instance_stats.append({
            "instance_id": label,
            "num_jobs": instances[label].num_jobs,
            "num_machines": instances[label].num_machines,
            "recovery_limit": instances[label].recovery_limit,
            "file_sha256": hashes[label]["file_sha256"],
            "instance_hash": hashes[label]["instance_hash"],
            "best_algorithm_lexicographic": best["algorithm"] if best else None,
            "best_objective": list(_lexicographic(best)) if best else None,
        })
    _write_csv(report_output / "instance_statistics.csv", instance_stats, ["instance_id", "num_jobs", "num_machines", "recovery_limit", "file_sha256", "instance_hash", "best_algorithm_lexicographic", "best_objective"])
    summary = {
        "run_count": len(rows), "new_run_count": 15, "reused_pr19_count": 9,
        "all_validation_ok": validation["all_validation_ok"],
        "all_budget_ok": validation["all_budget_ok"],
        "all_deterministic_checks_ok": validation["all_deterministic_checks_ok"],
        "by_algorithm": summary_by_algorithm,
        "instance_statistics": instance_stats,
        "construction_failures": [row for row in rows if row["status"] != "FEASIBLE"],
        "unexpected_backtracks": [row for row in rows if row["backtracks"] not in (0, None)],
    }
    _json_write(output / "summary.json", summary)
    _json_write(report_output / "summary.json", summary)
    readme = _make_readme(instances, hashes, pivot_rows, summary, validation)
    (report_output / "README.md").write_text(readme, encoding="utf-8")
    return summary


def _make_readme(instances: dict[str, Any], hashes: dict[str, Any], pivot_rows: list[dict[str, Any]], summary: dict[str, Any], validation: dict[str, Any]) -> str:
    table_fields = ["instance_id"] + [f"{algorithm}_{metric}" for algorithm in ALGORITHMS for metric in ("Cmax", "Recovery", "Time")]
    lines = [
        "# CDR2、CDR3、CDR4 八实例完整规则实验",
        "",
        "## 1. 实验目的",
        "",
        "本实验验证三种传统组合调度规则在联合工艺路线、机器分配、资格恢复与时序构造任务上的可行构造结果。它不包含 CP-SAT、Random-ALNS、KG-ALNS、GA 或其他跨算法比较。",
        "",
        "## 2. 数据集与参数",
        "",
        "使用 `work/phase6_medium_benchmark_v1/instances/` 中冻结的 KG_MED_M01–M08 实例。实例哈希、规范化哈希、工件/机器数量和恢复预算见 `experiment_protocol.json` 与 `instance_statistics.csv`。资格恢复预算直接来自 `RecoveryInstance.recovery_limit`；目标按字典序记录 `(Cmax, recovery_count)`。",
        "",
        "## 3. 算法设置",
        "",
        "- CDR2 = SRT + SPTO + SPTM + QBR。",
        "- CDR3 = MRQ + MOR + LUM + QBR。",
        "- CDR4 = MRQ + MWKR + ECTM + QBR。",
        "",
        "三者复用 PR #19 冻结的统一构造器：DAG 就绪判断、资格三态判断、预算检查、有限回溯和最早可行时间插入。构造过程不调用 CP-SAT。",
        "",
        "## 4. 实验结果",
        "",
        "下表为 8 个实例的简洁主结果；时间为单次确定性构造耗时（秒）。M03/M06/M08 的 9 条结果只读复用 PR #19，其余 15 条为本轮新增构造。",
        "",
        "| 实例 | " + " | ".join(table_fields[1:]) + " |",
        "|---|" + "---:|" * (len(table_fields) - 1),
    ]
    for row in pivot_rows:
        lines.append("| " + " | ".join(str(row[field]) for field in table_fields) + " |")
    lines.extend([
        "",
        "## 5. 结果统计",
        "",
    ])
    for algorithm in ALGORITHMS:
        item = summary["by_algorithm"][algorithm]
        lines.append(f"- **{algorithm}**：平均 Cmax `{item['mean_cmax']:.3f}`，平均恢复资格数 `{item['mean_recovery_count']:.3f}`，平均构造耗时 `{item['mean_elapsed_s']:.6f}s`，成功率 `{item['success_rate']:.1%}`。")
    lines.extend([
        "",
        "同一实例的最优规则按 `(Cmax, recovery_count)` 比较；本报告不把描述性均值解释为泛化性能证明。",
        "",
        "## 6. 规则行为与机器负载",
        "",
        "机器级累计加工负载、工序数量、平均负载、最大负载、标准差、最大/平均比和截至 Cmax 的机器空闲时间见 `machine_load_analysis.csv`。这些记录用于描述规则行为，不预设 CDR2 必然集中、CDR3 必然均衡或 CDR4 必然最优；结论以实际表格为准。",
        "",
        "## 7. 可行性与复现性",
        "",
        f"本轮共 `{validation['run_count']}` 条结果，其中新增 `{validation['new_run_count']}` 条、复用 PR #19 `{validation['reused_run_count']}` 条。独立验证、预算检查和确定性检查分别为 `{validation['all_validation_ok']}`、`{validation['all_budget_ok']}`、`{validation['all_deterministic_checks_ok']}`。完整调度解、路线/机器/开始时间、规划与实际恢复集合、决策记录保存在本地 work 目录；GitHub 仅提交精简报告。",
        "",
        "## 8. 实验小结",
        "",
        "三种 CDR 均在本批实例上产生了可独立验证的确定性调度结果。该实验只建立规则基线，不比较其他算法，也不据此得出 KG-ALNS 或 B2 的优劣结论。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/cdr_rule_baselines_8instances_v1")
    parser.add_argument("--report-output", default="reports/cdr_rule_baselines_8instances_v1")
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.output, args.report_output), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
