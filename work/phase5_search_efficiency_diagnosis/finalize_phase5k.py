"""Finalize the Phase-5K ledgers, audits, and report.

This script is intentionally outcome-neutral.  It never creates a result row
for a missing run and it marks an experiment incomplete until every frozen
run-id is present.  It can therefore be called repeatedly while the long
experiments are being resumed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

# Trace columns contain serialized decision scopes that can exceed Python's
# conservative CSV field limit.  Raising the parser limit is read-only and
# keeps aggregation from failing on otherwise valid ledgers.
csv.field_size_limit(10**9)

HERE = Path(__file__).resolve().parent
EXPECTED_TIME = 6 * 4 * 4 * 5
EXPECTED_ITERATION = 4 * 3 * 3 * 5
EXPECTED_A300 = 12 * (1 + 1 + 5)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # A partial final line is a failed/unflushed record, not a
                    # reason to discard the completed records before it.
                    continue
    return rows


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def first_rows(names: list[str], *, csv_fallback: bool = True) -> tuple[list[dict[str, Any]], str | None]:
    for name in names:
        path = HERE / name
        rows = read_jsonl(path)
        if rows:
            return rows, str(path)
        if csv_fallback:
            rows = read_csv_rows(path.with_suffix(".csv"))
            if rows:
                return rows, str(path.with_suffix(".csv"))
    return [], None


def glob_rows(patterns: list[str]) -> tuple[list[dict[str, Any]], str | None]:
    """Read and combine matching JSONL ledgers, preserving resumable rows."""
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(HERE.glob(pattern)))
        paths.extend(sorted((HERE / "raw").glob(pattern)))
    # Avoid reading the same path twice when a pattern includes raw/ explicitly.
    unique = list(dict.fromkeys(path.resolve() for path in paths if path.exists()))
    rows: list[dict[str, Any]] = []
    for path in unique:
        rows.extend(read_jsonl(path))
    return rows, ";".join(str(path) for path in unique) if unique else None


def flat(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flattened = [{key: flat(value) for key, value in row.items()} for row in rows]
    fields: list[str] = []
    for row in flattened:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or ["note"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flattened)


def num(row: dict[str, Any], key: str) -> float | None:
    try:
        value = row.get(key)
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def is_valid(row: dict[str, Any]) -> bool:
    return bool(row.get("validation_ok")) and num(row, "makespan") is not None


def dedup(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last row for a run-id, while exposing duplicate counts later."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = str(row.get("run_id") or "")
        if rid:
            by_id[rid] = row
    return list(by_id.values())


def expected_time_ids() -> set[str]:
    cases = [f"KIM{i:02d}_SHARED_B3_SHARED" for i in range(1, 7)]
    methods = ("KG-ALNS-V3", "Ordinary-ALNS-V3", "Random-ALNS-V3", "Abl-NoKnowledge-V3")
    ids: set[str] = set()
    for case in cases:
        for budget in (8, 60, 180, 300):
            for method in methods:
                for seed in (101, 102, 103, 104, 105):
                    ids.add(f"K|{case}|{method}|{seed}|time_budget|{float(budget)}")
    return ids


def expected_iteration_ids() -> set[str]:
    cases = ("KIM01_SHARED_B3_SHARED", "KIM02_SHARED_B3_SHARED", "KIM03_SHARED_B3_SHARED", "KIM05_SHARED_B3_SHARED")
    methods = ("KG-ALNS-V3", "Ordinary-ALNS-V3", "Random-ALNS-V3")
    ids: set[str] = set()
    for case in cases:
        for budget in (20, 50, 100):
            for method in methods:
                for seed in (101, 102, 103, 104, 105):
                    # The runner receives integer iteration budgets and uses
                    # their integer representation in run_id.
                    ids.add(f"K|{case}|{method}|{seed}|iteration_budget|{budget}")
    return ids


def expected_a300_ids() -> set[str]:
    # Use the single run_id convention frozen in a300_matrix.csv.  Earlier
    # development batches used a K300-A prefix, but accepting both prefixes
    # here makes a complete 84-row ledger look like 168 expected rows and
    # produces misleading missing_run_ids in validation_audit.json.
    cases = [f"KIM{i:02d}_SHARED_B3_SHARED" for i in range(1, 7)] + [
        "E1_HURINK_EDATA_LA03_B3", "E1_HURINK_EDATA_LA06_B3",
        "E1_HURINK_RDATA_LA01_B3", "E1_HURINK_RDATA_LA07_B3",
        "E1_HURINK_VDATA_LA02_B3", "E1_HURINK_VDATA_LA08_B3",
    ]
    ids: set[str] = set()
    for case in cases:
        for method, seeds in (("MILP", (0,)), ("CP-SAT", (0,)), ("KG-ALNS-V3", (101, 102, 103, 104, 105))):
            for seed in seeds:
                ids.add(f"K|A300|{case}|{method}|{seed}|300")
    return ids


def summarize_a300(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row.get("case_id")), str(row.get("algorithm") or row.get("configuration"))), []).append(row)
    output: list[dict[str, Any]] = []
    for (case, algorithm), items in sorted(groups.items()):
        valid = [num(x, "makespan") for x in items if is_valid(x)]
        valid = [x for x in valid if x is not None]
        times = [num(x, "end_to_end_time_s") for x in items]
        times = [x for x in times if x is not None]
        output.append({
            "case_id": case, "algorithm": algorithm, "runs": len(items),
            "valid_runs": len(valid), "valid_rate": len(valid) / len(items) if items else 0.0,
            "cmax_mean": statistics.mean(valid) if valid else None,
            "cmax_sd": statistics.stdev(valid) if len(valid) > 1 else (0.0 if valid else None),
            "cmax_best": min(valid) if valid else None, "cmax_worst": max(valid) if valid else None,
            "end_to_end_mean_s": statistics.mean(times) if times else None,
            "status_counts": dict(Counter(str(x.get("status")) for x in items)),
        })
    return output


def audit_set(rows: list[dict[str, Any]], expected: set[str]) -> dict[str, Any]:
    ids = [str(x.get("run_id") or "") for x in rows]
    counts = Counter(ids)
    return {
        "records": len(rows), "unique_run_ids": len(set(ids) - {""}),
        "expected_records": len(expected),
        "missing_run_ids": sorted(expected - set(ids)),
        "extra_run_ids": sorted((set(ids) - {""}) - expected),
        "duplicate_run_ids": sorted(k for k, v in counts.items() if k and v > 1),
        "status_counts": dict(Counter(str(x.get("status")) for x in rows)),
        "valid_solution_records": sum(is_valid(x) for x in rows),
        "invalid_or_missing_solution_records": sum(not is_valid(x) for x in rows),
    }


def load_analysis_helpers():
    # Importing the existing analyzer keeps aggregation definitions identical
    # to the smoke and long-run analyses.
    import sys
    sys.path.insert(0, str(HERE))
    import analyze_search_efficiency as analysis  # type: ignore
    return analysis


def build_report(out: Path, manifest: dict[str, Any], audit: dict[str, Any], summaries: dict[str, list[dict[str, Any]]]) -> None:
    time_rows = summaries.get("time", [])
    iter_rows = summaries.get("iteration", [])
    a300_rows = summaries.get("a300", [])
    def mean(values: list[float]) -> float | None:
        return statistics.mean(values) if values else None

    def fmt(value: float | None, digits: int = 3) -> str:
        return "NA" if value is None else f"{value:.{digits}f}"

    def valid_cmax(row: dict[str, Any]) -> float | None:
        return num(row, "makespan") if is_valid(row) else None

    # Pairing is done only within the same instance/budget/seed.  It is a
    # descriptive summary across paired replicates, not an assertion that
    # seeds are independent instances.
    pair_deltas: dict[tuple[str, float, str], list[float]] = {}
    keyed = {(str(r.get("case_id")), num(r, "budget_value"), int(r.get("seed") or 0), str(r.get("algorithm"))): r for r in time_rows}
    for (case, budget, seed, alg), row in keyed.items():
        if alg == "KG-ALNS-V3" or budget is None:
            continue
        base = keyed.get((case, budget, seed, "KG-ALNS-V3"))
        other, kg = valid_cmax(row), valid_cmax(base) if base else None
        if other is not None and kg is not None:
            pair_deltas.setdefault((case, budget, alg), []).append(other - kg)

    iter_groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in iter_rows:
        budget = num(row, "budget_value")
        if budget is not None:
            iter_groups.setdefault((str(row.get("case_id")), int(budget), str(row.get("algorithm"))), []).append(row)
    lines = [
        "# 阶段五K_KG-ALNS搜索效率诊断与延长时间实验报告",
        "",
        "> 本报告由 `finalize_phase5k.py` 根据当前已保存原始记录自动生成；缺失运行不会被补造。",
        "",
        "## 第一章：任务完成情况与实验协议",
        "",
        f"- 时间预算实验：{manifest['time_budget']['records']}/{manifest['time_budget']['expected']} 条。",
        f"- 固定迭代实验：{manifest['iteration_budget']['records']}/{manifest['iteration_budget']['expected']} 条。",
        f"- A组300秒实验：{manifest['a300']['records']}/{manifest['a300']['expected']} 条。",
        f"- 全部冻结运行是否完整：**{manifest['complete']}**。历史阶段五J记录未纳入上述计数。",
        "- 预算、种子、实例快照与有效迭代定义见 [protocol.json](protocol.json)。",
        "",
        "## 第二章：真实运行流程与耗时构成",
        "",
        "执行入口复核见 [execution_audit.md](execution_audit.md)。ALNS记录将关联分析、邻域选择、局部CP-SAT修复、验证、接受/权重更新分项计时；端到端时间包含共享初始解与搜索，独立验证时间单列。",
        "",
        "## 第三章：不同运行时间下的算法表现",
        "",
    ]
    if time_rows:
        lines += ["按实例和算法的均值、标准差及有效率已保存至 [time_budget_summary.csv](time_budget_summary.csv)。仅当对应记录完整时才可据此作正式时间敏感性结论。", ""]
        # Compact, outcome-neutral highlights by budget.
        for budget in (8.0, 60.0, 180.0, 300.0):
            subset = [r for r in time_rows if num(r, "budget_value") == budget]
            if subset:
                lines.append(f"- {budget:g}秒：已汇总 {len(subset)} 个实例-算法组；详见CSV。")
        if manifest["complete"]:
            lines.append("")
            lines.append("完整时间矩阵的配对差值（comparison − KG；负值表示 comparison 的 Cmax 更低）如下：")
            for budget in (8.0, 60.0, 180.0, 300.0):
                for comparison in ("Ordinary-ALNS-V3", "Random-ALNS-V3", "Abl-NoKnowledge-V3"):
                    values = [value for (case, b, alg), deltas in pair_deltas.items() if b == budget and alg == comparison for value in deltas]
                    if values:
                        lines.append(f"- {budget:g}s {comparison}: mean ΔCmax={fmt(mean(values))}, paired n={len(values)}。")
    else:
        lines += ["当前未发现时间预算原始记录，无法回答6—8秒是否过短或延长时间是否改善竞争力。", ""]
    lines += ["", "## 第四章：相同迭代次数下的搜索质量", ""]
    if iter_rows:
        lines.append("固定迭代结果见 [iteration_efficiency_summary.csv](iteration_efficiency_summary.csv)。有效迭代定义和失败尝试的计入规则已冻结在协议中。")
        if manifest["complete"]:
            lines.append("各实例/迭代档位的 Cmax 与单位迭代效率已逐组写入CSV；不以跨实例原始Cmax混合平均替代实例级比较。")
    else:
        lines.append("当前未发现固定迭代原始记录，单位迭代搜索质量尚不能判断。")
    lines += ["", "## 第五章：知识引导计算开销分析", ""]
    overhead_path = out / "knowledge_overhead_summary.csv"
    if overhead_path.exists() and overhead_path.stat().st_size > 20:
        lines.append("知识分析累计时间、占端到端比例、每秒有效迭代数见 [knowledge_overhead_summary.csv](knowledge_overhead_summary.csv)。不能仅依据耗时或单一指标判定知识引导有效性。")
        if manifest["complete"]:
            kg = [r for r in time_rows if str(r.get("algorithm")) == "KG-ALNS-V3" and is_valid(r)]
            ordinary = [r for r in time_rows if str(r.get("algorithm")) == "Ordinary-ALNS-V3" and is_valid(r)]
            random_rows = [r for r in time_rows if str(r.get("algorithm")) == "Random-ALNS-V3" and is_valid(r)]
            def avg_key(rows: list[dict[str, Any]], key: str) -> float | None:
                return mean([v for v in (num(x, key) for x in rows) if v is not None])
            lines.append(f"完整矩阵汇总：KG关联分析平均耗时/run={fmt(avg_key(kg, 'knowledge_analysis_time_s'))}s；平均有效迭代数={fmt(avg_key(kg, 'effective_iterations'), 1)}；Ordinary={fmt(avg_key(ordinary, 'effective_iterations'), 1)}，Random={fmt(avg_key(random_rows, 'effective_iterations'), 1)}。这些是描述性汇总，实例分层结果见CSV。")
    else:
        lines.append("尚无足够原始记录计算知识分析开销。")
    lines += ["", "## 第六章：MILP、CP-SAT与KG-ALNS的300秒对比", ""]
    if a300_rows:
        lines.append("A/300秒逐次结果见 [a_300s_raw.csv](a_300s_raw.csv)，分组统计见 [a_300s_summary.csv](a_300s_summary.csv)。TIMEOUT_NO_INCUMBENT、TIMEOUT_PROCESS和UNKNOWN均保留为状态，不转成数值Cmax。")
        if manifest["complete"]:
            for alg in ("MILP", "CP-SAT", "KG-ALNS-V3"):
                subset = [r for r in a300_rows if str(r.get("algorithm") or r.get("configuration")) == alg]
                good = [v for v in (valid_cmax(r) for r in subset) if v is not None]
                lines.append(f"- {alg}：{len(good)}/{len(subset)} 条有独立验证的可行解；状态分布见 `a_300s_summary.csv`。")
    else:
        lines.append("当前未发现A/300秒原始记录，不能宣称MILP在300秒内取得了可行解或最优性证明。")
    lines += ["", "## 第七章：统计分析与显著性检验", "", "配对检验、Bootstrap置信区间及Holm校正结果见 [statistical_tests.csv](statistical_tests.csv)。5个种子是配对重复，不等同于5个独立问题实例；正式结论应按实例分层。", "", "## 第八章：原因诊断", ""]
    if manifest["complete"]:
        lines.append("冻结矩阵已完整保存，可据真实数据综合判断时间开销、单位迭代质量与实例异质性；请以CSV中的逐实例证据为准。")
    else:
        lines.append("由于冻结矩阵尚未完整，当前只能作阶段性诊断，不能选择A—E中的最终归类。缺失与失败清单见 [completion_manifest.json](completion_manifest.json)。")
    lines += ["", "## 第九章：下一步建议", "", "在完整矩阵和独立验证通过前，不修改KG-ALNS核心逻辑、不重写历史阶段五J记录。完成后优先按实例检查知识分析占比、有效迭代速率和固定迭代下的配对差值，再决定是否进入算法调整。", "", "## 证据文件", "", "- [timing_breakdown.csv](timing_breakdown.csv)", "- [time_budget_raw.csv](time_budget_raw.csv)", "- [iteration_budget_raw.csv](iteration_budget_raw.csv)", "- [a_300s_raw.csv](a_300s_raw.csv)", "- [validation_audit.json](validation_audit.json)", "- [completion_manifest.json](completion_manifest.json)"]
    (out / "阶段五K_KG-ALNS搜索效率诊断与延长时间实验报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    # Combine separately launched budget batches (e.g. 8s and 60/180/300s)
    # before de-duplicating by deterministic run_id.
    time_rows, time_source = glob_rows(["raw/time_budget*.jsonl", "raw/tb_*.jsonl", "time_budget*.jsonl", "tb_*.jsonl", "smoke_*.jsonl"])
    iter_rows, iter_source = glob_rows(["raw/iteration_budget*.jsonl", "raw/iteration_part*.jsonl", "raw/it_*.jsonl", "iteration_budget*.jsonl", "it_*.jsonl"])
    a300_rows, a300_source = glob_rows(["a_300s_raw.jsonl", "a300_raw*.jsonl", "raw/a_300s*.jsonl", "raw/a300*.jsonl", "raw/a300_parts/*.jsonl"])
    # Do not count the smoke ledger as a complete time-budget experiment.
    time_rows = dedup(time_rows)
    iter_rows = dedup(iter_rows)
    a300_rows = dedup(a300_rows)
    # Exclude exploratory smoke budgets (for example 0.2s) from the frozen
    # Phase-5K time ledger.  They remain on disk as evidence but must not
    # inflate counts or enter formal summaries.
    time_rows = [
        row for row in time_rows
        if str(row.get("phase")) == "time_budget"
        and num(row, "budget_value") in (8.0, 60.0, 180.0, 300.0)
    ]
    iter_rows = [row for row in iter_rows if str(row.get("phase")) == "iteration_budget"]
    try:
        analysis = load_analysis_helpers()
        all_rows = time_rows + iter_rows
        analysis.write_csv(out / "timing_breakdown.csv", all_rows)
        analysis.write_csv(out / "time_budget_summary.csv", analysis.summarize([x for x in time_rows if x.get("phase") == "time_budget"]))
        analysis.write_csv(out / "iteration_efficiency_summary.csv", analysis.efficiency([x for x in iter_rows if x.get("phase") == "iteration_budget"]))
        analysis.write_csv(out / "knowledge_overhead_summary.csv", analysis.overhead([x for x in time_rows if x.get("phase") == "time_budget"]))
        analysis.write_csv(out / "statistical_tests.csv", analysis.tests([x for x in time_rows if x.get("phase") == "time_budget"]))
    except Exception as exc:
        write_csv(out / "timing_breakdown.csv", time_rows + iter_rows)
        for filename in ("time_budget_summary.csv", "iteration_efficiency_summary.csv", "knowledge_overhead_summary.csv", "statistical_tests.csv"):
            write_csv(out / filename, [{"error": f"aggregation failed: {type(exc).__name__}: {exc}"}])
    write_csv(out / "time_budget_raw.csv", time_rows)
    write_csv(out / "iteration_budget_raw.csv", iter_rows)
    write_csv(out / "a_300s_raw.csv", a300_rows)
    write_csv(out / "a_300s_summary.csv", summarize_a300(a300_rows))
    audits = {
        "time_budget": audit_set(time_rows, expected_time_ids()),
        "iteration_budget": audit_set(iter_rows, expected_iteration_ids()),
        "a300": audit_set(a300_rows, expected_a300_ids()),
    }
    # A300 IDs have two accepted conventions; a row is complete if either
    # convention appears for each planned tuple.
    a300_tuples = {(str(x.get("case_id")), str(x.get("algorithm") or x.get("configuration")), int(x.get("seed") or 0)) for x in a300_rows}
    expected_a300_tuples = {(case, method, seed) for case in [f"KIM{i:02d}_SHARED_B3_SHARED" for i in range(1, 7)] + ["E1_HURINK_EDATA_LA03_B3", "E1_HURINK_EDATA_LA06_B3", "E1_HURINK_RDATA_LA01_B3", "E1_HURINK_RDATA_LA07_B3", "E1_HURINK_VDATA_LA02_B3", "E1_HURINK_VDATA_LA08_B3"] for method, seeds in (("MILP", (0,)), ("CP-SAT", (0,)), ("KG-ALNS-V3", (101, 102, 103, 104, 105))) for seed in seeds}
    audits["a300"]["tuple_records"] = len(a300_tuples)
    audits["a300"]["tuple_expected"] = len(expected_a300_tuples)
    audits["a300"]["tuple_missing"] = sorted([list(x) for x in expected_a300_tuples - a300_tuples])
    known_statuses = {None, "COMPLETED", "FEASIBLE", "OPTIMAL", "UNKNOWN", "TIMEOUT_NO_INCUMBENT", "TIMEOUT_PROCESS", "TIMEOUT_HARD_CUTOFF", "NO_FEASIBLE_INITIAL"}
    audit = {"sources": {"time_budget": time_source, "iteration_budget": iter_source, "a300": a300_source}, "audits": audits, "validation_failures": [{"run_id": x.get("run_id"), "status": x.get("status")} for x in time_rows + iter_rows + a300_rows if x.get("status") not in known_statuses]}
    audit["records"] = len(time_rows) + len(iter_rows) + len(a300_rows)
    (out / "validation_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "stage": "phase5K", "protocol": str(out / "protocol.json"),
        "time_budget": {"expected": EXPECTED_TIME, "records": len(time_rows), "source": time_source, "complete": len(time_rows) == EXPECTED_TIME and not audits["time_budget"]["missing_run_ids"]},
        "iteration_budget": {"expected": EXPECTED_ITERATION, "records": len(iter_rows), "source": iter_source, "complete": len(iter_rows) == EXPECTED_ITERATION and not audits["iteration_budget"]["missing_run_ids"]},
        "a300": {"expected": EXPECTED_A300, "records": len(a300_rows), "source": a300_source, "complete": len(a300_tuples) == EXPECTED_A300 and not audits["a300"]["tuple_missing"]},
    }
    manifest["planned_records"] = EXPECTED_TIME + EXPECTED_ITERATION + EXPECTED_A300
    manifest["actual_records"] = manifest["time_budget"]["records"] + manifest["iteration_budget"]["records"] + manifest["a300"]["records"]
    manifest["complete"] = all(manifest[k]["complete"] for k in ("time_budget", "iteration_budget", "a300"))
    (out / "completion_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Pass raw rows so report-level pairing can use instance/budget/seed keys;
    # aggregate CSVs above remain the canonical summaries.
    build_report(out, manifest, audit, {"time": time_rows, "iteration": iter_rows, "a300": a300_rows})
    print(json.dumps({"complete": manifest["complete"], "actual_records": manifest["actual_records"], "planned_records": manifest["planned_records"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
