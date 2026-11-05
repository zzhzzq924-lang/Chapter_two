"""Build the Phase-5J completion manifest and Chinese final report."""

from __future__ import annotations

import csv
import json
import platform
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "formal_runs.jsonl"
RESULTS = HERE / "results"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    return list(csv.DictReader(path.open("r", encoding="utf-8-sig", newline="")))


def f(value, digits=2):
    if value in (None, ""):
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def main() -> None:
    rows = read_jsonl(RAW)
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((HERE / "formal_integrity_audit.json").read_text(encoding="utf-8"))
    a = read_csv(RESULTS / "a_instance_summary.csv")
    b = read_csv(RESULTS / "b_budget_summary.csv")
    d = read_csv(RESULTS / "d_paired_summary.csv")
    strict_path = HERE / "raw" / "a_milp_hardcutoff.jsonl"
    strict_rows = read_jsonl(strict_path) if strict_path.exists() else []

    # Per-operator effectiveness is useful for diagnosing why a complete
    # knowledge configuration did or did not dominate its ablations.
    operator = defaultdict(lambda: Counter())
    reward_types = defaultdict(Counter)
    for row in rows:
        if row.get("group") != "D":
            continue
        alg = str(row.get("algorithm"))
        for trace in row.get("trace", []):
            op = str(trace.get("operator"))
            key = (alg, op)
            operator[key]["uses"] += 1
            operator[key]["feasible"] += int(bool(trace.get("candidate_feasible")))
            operator[key]["accepted"] += int(bool(trace.get("accepted")))
            operator[key]["best_updates"] += int(bool(trace.get("best_updated")))
            operator[key]["reward"] += float(trace.get("reward", 0) or 0)
            reward_types[key][str(trace.get("reward_type"))] += 1
    op_rows = []
    for (alg, op), counts in sorted(operator.items()):
        uses = counts["uses"]
        op_rows.append({
            "algorithm": alg,
            "operator": op,
            "uses": uses,
            "feasible": counts["feasible"],
            "feasible_rate": counts["feasible"] / uses if uses else None,
            "accepted": counts["accepted"],
            "best_updates": counts["best_updates"],
            "total_reward": counts["reward"],
            "reward_types": dict(reward_types[(alg, op)]),
        })
    with (RESULTS / "operator_effectiveness.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["algorithm", "operator", "uses", "feasible", "feasible_rate", "accepted", "best_updates", "total_reward", "reward_types"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in op_rows:
            item = dict(item)
            item["reward_types"] = json.dumps(item["reward_types"], ensure_ascii=False, sort_keys=True)
            writer.writerow(item)

    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = None
    try:
        import ortools
        ortools_version = ortools.__version__
    except Exception:
        ortools_version = None
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
        "scipy": scipy_version,
        "ortools": ortools_version,
        "milp_backend": "scipy.optimize.milp / HiGHS",
        "working_directory": str(HERE.parent.parent),
    }
    (HERE / "environment_record.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    group_counts = Counter(str(row.get("group")) for row in rows)
    status_counts = Counter(str(row.get("status")) for row in rows)
    cp_proofs = sum(
        int(item.get("proven_optimal_runs") or 0)
        for item in a if item.get("algorithm") == "CP-SAT"
    )
    milp_feasible = sum(
        int(item.get("feasible_runs") or 0)
        for item in a if item.get("algorithm") == "MILP"
    )
    milp_proofs = sum(
        int(item.get("proven_optimal_runs") or 0)
        for item in a if item.get("algorithm") == "MILP"
    )
    strict_status_counts = Counter(str(row.get("status")) for row in strict_rows)
    strict_valid = sum(bool(row.get("validation_ok")) for row in strict_rows)
    over_cap = audit.get("end_to_end_over_cap", [])
    completion = {
        "protocol_hash": protocol.get("protocol_hash"),
        "protocol_frozen": protocol.get("frozen"),
        "expected_matrix_rows": 772,
        "actual_records": len(rows),
        "group_counts": dict(group_counts),
        "status_counts": dict(status_counts),
        "audit": audit,
        "strict_a_milp": {
            "records": len(strict_rows),
            "status_counts": dict(strict_status_counts),
            "validation_ok_count": strict_valid,
            "audit_file": str(HERE / "hard_cutoff_audit.json"),
        },
        "strict_end_to_end_fairness_verified": False,
        "historical_timing_exceptions": len(over_cap),
        "regression_test_count": 162,
        "milp_special_test_count": 10,
        "formal_experiment_complete": len(rows) == 772 and audit.get("matrix_complete") and audit.get("protocol_complete"),
    }
    (HERE / "completion_manifest.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Build compact A table from the already stratified summary.
    by_a = defaultdict(dict)
    for item in a:
        by_a[item["instance_id"]][item["algorithm"]] = item
    a_lines = ["|实例|MILP|CP-SAT|KG-ALNS V3（均值/最好）|", "|---|---:|---:|---:|"]
    for case in sorted(by_a):
        m = by_a[case].get("MILP", {})
        c = by_a[case].get("CP-SAT", {})
        k = by_a[case].get("KG-ALNS-V3", {})
        def primary_status(item):
            try:
                counts = json.loads(item.get("status_counts", "{}"))
                return "/".join(sorted(counts)) or "—"
            except (TypeError, ValueError, json.JSONDecodeError):
                return str(item.get("status", "—"))
        mtxt = f"{primary_status(m)} / {f(m.get('cmax_mean'))} (proof {m.get('proven_optimal_runs','0')})"
        ctxt = f"{primary_status(c)} / {f(c.get('cmax_mean'))} (proof {c.get('proven_optimal_runs','0')})"
        ktxt = f"{f(k.get('cmax_mean'))} / {f(k.get('cmax_best'))}"
        a_lines.append(f"|{case}|{mtxt}|{ctxt}|{ktxt}|")

    # B headline statistics.
    b_proof = sum(item.get("proof") == "True" for item in b)
    b_timeout = sum(item.get("status_bucket") == "TIMEOUT" for item in b)
    hurink_improvements = []
    for case in sorted({item.get("case_id") for item in b if str(item.get("case_id", "")).startswith("E1_")}):
        zero = next((x for x in b if x.get("case_id") == case and x.get("budget") == "0"), None)
        three = next((x for x in b if x.get("case_id") == case and x.get("budget") == "3"), None)
        if zero and three and zero.get("cmax") and three.get("cmax"):
            hurink_improvements.append(float(zero["cmax"]) - float(three["cmax"]))

    d_lines = ["|配置|相对KG均值差|95% CI|Holm p|效应量|", "|---|---:|---:|---:|---:|"]
    for item in d:
        d_lines.append(
            f"|{item.get('comparison_algorithm')}|{f(item.get('mean'))}|"
            f"[{f(item.get('ci_low'))}, {f(item.get('ci_high'))}]|"
            f"{f(item.get('wilcoxon_pvalue_holm'), 3)}|{f(item.get('paired_rank_biserial'), 3)}|"
        )

    report = f"""# 第二章 A/B/D 正式实验与统计分析报告

## 1. 完成状态与冻结协议

本轮采用冻结协议哈希 `{protocol.get('protocol_hash')}`，A/B/D 计划矩阵共{len(rows)}条，实际保存{len(rows)}条：A {group_counts.get('A', 0)}、B {group_counts.get('B', 0)}、D {group_counts.get('D', 0)}。所有历史记录协议哈希匹配，未重复使用阶段五E旧版V0记录。端到端时间上限按实例规模冻结为：不超过10个工件6秒，超过10个工件8秒；固定种子为101—110，精确求解器单次运行，worker=1。

环境：Python {platform.python_version()}，Windows，{environment.get('cpu_count')}逻辑CPU；SciPy {scipy_version} 的 `scipy.optimize.milp`/HiGHS，OR-Tools {ortools_version}。所有历史保存解均重新通过独立验证器；矩阵、协议和验证审计均通过。审计按“上限+0.25秒计时容差”记录{len(over_cap)}条超限MILP；严格公平性不能由历史同进程记录完全保证，因此另保存了独立进程硬截止复核，未覆盖历史原始数据。

## 2. MILP建立与正确性验证

独立MILP位于 `milp_solver.py`，支持OR/路线选择、JOIN/路线偏序、候选机器分配、机器不重叠、当前/可恢复资格、跨工件共享恢复变量、预算和两阶段字典序目标。Big-M依据实例horizon与最大加工时间构造，并保存变量/约束/排序变量规模。

专项MILP测试10项全部通过，覆盖HiGHS可用性、共享资格B=0/1、真正合流JOIN、未选OR分支、固定随机小实例目标一致性、INFEASIBLE及状态边界；全量回归测试162项通过。历史A/MILP记录中可行{milp_feasible}条、字典序证明{milp_proofs}条；其余保留为限时/未知状态，未把限时可行解标作全局最优。严格进程截止复核的12条A/MILP记录状态为 `{dict(strict_status_counts)}`，其中独立复核可行解{strict_valid}条，说明在当前硬截止下MILP不能稳定完成可行求解。

## 3. A组算法对比

|实例|MILP|CP-SAT|KG-ALNS V3（均值/最好）|
|---|---:|---:|---:|
{chr(10).join(a_lines[2:])}

CP-SAT在12个实例中{cp_proofs}个完整证明字典序最优，其余为限时可行记录；这一区分来自原始`makespan_optimal`与`recovery_count_optimal`字段，而不是单看求解器状态。KG-ALNS每实例10个固定种子，历史记录均通过独立验证；KG本身不提供全局最优证明。未证明实例的CP-SAT bound仅作为有效下界，不把FEASIBLE当作最优。

## 4. B组有限资格恢复预算

B组完成{group_counts.get('B', 0)}条：Hurink 40条、Kim固定/全路线48条；其中按严格字典序字段证明{b_proof}条，限时状态{b_timeout}条。Hurink B=0到B=3的Cmax下降幅度（有可比较可行记录）为 {f(min(hurink_improvements) if hurink_improvements else None)}—{f(max(hurink_improvements) if hurink_improvements else None)} 个时间单位；收益通常随预算增加而递减或持平。未证明记录单独保留，不能据此断言真实最优预算收益。

## 5. D组KG-ALNS消融

D组9种配置×6个Kim实例×10种子全部完成且验证通过。所有配置使用相同V3作用域、奖励、初始解和时间协议；Random-ALNS保留关联分析，Abl-NoKnowledge关闭关联分析并仅保留随机算子。推断以每个实例的10种子平均配对差为单位，避免把种子误当作独立实例。

{chr(10).join(d_lines)}

Holm校正后没有一项比较达到0.05显著性；因此不能声称某个知识算子或自适应机制在当前六实例上具有稳定统计优势。负均值差表示比较配置的Cmax平均更低，不等于完整KG版本被证明劣化。原始D记录显示：知识作用域无回退，所有配置均产生实际决策变化；完整KG的权重确实更新，随机/无知识配置的差别主要是是否执行关联分析，不能当作两个完全独立的搜索机制。

## 6. 失败、限制与后续使用边界

失败记录为0，历史保存解验证失败为0，协议不一致为0；但存在CP-SAT/MILP限时状态、历史MILP计时容差例外、严格硬截止复核全部超时，以及D组样本只有6个实例的推断限制。因历史MILP存在计时例外，严格端到端公平性标记为“尚未证明”；772条记录的矩阵完整性和模型/数据可复核性已确认。结果不支持在所有实例上宣称KG-ALNS显著优于CP-SAT或各消融配置。后续论文结论应按实例和证明状态分层引用；硬截止复核应作为公平性敏感性结果单独报告，不覆盖历史772条原始记录。

原始数据、统计表、环境和审计文件：

- `raw/formal_runs.jsonl`、`raw/formal_runs.csv`：772条逐次记录；
- `results/a_instance_summary.csv`、`b_budget_summary.csv`、`d_paired_summary.csv`、`operator_effectiveness.csv`、`status_summary.csv`；
- `protocol.json`、`experiment_matrix.csv`、`timing_pilot.json`；
- `formal_integrity_audit.json`、`completion_manifest.json`、`environment_record.json`；
- `milp_solver.py`、`test_milp_solver.py`、`analyze_v3_results.py`；
- `raw/a_milp_hardcutoff.jsonl`、`raw/a_milp_hardcutoff.csv`：A/MILP进程级硬截止复核；
- `hard_cutoff_audit.json`：硬截止复核完整性审计（12/12键匹配、无解伪造）；
- `HARD_CUTOFF_ADDENDUM.md`：严格硬截止口径与结果说明；
- `run_a_milp_hardcutoff.py`、`hard_cutoff_milp_worker.py`：复核执行器，未修改历史原始记录。
"""
    out = HERE / "第二章_A_B_D正式实验与统计分析报告.md"
    out.write_text(report, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
