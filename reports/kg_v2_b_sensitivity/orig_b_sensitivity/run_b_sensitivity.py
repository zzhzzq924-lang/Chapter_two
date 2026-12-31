"""Resumable B-sensitivity experiment runner for KG-ALNS (Full) on Z8 and Z9.

Reuses frozen B=1 Full records from work/zenodo_ipps_case/nine_cases/formal_b2_B1.jsonl
(read-only) and runs B in {0, 2, 3, 4} for seeds 101, 102, 103 with 180s budget.
All outputs are written under work/kg_v2_b_sensitivity/ so tracked repo files stay untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "work/zenodo_ipps_case/stage2"
DATA = ROOT / "work/zenodo_ipps_case/nine_cases"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STAGE))

from j_rqs.kg_alns import run_kg_alns
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_hash
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from run_baseline_comparison import load_case
from run_nine_formal import cfg as full_cfg

SCENARIOS = ("Z8", "Z9")
SEEDS = (101, 102, 103)
BUDGETS = (0, 1, 2, 3, 4)
TIME_LIMIT_S = 180


def ms_to_s(value_ms: float | int) -> float:
    return float(value_ms) / 1000.0


def format_quals(sol) -> str:
    quals = sorted(getattr(sol, "recovered", []))
    return ";".join(f"M{m}:{c}" for c, m in quals) if quals else "NONE"


def dump_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_solution(inst, sol, expected_cmax=None, expected_nrec=None) -> tuple[int, int]:
    issues = validate_recovery_solution(inst, sol)
    metrics = recompute_recovery_metrics(inst, sol)
    if issues:
        raise ValueError(f"Validation failed: {issues}")
    if expected_cmax is not None and metrics[0] != expected_cmax:
        raise ValueError(f"Cmax mismatch: expected {expected_cmax}, got {metrics[0]}")
    if expected_nrec is not None and metrics[1] != expected_nrec:
        raise ValueError(f"Nrec mismatch: expected {expected_nrec}, got {metrics[1]}")
    if metrics[1] > inst.recovery_limit:
        raise ValueError(f"Nrec {metrics[1]} exceeds recovery_limit {inst.recovery_limit}")
    return int(metrics[0]), int(metrics[1])


def load_frozen_b1_records(scenarios=SCENARIOS, seeds=SEEDS) -> dict[tuple[str, int, int], dict]:
    hist_path = DATA / "formal_b2_B1.jsonl"
    records = {}
    for row in read_jsonl(hist_path):
        sc, seed, budget = row["scenario"], int(row["seed"]), int(row["budget"])
        if sc not in scenarios or seed not in seeds or budget != 1:
            continue
        inst, _, initial = load_case(sc)
        inst = replace(inst, recovery_limit=1)
        sol = solution_from_dict(row.get("final_solution") or row["solution"])
        cmax_ms, nrec = verify_solution(inst, sol, row["final_cmax"], row["final_recovery_count"])
        init_cmax_ms, init_nrec = verify_solution(inst, initial)
        records[(sc, 1, seed)] = {
            "run_id": f"{sc}|B1|seed{seed}|Full|180s",
            "scenario": sc,
            "budget": 1,
            "seed": seed,
            "seconds": int(row.get("seconds", row.get("time_limit_s", 180))),
            "source": "frozen_formal_b2_B1.jsonl",
            "status": row["status"],
            "initial_cmax_ms": init_cmax_ms,
            "initial_recovery_count": init_nrec,
            "final_cmax_ms": cmax_ms,
            "final_cmax_s": round(ms_to_s(cmax_ms), 4),
            "final_recovery_count": nrec,
            "recovered_quals": format_quals(sol),
            "elapsed_s": round(float(row["elapsed_s"]), 4),
            "validation_ok": True,
        }
    return records


def run_experiments(
    scenarios=SCENARIOS,
    budgets=(0, 2, 3, 4),
    seeds=SEEDS,
    seconds: float = TIME_LIMIT_S,
    output_dir: Path = OUT,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / "runs.jsonl"
    sol_dir = output_dir / "solutions"
    trace_dir = output_dir / "traces"
    sol_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)

    done_keys = set()
    for row in read_jsonl(runs_path):
        if row.get("validation_ok") and row.get("status") == "COMPLETED":
            done_keys.add((row["scenario"], int(row["budget"]), int(row["seed"])))

    tasks = [(sc, b, s) for sc in scenarios for b in budgets for s in seeds if (sc, b, s) not in done_keys]
    total = len(scenarios) * len(budgets) * len(seeds)
    print(f"[B-Sensitivity] Total new tasks={total}, already done={total - len(tasks)}, remaining={len(tasks)}", flush=True)

    for idx, (sc, budget, seed) in enumerate(tasks, start=1):
        inst_raw, graph, initial = load_case(sc)
        inst = replace(inst_raw, recovery_limit=budget)
        init_cmax_ms, init_nrec = verify_solution(inst, initial)
        cfg = full_cfg(seed, seconds, enabled=True)

        t0 = time.perf_counter()
        result = run_kg_alns(inst, cfg, initial_solution=initial, graph=graph)
        elapsed = time.perf_counter() - t0
        final = result.best_solution
        if final is None:
            raise RuntimeError(f"No solution returned for {sc} B={budget} seed={seed}")
        cmax_ms, nrec = verify_solution(inst, final)

        tag = f"{sc}_B{budget}_seed{seed}"
        dump_json(sol_dir / f"{tag}.json", {
            "scenario": sc,
            "budget": budget,
            "seed": seed,
            "seconds": seconds,
            "instance_id": inst.instance_id,
            "instance_hash": instance_hash(inst),
            "final_cmax_ms": cmax_ms,
            "final_recovery_count": nrec,
            "recovered_quals": format_quals(final),
            "solution": solution_to_dict(final),
        })
        dump_json(trace_dir / f"{tag}.json", {
            "scenario": sc,
            "budget": budget,
            "seed": seed,
            "config": asdict(cfg),
            "operator_stats": getattr(result, "operator_stats", {}),
            "trace": list(getattr(result, "trace", [])),
        })

        row = {
            "run_id": f"{sc}|B{budget}|seed{seed}|Full|{int(seconds)}s",
            "scenario": sc,
            "budget": budget,
            "seed": seed,
            "seconds": seconds,
            "source": "new_b_sensitivity_run",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "instance_id": inst.instance_id,
            "instance_hash": instance_hash(inst),
            "status": getattr(result, "status", None),
            "initial_cmax_ms": init_cmax_ms,
            "initial_recovery_count": init_nrec,
            "final_cmax_ms": cmax_ms,
            "final_cmax_s": round(ms_to_s(cmax_ms), 4),
            "final_recovery_count": nrec,
            "recovered_quals": format_quals(final),
            "elapsed_s": round(elapsed, 4),
            "validation_ok": True,
        }
        with runs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        print(
            f"[{idx}/{len(tasks)}] {sc} B={budget} seed={seed} -> "
            f"Cmax={row['final_cmax_s']:.2f}s, Nrec={nrec}/{budget} ({row['recovered_quals']}), "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )


def summarize(output_dir: Path = OUT) -> None:
    frozen_b1 = load_frozen_b1_records()
    new_rows = {}
    for row in read_jsonl(output_dir / "runs.jsonl"):
        if row.get("validation_ok") and row.get("status") == "COMPLETED":
            key = (row["scenario"], int(row["budget"]), int(row["seed"]))
            new_rows[key] = row

    all_records = []
    for sc in SCENARIOS:
        for b in BUDGETS:
            for s in SEEDS:
                key = (sc, b, s)
                rec = frozen_b1.get(key) if b == 1 else new_rows.get(key)
                if rec is not None:
                    all_records.append(rec)

    csv_fields = [
        "scenario", "budget", "seed", "final_cmax_s", "final_recovery_count",
        "recovered_quals", "initial_cmax_ms", "final_cmax_ms", "elapsed_s", "source",
    ]
    with (output_dir / "01_all_records.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_records)

    summary_rows = []
    for sc in SCENARIOS:
        b0_mean = None
        prev_mean = None
        for b in BUDGETS:
            group = [r for r in all_records if r["scenario"] == sc and int(r["budget"]) == b]
            if not group:
                continue
            cmaxs = [float(r["final_cmax_s"]) for r in group]
            nrecs = [int(r["final_recovery_count"]) for r in group]
            mean_c = statistics.mean(cmaxs)
            std_c = statistics.stdev(cmaxs) if len(cmaxs) > 1 else 0.0
            mean_n = statistics.mean(nrecs)
            if b == 0:
                b0_mean = mean_c
            improv_vs_b0 = ((b0_mean - mean_c) / b0_mean * 100.0) if (b0_mean and b0_mean > 0) else 0.0
            delta_prev = (prev_mean - mean_c) if prev_mean is not None else 0.0
            marg_pct = ((prev_mean - mean_c) / prev_mean * 100.0) if (prev_mean and prev_mean > 0) else 0.0
            util_pct = (mean_n / b * 100.0) if b > 0 else 0.0
            top_quals = Counter(r["recovered_quals"] for r in group).most_common(1)[0][0]
            summary_rows.append({
                "scenario": sc,
                "budget": b,
                "n_seeds": len(group),
                "cmax_mean_s": round(mean_c, 2),
                "cmax_std_s": round(std_c, 2),
                "cmax_min_s": round(min(cmaxs), 2),
                "cmax_max_s": round(max(cmaxs), 2),
                "nrec_mean": round(mean_n, 2),
                "budget_util_pct": round(util_pct, 1),
                "improv_vs_B0_pct": round(improv_vs_b0, 2),
                "marginal_gain_s": round(delta_prev, 2),
                "marginal_gain_pct": round(marg_pct, 2),
                "most_common_quals": top_quals,
            })
            prev_mean = mean_c

    if summary_rows:
        with (output_dir / "02_b_sensitivity_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    lines = [
        "# 资格恢复额度 B 参数敏感性实验报告（Z8、Z9，seed 101–103）",
        "",
        f"- 算法：完整 `KG-ALNS (Full)`，7 算子，搜索预算 {TIME_LIMIT_S}s，单次局部修复 2s，workers=1。",
        "- 初始解：冻结 `Deterministic-ECT-Initial`（`recovered=[]`，对所有 $B \\in \\{0,1,2,3,4\\}$ 均合法）。",
        "- $B=1$ 直接只读复用冻结历史结果 `formal_b2_B1.jsonl` 中对应 seed 101–103 的记录；$B=0,2,3,4$ 为本次独立串行运行。",
        "",
        "## 汇总结果",
        "",
        "| 实例 | 额度 B | 种子数 | 平均 $C_{\\max}$ ± 标准差 (s) | 最小 / 最大 (s) | 平均恢复数 $N_{\\text{rec}}$ | 额度利用率 | 相对 $B=0$ 改善 | 边际改善 (相对 $B-1$) | 主要恢复资格组合 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary_rows:
        marg = "—" if r["budget"] == 0 else f"{r['marginal_gain_s']:+.2f}s ({r['marginal_gain_pct']:+.2f}%)"
        imp0 = "—" if r["budget"] == 0 else f"{r['improv_vs_B0_pct']:+.2f}%"
        util = "—" if r["budget"] == 0 else f"{r['budget_util_pct']:.1f}%"
        lines.append(
            f"| {r['scenario']} | {r['budget']} | {r['n_seeds']} | "
            f"{r['cmax_mean_s']:.2f} ± {r['cmax_std_s']:.2f} | "
            f"{r['cmax_min_s']:.2f} / {r['cmax_max_s']:.2f} | "
            f"{r['nrec_mean']:.2f} | {util} | {imp0} | {marg} | `{r['most_common_quals']}` |"
        )
    (output_dir / "03_b_sensitivity_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[B-Sensitivity] Summary written to {output_dir / '03_b_sensitivity_report.md'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("smoke", "run", "summarize"))
    ap.add_argument("--seconds", type=float, default=TIME_LIMIT_S)
    args = ap.parse_args()
    if args.cmd == "smoke":
        smoke_dir = OUT / "_smoke"
        run_experiments(scenarios=("Z8",), budgets=(0, 2), seeds=(101,), seconds=4.0, output_dir=smoke_dir)
        print("[Smoke] Passed! Cleaning up smoke test directory...", flush=True)
    elif args.cmd == "run":
        run_experiments(seconds=args.seconds)
        summarize()
    elif args.cmd == "summarize":
        summarize()


if __name__ == "__main__":
    main()
