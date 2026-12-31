"""Formal 3x3 large-scale Zenodo batch experiment (20, 25, 30 jobs; B=1; 3 seeds 101-103).

Constructs 9 strictly symmetric batch scenarios from the 5 real Zenodo part types
(3 scales: 20/25/30 jobs x 3 mirror-symmetric order structures: Balanced, Front-heavy, Back-heavy),
with (M5, DRILLING) recoverable (5 recoverable qualifications, B=1 = 20% tight budget).

Runs all 7 algorithms in one unified, same-batch, resumable pipeline:
  CDR2, CDR3, CDR4 (deterministic), GA, ALNS-Base, KG-ALNS-No Joint, KG-ALNS (seeds 101-103, 180s).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZENODO = ROOT / "work/zenodo_ipps_case"
STAGE = ZENODO / "stage2"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STAGE))

from construct_initial import construct_initial
from j_rqs.cdr_scheduler import construct_cdr
from j_rqs.ga_scheduler import GAConfig, run_ga
from j_rqs.kg_alns import run_kg_alns
from j_rqs.kg_v2_ablation import base_config
from j_rqs.phase5_experiments import solution_to_dict
from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_model import RecoveryInstance, RecoveryJob
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from run_baseline_comparison import kgcfg
from run_nine_formal import cfg as full_cfg

# 3 scales (20, 25, 30 jobs) x 3 symmetric order structures (Balanced, Front-heavy, Back-heavy)
SCENARIO_CONFIG = {
    "Z1": ([4, 4, 4, 4, 4], "20件-均衡型"),
    "Z2": ([6, 6, 4, 2, 2], "20件-前重型"),
    "Z3": ([2, 2, 4, 6, 6], "20件-后重型"),
    "Z4": ([5, 5, 5, 5, 5], "25件-均衡型"),
    "Z5": ([8, 7, 5, 3, 2], "25件-前重型"),
    "Z6": ([2, 3, 5, 7, 8], "25件-后重型"),
    "Z7": ([6, 6, 6, 6, 6], "30件-均衡型"),
    "Z8": ([8, 8, 6, 4, 4], "30件-前重型"),
    "Z9": ([4, 4, 6, 8, 8], "30件-后重型"),
}
SCENARIOS = tuple(SCENARIO_CONFIG.keys())
SEEDS = (101, 102, 103)
DET_ALGS = ("CDR2", "CDR3", "CDR4")
STOCH_ALGS = ("GA", "ALNS-Base", "KG-ALNS-No Joint", "KG-ALNS")
BUDGET = 1
TIME_LIMIT_S = 180.0


def format_quals(sol) -> str:
    quals = sorted(getattr(sol, "recovered", []))
    return ";".join(f"M{m}:{c}" for c, m in quals) if quals else "NONE"


def task_key(sc: str, alg: str, seed: int) -> str:
    safe_alg = alg.replace(" ", "_").replace("-", "_")
    return f"{sc}_B{BUDGET}_{safe_alg}_seed{seed}"


def dump_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def build_scenario(sc: str, budget: int = BUDGET):
    counts, desc = SCENARIO_CONFIG[sc]
    src = load_instance(ZENODO / "data" / "case_instance.json").instance
    jobs = []
    jid = 0
    for source_id, count in enumerate(counts, 1):
        for _ in range(count):
            jid += 1
            jobs.append(RecoveryJob(jid, src.job(source_id).routes))
    new_rec = dict(src.capability.recoverable)
    new_rec["DRILLING"] = frozenset(set(new_rec.get("DRILLING", frozenset())) | {5})
    new_cap = replace(src.capability, recoverable=new_rec)
    inst = RecoveryInstance(
        f"ZENODO_L9_{sc}_{jid}JOB_B{budget}",
        tuple(jobs),
        src.machines,
        src.categories,
        new_cap,
        budget,
        notes=f"{sc} ({desc}), counts={counts}, M5:DRILLING recoverable, B={budget}",
    )
    graph = ProcessKnowledgeGraph.from_recovery_instance(inst)
    initial = construct_initial(inst)
    issues = validate_recovery_solution(inst, initial)
    if issues:
        raise ValueError(f"Initial solution invalid for {sc}: {issues}")
    return inst, graph, initial


def execute_single(args: tuple[str, str, int, float, str]) -> dict:
    sc, alg, seed, seconds, out_dir_str = args
    out_dir = Path(out_dir_str)
    inst, graph, initial = build_scenario(sc, budget=BUDGET)
    init_cmax_ms, init_nrec, _ = recompute_recovery_metrics(inst, initial)

    t0 = time.perf_counter()
    operator_stats = None
    iterations = None
    if alg in DET_ALGS:
        res = construct_cdr(inst, alg)
        final = res.solution
        status = res.status
        elapsed = res.elapsed_s
    elif alg == "GA":
        ga_cfg = GAConfig(
            time_limit_s=seconds,
            population_size=40,
            elite_count=2,
            tournament_size=3,
            crossover_probability=0.80,
            route_mutation_probability=0.12,
            machine_mutation_probability=0.12,
            priority_mutation_probability=0.15,
            qualification_mutation_probability=0.10,
            seed=seed,
        )
        res = run_ga(inst, initial, ga_cfg)
        final = res["solution"]
        status = res["status"]
        elapsed = res["elapsed_s"]
    elif alg == "ALNS-Base":
        res = run_kg_alns(inst, base_config(seed, seconds), initial_solution=initial, graph=graph)
        final = res.best_solution
        status = res.status
        elapsed = time.perf_counter() - t0
        operator_stats = getattr(res, "operator_stats", None)
        iterations = getattr(res, "iterations", None)
    elif alg == "KG-ALNS-No Joint":
        res = run_kg_alns(inst, kgcfg(seed, seconds), initial_solution=initial, graph=graph)
        final = res.best_solution
        status = res.status
        elapsed = time.perf_counter() - t0
        operator_stats = getattr(res, "operator_stats", None)
        iterations = getattr(res, "iterations", None)
    elif alg == "KG-ALNS":
        res = run_kg_alns(inst, full_cfg(seed, seconds, enabled=True), initial_solution=initial, graph=graph)
        final = res.best_solution
        status = res.status
        elapsed = time.perf_counter() - t0
        operator_stats = getattr(res, "operator_stats", None)
        iterations = getattr(res, "iterations", None)
    else:
        raise ValueError(f"Unknown alg: {alg}")

    if final is None:
        raise RuntimeError(f"No solution for {sc} {alg} seed={seed}")
    issues = validate_recovery_solution(inst, final)
    if issues:
        raise ValueError(f"Validation failed for {sc} {alg} seed={seed}: {issues}")
    cmax_ms, nrec, _ = recompute_recovery_metrics(inst, final)
    if nrec > BUDGET:
        raise ValueError(f"Nrec {nrec} > B={BUDGET}")

    k = task_key(sc, alg, seed)
    counts, desc = SCENARIO_CONFIG[sc]
    dump_json_atomic(out_dir / "solutions" / f"{k}.json", {
        "scenario": sc,
        "desc": desc,
        "counts": counts,
        "jobs": sum(counts),
        "budget": BUDGET,
        "algorithm": alg,
        "seed": seed,
        "final_cmax_ms": int(cmax_ms),
        "final_recovery_count": int(nrec),
        "recovered_quals": format_quals(final),
        "solution": solution_to_dict(final),
    })

    rec = {
        "key": k,
        "scenario": sc,
        "desc": desc,
        "counts": counts,
        "jobs": sum(counts),
        "budget": BUDGET,
        "algorithm": alg,
        "seed": seed,
        "seconds": seconds,
        "instance_id": inst.instance_id,
        "instance_hash": instance_hash(inst),
        "initial_cmax_ms": int(init_cmax_ms),
        "initial_cmax_s": round(init_cmax_ms / 1000.0, 4),
        "final_cmax_ms": int(cmax_ms),
        "final_cmax_s": round(cmax_ms / 1000.0, 4),
        "final_recovery_count": int(nrec),
        "recovered_quals": format_quals(final),
        "elapsed_s": round(float(elapsed), 4),
        "iterations": iterations,
        "status": status,
        "validation_ok": True,
        "operator_stats": operator_stats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    dump_json_atomic(out_dir / "records" / f"{k}.json", rec)
    return rec


def load_records(out_dir: Path) -> list[dict]:
    rdir = out_dir / "records"
    if not rdir.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(rdir.glob("*.json"))]


def summarize(out_dir: Path) -> None:
    rows = [r for r in load_records(out_dir) if r.get("validation_ok")]
    by_key = {(r["scenario"], r["algorithm"], int(r["seed"])): r for r in rows}

    # Compact JSONL of all 135 records
    (out_dir / "00_all_135_records.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    all_algs = DET_ALGS + STOCH_ALGS
    main_rows = []
    alg_means = {a: [] for a in all_algs}
    for sc in SCENARIOS:
        counts, desc = SCENARIO_CONFIG[sc]
        row = {"实例": sc, "规模结构": desc, "批量": str(counts)}
        for alg in all_algs:
            seeds = (0,) if alg in DET_ALGS else SEEDS
            vals = [by_key[(sc, alg, s)] for s in seeds if (sc, alg, s) in by_key]
            if not vals:
                row[f"{alg}_Cmax"] = ""
                row[f"{alg}_Std"] = ""
                continue
            cs = [v["final_cmax_s"] for v in vals]
            mc = statistics.mean(cs)
            sd = statistics.stdev(cs) if len(cs) > 1 else 0.0
            alg_means[alg].append(mc)
            row[f"{alg}_Cmax"] = round(mc, 2)
            row[f"{alg}_Std"] = round(sd, 2)
        main_rows.append(row)
    avg_row = {"实例": "平均", "规模结构": "—", "批量": "—"}
    for alg in all_algs:
        if alg_means[alg]:
            avg_row[f"{alg}_Cmax"] = round(statistics.mean(alg_means[alg]), 2)
            avg_row[f"{alg}_Std"] = "—"
    main_rows.append(avg_row)
    with (out_dir / "01_main_comparison_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        w.writerows(main_rows)

    ab_rows = []
    wtl_bf, wtl_bn, wtl_nf = [0, 0, 0], [0, 0, 0], [0, 0, 0]
    for sc in SCENARIOS:
        rb = [by_key[(sc, "ALNS-Base", s)] for s in SEEDS if (sc, "ALNS-Base", s) in by_key]
        rn = [by_key[(sc, "KG-ALNS-No Joint", s)] for s in SEEDS if (sc, "KG-ALNS-No Joint", s) in by_key]
        rf = [by_key[(sc, "KG-ALNS", s)] for s in SEEDS if (sc, "KG-ALNS", s) in by_key]
        if not (rb and rn and rf):
            continue
        mb, sb = statistics.mean([x["final_cmax_s"] for x in rb]), statistics.stdev([x["final_cmax_s"] for x in rb])
        mn, sn = statistics.mean([x["final_cmax_s"] for x in rn]), statistics.stdev([x["final_cmax_s"] for x in rn])
        mf, sf = statistics.mean([x["final_cmax_s"] for x in rf]), statistics.stdev([x["final_cmax_s"] for x in rf])
        for s in SEEDS:
            if (sc, "ALNS-Base", s) in by_key and (sc, "KG-ALNS", s) in by_key:
                a = (by_key[(sc, "ALNS-Base", s)]["final_cmax_ms"], by_key[(sc, "ALNS-Base", s)]["final_recovery_count"])
                b = (by_key[(sc, "KG-ALNS", s)]["final_cmax_ms"], by_key[(sc, "KG-ALNS", s)]["final_recovery_count"])
                wtl_bf[0 if b < a else (1 if b == a else 2)] += 1
            if (sc, "ALNS-Base", s) in by_key and (sc, "KG-ALNS-No Joint", s) in by_key:
                a = (by_key[(sc, "ALNS-Base", s)]["final_cmax_ms"], by_key[(sc, "ALNS-Base", s)]["final_recovery_count"])
                b = (by_key[(sc, "KG-ALNS-No Joint", s)]["final_cmax_ms"], by_key[(sc, "KG-ALNS-No Joint", s)]["final_recovery_count"])
                wtl_bn[0 if b < a else (1 if b == a else 2)] += 1
            if (sc, "KG-ALNS-No Joint", s) in by_key and (sc, "KG-ALNS", s) in by_key:
                a = (by_key[(sc, "KG-ALNS-No Joint", s)]["final_cmax_ms"], by_key[(sc, "KG-ALNS-No Joint", s)]["final_recovery_count"])
                b = (by_key[(sc, "KG-ALNS", s)]["final_cmax_ms"], by_key[(sc, "KG-ALNS", s)]["final_recovery_count"])
                wtl_nf[0 if b < a else (1 if b == a else 2)] += 1
        ab_rows.append({
            "实例": sc,
            "规模结构": SCENARIO_CONFIG[sc][1],
            "ALNS-Base_mean": round(mb, 2),
            "ALNS-Base_std": round(sb, 2),
            "NoJoint_mean": round(mn, 2),
            "NoJoint_std": round(sn, 2),
            "Full_mean": round(mf, 2),
            "Full_std": round(sf, 2),
            "常规关联改善率_%": round((mb - mn) / mb * 100.0, 2),
            "联合算子改善率_%": round((mn - mf) / mn * 100.0, 2),
            "整体知识引导改善率_%": round((mb - mf) / mb * 100.0, 2),
        })
    if ab_rows:
        mb_all = statistics.mean([r["ALNS-Base_mean"] for r in ab_rows])
        mn_all = statistics.mean([r["NoJoint_mean"] for r in ab_rows])
        mf_all = statistics.mean([r["Full_mean"] for r in ab_rows])
        ab_rows.append({
            "实例": "平均",
            "规模结构": "—",
            "ALNS-Base_mean": round(mb_all, 2),
            "ALNS-Base_std": "—",
            "NoJoint_mean": round(mn_all, 2),
            "NoJoint_std": "—",
            "Full_mean": round(mf_all, 2),
            "Full_std": "—",
            "常规关联改善率_%": round((mb_all - mn_all) / mb_all * 100.0, 2),
            "联合算子改善率_%": round((mn_all - mf_all) / mn_all * 100.0, 2),
            "整体知识引导改善率_%": round((mb_all - mf_all) / mb_all * 100.0, 2),
        })
        with (out_dir / "02_three_level_ablation.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
            w.writeheader()
            w.writerows(ab_rows)

    md = [
        "# 第二章 3×3 中大规模批次实例正式实验报告（20–30 工件，B=1，3 种子 101–103）",
        "",
        f"- 有效记录总数：{len(rows)} / 135 条（全部经 `validate_recovery_solution` 与 `recompute_recovery_metrics` 独立校验）",
        "- 实例设计：基于 Zenodo 真实 5 种零件工艺数据，按 3 档规模（20、25、30 工件）× 3 种对称订单结构（均衡型、前重型、后重型）构建 Z1—Z9；`(M5, DRILLING)` 纳入可恢复资格（总可恢复资格 = 5），紧约束 $B=1$（20%）。",
        "- 公平对照：所有随机算法共用相同 `Deterministic-ECT-Initial` 初始解、180 s 搜索预算、3 种子 `101–103`、`workers=1`。",
        "",
        "## 一、算法对比与知识引导消融主表（B=1，单位：s）",
        "",
        "| 实例 | 规模结构 | CDR2 | CDR3 | CDR4 | GA | ALNS-Base | No Joint | **KG-ALNS** |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in main_rows:
        md.append(
            f"| {r['实例']} | {r['规模结构']} | {r.get('CDR2_Cmax','')} | {r.get('CDR3_Cmax','')} | {r.get('CDR4_Cmax','')} | "
            f"{r.get('GA_Cmax','')} | {r.get('ALNS-Base_Cmax','')} | {r.get('KG-ALNS-No Joint_Cmax','')} | **{r.get('KG-ALNS_Cmax','')}** |"
        )
    md += [
        "",
        "## 二、三级消融详细统计（均值 ± 标准差）",
        "",
        f"- 27 组逐种子配对胜/平/负：Full vs Base = **{wtl_bf[0]}/{wtl_bf[1]}/{wtl_bf[2]}**；NoJoint vs Base = {wtl_bn[0]}/{wtl_bn[1]}/{wtl_bn[2]}；Full vs NoJoint = **{wtl_nf[0]}/{wtl_nf[1]}/{wtl_nf[2]}**",
        "",
        "| 实例 | 规模结构 | ALNS-Base (s) | No Joint (s) | **KG-ALNS (s)** | 常规关联改善率 | 联合算子改善率 | **整体知识引导改善率** |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ab_rows:
        if r["实例"] == "平均":
            md.append(
                f"| **平均** | — | **{r['ALNS-Base_mean']:.2f}** | **{r['NoJoint_mean']:.2f}** | **{r['Full_mean']:.2f}** | "
                f"**{r['常规关联改善率_%']:+.2f}%** | **{r['联合算子改善率_%']:+.2f}%** | **{r['整体知识引导改善率_%']:+.2f}%** |"
            )
        else:
            md.append(
                f"| {r['实例']} | {r['规模结构']} | {r['ALNS-Base_mean']:.2f} ± {r['ALNS-Base_std']:.2f} | "
                f"{r['NoJoint_mean']:.2f} ± {r['NoJoint_std']:.2f} | **{r['Full_mean']:.2f} ± {r['Full_std']:.2f}** | "
                f"{r['常规关联改善率_%']:+.2f}% | {r['联合算子改善率_%']:+.2f}% | **{r['整体知识引导改善率_%']:+.2f}%** |"
            )
    (out_dir / "03_large9_formal_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Large9] Report updated: {out_dir / '03_large9_formal_report.md'} ({len(rows)} validated records)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("verify", "run", "summarize"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.cmd == "verify":
        for sc in SCENARIOS:
            inst, _, init = build_scenario(sc)
            cmax_ms, nrec, _ = recompute_recovery_metrics(inst, init)
            print(f"[Verify] {sc} ({SCENARIO_CONFIG[sc][1]}, {SCENARIO_CONFIG[sc][0]}): init_Cmax={cmax_ms/1000:.2f}s, Nrec={nrec}, OK")
        return
    if args.cmd == "summarize":
        summarize(OUT)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    all_tasks = []
    for sc in SCENARIOS:
        for alg in DET_ALGS:
            all_tasks.append((sc, alg, 0, TIME_LIMIT_S))
    for sc in SCENARIOS:
        for s in SEEDS:
            for alg in STOCH_ALGS:
                all_tasks.append((sc, alg, s, TIME_LIMIT_S))

    done = {r["key"] for r in load_records(OUT) if r.get("validation_ok")}
    pending = [(sc, alg, s, sec, str(OUT)) for (sc, alg, s, sec) in all_tasks if task_key(sc, alg, s) not in done]
    print(f"[Large9] Total={len(all_tasks)}, done={len(all_tasks)-len(pending)}, remaining={len(pending)}, workers={args.workers}", flush=True)
    if pending:
        t0 = time.perf_counter()
        completed = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(execute_single, t) for t in pending]
            for fut in as_completed(futs):
                rec = fut.result()
                completed += 1
                mins = (time.perf_counter() - t0) / 60.0
                print(
                    f"[{completed}/{len(pending)} | {mins:.1f}m] {rec['scenario']} ({rec['jobs']}J) "
                    f"{rec['algorithm']:16s} seed={rec['seed']} -> Cmax={rec['final_cmax_s']:.2f}s, "
                    f"Nrec={rec['final_recovery_count']}/1 ({rec['recovered_quals']}), t={rec['elapsed_s']:.1f}s",
                    flush=True,
                )
    summarize(OUT)


if __name__ == "__main__":
    main()
