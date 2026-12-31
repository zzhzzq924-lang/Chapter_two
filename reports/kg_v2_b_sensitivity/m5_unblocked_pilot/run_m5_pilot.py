"""Pilot test: unblock (M5, DRILLING) as recoverable on Z8 & Z9.

Compares ALNS-Base vs KG-ALNS (Full) at B=1 and B=2 for seed=101 (180s each).
Original instance JSON files are never modified; graphs are rebuilt in-memory
from the modified RecoveryInstance.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "work/zenodo_ipps_case/stage2"
OUT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STAGE))

from j_rqs.kg_alns import run_kg_alns
from j_rqs.kg_v2_ablation import base_config
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from run_baseline_comparison import load_case
from run_nine_formal import cfg as full_cfg

SCENARIOS = ("Z8", "Z9")
BUDGETS = (1, 2, 3, 4)
SEED = 101
TIME_LIMIT_S = 180


def format_quals(sol) -> str:
    quals = sorted(getattr(sol, "recovered", []))
    return ";".join(f"M{m}:{c}" for c, m in quals) if quals else "NONE"


def unblock_m5_drilling(inst, budget: int):
    new_rec = dict(inst.capability.recoverable)
    new_rec["DRILLING"] = frozenset(set(new_rec.get("DRILLING", frozenset())) | {5})
    new_cap = replace(inst.capability, recoverable=new_rec)
    return replace(inst, capability=new_cap, recovery_limit=budget)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs_path = OUT / "pilot_runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("validation_ok"):
                    done.add((r["scenario"], int(r["budget"]), r["algorithm"], int(r["seed"])))

    tasks = [
        (sc, b, alg, SEED)
        for sc in SCENARIOS
        for b in BUDGETS
        for alg in ("ALNS-Base", "KG-ALNS")
        if (sc, b, alg, SEED) not in done
    ]
    total = len(SCENARIOS) * len(BUDGETS) * 2
    print(f"[M5-Pilot] Remaining tasks={len(tasks)}/{total}", flush=True)

    for idx, (sc, budget, alg, seed) in enumerate(tasks, start=1):
        inst_raw, _, initial = load_case(sc)
        inst = unblock_m5_drilling(inst_raw, budget)
        graph = ProcessKnowledgeGraph.from_recovery_instance(inst)

        # Verify initial solution is still valid
        init_issues = validate_recovery_solution(inst, initial)
        if init_issues:
            raise ValueError(f"Initial solution invalid: {init_issues}")
        init_cmax_ms, init_nrec, _ = recompute_recovery_metrics(inst, initial)

        cfg = base_config(seed, TIME_LIMIT_S) if alg == "ALNS-Base" else full_cfg(seed, TIME_LIMIT_S, enabled=True)
        t0 = time.perf_counter()
        res = run_kg_alns(inst, cfg, initial_solution=initial, graph=graph)
        elapsed = time.perf_counter() - t0
        final = res.best_solution
        issues = validate_recovery_solution(inst, final)
        if issues:
            raise ValueError(f"Final solution invalid: {issues}")
        cmax_ms, nrec, _ = recompute_recovery_metrics(inst, final)
        if nrec > budget:
            raise ValueError(f"Nrec {nrec} > B={budget}")

        row = {
            "scenario": sc,
            "budget": budget,
            "algorithm": alg,
            "seed": seed,
            "initial_cmax_s": round(init_cmax_ms / 1000.0, 2),
            "final_cmax_s": round(cmax_ms / 1000.0, 2),
            "final_recovery_count": nrec,
            "recovered_quals": format_quals(final),
            "elapsed_s": round(elapsed, 2),
            "status": getattr(res, "status", None),
            "validation_ok": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        with runs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        print(
            f"[{idx}/{len(tasks)}] {sc} B={budget} {alg:9s} -> "
            f"Cmax={row['final_cmax_s']:.2f}s (init {row['initial_cmax_s']:.2f}s), "
            f"Nrec={nrec}/{budget} ({row['recovered_quals']}), elapsed={elapsed:.1f}s",
            flush=True,
        )

    # Summarize
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lookup = {(r["scenario"], int(r["budget"]), r["algorithm"]): r for r in rows}
    summary = []
    for sc in SCENARIOS:
        for b in BUDGETS:
            rb = lookup.get((sc, b, "ALNS-Base"))
            rf = lookup.get((sc, b, "KG-ALNS"))
            if rb and rf:
                imp_s = rb["final_cmax_s"] - rf["final_cmax_s"]
                imp_pct = imp_s / rb["final_cmax_s"] * 100.0
                summary.append({
                    "scenario": sc,
                    "budget": b,
                    "base_cmax_s": rb["final_cmax_s"],
                    "base_quals": rb["recovered_quals"],
                    "full_cmax_s": rf["final_cmax_s"],
                    "full_quals": rf["recovered_quals"],
                    "improvement_s": round(imp_s, 2),
                    "improvement_pct": round(imp_pct, 2),
                })
    with (OUT / "pilot_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else [])
        w.writeheader()
        w.writerows(summary)
    print("\n=== M5-Unblocked Pilot Summary ===", flush=True)
    for s in summary:
        print(
            f"{s['scenario']} B={s['budget']}: Base={s['base_cmax_s']:.2f}s ({s['base_quals']}) vs "
            f"Full={s['full_cmax_s']:.2f}s ({s['full_quals']}) -> delta={s['improvement_s']:+.2f}s ({s['improvement_pct']:+.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
