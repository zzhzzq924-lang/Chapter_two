"""Aggregate Stage-5K raw ledgers without pooling unlike-sized instances."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from scipy.stats import wilcoxon
except Exception:  # pragma: no cover
    wilcoxon = None


HERE = Path(__file__).resolve().parent


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def num(row: dict[str, Any], key: str) -> float | None:
    try:
        value = row.get(key)
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None


def valid(row: dict[str, Any]) -> bool:
    return bool(row.get("validation_ok")) and num(row, "makespan") is not None


def fmean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def fsd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else (0.0 if values else None)


def bootstrap_ci(values: list[float], reps: int = 5000) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(20261102)
    samples = [
        statistics.mean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(reps)
    ]
    samples.sort()
    return samples[int(0.025 * (len(samples) - 1))], samples[int(0.975 * (len(samples) - 1))]


def paired_effect(deltas: list[float]) -> tuple[float | None, float | None, float | None]:
    nonzero = [value for value in deltas if value != 0]
    if not nonzero:
        return None, None, None
    if wilcoxon is None:
        return None, None, None
    try:
        result = wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
        return float(result.statistic), float(result.pvalue), None
    except Exception:
        return None, None, None


def flatten(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: json.dumps(value, ensure_ascii=False, sort_keys=True)
        if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [flatten(row) for row in rows]
    fields: list[str] = []
    for row in flat:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flat)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("case_id")), str(row.get("algorithm")), str(row.get("budget_value")))].append(row)
    output = []
    for (case, algorithm, budget), items in sorted(grouped.items()):
        good = [row for row in items if valid(row)]
        cmax = [num(row, "makespan") for row in good]
        cmax = [value for value in cmax if value is not None]
        iterations = [num(row, "effective_iterations") for row in items]
        iterations = [value for value in iterations if value is not None]
        knowledge = [num(row, "knowledge_analysis_time_s") for row in items]
        knowledge = [value for value in knowledge if value is not None]
        repair = [num(row, "local_repair_time_s") for row in items]
        repair = [value for value in repair if value is not None]
        end_to_end = [num(row, "end_to_end_time_s") for row in items]
        end_to_end = [value for value in end_to_end if value is not None]
        best_updates = [num(row, "best_update_count") for row in items]
        best_updates = [value for value in best_updates if value is not None]
        output.append({
            "case_id": case, "algorithm": algorithm, "budget": budget,
            "runs": len(items), "valid_runs": len(good),
            "cmax_mean": fmean(cmax), "cmax_sd": fsd(cmax),
            "cmax_median": statistics.median(cmax) if cmax else None,
            "cmax_best": min(cmax) if cmax else None,
            "cmax_worst": max(cmax) if cmax else None,
            "iterations_mean": fmean(iterations),
            "knowledge_time_mean_s": fmean(knowledge),
            "repair_time_mean_s": fmean(repair),
            "best_updates_mean": fmean(best_updates),
            "end_to_end_time_mean_s": fmean(end_to_end),
            "valid_rate": len(good) / len(items) if items else 0.0,
        })
    return output


def efficiency(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("case_id")), str(row.get("algorithm")), str(row.get("budget_value")))].append(row)
    output = []
    for (case, algorithm, budget), items in sorted(grouped.items()):
        for row in items:
            c0 = num(row, "initial_makespan")
            c1 = num(row, "makespan")
            iters = num(row, "effective_iterations") or 0.0
            search = num(row, "actual_time_s") or 0.0
            best = num(row, "best_update_count") or 0.0
            output.append({
                "case_id": case, "algorithm": algorithm, "budget": budget,
                "seed": row.get("seed"),
                "valid": valid(row),
                "effective_iterations": iters,
                "iterations_per_second": iters / search if search > 0 else None,
                "cmax_improvement": c0 - c1 if c0 is not None and c1 is not None else None,
                "improvement_rate_per_100_iterations": 100.0 * best / iters if iters else None,
                "cmax_improvement_per_100_iterations": 100.0 * (c0 - c1) / iters if c0 is not None and c1 is not None and iters else None,
                "avg_iteration_time_s": num(row, "avg_iteration_time_s"),
                "avg_success_improvement_time_s": num(row, "avg_success_improvement_time_s"),
            })
    return output


def overhead(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("case_id")), str(row.get("algorithm")), str(row.get("budget_value")))].append(row)
    output = []
    for (case, algorithm, budget), items in sorted(grouped.items()):
        def avg(key: str) -> float | None:
            values = [num(row, key) for row in items]
            values = [value for value in values if value is not None]
            return fmean(values)
        knowledge = avg("knowledge_analysis_time_s")
        end_to_end = avg("end_to_end_time_s")
        iterations = avg("effective_iterations")
        repair = avg("local_repair_time_s")
        output.append({
            "case_id": case, "algorithm": algorithm, "budget": budget,
            "runs": len(items),
            "knowledge_calls_mean": avg("knowledge_analysis_calls"),
            "knowledge_time_mean_s": knowledge,
            "knowledge_share_of_end_to_end": knowledge / end_to_end if knowledge is not None and end_to_end else None,
            "repair_calls_mean": avg("neighborhood_repair_calls"),
            "repair_time_mean_s": repair,
            "iterations_mean": iterations,
            "effective_iterations_per_second": iterations / end_to_end if iterations is not None and end_to_end else None,
            "end_to_end_mean_s": end_to_end,
        })
    return output


def tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Pair by instance, budget and seed.  Seeds are descriptive replicates;
    # inferential summaries are also emitted at the instance-mean level.
    keyed = {
        (str(row.get("case_id")), str(row.get("budget_value")), int(row.get("seed", 0)), str(row.get("algorithm"))): row
        for row in rows
    }
    comparisons = sorted({str(row.get("algorithm")) for row in rows if str(row.get("algorithm")) != "KG-ALNS-V3"})
    output = []
    for comparison in comparisons:
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for (case, budget, seed, algorithm), row in keyed.items():
            if algorithm != comparison:
                continue
            base = keyed.get((case, budget, seed, "KG-ALNS-V3"))
            if base is None or not valid(row) or not valid(base):
                continue
            other = num(row, "makespan")
            baseline = num(base, "makespan")
            if other is not None and baseline is not None:
                groups[(case, budget)].append(other - baseline)
        for (case, budget), deltas in sorted(groups.items()):
            ci_low, ci_high = bootstrap_ci(deltas)
            stat, pvalue, _ = paired_effect(deltas)
            output.append({
                "case_id": case, "budget": budget,
                "baseline": "KG-ALNS-V3", "comparison": comparison,
                "n_seed_pairs": len(deltas), "delta_definition": "comparison_minus_KG",
                "mean_delta": fmean(deltas), "median_delta": statistics.median(deltas) if deltas else None,
                "ci_low": ci_low, "ci_high": ci_high,
                "wins_comparison": sum(value < 0 for value in deltas),
                "ties": sum(value == 0 for value in deltas),
                "losses_comparison": sum(value > 0 for value in deltas),
                "wilcoxon_statistic": stat, "wilcoxon_pvalue_raw": pvalue,
                "note": "5 seeds are paired replicates, not independent instances",
            })
    # Holm correction over all available p-values.
    indexed = sorted(
        ((index, row["wilcoxon_pvalue_raw"]) for index, row in enumerate(output)
         if row.get("wilcoxon_pvalue_raw") is not None),
        key=lambda item: item[1],
    )
    previous = 0.0
    for rank, (index, pvalue) in enumerate(indexed):
        corrected = max(previous, min(1.0, (len(indexed) - rank) * pvalue))
        output[index]["wilcoxon_pvalue_holm"] = corrected
        output[index]["holm_significant_0_05"] = corrected < 0.05
        previous = corrected
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time", type=Path, default=None)
    parser.add_argument("--iterations", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    for path in (args.time, args.iterations):
        if path:
            rows.extend(read_jsonl(path))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "timing_breakdown.csv", rows)
    write_csv(args.out_dir / "time_budget_summary.csv", summarize([row for row in rows if row.get("phase") == "time_budget"]))
    write_csv(args.out_dir / "iteration_efficiency_summary.csv", efficiency([row for row in rows if row.get("phase") == "iteration_budget"]))
    write_csv(args.out_dir / "knowledge_overhead_summary.csv", overhead([row for row in rows if row.get("phase") == "time_budget"]))
    write_csv(args.out_dir / "statistical_tests.csv", tests([row for row in rows if row.get("phase") == "time_budget"]))
    validation = {
        "records": len(rows),
        "valid_solution_records": sum(valid(row) for row in rows),
        "validation_failures": sum(row.get("status") != "FAILED" and not valid(row) for row in rows),
        "failed_runs": sum(row.get("status") == "FAILED" for row in rows),
        "status_counts": dict(__import__("collections").Counter(str(row.get("status")) for row in rows)),
    }
    (args.out_dir / "validation_audit.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(rows), **validation}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
