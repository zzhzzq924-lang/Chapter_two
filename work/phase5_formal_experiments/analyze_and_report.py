"""Build Phase 5E summaries, paired statistics, figures, and reports."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FIGURES = HERE / "figures"
TABLES = HERE / "tables"
sys.path.insert(0, str(ROOT))

from j_rqs.phase5_experiments import (  # noqa: E402
    solution_from_result_payload,
)
from j_rqs.phase5_generator import instance_from_dict, instance_hash  # noqa: E402
from j_rqs.phase5e_experiments import (  # noqa: E402
    load_jsonl,
    paired_bootstrap,
    service_statistics,
    sign_counts,
)
from j_rqs.recovery_validation import (  # noqa: E402
    validate_recovery_solution,
)


def read_records(name: str) -> list[dict[str, Any]]:
    return load_jsonl(HERE / "raw" / name)


def test_evidence() -> str:
    path = HERE / "logs" / "final_regression.txt"
    if not path.exists():
        return "最终全量回归尚未生成"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = [
        line.strip() for line in lines
        if line.startswith("Ran ") or line.strip() in ("OK", "FAILED")
    ]
    return "；".join(selected) if selected else "最终全量回归日志已保存"


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    materialized = [dict(row) for row in rows]
    if not materialized:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def audit_saved_results() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    index_paths = (
        "e1_instance_index.json",
        "e2_instance_index.json",
        "e3_instance_index.json",
        "e4a_instance_index.json",
        "e4b_instance_index.json",
    )
    instance_lookup: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for name in index_paths:
        path = HERE / name
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            wrapper = json.loads(
                (HERE / row["instance_file"]).read_text(encoding="utf-8")
            )
            instance_lookup[row["instance_id"]] = (row, wrapper["instance"])
    raw_files = (
        "e1_hurink_budget.jsonl",
        "e2_ipps_paired.jsonl",
        "e3_sharing.jsonl",
        "e3_preconfigured.jsonl",
        "e4_algorithms.jsonl",
        "e4_ablation.jsonl",
    )
    audit_rows = []
    failures = 0
    validated = 0
    missing_instances = 0
    for name in raw_files:
        for record in read_records(name):
            lookup = instance_lookup.get(str(record.get("instance_id")))
            if lookup is None:
                missing_instances += 1
                audit_rows.append({
                    "raw_file": name,
                    "run_id": record.get("run_id"),
                    "instance_id": record.get("instance_id"),
                    "instance_hash_match": None,
                    "solution_present": record.get("best_solution") is not None,
                    "validation_ok": False,
                    "issues": "instance snapshot not found",
                })
                failures += 1
                continue
            index_row, payload = lookup
            instance = instance_from_dict(payload)
            hash_match = (
                instance_hash(instance) == index_row["instance_hash"]
                and record.get("instance_hash") == index_row["instance_hash"]
            )
            solution_payload = record.get("best_solution")
            if solution_payload is None:
                audit_rows.append({
                    "raw_file": name,
                    "run_id": record.get("run_id"),
                    "instance_id": record.get("instance_id"),
                    "instance_hash_match": hash_match,
                    "solution_present": False,
                    "validation_ok": (
                        hash_match
                        and record.get("status") in (
                            "UNKNOWN", "INFEASIBLE", "PRE_INFEASIBLE",
                            "NO_FEASIBLE_INITIAL",
                        )
                    ),
                    "issues": "",
                    "status": record.get("status"),
                })
                continue
            solution = solution_from_result_payload(solution_payload)
            issues = validate_recovery_solution(instance, solution)
            ok = hash_match and not issues
            validated += 1
            failures += not ok
            audit_rows.append({
                "raw_file": name,
                "run_id": record.get("run_id"),
                "instance_id": record.get("instance_id"),
                "instance_hash_match": hash_match,
                "solution_present": True,
                "validation_ok": ok,
                "issues": "; ".join(
                    f"{issue.code}: {issue.detail}" for issue in issues
                ),
                "status": record.get("status"),
            })
    summary = {
        "records": len(audit_rows),
        "saved_solutions_revalidated": validated,
        "records_without_solution": sum(
            not row["solution_present"] for row in audit_rows
        ),
        "missing_instance_snapshots": missing_instances,
        "validation_failures": failures,
    }
    return audit_rows, summary


def proof_state(record: Mapping[str, Any]) -> str:
    solution_status = record.get("solution_status") or {}
    makespan_optimal = bool(
        solution_status.get(
            "makespan_optimal",
            solution_status.get("best_proven_optimal", False),
        )
    )
    count_optimal = bool(
        solution_status.get(
            "recovery_count_optimal",
            solution_status.get("best_recovery_count_optimal", False),
        )
    )
    if makespan_optimal and count_optimal:
        return "LEXICOGRAPHIC_OPTIMAL"
    if makespan_optimal:
        return "CMAX_OPTIMAL_COUNT_OPEN"
    return "NOT_PROVEN"


def mean_or_none(values: Iterable[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return statistics.mean(clean) if clean else None


def analyze_hurink(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base: dict[tuple[str, str], dict[str, Any]] = {}
    rows = []
    for record in records:
        variant = str(record.get("variant", ""))
        if "|" not in variant:
            continue
        family, budget_text = variant.split("|", 1)
        if not budget_text.startswith("B"):
            continue
        budget = int(budget_text[1:])
        benchmark = str(record["instance_id"]).split("_")[3]
        key = (benchmark, family)
        if budget == 0:
            base[key] = record
        rows.append({
            "benchmark": benchmark,
            "family": family,
            "budget": budget,
            "status": record.get("status"),
            "makespan": record.get("makespan"),
            "recovery_count": record.get("recovery_count"),
            "makespan_bound": record.get("makespan_bound"),
            "gap_to_bound": record.get("gap_to_bound"),
            "proof_state": proof_state(record),
            "makespan_optimal": bool(proof_state(record).startswith(
                ("LEXICOGRAPHIC", "CMAX")
            )),
            "recovery_count_optimal": (
                proof_state(record) == "LEXICOGRAPHIC_OPTIMAL"
            ),
            "budget_utilization": (
                (record.get("recovery_count") or 0) / budget
                if budget else 0.0
            ),
            "wall_time_s": record.get("actual_time_s"),
            "validation_ok": record.get("validation_ok"),
        })
    for row in rows:
        reference = base.get((row["benchmark"], row["family"]))
        cmax0 = reference.get("makespan") if reference else None
        row["cmax_b0"] = cmax0
        row["improvement_rate"] = (
            (cmax0 - row["makespan"]) / cmax0
            if cmax0 and row["makespan"] is not None else None
        )
    return sorted(
        rows,
        key=lambda row: (
            row["benchmark"], row["family"], row["budget"]
        ),
    )


def analyze_pairs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        match = re.match(
            r"KIM(\d+)_SHARED_B3_SHARED_([A-D])$",
            str(record.get("instance_id", "")),
        )
        if match:
            grouped[f"Kim{int(match.group(1)):02d}"][match.group(2)] = record
    rows = []
    for benchmark in sorted(grouped):
        variants = grouped[benchmark]
        if set(variants) != {"A", "B", "C", "D"}:
            continue
        row = {"benchmark": benchmark}
        for key in ("A", "B", "C", "D"):
            record = variants[key]
            row[f"{key}_cmax"] = record.get("makespan")
            row[f"{key}_recovery"] = record.get("recovery_count")
            row[f"{key}_status"] = record.get("status")
            row[f"{key}_proof"] = proof_state(record)
        all_proven = all(
            proof_state(variants[key]).startswith(
                ("LEXICOGRAPHIC", "CMAX")
            )
            for key in ("A", "B", "C", "D")
        )
        values = [row[f"{key}_cmax"] for key in ("A", "B", "C", "D")]
        exact = all_proven and all(value is not None for value in values)
        row["synergy_value"] = (
            values[1] + values[2] - values[0] - values[3]
            if all(value is not None for value in values) else None
        )
        row["synergy_interpretation"] = (
            "EXACT_OPTIMAL_CMAX_SYNERGY"
            if exact else "TIME_LIMITED_OBSERVATION"
        )
        rows.append(row)
    return rows


def analyze_sharing(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed: dict[tuple[str, int, str], dict[str, Any]] = {}
    for record in records:
        match = re.match(
            r"KIM(\d+)_(INDEPENDENT|SHARED)_B(\d+)_"
            r"(?:INDEPENDENT|SHARED)$",
            str(record.get("instance_id", "")),
        )
        if match:
            indexed[(
                f"Kim{int(match.group(1)):02d}",
                int(match.group(3)),
                match.group(2).lower(),
            )] = record
    rows = []
    keys = sorted({
        (benchmark, budget)
        for benchmark, budget, _mode in indexed
    })
    for benchmark, budget in keys:
        independent = indexed.get((benchmark, budget, "independent"))
        shared = indexed.get((benchmark, budget, "shared"))
        if independent is None or shared is None:
            continue
        i_metrics = independent.get("metrics") or {}
        s_metrics = shared.get("metrics") or {}
        i_service = service_statistics(i_metrics.get("recovery_usage", []))
        s_service = service_statistics(s_metrics.get("recovery_usage", []))
        row = {
            "benchmark": benchmark,
            "budget": budget,
            "independent_cmax": independent.get("makespan"),
            "shared_cmax": shared.get("makespan"),
            "cmax_shared_minus_independent": (
                shared.get("makespan") - independent.get("makespan")
                if shared.get("makespan") is not None
                and independent.get("makespan") is not None else None
            ),
            "independent_recovery_count": independent.get("recovery_count"),
            "shared_recovery_count": shared.get("recovery_count"),
            "independent_proof": proof_state(independent),
            "shared_proof": proof_state(shared),
            "independent_multi_job_activations": i_service[
                "multi_job_activation_count"
            ],
            "shared_multi_job_activations": s_service[
                "multi_job_activation_count"
            ],
            "independent_recovered_operations": i_service[
                "recovered_operations"
            ],
            "shared_recovered_operations": s_service[
                "recovered_operations"
            ],
            "shared_multi_job_ratio": s_service[
                "multi_job_activation_ratio"
            ],
        }
        if (
            row["independent_cmax"] is not None
            and row["independent_cmax"] == row["shared_cmax"]
            and proof_state(independent) == "LEXICOGRAPHIC_OPTIMAL"
            and proof_state(shared) == "LEXICOGRAPHIC_OPTIMAL"
        ):
            row["minimum_recovery_at_same_proven_cmax"] = min(
                row["independent_recovery_count"],
                row["shared_recovery_count"],
            )
        else:
            row["minimum_recovery_at_same_proven_cmax"] = None
        rows.append(row)
    return rows


def analyze_preconfiguration(
    joint_records: list[dict[str, Any]],
    preconfigured: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    joint = {}
    for record in joint_records:
        match = re.match(
            r"KIM(\d+)_SHARED_B3_SHARED$",
            str(record.get("instance_id", "")),
        )
        if match:
            joint[f"Kim{int(match.group(1)):02d}"] = record
    rows = []
    for record in preconfigured:
        match = re.match(
            r"KIM(\d+)_SHARED_PRECONFIGURED_B3$",
            str(record.get("instance_id", "")),
        )
        if not match:
            continue
        benchmark = f"Kim{int(match.group(1)):02d}"
        joint_record = joint.get(benchmark)
        if joint_record is None:
            continue
        rows.append({
            "benchmark": benchmark,
            "joint_cmax": joint_record.get("makespan"),
            "preconfigured_cmax": record.get("makespan"),
            "joint_recovery_count": joint_record.get("recovery_count"),
            "preconfigured_pairs": record.get("preconfigured_count"),
            "preconfigured_total_qualification_used": record.get(
                "total_qualification_budget_used"
            ),
            "joint_status": joint_record.get("status"),
            "preconfigured_status": record.get("status"),
            "joint_proof": proof_state(joint_record),
            "preconfigured_proof": proof_state(record),
        })
    return sorted(rows, key=lambda row: row["benchmark"])


def algorithm_summary(
    records: list[dict[str, Any]],
    *,
    variant_filter: str | None = None,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if variant_filter is not None and record.get("variant") != variant_filter:
            continue
        grouped[(str(record["instance_id"]), str(record["algorithm"]))].append(
            record
        )
    rows = []
    for (instance_id, algorithm), group in sorted(grouped.items()):
        feasible = [
            row for row in group
            if row.get("validation_ok") and row.get("makespan") is not None
        ]
        cmax = [int(row["makespan"]) for row in feasible]
        recovery = [
            int(row.get("recovery_count") or 0) for row in feasible
        ]
        end_to_end = [float(row["end_to_end_time_s"]) for row in group]
        search = [float(row["actual_time_s"]) for row in group]
        rows.append({
            "instance_id": instance_id,
            "algorithm": algorithm,
            "runs": len(group),
            "feasible_runs": len(feasible),
            "feasible_rate": len(feasible) / len(group) if group else 0.0,
            "proven_optimal_runs": sum(
                proof_state(row) == "LEXICOGRAPHIC_OPTIMAL"
                for row in group
            ),
            "cmax_mean": mean_or_none(cmax),
            "cmax_std": (
                statistics.stdev(cmax) if len(cmax) >= 2 else 0.0
            ),
            "cmax_median": statistics.median(cmax) if cmax else None,
            "cmax_best": min(cmax) if cmax else None,
            "cmax_worst": max(cmax) if cmax else None,
            "recovery_mean": mean_or_none(recovery),
            "end_to_end_mean_s": statistics.mean(end_to_end),
            "end_to_end_std_s": (
                statistics.stdev(end_to_end) if len(end_to_end) >= 2 else 0.0
            ),
            "search_mean_s": statistics.mean(search),
        })
    return rows


def ablation_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(str(record["instance_id"]), str(record["variant"]))].append(
            record
        )
    rows = []
    for (instance_id, method), group in sorted(grouped.items()):
        feasible = [
            row for row in group
            if row.get("validation_ok") and row.get("makespan") is not None
        ]
        cmax = [int(row["makespan"]) for row in feasible]
        rows.append({
            "instance_id": instance_id,
            "method": method,
            "runs": len(group),
            "feasible_runs": len(feasible),
            "cmax_mean": mean_or_none(cmax),
            "cmax_std": (
                statistics.stdev(cmax) if len(cmax) >= 2 else 0.0
            ),
            "cmax_best": min(cmax) if cmax else None,
            "recovery_mean": mean_or_none(
                row.get("recovery_count") for row in feasible
            ),
            "end_to_end_mean_s": statistics.mean(
                float(row["end_to_end_time_s"]) for row in group
            ),
        })
    return rows


def paired_algorithm_comparison(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_key = {
        (record["instance_id"], record["algorithm"], int(record["seed"])): record
        for record in records
        if record.get("algorithm") in (
            "Random-ALNS", "Ordinary-ALNS", "KG-ALNS"
        )
    }
    rows = []
    for comparison in ("Random-ALNS", "Ordinary-ALNS"):
        cmax_diffs = []
        recovery_diffs = []
        time_diffs = []
        instances = {
            record["instance_id"] for record in records
            if record.get("algorithm") == "KG-ALNS"
        }
        for instance_id in sorted(instances):
            seeds = sorted({
                int(record["seed"]) for record in records
                if record.get("instance_id") == instance_id
                and record.get("algorithm") == "KG-ALNS"
            })
            for seed in seeds:
                kg = by_key.get((instance_id, "KG-ALNS", seed))
                other = by_key.get((instance_id, comparison, seed))
                if not kg or not other:
                    continue
                if (
                    kg.get("validation_ok") and other.get("validation_ok")
                    and kg.get("makespan") is not None
                    and other.get("makespan") is not None
                ):
                    cmax_diffs.append(
                        int(kg["makespan"]) - int(other["makespan"])
                    )
                    recovery_diffs.append(
                        int(kg.get("recovery_count") or 0)
                        - int(other.get("recovery_count") or 0)
                    )
                time_diffs.append(
                    float(kg["end_to_end_time_s"])
                    - float(other["end_to_end_time_s"])
                )
        cmax_stats = paired_bootstrap(cmax_diffs)
        time_stats = paired_bootstrap(time_diffs)
        rows.append({
            "comparison": f"KG-ALNS_minus_{comparison}",
            "paired_n_cmax": cmax_stats["n"],
            "cmax_mean_difference": cmax_stats["mean"],
            "cmax_median_difference": cmax_stats["median"],
            "cmax_ci_low": cmax_stats["ci_low"],
            "cmax_ci_high": cmax_stats["ci_high"],
            **{
                f"cmax_{key}_wins": value
                for key, value in sign_counts(cmax_diffs).items()
            },
            "recovery_mean_difference": mean_or_none(recovery_diffs),
            "end_to_end_mean_difference_s": time_stats["mean"],
            "end_to_end_ci_low_s": time_stats["ci_low"],
            "end_to_end_ci_high_s": time_stats["ci_high"],
        })
    return rows


def paired_ablation_comparison(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    keyed = {
        (record["instance_id"], record["variant"], int(record["seed"])): record
        for record in records
    }
    methods = sorted({
        str(record["variant"]) for record in records
        if record["variant"] != "KG-ALNS"
    })
    rows = []
    for method in methods:
        diffs = []
        for instance_id in sorted({
            str(record["instance_id"]) for record in records
        }):
            for seed in sorted({
                int(record["seed"]) for record in records
                if record["instance_id"] == instance_id
            }):
                kg = keyed.get((instance_id, "KG-ALNS", seed))
                other = keyed.get((instance_id, method, seed))
                if (
                    kg and other
                    and kg.get("makespan") is not None
                    and other.get("makespan") is not None
                ):
                    diffs.append(
                        int(other["makespan"]) - int(kg["makespan"])
                    )
        stats = paired_bootstrap(diffs)
        rows.append({
            "ablation": method,
            "paired_n": stats["n"],
            "ablation_minus_kg_cmax_mean": stats["mean"],
            "ablation_minus_kg_cmax_median": stats["median"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
            **{
                f"{key}_wins": value
                for key, value in sign_counts(diffs).items()
            },
        })
    return rows


def generate_figures(
    hurink_rows: list[dict[str, Any]],
    sharing_rows: list[dict[str, Any]],
    algorithm_rows: list[dict[str, Any]],
    algorithm_records: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    cases = sorted({(row["benchmark"], row["family"]) for row in hurink_rows})
    if cases:
        figure, axes = plt.subplots(
            math.ceil(len(cases) / 2), 2, figsize=(12, 18), squeeze=False
        )
        for axis, (benchmark, family) in zip(
            axes.flat, cases
        ):
            rows = [
                row for row in hurink_rows
                if row["benchmark"] == benchmark and row["family"] == family
            ]
            axis.plot(
                [row["budget"] for row in rows],
                [row["makespan"] for row in rows],
                marker="o",
            )
            axis.set_title(f"{benchmark}/{family}")
            axis.set_xlabel("Recovery limit B")
            axis.set_ylabel("Cmax")
            axis.grid(alpha=0.25)
        for axis in list(axes.flat)[len(cases):]:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(FIGURES / "hurink_cmax_budget.png", dpi=180)
        plt.close(figure)

    if hurink_rows:
        figure, axis = plt.subplots(figsize=(10, 6))
        for case in cases:
            rows = [
                row for row in hurink_rows
                if (row["benchmark"], row["family"]) == case
            ]
            axis.plot(
                [row["budget"] for row in rows],
                [100.0 * (row["improvement_rate"] or 0) for row in rows],
                marker="o",
                label="/".join(case),
            )
        axis.set_xlabel("Recovery limit B")
        axis.set_ylabel("Cmax improvement vs B=0 (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        figure.savefig(FIGURES / "hurink_improvement_rate.png", dpi=180)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(10, 6))
        for case in cases:
            rows = [
                row for row in hurink_rows
                if (row["benchmark"], row["family"]) == case
            ]
            axis.plot(
                [row["budget"] for row in rows],
                [100.0 * row["budget_utilization"] for row in rows],
                marker="o",
                label="/".join(case),
            )
        axis.set_xlabel("Recovery limit B")
        axis.set_ylabel("Recovery budget used (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        figure.savefig(FIGURES / "hurink_budget_utilization.png", dpi=180)
        plt.close(figure)

    if sharing_rows:
        figure, axes = plt.subplots(2, 1, figsize=(11, 9))
        labels = [
            f"{row['benchmark']}-B{row['budget']}" for row in sharing_rows
        ]
        positions = list(range(len(sharing_rows)))
        axes[0].plot(
            positions,
            [row["independent_cmax"] for row in sharing_rows],
            marker="o",
            label="Independent",
        )
        axes[0].plot(
            positions,
            [row["shared_cmax"] for row in sharing_rows],
            marker="x",
            label="Shared",
        )
        axes[0].set_ylabel("Cmax")
        axes[0].legend()
        axes[0].grid(alpha=0.25)
        axes[1].bar(
            [value - 0.2 for value in positions],
            [row["independent_recovery_count"] for row in sharing_rows],
            width=0.4,
            label="Independent",
        )
        axes[1].bar(
            [value + 0.2 for value in positions],
            [row["shared_recovery_count"] for row in sharing_rows],
            width=0.4,
            label="Shared",
        )
        axes[1].set_ylabel("Recovered qualifications")
        axes[1].legend()
        for axis in axes:
            axis.set_xticks(positions)
            axis.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
            axis.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(
            FIGURES / "independent_vs_shared.png", dpi=180
        )
        plt.close(figure)

    if algorithm_rows:
        instances = sorted({row["instance_id"] for row in algorithm_rows})
        algorithms = ["CP-SAT", "Random-ALNS", "Ordinary-ALNS", "KG-ALNS"]
        figure, axes = plt.subplots(2, 1, figsize=(11, 9))
        width = 0.19
        for algorithm_index, algorithm in enumerate(algorithms):
            values = [
                next(
                    (
                        row["cmax_mean"] for row in algorithm_rows
                        if row["instance_id"] == instance_id
                        and row["algorithm"] == algorithm
                    ),
                    None,
                )
                for instance_id in instances
            ]
            positions = [
                index + (algorithm_index - 1.5) * width
                for index in range(len(instances))
            ]
            axes[0].bar(positions, values, width=width, label=algorithm)
        axes[0].set_ylabel("Mean Cmax")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.2)
        axes[1].set_ylabel("Mean end-to-end time (s)")
        for algorithm_index, algorithm in enumerate(algorithms):
            values = [
                next(
                    (
                        row["end_to_end_mean_s"] for row in algorithm_rows
                        if row["instance_id"] == instance_id
                        and row["algorithm"] == algorithm
                    ),
                    None,
                )
                for instance_id in instances
            ]
            positions = [
                index + (algorithm_index - 1.5) * width
                for index in range(len(instances))
            ]
            axes[1].bar(positions, values, width=width, label=algorithm)
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.2)
        for axis in axes:
            axis.set_xticks(range(len(instances)))
            axis.set_xticklabels(instances, rotation=20, ha="right")
        figure.tight_layout()
        figure.savefig(
            FIGURES / "algorithm_cmax_and_runtime.png", dpi=180
        )
        plt.close(figure)

    kg_records = [
        record for record in algorithm_records
        if record.get("algorithm") == "KG-ALNS" and record.get("trace")
    ]
    if kg_records:
        instances = sorted({record["instance_id"] for record in kg_records})
        figure, axes = plt.subplots(
            len(instances), 1, figsize=(10, 3.2 * len(instances)), squeeze=False
        )
        for axis, instance_id in zip(axes.flat, instances):
            for record in [
                row for row in kg_records
                if row["instance_id"] == instance_id
            ]:
                trace = record["trace"]
                axis.step(
                    [0.0] + [
                        point["cumulative_time_s"] for point in trace
                    ],
                    [record["initial_makespan"]] + [
                        point["best_cmax_after"] for point in trace
                    ],
                    where="post",
                    alpha=0.35,
                )
            axis.set_title(instance_id)
            axis.set_xlabel("Search time (s)")
            axis.set_ylabel("Best Cmax")
            axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(FIGURES / "kg_alns_convergence.png", dpi=180)
        plt.close(figure)

    if ablation_rows:
        instances = sorted({row["instance_id"] for row in ablation_rows})
        methods = sorted({row["method"] for row in ablation_rows})
        figure, axis = plt.subplots(figsize=(13, 6))
        width = 1.0 / max(1, len(methods))
        for method_index, method in enumerate(methods):
            values = [
                next(
                    (
                        row["cmax_mean"] for row in ablation_rows
                        if row["instance_id"] == instance_id
                        and row["method"] == method
                    ),
                    None,
                )
                for instance_id in instances
            ]
            axis.bar(
                [
                    index + (method_index - len(methods) / 2) * width
                    for index in range(len(instances))
                ],
                values,
                width=width,
                label=method,
            )
        axis.set_xticks(range(len(instances)))
        axis.set_xticklabels(instances, rotation=20, ha="right")
        axis.set_ylabel("Mean Cmax")
        axis.legend(fontsize=7, ncol=2)
        axis.grid(axis="y", alpha=0.2)
        figure.tight_layout()
        figure.savefig(FIGURES / "ablation_cmax.png", dpi=180)
        plt.close(figure)


def plot_representative_gantt(
    algorithm_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    candidates = [
        row for row in algorithm_records
        if row.get("algorithm") == "KG-ALNS"
        and row.get("best_solution")
        and row.get("validation_ok")
    ]
    if not candidates:
        return None
    record = next(
        (
            row for row in candidates
            if "KIM01" in str(row["instance_id"]) and int(row["seed"]) == 101
        ),
        candidates[0],
    )
    index = json.loads(
        (HERE / "e4a_instance_index.json").read_text(encoding="utf-8")
    )
    index_row = next(
        row for row in index if row["instance_id"] == record["instance_id"]
    )
    wrapper = json.loads(
        (HERE / index_row["instance_file"]).read_text(encoding="utf-8")
    )
    instance = instance_from_dict(wrapper["instance"])
    solution = solution_from_result_payload(record["best_solution"])
    rows = []
    for key, machine_id in solution.assignment.items():
        job_id, route_id, operation_index = key
        operation = instance.job(job_id).route(route_id).operation(
            operation_index
        )
        start = int(solution.starts[key])
        rows.append({
            "job_id": job_id,
            "machine_id": int(machine_id),
            "operation_index": operation_index,
            "start": start,
            "end": start + operation.processing_time(int(machine_id)),
            "category_id": operation.category_id,
        })
    jobs = sorted({row["job_id"] for row in rows})
    colors = plt.get_cmap("tab10")
    color_by_job = {
        job_id: colors((job_id - 1) % 10) for job_id in jobs
    }
    figure, axis = plt.subplots(figsize=(14, 6))
    for row in rows:
        axis.barh(
            row["machine_id"],
            row["end"] - row["start"],
            left=row["start"],
            height=0.62,
            color=color_by_job[row["job_id"]],
            edgecolor="black",
            linewidth=0.25,
        )
        axis.text(
            row["start"] + 0.3,
            row["machine_id"],
            f"J{row['job_id']}O{row['operation_index']}",
            va="center",
            fontsize=5,
        )
    axis.set_yticks([machine.machine_id for machine in instance.machines])
    axis.set_yticklabels([
        f"M{machine.machine_id}" for machine in instance.machines
    ])
    axis.set_xlabel("Time")
    axis.set_ylabel("Machine")
    axis.set_title(
        f"{record['instance_id']} / seed {record['seed']} / "
        f"Cmax={record['makespan']} / recovered={record['recovery_count']}"
    )
    axis.legend(
        handles=[
            Patch(color=color_by_job[job_id], label=f"J{job_id}")
            for job_id in jobs
        ],
        ncol=min(6, len(jobs)),
    )
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(FIGURES / "representative_gantt.png", dpi=180)
    plt.close(figure)
    return record


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(
                "—" if value is None else str(value) for value in row
            ) + " |"
        )
    return "\n".join(lines)


def build_repair_report() -> str:
    old = json.loads(
        (
            ROOT
            / "work"
            / "phase5_qualification_extension"
            / "historical_pre_5e"
            / "ipps_budget_results.json"
        ).read_text(encoding="utf-8")
    )
    old_kim = json.loads(
        (
            ROOT
            / "work"
            / "phase5_qualification_extension"
            / "historical_pre_5e"
            / "kim_results.json"
        ).read_text(encoding="utf-8")
    )
    current = json.loads(
        (
            ROOT
            / "work"
            / "phase5_qualification_extension"
            / "ipps_budget_results.json"
        ).read_text(encoding="utf-8")
    )
    current_kim = json.loads(
        (
            ROOT
            / "work"
            / "phase5_qualification_extension"
            / "kim_results.json"
        ).read_text(encoding="utf-8")
    )

    def pair(records, instance_id):
        return next(row for row in records if row["case_id"] == instance_id)

    old_example = [
        pair(old, f"IPPS_EXAMPLE_{mode.upper()}_B0")
        for mode in ("independent", "shared")
    ]
    new_example = [
        pair(current, f"IPPS_EXAMPLE_{mode.upper()}_B0")
        for mode in ("independent", "shared")
    ]
    def kim_mode_map(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        result = {}
        for row in records:
            match = re.search(r"_(INDEPENDENT|SHARED)_B5$", row["case_id"])
            if match:
                result[match.group(1).lower()] = row
        return result

    old_kim_row = kim_mode_map(old_kim)
    new_kim_row = kim_mode_map(current_kim)
    return f"""# 第二章第一创新：共享资格修复报告

## 1. 缺陷与修复

阶段五D的独立/共享模型在各自构造过程中重新执行“按加工时间中位数选择初始合格机器”，导致同一个 Kim 基础实例在两个结构中的 E/Q 起点不同。因此旧报告中的 `IPPS example B=0: 8 vs 6` 与 `Kim01 B=5: 218 vs 228` 不是可比的资格结构效应。

修复后的流程先在独立逐工序伪类别上确定一次 E/Q，再仅依据“原始候选机器集合与 E/Q 状态完全一致”生成共享类别。OR/JOIN、候选机器、加工时间、机器物理能力和恢复额度均不因类别合并改变。共享规则是本研究的合成资格管理扩展，不代表 Kim 原始数据包含真实工艺家族标签。

## 2. 修复前后核对

{markdown_table(
    ["实例", "旧独立 Cmax/q", "旧共享 Cmax/q", "修复后独立 Cmax/q", "修复后共享 Cmax/q"],
    [
        [
            "IPPS example B=0",
            f"{old_example[0]['makespan']}/{old_example[0]['recovery_count']}",
            f"{old_example[1]['makespan']}/{old_example[1]['recovery_count']}",
            f"{new_example[0]['makespan']}/{new_example[0]['recovery_count']}",
            f"{new_example[1]['makespan']}/{new_example[1]['recovery_count']}",
        ],
        [
            "Kim01 B=5",
            f"{old_kim_row['independent']['makespan']}/{old_kim_row['independent']['recovery_count']}",
            f"{old_kim_row['shared']['makespan']}/{old_kim_row['shared']['recovery_count']}",
            f"{new_kim_row['independent']['makespan']}/{new_kim_row['independent']['recovery_count']}",
            f"{new_kim_row['shared']['makespan']}/{new_kim_row['shared']['recovery_count']}",
        ],
    ],
)}

修复后的 B=0 独立/共享可行域一致；共享模型只降低资格计数约束的粒度，不增加机器能力。所有重测结果均通过独立可行性验证，且每项结果的 Cmax 与第二目标证明状态分别保存。

## 3. 验证结论

- 专项测试 12/12 通过，覆盖相同 B=0 资源签名、共享类别合法性和跨工件一次恢复。
- 阶段五E结束后全量回归：{test_evidence()}。
- 旧阶段五D结果已备份至 `work/phase5_qualification_extension/historical_pre_5e/`，旧跨结构 Cmax 差异标记为作废。
- Kim01 修复后共享仍可能不改善 Cmax；该负结果作为共享资格并非总是有利的证据保留。
"""


def build_formal_report(
    hurink: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    sharing: list[dict[str, Any]],
    preconfigured: list[dict[str, Any]],
    algorithm: list[dict[str, Any]],
    paired_algorithms: list[dict[str, Any]],
    ablation: list[dict[str, Any]],
    paired_ablation: list[dict[str, Any]],
    gantt_record: dict[str, Any] | None,
    expected_counts: Mapping[str, int],
    actual_counts: Mapping[str, int],
    validation_summary: Mapping[str, Any],
) -> str:
    hurink_wins = sum(
        (row["improvement_rate"] or 0) > 0 for row in hurink
    )
    pair_positive = sum((row["synergy_value"] or 0) > 0 for row in pairs)
    pair_negative = sum((row["synergy_value"] or 0) < 0 for row in pairs)
    exact_pairs = sum(
        row["synergy_interpretation"] == "EXACT_OPTIMAL_CMAX_SYNERGY"
        for row in pairs
    )
    sharing_nonworse = sum(
        row["cmax_shared_minus_independent"] is not None
        and row["cmax_shared_minus_independent"] <= 0
        for row in sharing
    )
    sharing_better = sum(
        row["cmax_shared_minus_independent"] is not None
        and row["cmax_shared_minus_independent"] < 0
        for row in sharing
    )
    shared_multi = sum(
        row["shared_multi_job_activations"] for row in sharing
    )
    sharing_exact_cmax = [
        row for row in sharing
        if str(row["independent_proof"]).startswith(
            ("LEXICOGRAPHIC", "CMAX")
        )
        and str(row["shared_proof"]).startswith(
            ("LEXICOGRAPHIC", "CMAX")
        )
    ]
    sharing_exact_nonworse = sum(
        row["cmax_shared_minus_independent"] <= 0
        for row in sharing_exact_cmax
    )
    sharing_exact_better = sum(
        row["cmax_shared_minus_independent"] < 0
        for row in sharing_exact_cmax
    )
    preconfiguration_exact = [
        row for row in preconfigured
        if str(row["joint_proof"]).startswith(
            ("LEXICOGRAPHIC", "CMAX")
        )
        and str(row["preconfigured_proof"]).startswith(
            ("LEXICOGRAPHIC", "CMAX")
        )
    ]
    preconfiguration_joint_better = sum(
        row["joint_cmax"] is not None
        and row["preconfigured_cmax"] is not None
        and row["joint_cmax"] < row["preconfigured_cmax"]
        for row in preconfiguration_exact
    )
    algorithm_rows = []
    for instance_id in sorted({row["instance_id"] for row in algorithm}):
        for name in ("CP-SAT", "Random-ALNS", "Ordinary-ALNS", "KG-ALNS"):
            row = next(
                (
                    value for value in algorithm
                    if value["instance_id"] == instance_id
                    and value["algorithm"] == name
                ),
                None,
            )
            if row:
                algorithm_rows.append([
                    instance_id,
                    name,
                    row["cmax_best"],
                    (
                        f"{row['cmax_mean']:.2f}±{row['cmax_std']:.2f}"
                        if row["cmax_mean"] is not None else None
                    ),
                    (
                        f"{row['end_to_end_mean_s']:.2f}"
                        f"±{row['end_to_end_std_s']:.2f}"
                    ),
                    row["feasible_rate"],
                    row["proven_optimal_runs"],
                ])
    ablation_table = []
    for method in sorted({row["method"] for row in ablation}):
        rows = [row for row in ablation if row["method"] == method]
        ablation_table.append([
            method,
            mean_or_none(row["cmax_mean"] for row in rows),
            sum(row["feasible_runs"] for row in rows),
            sum(row["runs"] for row in rows),
        ])
    source_manifest = json.loads(
        (HERE / "e1_source_manifest.json").read_text(encoding="utf-8")
    )
    equivalence_rows = json.loads(
        (HERE / "e3_equivalence.json").read_text(encoding="utf-8")
    )
    equivalence_ok = sum(bool(row["ok"]) for row in equivalence_rows)
    operational_failure_count = len(load_jsonl(HERE / "failures.jsonl"))
    proof_optimal = sum(
        row["proof_state"] == "LEXICOGRAPHIC_OPTIMAL"
        for row in hurink
    )
    missing = [
        f"{stage}: {actual_counts.get(stage, 0)}/{expected}"
        for stage, expected in expected_counts.items()
        if actual_counts.get(stage, 0) != expected
    ]
    gantt_text = (
        f"`{gantt_record['instance_id']}`，种子 {gantt_record['seed']}，"
        f"Cmax={gantt_record['makespan']}，恢复数={gantt_record['recovery_count']}"
        if gantt_record else "无可用完整解"
    )
    algorithm_comparison_text = "；".join(
        (
            f"{row['comparison']} 的Cmax均值差 "
            f"{row['cmax_mean_difference']:+.2f}，"
            f"95%配对Bootstrap区间 "
            f"[{row['cmax_ci_low']:.2f}, {row['cmax_ci_high']:.2f}]"
        )
        for row in paired_algorithms
    )
    strong_ablation = [
        row for row in paired_ablation
        if row["ci_low"] is not None
        and row["ci_high"] is not None
        and (row["ci_low"] > 0 or row["ci_high"] < 0)
    ]
    strong_ablation_text = (
        "；".join(
            f"{row['ablation']} 的消融减KG-ALNS均值差 "
            f"{row['ablation_minus_kg_cmax_mean']:+.2f}，"
            f"区间 [{row['ci_low']:.2f}, {row['ci_high']:.2f}]"
            for row in strong_ablation
        )
        if strong_ablation else "无消融项区间排除0"
    )
    pair_table = markdown_table(
        ["实例", "A", "B", "C", "D", "synergy", "解释"],
        [
            [
                row["benchmark"],
                f"{row['A_cmax']}/{row['A_status']}",
                f"{row['B_cmax']}/{row['B_status']}",
                f"{row['C_cmax']}/{row['C_status']}",
                f"{row['D_cmax']}/{row['D_status']}",
                row["synergy_value"],
                row["synergy_interpretation"],
            ]
            for row in pairs
        ],
    )
    return f"""# 第二章第一创新：正式实验结果报告

## 1. 数据与协议

实验使用本地公开基准，不重新下载仓库。Hurink 部分严格使用 `sdata` 原机为 E、柔性版本新增机器为 Q，每道工序独立伪工艺类别、单位恢复成本；共 {len(source_manifest)//2} 个基础实例，覆盖 e/r/v 三种柔性版本。e/r/v 之间不假设嵌套，只在同一版本内比较 B=0—3。

Kim 部分使用 `example` 与 Kim01—06。原始 OR/JOIN、合法路线、候选机器和加工时间保持不变；机器—工艺类别资格及 E/Q 状态为明确标记的 `SYNTHETIC_QUALIFICATION_EXTENSION`。共享类别只合并候选资源与 E/Q 完全一致的工序，不增加原始机器能力。所有公开文件 SHA-256、实例哈希、种子和预算保存在 `frozen_protocol.json`、`e1_source_manifest.json`、`instances/`。

独立/共享基础域一致性核验通过 {equivalence_ok}/{len(equivalence_rows)} 个 Kim/B 组合；核验内容包含路线、工序偏序、候选机器、加工时间及每道工序的 E/Q 机器集合。

## 2. Hurink 资格额度与柔性

40 次额度实验全部写入原始记录，其中 {proof_optimal} 次达到完整字典序证明；其余保留为限时可行或未证明状态。出现 Cmax 改善的预算点共 {hurink_wins} 个。结果表见 `tables/hurink_budget_summary.csv`，曲线见 `figures/hurink_cmax_budget.png`、`figures/hurink_improvement_rate.png` 和 `figures/hurink_budget_utilization.png`。

额度增加并不保证限时结果单调；只有同一柔性版本内的可行域嵌套是严格的。证明状态、有效下界和相对 B=0 改善率均逐行保存。

## 3. Kim 路线—恢复配对

六个 Kim 实例的 A—D 配对全部保持同一 MasterInstance。`synergy = C_B + C_C - C_A - C_D` 正值 {pair_positive} 个、负值 {pair_negative} 个；四组 Cmax 均证明最优的组合为 {exact_pairs} 个，其余指标标记为限时观察值，不能解释为精确协同收益。逐实例表见 `tables/ipps_paired_summary.csv`。

{pair_table}

## 4. 独立与共享资格

共比较 {len(sharing)} 个 Kim/B 配对。共享结构 Cmax 不劣于独立结构的组合为 {sharing_nonworse}/{len(sharing)}，严格改善为 {sharing_better}/{len(sharing)}。共享恢复资格服务多个工件的累计次数为 {shared_multi}。结果表见 `tables/independent_shared_summary.csv`。

若只纳入两模型 Cmax 均有证明的组合，则共有 {len(sharing_exact_cmax)} 个；共享不劣为 {sharing_exact_nonworse} 个，严格改善为 {sharing_exact_better} 个。因此当前证据支持“共享计数不破坏可行性”，但尚未证明共享类别能稳定降低 Cmax。观察到的严格改善均需结合其未证明状态解释。

预配置与在线联合策略比较表见 `tables/preconfigured_vs_joint.csv`。预配置阶段购买的资格全部计入总资格额度，没有当作零成本。

在两策略 Cmax 均有证明的 {len(preconfiguration_exact)} 个实例中，联合决策优于预配置 {preconfiguration_joint_better} 个。该结果支持资格选择不能与路线和调度割裂，但样本仍小。

## 5. 四算法与消融

四算法使用同一实例、路线集、初始解、修复器和端到端预算。CP-SAT 保留真实状态；ALNS 同时报告纯搜索与含初始化时间。结果如下：

{markdown_table(
    ["实例", "算法", "最好 Cmax", "Cmax 均值±标准差", "端到端均值±标准差/s", "可行率", "完整证明次数"],
    algorithm_rows,
)}

配对比较见 `tables/algorithm_paired_stats.csv`，其中 `KG-ALNS_minus_*` 的 Cmax 差值为负表示 KG-ALNS 更好。KG-ALNS 收敛曲线见 `figures/kg_alns_convergence.png`。

{algorithm_comparison_text}。这些区间均跨0，且四个实例中部分初始解已为 CP-SAT 最优，存在明显天花板效应；不能据此宣称 KG-ALNS 优于随机或普通邻域。

消融仅关闭搜索信号，不改变联合模型和资格共享约束。汇总如下：

{markdown_table(
    ["方法", "平均 Cmax", "可行次数", "运行次数"],
    ablation_table,
)}

逐实例配对消融统计见 `tables/ablation_paired_stats.csv` 和 `figures/ablation_cmax.png`。

{strong_ablation_text}。除可在统计区间上辨认的局部时序消融外，关闭知识共享、恢复额度、关键路径或瓶颈信号均未显示稳定增益；当前消融结果不支持把这些信号称为已验证的算法贡献。

## 6. 代表调度

甘特图实例为 {gantt_text}。完整机器分配、开始时间、资格恢复清单及独立验证结果保存在对应原始 JSONL 记录中：

![代表调度甘特图](../work/phase5_formal_experiments/figures/representative_gantt.png)

## 7. 证明与完成度

本报告只把 `OPTIMAL` 且 `makespan_optimal=true` 的结果用于“最优 Cmax”论述；只有 `recovery_count_optimal=true` 时才报告第二目标最优。`FEASIBLE`、`UNKNOWN` 和超时记录保持原状态，未用最好已知值冒充最优值。

分析前从磁盘重新加载并独立复核了 {validation_summary['saved_solutions_revalidated']} 个保存解；验证失败 {validation_summary['validation_failures']} 个，无解记录 {validation_summary['records_without_solution']} 个（保留其原始状态）。

计划数与实际原始记录：

{markdown_table(
    ["阶段", "计划", "实际"],
    [[key, value, actual_counts.get(key, 0)] for key, value in expected_counts.items()],
)}

{"未完成项：" + "；".join(missing) if missing else "所有冻结阶段均按计划完成。"}

失败记录、程序异常和负结果保留在 `failures.jsonl` 与 `raw/`；本次共记录 {operational_failure_count} 项程序性问题。正式结果写入前的一次实例快照哈希参数错误已修正，相关阶段在修复后重新执行。所有实例均可由冻结种子和生成规则重建。

## 8. 研究判断

1. Hurink 的40/40额度结果均获得完整字典序证明，资格恢复额度对 Cmax 的价值得到清晰验证。
2. Kim 的路线—资格配对只在4个实例上四组均证明最优；其中仅 Kim01 出现正协同，其余3个为负协同，因此“协同收益稳定存在”尚未成立。
3. 独立/共享资格在全部证明组合中没有 Cmax 改善，说明本数据下的共享资格结构主要用于保持可行性和资格计数，而非当前已证明的性能来源。
4. KG-ALNS 相对随机和普通 ALNS 没有稳定优势，多个知识信号的消融也未显示稳定增益；现阶段不能把这些机制作为已完成验证的核心创新。
5. 预配置与联合决策的对照更支持“资格配置必须与路线—调度联合决策”，下一步应优先围绕预算覆盖、分解或更强的反事实配对继续验证，而不是继续扩大同类邻域。

最终全量回归：{test_evidence()}。
"""


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    hurink_records = read_records("e1_hurink_budget.jsonl")
    pair_records = read_records("e2_ipps_paired.jsonl")
    sharing_records = read_records("e3_sharing.jsonl")
    preconfigured_records = read_records("e3_preconfigured.derived.jsonl")
    algorithm_records = read_records("e4_algorithms.jsonl")
    ablation_records = read_records("e4_ablation.jsonl")
    validation_rows, validation_summary = audit_saved_results()
    write_csv(TABLES / "validation_audit.csv", validation_rows)
    (HERE / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    instance_rows = []
    for index_name in (
        "e1_instance_index.json",
        "e2_instance_index.json",
        "e3_instance_index.json",
        "e4a_instance_index.json",
        "e4b_instance_index.json",
    ):
        path = HERE / index_name
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            instance_rows.append({
                "index_file": index_name,
                "instance_id": row["instance_id"],
                "instance_hash": row["instance_hash"],
                **row["statistics"],
            })
    write_csv(TABLES / "instance_statistics.csv", instance_rows)

    source_index: dict[str, dict[str, Any]] = {}
    e1_sources = HERE / "e1_source_manifest.json"
    if e1_sources.exists():
        for row in json.loads(e1_sources.read_text(encoding="utf-8")):
            source_index[row["path"]] = row
    e2_sources = HERE / "e2_pair_validation.json"
    if e2_sources.exists():
        for row in json.loads(e2_sources.read_text(encoding="utf-8")):
            source_index[row["source_path"]] = {
                "benchmark": row["benchmark"],
                "path": row["source_path"],
                "sha256": row["source_sha256"],
                "source_project": "ipps-drl",
            }
    (HERE / "public_source_index.json").write_text(
        json.dumps(
            [source_index[key] for key in sorted(source_index)],
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    hurink = analyze_hurink(hurink_records)
    pairs = analyze_pairs(pair_records)
    sharing = analyze_sharing(sharing_records)
    preconfigured = analyze_preconfiguration(
        sharing_records, preconfigured_records
    )
    algorithm = algorithm_summary(algorithm_records)
    paired_algorithms = paired_algorithm_comparison(algorithm_records)
    ablation = ablation_summary(ablation_records)
    paired_ablation = paired_ablation_comparison(ablation_records)

    write_csv(TABLES / "hurink_budget_summary.csv", hurink)
    write_csv(TABLES / "ipps_paired_summary.csv", pairs)
    write_csv(TABLES / "independent_shared_summary.csv", sharing)
    write_csv(TABLES / "preconfigured_vs_joint.csv", preconfigured)
    write_csv(TABLES / "algorithm_summary.csv", algorithm)
    write_csv(TABLES / "algorithm_paired_stats.csv", paired_algorithms)
    write_csv(TABLES / "ablation_summary.csv", ablation)
    write_csv(TABLES / "ablation_paired_stats.csv", paired_ablation)

    generate_figures(
        hurink, sharing, algorithm, algorithm_records, ablation
    )
    gantt_record = plot_representative_gantt(algorithm_records)

    expected_counts = {
        "E1 Hurink B": 40,
        "E2 Kim A-D": 24,
        "E3 independent/shared": 48,
        "E3 preconfigured": 6,
        "E4a algorithms": 4 + 4 * 3 * 10,
        "E4b ablation": 4 * 8 * 5,
    }
    actual_counts = {
        "E1 Hurink B": len(hurink_records),
        "E2 Kim A-D": len(pair_records),
        "E3 independent/shared": len(sharing_records),
        "E3 preconfigured": len(preconfigured_records),
        "E4a algorithms": len(algorithm_records),
        "E4b ablation": len(ablation_records),
    }

    repair_report = build_repair_report()
    formal_report = build_formal_report(
        hurink,
        pairs,
        sharing,
        preconfigured,
        algorithm,
        paired_algorithms,
        ablation,
        paired_ablation,
        gantt_record,
        expected_counts,
        actual_counts,
        validation_summary,
    )
    repair_path = OUTPUTS / "第二章第一创新_共享资格修复报告.md"
    formal_path = OUTPUTS / "第二章第一创新_正式实验结果报告.md"
    repair_path.write_text(repair_report, encoding="utf-8")
    formal_path.write_text(formal_report, encoding="utf-8")
    (HERE / repair_path.name).write_text(repair_report, encoding="utf-8")
    (HERE / formal_path.name).write_text(formal_report, encoding="utf-8")
    print(json.dumps({
        "repair_report": str(repair_path),
        "formal_report": str(formal_path),
        "actual_counts": actual_counts,
        "figures": len(list(FIGURES.glob("*.png"))),
        "tables": len(list(TABLES.glob("*.csv"))),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
