"""JSON/CSV export helpers for KG-ALNS results and search traces."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def write_json(path: str | Path, payload: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return target


def write_trace_csv(path: str | Path, trace: list[dict]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not trace:
        target.write_text("", encoding="utf-8")
        return target
    fieldnames = [
        "iteration",
        "operator",
        "operator_weight",
        "operator_selection_probability",
        "operator_selection_probabilities_json",
        "adaptive_weights",
        "temperature_cmax",
        "temperature_recovery",
        "neighborhood_size",
        "local_timing_mode",
        "repair_scope_mode",
        "scope_fallback",
        "scope_fallback_reason",
        "selected_jobs",
        "released_decision_counts_json",
        "released_qualification_pairs_json",
        "fixed_qualification_pairs_json",
        "actual_decision_changes_json",
        "current_cmax_before",
        "current_recovery_before",
        "best_cmax_before",
        "best_recovery_before",
        "repair_status",
        "candidate_cmax",
        "candidate_recovery_count",
        "candidate_feasible",
        "accepted",
        "acceptance_probability",
        "acceptance_reason",
        "delta_cmax",
        "delta_recovery_count",
        "best_updated",
        "current_cmax_after",
        "current_recovery_after",
        "best_cmax_after",
        "best_recovery_after",
        "reward",
        "reward_type",
        "candidate_same_as_current",
        "structure_changed",
        "association_time_s",
        "selection_time_s",
        "repair_time_s",
        "validation_time_s",
        "acceptance_time_s",
        "iteration_time_s",
        "cumulative_time_s",
        "weight_updated",
        "stagnation_triggered",
        "stagnation_actions",
    ]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        for row in trace:
            output = dict(row)
            output["selected_jobs"] = " ".join(
                str(job_id) for job_id in row.get("selected_jobs", [])
            )
            output["released_decision_counts_json"] = json.dumps(
                row.get("released_decision_counts", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            output["operator_selection_probabilities_json"] = json.dumps(
                row.get("operator_selection_probabilities", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            output["released_qualification_pairs_json"] = json.dumps(
                row.get("released_qualification_pairs", []),
                ensure_ascii=False,
                sort_keys=True,
            )
            output["fixed_qualification_pairs_json"] = json.dumps(
                row.get("fixed_qualification_pairs", []),
                ensure_ascii=False,
                sort_keys=True,
            )
            output["actual_decision_changes_json"] = json.dumps(
                row.get("actual_decision_changes", {}),
                ensure_ascii=False,
                sort_keys=True,
            )
            output["stagnation_actions"] = " ".join(
                row.get("stagnation_actions", [])
            )
            writer.writerow(output)
    return target


def write_weight_history_csv(path: str | Path,
                             history: list[dict]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for update in history:
        for row in update.get("updates", []):
            rows.append({
                "iteration": update["iteration"],
                **row,
            })
    if not rows:
        target.write_text("", encoding="utf-8")
        return target
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target
