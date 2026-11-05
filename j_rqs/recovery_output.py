"""Standardized JSON/CSV output for recovery-model solutions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .recovery_model import RecoveryInstance
from .recovery_solver import RecoverySolveOutcome


def build_result_payload(
    instance: RecoveryInstance, outcome: RecoverySolveOutcome
) -> dict:
    solution = outcome.solution
    violation_rows = [
        {"code": violation.code, "detail": violation.detail}
        for violation in outcome.violations
    ]
    operation_rows = []
    routes: dict[str, str] = {}
    route_details = []
    if solution is not None:
        routes = {
            str(job_id): route_id
            for job_id, route_id in sorted(solution.route_of_job.items())
        }
        for job in instance.jobs:
            route_id = solution.route_of_job[job.job_id]
            route = job.route(route_id)
            route_details.append({
                "job_id": job.job_id,
                "route_id": route_id,
                "label": route.label,
                "operation_indices": [operation.index
                                      for operation in route.operations],
                "precedences": [
                    [before, after]
                    for before, after in route.precedence_pairs
                ],
            })
            for operation in route.operations:
                key = (job.job_id, route_id, operation.index)
                machine_id = int(solution.assignment[key])
                start = int(solution.starts[key])
                duration = operation.processing_time(machine_id)
                recovered = (not instance.is_currently_qualified(
                    operation.category_id, machine_id)
                    and (operation.category_id, machine_id) in solution.recovered)
                operation_rows.append({
                    "job_id": job.job_id,
                    "route_id": route_id,
                    "operation_index": operation.index,
                    "category_id": operation.category_id,
                    "method_id": operation.method_id,
                    "feature_id": operation.feature_id,
                    "machine_id": machine_id,
                    "start": start,
                    "end": start + duration,
                    "duration": duration,
                    "uses_recovered_qualification": recovered,
                })

    return {
        "instance_id": instance.instance_id,
        "status": outcome.status,
        "model": {
            "qualification_recovery_cost": 1,
            "recovery_limit_B": instance.recovery_limit,
            "objective": "lexicographic(cmax, recovery_count)",
        },
        "makespan": outcome.makespan,
        "recovery_count": outcome.recovery_count,
        "makespan_optimal": outcome.makespan_optimal,
        "recovery_count_optimal": outcome.recovery_count_optimal,
        "makespan_bound": outcome.makespan_bound,
        "recovery_count_bound": outcome.recovery_count_bound,
        "stage1_status": outcome.stage1_status,
        "stage2_status": outcome.stage2_status,
        "wall_time_s": round(float(outcome.wall_time_s), 6),
        "num_branches": outcome.num_branches,
        "num_conflicts": outcome.num_conflicts,
        "recovered": [
            {"category_id": category_id, "machine_id": int(machine_id)}
            for category_id, machine_id in sorted(solution.recovered)
        ] if solution is not None else [],
        "routes": routes,
        "route_details": route_details,
        "operations": operation_rows,
        "validation": {
            "ok": len(outcome.violations) == 0 and solution is not None,
            "issues": violation_rows,
        },
        "notes": list(outcome.notes),
    }


def write_result_json(
    path: str | Path,
    instance: RecoveryInstance,
    outcome: RecoverySolveOutcome,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            build_result_payload(instance, outcome),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return target


def write_result_csv(
    path: str | Path,
    instance: RecoveryInstance,
    outcome: RecoverySolveOutcome,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_result_payload(instance, outcome)
    fieldnames = [
        "instance_id",
        "status",
        "makespan",
        "recovery_count",
        "job_id",
        "route_id",
        "operation_index",
        "category_id",
        "method_id",
        "feature_id",
        "machine_id",
        "start",
        "end",
        "duration",
        "uses_recovered_qualification",
        "validation_ok",
    ]
    validation_ok = payload["validation"]["ok"]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in payload["operations"]:
            writer.writerow({
                "instance_id": payload["instance_id"],
                "status": payload["status"],
                "makespan": payload["makespan"],
                "recovery_count": payload["recovery_count"],
                "validation_ok": validation_ok,
                **row,
            })
    return target
