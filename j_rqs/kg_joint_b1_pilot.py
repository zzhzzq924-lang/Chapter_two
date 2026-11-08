"""Static ranking diagnostics and four-run B1 value-ranked pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

from .joint_actions import propose_joint_actions
from .kg_alns import _select_joint_action_mask, run_kg_alns
from .kg_medium_benchmark import (
    _assert_valid_solution,
    _solution_record,
    _trace_counts,
    canonical_hash,
    file_hash,
)
from .kg_reward_comparison import SOURCE, _git_head, _validate_source, reward_configs
from .phase5_experiments import solution_to_dict
from .recovery_validation import validate_recovery_solution

OUTPUT = Path("work/phase8_kg_joint_b1_pilot_v1")
PILOT_KEYS = (("KG_MED_M01", 101), ("KG_MED_M01", 103),
              ("KG_MED_M08", 101), ("KG_MED_M08", 103))


def _hash_json(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _score_mask_machine_check(action, score_domains, mask) -> dict:
    """Record, without reconciling, action-score and precise-mask machine domains."""
    original_sets = {
        ":".join(map(str, row["operation_key"])): sorted(
            int(machine) for machine in row.get("allowed_machines", [])
        )
        for row in (action or {}).get("candidate_machines", [])
    }
    score_sets = {
        **dict((score_domains or {}).get("current_action", {})),
        **dict((score_domains or {}).get("new_route", {})),
    }
    mask_sets = {}
    for row in (mask or {}).get("allowed_x", []):
        key = ":".join(map(str, row["operation_key"]))
        mask_sets[key] = sorted(int(machine) for machine in row["allowed_machines"])
    mismatches = [
        {"operation_key": key, "score_allowed_machines": score_sets.get(key),
         "mask_allowed_machines": mask_sets.get(key)}
        for key in sorted(score_sets)
        if score_sets.get(key) != mask_sets.get(key)
    ]
    return {
        "original_action_machine_sets": original_sets,
        "score_machine_sets": score_sets,
        "mask_machine_sets": mask_sets,
        "unscored_mask_machine_sets": {
            key: value for key, value in mask_sets.items() if key not in score_sets
        },
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _config_payload(config):
    payload = {
        field: getattr(config, field) for field in config.__dataclass_fields__
    }
    payload["enabled_operators"] = list(config.enabled_operators)
    if config.initial_operator_weights is not None:
        payload["initial_operator_weights"] = dict(config.initial_operator_weights)
    return payload


def _static_diagnostics(instances):
    rows = []
    for instance_id, data in sorted(instances.items()):
        instance = data["bundle"].instance
        graph = data["graph"]
        for seed in (101, 102, 103, 104, 105):
            current = data[f"initial_{seed}"].solution
            actions = propose_joint_actions(graph, instance, current)
            for attempt, mode in ((0, "A"), (2, "A"), (1, "B"), (3, "B")):
                legacy_meta = {}
                ranked_meta = {}
                legacy = _select_joint_action_mask(
                    graph, instance, current, actions, attempt=attempt,
                    requested_mode=mode, selection_mode="legacy",
                    selection_metadata=legacy_meta,
                )
                ranked = _select_joint_action_mask(
                    graph, instance, current, actions, attempt=attempt,
                    requested_mode=mode, selection_mode="value_ranked",
                    selection_metadata=ranked_meta,
                )
                legacy_action, legacy_mask = legacy[0], legacy[1]
                ranked_action, ranked_mask = ranked[0], ranked[1]
                rows.append({
                    "instance_id": instance_id, "seed": seed,
                    "attempt": attempt, "requested_mode": mode, "candidate_count": len(actions),
                    "legacy_status": legacy[3], "value_ranked_status": ranked[3],
                    "legacy_q_in": legacy_action.get("q_in") if legacy_action else None,
                    "legacy_q_out": legacy_action.get("q_out") if legacy_action else None,
                    "ranked_q_in": ranked_action.get("q_in") if ranked_action else None,
                    "ranked_q_out": ranked_action.get("q_out") if ranked_action else None,
                    "same_selected_action": bool(legacy_action and ranked_action and
                        legacy_action.get("q_in") == ranked_action.get("q_in") and
                        legacy_action.get("q_out") == ranked_action.get("q_out") and
                        legacy[2] == ranked[2]),
                    "value_ranked_score": ranked_meta.get("selected_action_score"),
                    "value_ranked_rank": ranked_meta.get("selected_action_rank"),
                    "legacy_rank": ranked_meta.get("legacy_selected_action_rank"),
                    "score_components": ranked_meta.get("score_components"),
                    "score_time_s": ranked_meta.get("score_time_s"),
                    "legacy_mask_valid": bool(legacy_mask and legacy_mask.get("static_validation", {}).get("valid")),
                    "ranked_mask_valid": bool(ranked_mask and ranked_mask.get("static_validation", {}).get("valid")),
                    "score_mask_machine_check": _score_mask_machine_check(
                        ranked_action, ranked_meta.get("score_machine_domains"), ranked_mask
                    ),
                })
    return rows


def _pilot_record(instance_id, seed, data):
    instance = data["bundle"].instance
    graph = data["graph"]
    initial = data[f"initial_{seed}"].solution
    legacy, informative = reward_configs(seed)
    config = replace(informative, kg_joint_selection_mode="value_ranked")
    started = time.perf_counter()
    result = run_kg_alns(instance, config, initial_solution=initial, graph=graph)
    elapsed = time.perf_counter() - started
    best_payload, best_validation = _solution_record(instance, result.best_solution)
    current_payload, current_validation = _solution_record(instance, result.current_solution)
    trace = list(result.trace)
    kg_rows = [row for row in trace if row.get("operator") == "kg_joint"]
    score_times = [float(row.get("score_time_s") or 0.0) for row in kg_rows]
    return {
        "schema": "KGJointB1Pilot/v1", "instance_id": instance_id,
        "instance_hash": data["bundle"].instance_hash, "seed": seed,
        "algorithm": "B1_VALUE_RANKED", "algorithm_config": _config_payload(config),
        "initial_solution_sha256": canonical_hash(solution_to_dict(initial)),
        "status": result.status, "iterations": result.iterations,
        "alns_time_s": elapsed, "best_cmax": result.best_solution.reported_makespan if result.best_solution else None,
        "best_recovery_count": result.best_solution.reported_recovery_count if result.best_solution else None,
        "validation_ok": best_validation is not None and current_validation is not None,
        "best_validation": best_validation, "current_validation": current_validation,
        "best_solution": best_payload, "current_solution": current_payload,
        "trace_counts": _trace_counts(trace), "trace": trace,
        "kg_joint_calls": len(kg_rows),
        "kg_joint_same_as_current": sum(bool(row.get("candidate_same_as_current")) for row in kg_rows),
        "kg_joint_actual_route_changes": sum(bool(row.get("actual_route_change")) for row in kg_rows),
        "kg_joint_actual_assignment_changes": sum((row.get("actual_decision_changes") or {}).get("assignment_changes", 0) > 0 for row in kg_rows),
        "kg_joint_actual_recovery_changes": sum((row.get("actual_decision_changes") or {}).get("recovery_changes", 0) > 0 for row in kg_rows),
        "kg_joint_best_updates": sum(bool(row.get("best_updated")) for row in kg_rows),
        "avg_score_time_s": sum(score_times) / len(score_times) if score_times else 0.0,
        "avg_kg_joint_iteration_time_s": sum(float(row.get("kg_joint_iteration_time_s") or 0.0) for row in kg_rows) / len(kg_rows) if kg_rows else 0.0,
    }


def _build_protocol(source_protocol, instances) -> dict:
    return {
        "schema": "KGJointB1Pilot/v1", "source": str(SOURCE),
        "source_protocol_hash": canonical_hash(source_protocol),
        "source_runs_sha256": file_hash(SOURCE / "runs.jsonl"),
        "git_baseline": _git_head(), "python": sys.version,
        "platform": platform.platform(), "pilot_keys": [list(key) for key in PILOT_KEYS],
        "static_state_count": 40, "static_mode_checks": 80,
        "config_difference": "kg_joint_selection_mode: legacy -> value_ranked",
        "input_hashes": [
            {
                "instance_id": instance_id,
                "instance_hash": data["input"]["instance_hash"],
                "instance_file_sha256": data["input"]["instance_file_sha256"],
                "graph_file_sha256": data["input"]["graph_file_sha256"],
                "initial_solution_sha256": {
                    str(seed): canonical_hash(
                        solution_to_dict(data[f"initial_{seed}"].solution)
                    )
                    for seed in (101, 102, 103, 104, 105)
                },
            }
            for instance_id, data in sorted(instances.items())
        ],
    }


def run_smoke(output: str | Path):
    """Write a verified no-ALNS fixture for the pilot input/output path."""
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"output already exists: {target}")
    source_protocol, instances, _ = _validate_source(SOURCE)
    target.mkdir(parents=True)
    protocol = _build_protocol(source_protocol, instances)
    (target / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    instance_id, seed = PILOT_KEYS[0]
    initial = instances[instance_id][f"initial_{seed}"]
    record = {
        "schema": "KGJointB1PilotSmoke/v1", "instance_id": instance_id,
        "seed": seed, "initial_solution_sha256": canonical_hash(
            solution_to_dict(initial.solution)
        ),
        "initial_validation_ok": bool(initial.validation_ok),
        "alns_executed": False,
    }
    (target / "smoke_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return record


def run_pilot(output: str | Path = OUTPUT):
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"output already exists: {target}")
    source_protocol, instances, r1 = _validate_source(SOURCE)
    static = _static_diagnostics(instances)
    if any(not row["legacy_mask_valid"] or not row["ranked_mask_valid"] for row in static if row["legacy_status"] == "MASK_READY" and row["value_ranked_status"] == "MASK_READY"):
        raise ValueError("static mask validation failed")
    target.mkdir(parents=True)
    protocol = _build_protocol(source_protocol, instances)
    (target / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (target / "static_ranking_diagnostic.json").write_text(json.dumps(static, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    pilot = []
    for instance_id, seed in PILOT_KEYS:
        row = _pilot_record(instance_id, seed, instances[instance_id])
        pilot.append(row)
        with (target / "pilot_runs.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    paired = []
    for row in pilot:
        r2 = next(x for x in (json.loads(line) for line in (SOURCE.parent / "phase7_reward_comparison_v1" / "runs_informative.jsonl").read_text(encoding="utf-8").splitlines()) if x["instance_id"] == row["instance_id"] and int(x["seed"]) == row["seed"])
        cmax_diff = r2.get("best_cmax") - row.get("best_cmax") if r2.get("best_cmax") is not None and row.get("best_cmax") is not None else None
        rec_diff = r2.get("best_recovery_count") - row.get("best_recovery_count") if r2.get("best_recovery_count") is not None and row.get("best_recovery_count") is not None else None
        result = None if cmax_diff is None else ("R2_WIN" if cmax_diff < 0 else "B1_WIN" if cmax_diff > 0 else ("R2_WIN" if rec_diff < 0 else "B1_WIN" if rec_diff > 0 else "TIE"))
        paired.append({"instance_id": row["instance_id"], "seed": row["seed"], "r2_cmax": r2.get("best_cmax"), "b1_cmax": row.get("best_cmax"), "cmax_diff_r2_minus_b1": cmax_diff, "r2_recovery_count": r2.get("best_recovery_count"), "b1_recovery_count": row.get("best_recovery_count"), "recovery_diff_r2_minus_b1": rec_diff, "lexicographic_result": result, "b1_validation_ok": row["validation_ok"]})
    (target / "paired_comparison.csv").write_text("instance_id,seed,r2_cmax,b1_cmax,cmax_diff_r2_minus_b1,r2_recovery_count,b1_recovery_count,recovery_diff_r2_minus_b1,lexicographic_result,b1_validation_ok\n" + "\n".join(",".join(str(row.get(key, "")) for key in ("instance_id","seed","r2_cmax","b1_cmax","cmax_diff_r2_minus_b1","r2_recovery_count","b1_recovery_count","recovery_diff_r2_minus_b1","lexicographic_result","b1_validation_ok")) for row in paired) + "\n", encoding="utf-8")
    (target / "validation_report.json").write_text(json.dumps({"static_records": len(static), "static_masks_valid": all(row["legacy_mask_valid"] and row["ranked_mask_valid"] for row in static if row["legacy_status"] == "MASK_READY" and row["value_ranked_status"] == "MASK_READY"), "pilot_records": len(pilot), "pilot_valid": sum(bool(row["validation_ok"]) for row in pilot), "output_hashes": {name: _hash_json(target / name) for name in ("protocol.json", "static_ranking_diagnostic.json", "pilot_runs.jsonl", "paired_comparison.csv")}}, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return pilot, static


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUTPUT))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        run_smoke(args.output)
    else:
        run_pilot(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
