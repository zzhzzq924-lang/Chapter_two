"""Route-B feasibility and exact-mask diagnostics for frozen Phase 6 states."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

from .joint_action_masks import build_joint_action_mask, validate_joint_action_mask
from .joint_actions import propose_joint_actions
from .kg_alns import _select_joint_action_mask
from .phase5_experiments import load_shared_initial
from .phase5_generator import load_instance
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution

SEEDS = (101, 102, 103, 104, 105)
INSTANCE_LABELS = tuple(f"M{i:02d}" for i in range(1, 9))
SCHEMA = "KGRouteBDiagnostic/v1"


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNAVAILABLE"


def _initial_solution_hash(initial) -> str:
    from .phase5_experiments import solution_to_dict
    if initial.solution is None:
        return ""
    return canonical_hash(solution_to_dict(initial.solution))


def load_frozen_inputs(source: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    instances = {}
    for label in INSTANCE_LABELS:
        instance_id = f"KG_MED_{label}"
        row = next((x for x in protocol["inputs"] if x["instance_id"] == instance_id), None)
        if row is None:
            raise ValueError(f"protocol missing {instance_id}")
        instance_path = source / "instances" / f"{instance_id}.json"
        graph_path = source / "graphs" / f"{instance_id}.json"
        if file_hash(instance_path) != row["instance_file_sha256"]:
            raise ValueError(f"{instance_id}: instance SHA-256 mismatch")
        if file_hash(graph_path) != row["graph_file_sha256"]:
            raise ValueError(f"{instance_id}: graph SHA-256 mismatch")
        bundle = load_instance(instance_path)
        graph = ProcessKnowledgeGraph.load_json(graph_path)
        if bundle.instance_hash != row["instance_hash"] or graph.metadata.get("instance_id") != instance_id:
            raise ValueError(f"{instance_id}: semantic input identity mismatch")
        instances[instance_id] = {"bundle": bundle, "graph": graph, "input": row}

    run_rows = [json.loads(line) for line in (source / "runs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in run_rows:
        by_key.setdefault((row["instance_id"], int(row["seed"])), []).append(row)
    for instance_id in instances:
        for seed in SEEDS:
            initial_path = source / "initial_solutions" / f"{instance_id}_seed{seed}.json"
            initial = load_shared_initial(initial_path)
            if initial.solution is None or not initial.validation_ok:
                raise ValueError(f"{instance_id}/seed{seed}: initial solution unavailable or invalid")
            issues = validate_recovery_solution(instances[instance_id]["bundle"].instance, initial.solution)
            if issues:
                raise ValueError(f"{instance_id}/seed{seed}: independent validation failed: {issues}")
            actual_hash = _initial_solution_hash(initial)
            stored = json.loads(initial_path.read_text(encoding="utf-8"))
            if stored.get("solution_sha256") != actual_hash:
                raise ValueError(f"{instance_id}/seed{seed}: initial solution SHA-256 mismatch")
            rows = by_key.get((instance_id, seed), [])
            hashes = {row.get("initial_solution_sha256") for row in rows}
            if hashes != {actual_hash} or len(rows) != 3:
                raise ValueError(f"{instance_id}/seed{seed}: runs initial hashes do not agree")
            instances[instance_id][f"initial_{seed}"] = initial
    return protocol, instances


def _counts(mask: Mapping[str, Any] | None) -> dict[str, int | None]:
    if mask is None:
        return {"released_y": None, "allowed_x": None, "released_q": None}
    static = mask.get("static_validation", {})
    counts = static.get("counts", {})
    return {key: counts.get(key) for key in ("released_y", "allowed_x", "released_q")}


def _status_record(outcome, instance, initial, action_id, action, requested_route, mask, audit, forced):
    candidate = outcome.solution
    validation_ok = False
    candidate_cmax = None
    candidate_recovery = None
    actual_route_changed = None
    route_matches = None
    if candidate is not None:
        issues = validate_recovery_solution(instance, candidate)
        if not issues:
            cmax, recovery, _ = recompute_recovery_metrics(instance, candidate)
            validation_ok = True
            candidate_cmax = cmax
            candidate_recovery = recovery
            if requested_route is not None:
                job_id, new_route = requested_route
                actual_route_changed = candidate.route_of_job.get(job_id) != initial.solution.route_of_job.get(job_id)
                route_matches = candidate.route_of_job.get(job_id) == new_route
    force_audit = (audit or {}).get("diagnostic_force_route", {})
    counts = _counts(mask)
    return {
        "action_id": action_id, "q_in": action.get("q_in") if action else None,
        "q_out": action.get("q_out") if action else None,
        "old_route": initial.solution.route_of_job.get(requested_route[0]) if requested_route else None,
        "new_route": requested_route[1] if requested_route else None,
        "solver_status": outcome.status, "stage1_status": outcome.stage1_status,
        "stage2_status": outcome.stage2_status,
        "makespan_optimal": outcome.makespan_optimal,
        "recovery_count_optimal": outcome.recovery_count_optimal,
        "makespan_bound": outcome.makespan_bound,
        "recovery_count_bound": outcome.recovery_count_bound,
        "candidate_found": candidate is not None,
        "actual_route_changed": actual_route_changed,
        "actual_route_matches_requested": route_matches,
        "candidate_cmax": candidate_cmax,
        "candidate_recovery_count": candidate_recovery,
        "solver_wall_time_s": outcome.wall_time_s,
        "released_y": counts["released_y"], "released_x": counts["allowed_x"],
        "released_q": counts["released_q"],
        "mask_audit_status": (audit or {}).get("status", "NOT_APPLICABLE"),
        "mask_coverage_exact": (audit or {}).get("coverage_exact"),
        "proto_constraints_verified": (audit or {}).get("proto_constraints_verified"),
        "forced_route_constraint_verified": force_audit.get("forced_route_constraint_verified", False),
        "validation_ok": validation_ok,
        "requested_route_matches": route_matches if forced else None,
        "notes": list(outcome.notes),
        "mask_constraint_audit": audit or {},
    }


def _solve_diagnostic(instance, initial, action_id, action, requested_route, mask, *, force):
    audit: dict[str, Any] = {}
    config = RecoverySolverConfig(time_limit_s=5.0, workers=1, random_seed=101)
    if force:
        outcome = solve_recovery_instance(
            instance, config, RecoveryScenario(hint_solution=initial.solution),
            mask=mask, mask_audit=audit, diagnostic_force_route=requested_route,
        )
    else:
        outcome = solve_recovery_instance(
            instance, config, RecoveryScenario(hint_solution=initial.solution),
            mask=mask, mask_audit=audit,
        )
    return _status_record(instance=instance, initial=initial, outcome=outcome, action_id=action_id,
                          action=action, requested_route=requested_route, mask=mask,
                          audit=audit, forced=force)


def _solve_global(instance, initial, action_id, action, requested_route):
    audit = {}
    job_id, new_route = requested_route
    outcome = solve_recovery_instance(
        instance, RecoverySolverConfig(time_limit_s=5.0, workers=1, random_seed=101),
        RecoveryScenario(fixed_routes={job_id: new_route}, hint_solution=initial.solution),
    )
    return _status_record(instance=instance, initial=initial, outcome=outcome, action_id=action_id,
                          action=action, requested_route=requested_route, mask=None,
                          audit=audit, forced=True)


def _find_second_legal_route(graph, instance, initial_solution, action, primary_route):
    """Return the first additional legal B route in deterministic order."""
    alternatives = []
    for raw_job, rows in action.get("alternative_routes", {}).items():
        for row in rows:
            alternatives.append((int(raw_job), str(row["route_id"])))
    for candidate_route in sorted(set(alternatives)):
        if candidate_route == primary_route:
            continue
        try:
            alternate_mask = build_joint_action_mask(
                graph, instance, initial_solution, action,
                route_change=candidate_route,
            )
            validate_joint_action_mask(instance, initial_solution, alternate_mask)
        except ValueError as error:
            if str(error).startswith(("NO_ROUTE_CANDIDATE", "UNSUPPORTED_ROUTE")):
                continue
            raise
        return candidate_route, alternate_mask
    return None, None


def _skipped(action_id, action, reason):
    return {"action_id": action_id, "q_in": action.get("q_in") if action else None,
            "q_out": action.get("q_out") if action else None, "old_route": None,
            "new_route": None, "solver_status": "SKIPPED", "stage1_status": None,
            "stage2_status": None, "makespan_optimal": None,
            "recovery_count_optimal": None, "makespan_bound": None,
            "recovery_count_bound": None, "candidate_found": False,
            "actual_route_changed": None, "actual_route_matches_requested": None,
            "candidate_cmax": None, "candidate_recovery_count": None,
            "solver_wall_time_s": 0.0, "released_y": None, "released_x": None,
            "released_q": None, "mask_audit_status": "SKIPPED",
            "mask_coverage_exact": None, "proto_constraints_verified": None,
            "forced_route_constraint_verified": None, "validation_ok": False,
            "requested_route_matches": None, "notes": [reason],
            "mask_constraint_audit": {"reason": reason}}


def diagnose_state(instance_id, seed, data):
    bundle, graph, initial = data["bundle"], data["graph"], data[f"initial_{seed}"]
    instance = bundle.instance
    started = time.perf_counter()
    actions = propose_joint_actions(graph, instance, initial.solution)
    action, mask, route_change, selection_status = _select_joint_action_mask(
        graph, instance, initial.solution, actions, attempt=0, requested_mode="B"
    )
    action_elapsed = time.perf_counter() - started
    if action is None or mask is None or route_change is None:
        action_id = canonical_hash({"instance_id": instance_id, "seed": seed, "action": action, "status": selection_status})[:16]
        skipped = _skipped(action_id, action or {}, selection_status)
        return {"instance_id": instance_id, "seed": seed, "action_id": action_id,
                "selection_status": "SKIPPED", "selection_reason": selection_status,
                "action_generation_time_s": action_elapsed, "q_in": None,
                "q_out": None, "related_jobs": [], "current_routes": {},
                "requested_route": None, "released_counts": _counts(None),
                "diagnostics": {"D1": skipped, "D2": skipped, "D3": skipped, "D4": _skipped(action_id, action or {}, "no primary legal B route")}}

    primary_route = (int(route_change[0]), str(route_change[1]))
    action_id = canonical_hash({"instance_id": instance_id, "seed": seed, "action": action, "route_change": list(primary_route)})[:16]
    d1 = _solve_diagnostic(instance, initial, action_id, action, primary_route, mask, force=False)
    d2 = _solve_diagnostic(instance, initial, action_id, action, primary_route, mask, force=True)
    d3 = _solve_global(instance, initial, action_id, action, primary_route)

    d4 = _skipped(action_id, action, "no second legal B route")
    candidate_route, alternate_mask = _find_second_legal_route(
        graph, instance, initial.solution, action, primary_route,
    )
    if candidate_route is not None:
        alternate_id = canonical_hash({"instance_id": instance_id, "seed": seed, "action": action, "route_change": list(candidate_route)})[:16]
        d4 = _solve_diagnostic(instance, initial, alternate_id, action, candidate_route, alternate_mask, force=True)
    return {
        "instance_id": instance_id, "seed": seed, "action_id": action_id,
        "selection_status": "SELECTED", "selection_reason": "MASK_READY",
        "action_generation_time_s": action_elapsed, "q_in": action["q_in"],
        "q_out": action["q_out"], "related_jobs": action["related_jobs"],
        "current_routes": action["current_routes"], "requested_route": list(primary_route),
        "released_counts": _counts(mask), "action": action,
        "diagnostics": {"D1": d1, "D2": d2, "D3": d3, "D4": d4},
    }


def _protocol_payload(source, frozen_protocol, input_rows):
    return {
        "schema": SCHEMA, "source_directory": str(source),
        "source_protocol_hash": canonical_hash(frozen_protocol),
        "git_baseline": git_head(), "python": sys.version,
        "platform": platform.platform(), "seeds": list(SEEDS),
        "instances": list(INSTANCE_LABELS), "state_count": 40,
        "solver_config": {"workers": 1, "random_seed": 101, "time_limit_s": 5.0},
        "mode": "global_resequence", "requested_mode": "B",
        "input_hashes": input_rows,
    }


def append_jsonl(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False))
        handle.write("\n")
        handle.flush(); os.fsync(handle.fileno())


def run_diagnostic(output: str | Path) -> None:
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"diagnostic output already exists: {target}")
    source = Path("work/phase6_medium_benchmark_v1")
    frozen_protocol, frozen = load_frozen_inputs(source)
    target.mkdir(parents=True)
    input_rows = []
    for instance_id, data in frozen.items():
        input_rows.append({"instance_id": instance_id, "instance_hash": data["bundle"].instance_hash,
                           "instance_file_sha256": data["input"]["instance_file_sha256"],
                           "graph_file_sha256": data["input"]["graph_file_sha256"]})
    protocol = _protocol_payload(source, frozen_protocol, input_rows)
    protocol_hash = canonical_hash(protocol)
    protocol["protocol_hash"] = protocol_hash
    (target / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    runs_path = target / "diagnostic_runs.jsonl"
    for label in INSTANCE_LABELS:
        instance_id = f"KG_MED_{label}"
        for seed in SEEDS:
            row = diagnose_state(instance_id, seed, frozen[instance_id])
            row["protocol_hash"] = protocol_hash
            append_jsonl(runs_path, row)
            print(f"[{sum(1 for _ in runs_path.open(encoding='utf-8'))}/40] {instance_id} seed{seed} {row['selection_status']}", flush=True)
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    statuses = {label: {} for label in ("D1", "D2", "D3", "D4")}
    route_matches = {label: 0 for label in ("D2", "D3", "D4")}
    for row in rows:
        for label in statuses:
            status = row["diagnostics"][label]["solver_status"]
            statuses[label][status] = statuses[label].get(status, 0) + 1
            if label in route_matches and row["diagnostics"][label].get("candidate_found") and row["diagnostics"][label].get("actual_route_matches_requested"):
                route_matches[label] += 1
    summary = {"record_count": len(rows), "status_counts": statuses, "forced_route_valid_candidate_counts": route_matches,
               "selected_b_masks": sum(row["selection_status"] == "SELECTED" for row in rows),
               "skipped_b_masks": sum(row["selection_status"] == "SKIPPED" for row in rows)}
    (target / "comparison_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    report = {"protocol_hash": protocol_hash, "record_count": len(rows), "unique_instance_seed": len({(r["instance_id"], r["seed"]) for r in rows}),
              "all_input_checks_passed": True, "all_selected_candidates_validation_ok": all(
                  d.get("validation_ok") for r in rows for d in r["diagnostics"].values()
                  if d.get("solver_status") not in {"SKIPPED", "PRE_INFEASIBLE", "INFEASIBLE", "UNKNOWN"}
              ), "diagnostic_runs_sha256": file_hash(runs_path)}
    (target / "validation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    run_diagnostic(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
