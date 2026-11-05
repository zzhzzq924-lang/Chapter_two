"""Reproducible small controlled pilot for the existing KG-ALNS mechanisms."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import j_rqs.kg_alns as kg_alns_module

from .joint_actions import propose_joint_actions
from .joint_action_masks import (
    _current_value,
    _model_variables,
    build_joint_action_mask,
    validate_joint_action_mask,
)
from .kg_alns import (
    KGALNSConfig,
    _joint_action_sort_key,
    _mask_candidate_violations,
    run_kg_alns,
)
from .knowledge_neighborhoods import NEIGHBORHOOD_TYPES
from .phase5_experiments import solution_from_dict, solution_to_dict
from .phase5_generator import instance_from_dict
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_local_repair import generate_neighborhood_candidate
from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_solver import (
    RecoveryScenario,
    RecoverySolverConfig,
    solve_recovery_instance,
)
from .recovery_validation import (
    recompute_recovery_metrics,
    validate_recovery_solution,
)


ROOT = Path(__file__).resolve().parents[1]
SOLVER_CONFIG = RecoverySolverConfig(
    workers=1, random_seed=101, time_limit_s=2
)


@dataclass(frozen=True, slots=True)
class PilotInputs:
    instance: RecoveryInstance
    initial: RecoverySolution
    graph: ProcessKnowledgeGraph
    hashes: dict
    paths: dict


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _issue_rows(issues) -> list[dict]:
    return [
        {"code": issue.code, "detail": issue.detail}
        for issue in issues
    ]


def _verified_solution(
    instance: RecoveryInstance, solution: RecoverySolution | None
) -> dict:
    if solution is None:
        return {
            "candidate_exists": False,
            "validation_ok": False,
            "validation_issues": [],
            "cmax": None,
            "recovery_count": None,
            "reported_metrics_match": None,
        }
    issues = validate_recovery_solution(instance, solution)
    cmax, recovery_count, _ = recompute_recovery_metrics(instance, solution)
    reported_match = (
        solution.reported_makespan == cmax
        and solution.reported_recovery_count == recovery_count
    )
    return {
        "candidate_exists": True,
        "validation_ok": not issues,
        "validation_issues": _issue_rows(issues),
        "cmax": cmax,
        "recovery_count": recovery_count,
        "reported_metrics_match": reported_match,
    }


def load_kim02_inputs(root: str | Path = ROOT) -> PilotInputs:
    root = Path(root)
    pool = root / "work/phase5_m2_state_pool"
    protocol_path = pool / "build_protocol.json"
    manifest_path = pool / "state_pool_manifest.csv"
    state_path = pool / "states/state_03.json"
    graph_path = root / "work/phase5_full_process_kg/kim02_full_process_graph.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    instance_path = Path(protocol["instance_path"])
    instance_hash = _sha256(instance_path)
    if instance_hash != protocol["instance_sha256"]:
        raise ValueError("KIM02 instance SHA-256 mismatch")
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["state_id"]: row for row in csv.DictReader(stream)}
    state_hash = _sha256(state_path)
    if state_hash != manifest["state_03"]["file_sha256"]:
        raise ValueError("state_03 SHA-256 mismatch")
    instance = instance_from_dict(
        json.loads(instance_path.read_text(encoding="utf-8"))["instance"]
    )
    initial = solution_from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    graph = ProcessKnowledgeGraph.load_json(graph_path)
    if graph.metadata.get("instance_id") != instance.instance_id:
        raise ValueError("graph instance_id mismatch")
    issues = validate_recovery_solution(instance, initial)
    if issues:
        raise ValueError(f"state_03 validation failed: {_issue_rows(issues)}")
    cmax, recovery_count, _ = recompute_recovery_metrics(instance, initial)
    if (cmax, recovery_count) != (263, 1):
        raise ValueError(
            f"state_03 metrics mismatch: {(cmax, recovery_count)} != (263, 1)"
        )
    if (
        initial.reported_makespan != cmax
        or initial.reported_recovery_count != recovery_count
    ):
        raise ValueError("state_03 reported metrics mismatch")
    return PilotInputs(
        instance=instance,
        initial=initial,
        graph=graph,
        hashes={
            "instance_sha256": instance_hash,
            "state_03_sha256": state_hash,
            "graph_sha256": _sha256(graph_path),
            "build_protocol_sha256": _sha256(protocol_path),
            "state_pool_manifest_sha256": _sha256(manifest_path),
        },
        paths={
            "instance": str(instance_path.resolve()),
            "state_03": str(state_path.resolve()),
            "graph": str(graph_path.resolve()),
            "build_protocol": str(protocol_path.resolve()),
            "state_pool_manifest": str(manifest_path.resolve()),
        },
    )


def build_t0_mask(
    instance: RecoveryInstance, initial: RecoverySolution
) -> dict:
    mask = {
        "instance_id": instance.instance_id,
        "timing_mode": "global_resequence",
        "fixed_y": [],
        "released_y": [],
        "fixed_other_x": [],
        "allowed_x": [],
        "fixed_other_q": [],
        "released_q": [],
    }
    target = {"y": "fixed_y", "x": "fixed_other_x", "q": "fixed_other_q"}
    for kind, variables in _model_variables(instance).items():
        for key, symbol in sorted(variables.items()):
            current = _current_value(initial, kind, key)
            mask[target[kind]].append({
                "variable_type": kind,
                "model_key": list(key),
                "model_symbol": symbol,
                "current_value": current,
                "fixed_value": current,
            })
    expected = _model_variables(instance)
    for kind, groups in {
        "y": ("fixed_y", "released_y"),
        "x": ("fixed_other_x", "allowed_x"),
        "q": ("fixed_other_q", "released_q"),
    }.items():
        keys = [tuple(row["model_key"]) for group in groups for row in mask[group]]
        if len(keys) != len(set(keys)) or set(keys) != set(expected[kind]):
            raise AssertionError(f"T0 {kind} variable coverage is not exact")
    return mask


def _decision_changes(before: RecoverySolution, after: RecoverySolution) -> dict:
    route_jobs = sorted(
        job for job in set(before.route_of_job) | set(after.route_of_job)
        if before.route_of_job.get(job) != after.route_of_job.get(job)
    )
    assignment_keys = sorted(
        key for key in set(before.assignment) | set(after.assignment)
        if before.assignment.get(key) != after.assignment.get(key)
    )
    start_keys = sorted(
        key for key in set(before.starts) | set(after.starts)
        if before.starts.get(key) != after.starts.get(key)
    )
    recovery_pairs = sorted(set(before.recovered) ^ set(after.recovered))
    return {
        "route_changes": len(route_jobs),
        "route_change_jobs": route_jobs,
        "assignment_changes": len(assignment_keys),
        "assignment_change_operations": [list(key) for key in assignment_keys],
        "recovery_changes": len(recovery_pairs),
        "recovery_change_pairs": [list(pair) for pair in recovery_pairs],
        "start_changes": len(start_keys),
        "start_change_operations": [list(key) for key in start_keys],
    }


def _audit_ok(audit: dict) -> bool:
    return (
        audit.get("status") == "APPLIED"
        and audit.get("coverage_exact") is True
        and audit.get("proto_constraints_verified") is True
    )


def _single_record(
    label: str,
    instance: RecoveryInstance,
    initial: RecoverySolution,
    candidate: RecoverySolution | None,
    *,
    solver_status: str,
    solver_time_s: float,
    mask: dict,
    audit: dict,
    scope_fallback: bool,
    requested_route_change=None,
    api_call_count: int = 1,
) -> dict:
    initial_metrics = _verified_solution(instance, initial)
    candidate_metrics = _verified_solution(instance, candidate)
    mask_violations = (
        list(_mask_candidate_violations(mask, candidate))
        if candidate is not None else []
    )
    changes = (
        _decision_changes(initial, candidate)
        if candidate is not None else None
    )
    counts = {
        "released_y": len(mask.get("released_y", [])),
        "released_x": len(mask.get("allowed_x", [])),
        "released_q": len(mask.get("released_q", [])),
        "fixed_y": len(mask.get("fixed_y", [])),
        "fixed_x": len(mask.get("fixed_other_x", [])),
        "fixed_q": len(mask.get("fixed_other_q", [])),
    }
    return {
        "group": label,
        "solver_status": solver_status,
        "repair_api_call_count": api_call_count,
        "candidate_exists": candidate is not None,
        "initial_cmax": initial_metrics["cmax"],
        "initial_recovery_count": initial_metrics["recovery_count"],
        "candidate_cmax": candidate_metrics["cmax"],
        "candidate_recovery_count": candidate_metrics["recovery_count"],
        "improvement": (
            initial_metrics["cmax"] - candidate_metrics["cmax"]
            if candidate is not None else None
        ),
        "released_variables": counts,
        "requested_route_change": (
            list(requested_route_change)
            if requested_route_change is not None else None
        ),
        "actual_decision_changes": changes,
        "solver_time_s": solver_time_s,
        "mask_audit": audit,
        "mask_audit_ok": _audit_ok(audit),
        "scope_fallback": scope_fallback,
        "independent_validation": candidate_metrics,
        "mask_candidate_violations": mask_violations,
        "candidate_solution": (
            solution_to_dict(candidate) if candidate is not None else None
        ),
    }


def run_single_step_experiments(inputs: PilotInputs) -> dict:
    instance, initial, graph = inputs.instance, inputs.initial, inputs.graph
    t0_mask = build_t0_mask(instance, initial)
    t0_audit = {}
    t0_outcome = solve_recovery_instance(
        instance, SOLVER_CONFIG,
        RecoveryScenario(hint_solution=initial),
        mask=t0_mask, mask_audit=t0_audit,
    )
    t0 = _single_record(
        "T0", instance, initial, t0_outcome.solution,
        solver_status=t0_outcome.status,
        solver_time_s=t0_outcome.wall_time_s,
        mask=t0_mask,
        audit=t0_audit,
        scope_fallback=False,
    )
    if not _audit_ok(t0_audit):
        raise AssertionError("T0 mask audit failed")
    if t0_outcome.solution is not None:
        changes = t0["actual_decision_changes"]
        if any(changes[key] for key in (
            "route_changes", "assignment_changes", "recovery_changes"
        )):
            raise AssertionError("T0 changed a fixed y/x/q decision")
        if not t0["independent_validation"]["validation_ok"]:
            raise AssertionError("T0 candidate failed independent validation")

    actions = sorted(
        propose_joint_actions(graph, instance, initial),
        key=_joint_action_sort_key,
    )
    selected_action = None
    mask_b = None
    route_change = None
    for action in actions:
        alternatives = sorted(
            (int(job_id), route["route_id"])
            for job_id, routes in action["alternative_routes"].items()
            for route in routes
        )
        for candidate_route in alternatives:
            try:
                candidate_mask = build_joint_action_mask(
                    graph, instance, initial, action,
                    route_change=candidate_route,
                )
            except ValueError as error:
                if str(error).startswith(("NO_ROUTE_CANDIDATE", "UNSUPPORTED_ROUTE")):
                    continue
                raise
            validate_joint_action_mask(instance, initial, candidate_mask)
            selected_action = action
            mask_b = candidate_mask
            route_change = candidate_route
            break
        if selected_action is not None:
            break
    mask_a = None
    if selected_action is None:
        for action in actions:
            mask_a = build_joint_action_mask(graph, instance, initial, action)
            validate_joint_action_mask(instance, initial, mask_a)
            selected_action = action
            break
    else:
        mask_a = build_joint_action_mask(
            graph, instance, initial, selected_action
        )
        validate_joint_action_mask(instance, initial, mask_a)

    records = {"T0": t0, "A": None, "B": None}
    if selected_action is None:
        records["A"] = {
            "group": "A", "status": "SKIPPED_NO_ACTION",
            "repair_api_call_count": 0, "candidate_exists": False,
            "candidate_cmax": None, "candidate_recovery_count": None,
            "improvement": None,
        }
        records["B"] = {
            "group": "B", "status": "SKIPPED_NO_ACTION",
            "repair_api_call_count": 0, "candidate_exists": False,
            "candidate_cmax": None, "candidate_recovery_count": None,
            "improvement": None,
        }
    else:
        audit_a = {}
        generated_a = generate_neighborhood_candidate(
            instance, initial, selected_action["related_jobs"], SOLVER_CONFIG,
            local_timing_mode="global_resequence",
            repair_scope_mode="knowledge_scoped_repair",
            mask=mask_a, mask_audit=audit_a,
        )
        records["A"] = _single_record(
            "A", instance, initial, generated_a.candidate,
            solver_status=generated_a.outcome.status,
            solver_time_s=generated_a.outcome.wall_time_s,
            mask=mask_a, audit=audit_a,
            scope_fallback=generated_a.scope_fallback,
        )
        records["A"]["action"] = {
            "q_in": selected_action["q_in"],
            "q_out": selected_action["q_out"],
            "related_jobs": selected_action["related_jobs"],
        }
        if mask_b is None:
            records["B"] = {
                "group": "B", "status": "SKIPPED_NO_ROUTE",
                "repair_api_call_count": 0, "candidate_exists": False,
                "candidate_cmax": None, "candidate_recovery_count": None,
                "improvement": None,
                "action": records["A"]["action"],
            }
        else:
            audit_b = {}
            generated_b = generate_neighborhood_candidate(
                instance, initial, selected_action["related_jobs"], SOLVER_CONFIG,
                local_timing_mode="global_resequence",
                repair_scope_mode="knowledge_scoped_repair",
                mask=mask_b, mask_audit=audit_b,
            )
            records["B"] = _single_record(
                "B", instance, initial, generated_b.candidate,
                solver_status=generated_b.outcome.status,
                solver_time_s=generated_b.outcome.wall_time_s,
                mask=mask_b, audit=audit_b,
                scope_fallback=generated_b.scope_fallback,
                requested_route_change=route_change,
            )
            records["B"]["action"] = records["A"]["action"]
        for label, generated, audit in (
            ("A", generated_a, audit_a),
            ("B", generated_b if mask_b is not None else None,
             audit_b if mask_b is not None else None),
        ):
            if generated is None:
                continue
            record = records[label]
            if not _audit_ok(audit) or generated.scope_fallback:
                raise AssertionError(f"{label} mask audit/scope failed")
            if generated.candidate is not None and (
                not record["independent_validation"]["validation_ok"]
                or record["mask_candidate_violations"]
                or record["candidate_recovery_count"] > instance.recovery_limit
            ):
                raise AssertionError(f"{label} candidate validation failed")

    ct = records["T0"].get("candidate_cmax")
    ca = records["A"].get("candidate_cmax")
    cb = records["B"].get("candidate_cmax")
    c0 = 263
    derived = {
        "T0_improvement": c0 - ct if ct is not None else None,
        "A_improvement": c0 - ca if ca is not None else None,
        "B_improvement": c0 - cb if cb is not None else None,
        "A_minus_T0": ct - ca if ct is not None and ca is not None else None,
        "B_minus_A": ca - cb if ca is not None and cb is not None else None,
    }
    return {
        "initial_solution_sha256": inputs.hashes.get("state_03_sha256"),
        "action_count": len(actions),
        "selected_action": records["A"].get("action"),
        "records": records,
        "derived_values": derived,
    }


def loop_configs() -> dict[str, tuple[KGALNSConfig, bool]]:
    common = dict(
        seed=101,
        max_iterations=4,
        total_time_limit_s=20,
        repair_time_limit_s=2,
        adaptive_weights=False,
        exploration_probability=0,
        stagnation_threshold=10,
        accept_equal=True,
    )
    return {
        "G1_Random": (
            KGALNSConfig(
                enabled_operators=("random",),
                compute_associations=False,
                **common,
            ),
            False,
        ),
        "G2_Legacy": (
            KGALNSConfig(
                enabled_operators=NEIGHBORHOOD_TYPES,
                compute_associations=True,
                **common,
            ),
            False,
        ),
        "G3_KG_Fixed": (
            KGALNSConfig(
                enabled_operators=("kg_joint",),
                kg_joint_route_policy="fixed",
                compute_associations=True,
                **common,
            ),
            True,
        ),
        "G4_KG_Route": (
            KGALNSConfig(
                enabled_operators=("kg_joint",),
                kg_joint_route_policy="single_route",
                compute_associations=True,
                **common,
            ),
            True,
        ),
        "G5_KG_Alternate": (
            KGALNSConfig(
                enabled_operators=("kg_joint",),
                kg_joint_route_policy="alternate",
                compute_associations=True,
                **common,
            ),
            True,
        ),
    }


def run_loop_experiments(inputs: PilotInputs) -> dict:
    groups = {}
    initial_payload = solution_to_dict(inputs.initial)
    for name, (config, uses_graph) in loop_configs().items():
        repair_calls = 0
        original_repair = kg_alns_module.generate_neighborhood_candidate

        def counted_repair(*args, **kwargs):
            nonlocal repair_calls
            repair_calls += 1
            return original_repair(*args, **kwargs)

        started = perf_counter()
        with patch(
            "j_rqs.kg_alns.generate_neighborhood_candidate",
            side_effect=counted_repair,
        ):
            result = run_kg_alns(
                inputs.instance,
                config,
                initial_solution=inputs.initial,
                graph=inputs.graph if uses_graph else None,
            )
        elapsed = perf_counter() - started
        current_check = _verified_solution(inputs.instance, result.current_solution)
        best_check = _verified_solution(inputs.instance, result.best_solution)
        if not (
            current_check["validation_ok"]
            and current_check["reported_metrics_match"]
            and best_check["validation_ok"]
            and best_check["reported_metrics_match"]
        ):
            raise AssertionError(f"{name} final solution validation failed")
        trace = list(result.trace)
        accepted_changes = {
            key: sum(
                int(row.get("actual_decision_changes", {}).get(key, 0))
                for row in trace if row.get("accepted") is True
            )
            for key in ("route_changes", "assignment_changes", "recovery_changes")
        }
        groups[name] = {
            "configuration": {
                "enabled_operators": list(config.enabled_operators),
                "compute_associations": config.compute_associations,
                "graph_supplied": uses_graph,
                "kg_joint_route_policy": config.kg_joint_route_policy,
                "seed": config.seed,
                "max_iterations": config.max_iterations,
                "total_time_limit_s": config.total_time_limit_s,
                "repair_time_limit_s": config.repair_time_limit_s,
                "adaptive_weights": config.adaptive_weights,
                "exploration_probability": config.exploration_probability,
                "stagnation_threshold": config.stagnation_threshold,
                "accept_equal": config.accept_equal,
            },
            "initial_solution": initial_payload,
            "initial_cmax": 263,
            "initial_recovery_count": 1,
            "best_cmax": best_check["cmax"],
            "best_recovery_count": best_check["recovery_count"],
            "iterations": result.iterations,
            "repair_api_call_count": repair_calls,
            "feasible_candidate_count": sum(
                row.get("candidate_feasible") is True for row in trace
            ),
            "accepted_count": sum(row.get("accepted") is True for row in trace),
            "best_update_count": sum(row.get("best_updated") is True for row in trace),
            "no_action_count": sum(
                row.get("kg_action_status") in (
                    "NO_JOINT_ACTION", "NO_SUPPORTED_ACTION", "NO_ROUTE_CANDIDATE"
                )
                for row in trace
            ),
            "accepted_decision_changes": accepted_changes,
            "total_time_s": result.total_time_s,
            "external_call_elapsed_s": elapsed,
            "termination_reason": result.termination_reason,
            "current_validation": current_check,
            "best_validation": best_check,
            "current_solution": solution_to_dict(result.current_solution),
            "best_solution": solution_to_dict(result.best_solution),
            "trace": trace,
        }
    return {
        "shared_initial_solution": initial_payload,
        "shared_graph_object_for_G3_G5": True,
        "groups": groups,
    }


def _compact_single(single: dict) -> dict:
    return {
        label: {
            key: record.get(key)
            for key in (
                "solver_status", "status", "candidate_exists", "initial_cmax",
                "candidate_cmax", "initial_recovery_count",
                "candidate_recovery_count", "improvement",
                "repair_api_call_count", "released_variables",
                "requested_route_change", "actual_decision_changes",
                "solver_time_s", "mask_audit_ok", "scope_fallback",
            )
        }
        for label, record in single["records"].items()
    }


def _compact_loops(loops: dict) -> dict:
    keys = (
        "initial_cmax", "initial_recovery_count", "best_cmax",
        "best_recovery_count", "iterations", "repair_api_call_count",
        "feasible_candidate_count", "accepted_count", "best_update_count",
        "no_action_count", "accepted_decision_changes", "total_time_s",
        "termination_reason",
    )
    return {
        name: {key: row[key] for key in keys}
        for name, row in loops["groups"].items()
    }


def run_controlled_pilot(
    output_directory: str | Path,
    *,
    root: str | Path = ROOT,
) -> dict:
    output = Path(output_directory)
    if output.exists():
        raise FileExistsError(f"output directory already exists: {output}")
    inputs = load_kim02_inputs(root)
    single = run_single_step_experiments(inputs)
    loops = run_loop_experiments(inputs)
    validation = {
        "input_validation_ok": True,
        "single_step_validation": {
            label: {
                "candidate_exists": row.get("candidate_exists"),
                "independent_validation_ok": row.get(
                    "independent_validation", {}
                ).get("validation_ok"),
                "reported_metrics_match": row.get(
                    "independent_validation", {}
                ).get("reported_metrics_match"),
                "mask_audit_ok": row.get("mask_audit_ok"),
                "mask_candidate_violations": row.get(
                    "mask_candidate_violations", []
                ),
            }
            for label, row in single["records"].items()
        },
        "loop_validation": {
            name: {
                "current": row["current_validation"],
                "best": row["best_validation"],
            }
            for name, row in loops["groups"].items()
        },
        "errors": [],
    }
    git_sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(root), text=True
    ).strip()
    protocol = {
        "experiment": "KG-ALNS controlled pilot v1",
        "git_sha": git_sha,
        "instance_id": inputs.instance.instance_id,
        "inputs": inputs.paths,
        "input_hashes": inputs.hashes,
        "single_step_configuration": asdict(SOLVER_CONFIG),
        "loop_configurations": {
            name: row["configuration"]
            for name, row in loops["groups"].items()
        },
        "no_retries": True,
    }
    comparison = {
        "single_step": _compact_single(single),
        "single_step_derived_values": single["derived_values"],
        "loop_groups": _compact_loops(loops),
    }
    output.mkdir(parents=True, exist_ok=False)
    payloads = {
        "protocol.json": protocol,
        "single_step_results.json": single,
        "loop_results.json": loops,
        "comparison_summary.json": comparison,
        "validation_report.json": validation,
    }
    for filename, payload in payloads.items():
        (output / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return comparison


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    run_controlled_pilot(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
