"""Static rule coverage and bounded exact-mask repair smoke tests."""

import csv
import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from j_rqs.joint_actions import propose_joint_actions
from j_rqs.joint_action_masks import build_joint_action_mask, validate_joint_action_mask
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_local_repair import generate_neighborhood_candidate
from j_rqs.recovery_model import RecoverySolution
from j_rqs.recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from tests.test_recovery_model import category, instance, job, machine, operation, route


CONFIG = RecoverySolverConfig(workers=1, random_seed=101, time_limit_s=3)
ROOT = Path(__file__).resolve().parents[1]


def _sequential_solution(inst, routes, assignments, recovered):
    starts = {}
    cursor = 0
    for key, mid in sorted(assignments.items()):
        starts[key] = cursor
        cursor += inst.job(key[0]).route(key[1]).operation(key[2]).processing_time(mid)
    return RecoverySolution(routes, frozenset(recovered), assignments, starts, cursor, len(recovered), "synthetic_mask_test")


def _fixture(closure=False, guaranteed=False, unsupported=False):
    old = operation(1, "extra", ((1, 20), (4, 30)))
    new = operation(1, "target", ((2, 2),))
    second_ops = [operation(1, "target", ((2, 2), (3, 3)))]
    if guaranteed:
        second_ops.append(operation(2, "extra", ((1, 1), (4, 2))))
    jobs = [job(1, route("R01", old), route("R02", new)), job(2, route("R01", *second_ops))]
    categories = [category("extra"), category("target")]
    machines = [machine(1, "extra"), machine(2, "target"), machine(3, "target"), machine(4, "extra")]
    current = {"extra": frozenset({4}), "target": frozenset({3})}
    recoverable = {"extra": frozenset({1}), "target": frozenset({2})}
    recovered = {("extra", 1)}
    assignments = {(1, "R01", 1): 1, (2, "R01", 1): 3}
    if guaranteed:
        assignments[(2, "R01", 2)] = 1
    if closure:
        jobs[0] = job(1, route("R01", old, operation(2, "target", ((2, 2), (3, 3)))), route("R02", new))
        assignments[(1, "R01", 2)] = 3
        jobs.append(job(3, route("R01", operation(1, "out", ((5, 1), (6, 2))))))
        categories.append(category("out"))
        machines.extend([machine(5, "out"), machine(6, "out")])
        current["out"] = frozenset({6})
        recoverable["out"] = frozenset({5})
        recovered.add(("out", 5))
        assignments[(3, "R01", 1)] = 5
    if unsupported:
        new_machine = len(machines) + 1
        jobs[0] = job(1, route("R01", old), route("R02", new, operation(2, "unavailable", ((new_machine, 1),))))
        categories.append(category("unavailable"))
        machines.append(machine(new_machine, "unavailable"))
        recoverable["unavailable"] = frozenset({new_machine})
    inst = instance("SYNTHETIC_JOINT_MASK", tuple(jobs), tuple(machines), tuple(categories),
                    current, recoverable, len(recovered))
    solution = _sequential_solution(inst, {j.job_id: "R01" for j in jobs}, assignments, recovered)
    graph = ProcessKnowledgeGraph.from_recovery_instance(inst)
    actions = propose_joint_actions(graph, inst, solution)
    desired_out = ("out", 5) if closure else ("extra", 1)
    action = next(a for a in actions if tuple(a["q_out_key"]) == desired_out)
    return inst, graph, solution, action


def _released(mask, group):
    return {tuple(r["model_key"]) for r in mask[group]}


def _candidate_mask_violations(mask, solution):
    violations = []
    for group in ("fixed_y", "released_y", "fixed_other_x", "allowed_x", "fixed_other_q", "released_q"):
        for row in mask.get(group, []):
            key = tuple(row["model_key"])
            kind = row["variable_type"]
            if kind == "y":
                value = int(solution.route_of_job[key[0]] == key[1])
            elif kind == "q":
                value = int(key in solution.recovered)
            else:
                value = int(solution.assignment.get(key[:3]) == key[3])
            domain = [row["fixed_value"]] if group.startswith("fixed") else row["allowed_values"]
            if value not in domain:
                violations.append({"group": group, "key": list(key), "value": value})
    return violations


def _solve_once(inst, current, action, mask):
    audit = {}
    before = recompute_recovery_metrics(inst, current)[0]
    started = perf_counter()
    result = generate_neighborhood_candidate(
        inst, current, action["related_jobs"], CONFIG, local_timing_mode="global_resequence",
        repair_scope_mode="knowledge_scoped_repair", mask=mask, mask_audit=audit,
    )
    outcome = asdict(result.outcome)
    outcome.pop("solution")
    counts = mask["static_validation"]["counts"]
    row = {"mask_valid": mask["static_validation"]["valid"], "mask": mask, "outcome": outcome,
           "mask_audit": audit, "call_elapsed_s": perf_counter() - started,
           "candidate_returned": result.candidate is not None, "candidate_valid": False,
           "candidate_mask_valid": False, "validation_status": "NO_CANDIDATE",
           "route_actually_changed": None, "recovery_set_changed": None,
           "cmax_actually_improved": None, "before_cmax": before, "candidate_cmax": None,
           "cmax_improvement": None, "solver_status": outcome["status"],
           "solver_wall_time_s": outcome["wall_time_s"],
           "released_counts": {"y": counts["released_y"], "x": counts["allowed_x"],
                               "q": counts["released_q"]}}
    if result.candidate is not None:
        candidate = result.candidate
        issues = validate_recovery_solution(inst, candidate)
        mask_issues = _candidate_mask_violations(mask, candidate)
        after = recompute_recovery_metrics(inst, candidate)[0]
        valid = not issues and not mask_issues and result.feasible
        row.update(candidate_valid=not issues, candidate_mask_valid=not mask_issues,
                   validation_status="VALIDATED" if valid else "VALIDATION_FAILED",
                   independent_validation=[asdict(issue) for issue in issues],
                   fixed_mask_violations=mask_issues,
                   candidate_solution=solution_to_dict(candidate),
                   route_actually_changed=dict(candidate.route_of_job) != dict(current.route_of_job),
                   changed_route_jobs=[j for j in current.route_of_job if current.route_of_job[j] != candidate.route_of_job[j]],
                   before_cmax=before, candidate_cmax=after, cmax_improvement=before-after,
                   recovery_count=candidate.recovery_count,
                   recovery_set_changed=set(candidate.recovered) != set(current.recovered),
                   cmax_actually_improved=after < before)
    return row


class JointActionMaskTests(unittest.TestCase):
    def setUp(self):
        self.inst, self.graph, self.current, self.action = _fixture()

    def build(self, route_change=None):
        return build_joint_action_mask(self.graph, self.inst, self.current, self.action, route_change)

    def test_mode_a_fixed_routes_and_original_allowed(self):
        mask = self.build()
        self.assertEqual(mask["released_y"], [])
        self.assertEqual(len(mask["fixed_y"]), 3)
        self.assertTrue(validate_joint_action_mask(self.inst, self.current, mask)["current_solution_allowed"])
        self.assertEqual(_candidate_mask_violations(mask, self.current), [])
        self.assertEqual(_released(mask, "released_q"), {("target", 2), ("extra", 1)})

    def test_mode_b_old_assignments_and_new_route(self):
        mask = self.build((1, "R02"))
        self.assertEqual(_released(mask, "released_y"), {(1, "R01"), (1, "R02")})
        for key, machine_id in self.current.assignment.items():
            if key[0] == 1:
                self.assertIn((*key, machine_id), _released(mask, "allowed_x"))
        self.assertIn((1, "R02", 1, 2), _released(mask, "allowed_x"))
        self.assertEqual(_candidate_mask_violations(mask, self.current), [])

    def test_complete_unique_partition_and_budget(self):
        for route_change in (None, (1, "R02")):
            mask = self.build(route_change)
            self.assertEqual(mask["dependency_evidence"]["budget"]["B"], self.inst.recovery_limit)
            for groups in (("fixed_y", "released_y"), ("fixed_other_x", "allowed_x"), ("fixed_other_q", "released_q")):
                keys = [tuple(row["model_key"]) for group in groups for row in mask[group]]
                self.assertEqual(len(keys), len(set(keys)))
            self.assertTrue(validate_joint_action_mask(self.inst, self.current, mask)["valid"])

    def test_q_out_users_fully_reassigned(self):
        mask = self.build()
        self.assertEqual(mask["dependency_evidence"]["q_out_actual_users"], [[1, "R01", 1]])
        self.assertTrue({(1, "R01", 1, 1), (1, "R01", 1, 4)} <= _released(mask, "allowed_x"))

    def test_lost_user_closure_and_guaranteed_user(self):
        for guaranteed in (False, True):
            with self.subTest(guaranteed=guaranteed):
                inst, graph, current, action = _fixture(closure=True, guaranteed=guaranteed)
                fixed = build_joint_action_mask(graph, inst, current, action)
                self.assertNotIn(("extra", 1), _released(fixed, "released_q"))
                switched = build_joint_action_mask(graph, inst, current, action, (1, "R02"))
                self.assertEqual(("extra", 1) in _released(switched, "released_q"), not guaranteed)
                if not guaranteed:
                    extra = next(r for r in switched["released_q"] if r["model_key"] == ["extra", 1])
                    self.assertIn("RECOVERED_QUALIFICATION_LOST_USER", extra["release_reasons"])

    def test_unauthorized_recovery_fixed_zero(self):
        inst, graph, current, action = _fixture(unsupported=True)
        mask = build_joint_action_mask(graph, inst, current, action)
        for row in mask["fixed_other_q"]:
            self.assertEqual(row["fixed_value"], int(tuple(row["model_key"]) in current.recovered))

    def test_unsupported_route_rejected(self):
        inst, graph, current, action = _fixture(unsupported=True)
        with self.assertRaisesRegex(ValueError, "UNSUPPORTED_ROUTE"):
            build_joint_action_mask(graph, inst, current, action, (1, "R02"))

    def test_invalid_route_and_qualification_rejected(self):
        for route_change in ((1, "missing"), (1, "R01"), (99, "R02")):
            with self.subTest(route_change=route_change), self.assertRaises(ValueError):
                self.build(route_change)
        action = deepcopy(self.action)
        action["q_in_key"] = ["missing", 999]
        with self.assertRaisesRegex(ValueError, "Invalid q_in"):
            build_joint_action_mask(self.graph, self.inst, self.current, action)

    def test_missing_actual_user_and_alternative_rejected(self):
        for field in ("q_out_actual_users", "exchange_reassignments"):
            action = deepcopy(self.action)
            action["state_evidence"][field] = []
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_joint_action_mask(self.graph, self.inst, self.current, action)
        action = deepcopy(self.action)
        action["state_evidence"]["exchange_reassignments"][0].pop("alternative_machine")
        with self.assertRaisesRegex(ValueError, "alternative machine"):
            build_joint_action_mask(self.graph, self.inst, self.current, action)
        action = deepcopy(self.action)
        action["state_evidence"].pop("q_out_actual_users")
        with self.assertRaisesRegex(ValueError, "Missing q_out"):
            build_joint_action_mask(self.graph, self.inst, self.current, action)

    def test_route_without_either_eligibility_condition(self):
        changed = replace(self.inst, jobs=(self.inst.job(1), job(2, self.inst.job(2).route("R01"),
            route("R02", operation(1, "extra", ((4, 1),))))))
        graph = ProcessKnowledgeGraph.from_recovery_instance(changed)
        action = propose_joint_actions(graph, changed, self.current)[0]
        with self.assertRaisesRegex(ValueError, "NO_ROUTE_CANDIDATE"):
            build_joint_action_mask(graph, changed, self.current, action, (2, "R02"))

    def test_new_route_machine_cap_and_tie_break(self):
        options = ((2, 2), (3, 5), (4, 3), (5, 5), (6, 1))
        inst = instance("THREE_MACHINE_CATEGORIES", (
            job(1, route("R01", operation(1, "extra", ((1, 20), (3, 30)))),
                route("R02", operation(1, "target", options))),
            job(2, route("R01", operation(1, "target", options), operation(2, "target", options)))),
            tuple(machine(m, "extra", "target") for m in range(1, 7)),
            (category("extra"), category("target")),
            {"extra": frozenset({3}), "target": frozenset({3, 5})},
            {"extra": frozenset({1}), "target": frozenset({2, 4, 6})}, 3)
        current = _sequential_solution(inst, {1: "R01", 2: "R01"},
            {(1, "R01", 1): 1, (2, "R01", 1): 4, (2, "R01", 2): 6},
            {("extra", 1), ("target", 4), ("target", 6)})
        graph = ProcessKnowledgeGraph.from_recovery_instance(inst)
        action = next(a for a in propose_joint_actions(graph, inst, current) if a["q_out_key"] == ["extra", 1])
        mask = build_joint_action_mask(graph, inst, current, action, (1, "R02"))
        allowed = {key[3] for key in _released(mask, "allowed_x") if key[:3] == (1, "R02", 1)}
        self.assertEqual(allowed, {2, 3, 6})

    def test_graph_mismatches_rejected(self):
        graph = deepcopy(self.graph)
        graph.nodes[graph.qualification_node("target", 2)].attributes["h"] = False
        with self.assertRaisesRegex(ValueError, "qualification mismatch"):
            build_joint_action_mask(graph, self.inst, self.current, self.action)
        graph = deepcopy(self.graph)
        edge = next(e for e in graph.edges if e.relation_type == "OPERATION_CANDIDATE_ON_MACHINE")
        edge.attributes["processing_time"] += 1
        with self.assertRaisesRegex(ValueError, "operation mismatch"):
            build_joint_action_mask(graph, self.inst, self.current, self.action)
        graph = deepcopy(self.graph)
        graph.add_edge(graph.recovery_operation_node(1, "R01", 1), "OPERATION_PRECEDES_OPERATION",
                       graph.recovery_operation_node(1, "R01", 1))
        with self.assertRaisesRegex(ValueError, "precedence mismatch"):
            build_joint_action_mask(graph, self.inst, self.current, self.action)

    def test_static_validator_rejects_tampering(self):
        mask = self.build()
        duplicate = deepcopy(mask)
        duplicate["fixed_y"].append(deepcopy(duplicate["fixed_y"][0]))
        missing = deepcopy(mask)
        missing["fixed_y"].pop()
        conflict = deepcopy(mask)
        conflict["fixed_y"][0]["fixed_value"] = 1 - conflict["fixed_y"][0]["fixed_value"]
        for changed in (duplicate, missing, conflict):
            with self.assertRaises(ValueError):
                validate_joint_action_mask(self.inst, self.current, changed)

    def test_legacy_mask_without_released_y(self):
        mask = self.build()
        mask.pop("released_y")
        audit = {}
        result = solve_recovery_instance(self.inst, CONFIG, RecoveryScenario(hint_solution=self.current),
                                         mask=mask, mask_audit=audit)
        self.assertIsNotNone(result.solution)
        self.assertEqual(validate_recovery_solution(self.inst, result.solution), ())
        self.assertTrue(audit["coverage_exact"])

    def test_synthetic_route_switch_and_improvement(self):
        mask = self.build((1, "R02"))
        row = _solve_once(self.inst, self.current, self.action, mask)
        self.assertTrue(row["mask_valid"])
        self.assertTrue(row["candidate_valid"])
        self.assertTrue(row["route_actually_changed"])
        self.assertEqual(row["candidate_solution"]["route_of_job"]["1"], "R02")
        self.assertTrue(row["cmax_actually_improved"])
        self.assertEqual(row["mask_audit"]["counts"]["released_y"], 2)
        self.assertTrue(row["mask_audit"]["proto_constraints_verified"])

    def test_action_state_snapshot_accepts_current_action(self):
        self.assertTrue(self.build()["static_validation"]["valid"])

    def test_action_state_snapshot_rejects_stale_and_accepts_regenerated(self):
        shifted = RecoverySolution(
            dict(self.current.route_of_job), self.current.recovered, dict(self.current.assignment),
            {key: start + 1 for key, start in self.current.starts.items()},
            recompute_recovery_metrics(self.inst, self.current)[0] + 1,
            self.current.recovery_count, "legal_shifted_schedule",
        )
        self.assertEqual(validate_recovery_solution(self.inst, shifted), ())
        with self.assertRaisesRegex(ValueError, "^STALE_JOINT_ACTION$"):
            build_joint_action_mask(self.graph, self.inst, shifted, self.action)
        regenerated = propose_joint_actions(self.graph, self.inst, shifted)
        fresh = next(action for action in regenerated if action["q_in_key"] == self.action["q_in_key"]
                     and action["q_out_key"] == self.action["q_out_key"])
        self.assertTrue(build_joint_action_mask(self.graph, self.inst, shifted, fresh)["static_validation"]["valid"])

    def test_solver_closes_recovery_after_last_user_switches_route(self):
        mask = self.build((1, "R02"))
        self.assertIn(("extra", 1), _released(mask, "released_q"))
        row = _solve_once(self.inst, self.current, self.action, mask)
        self.assertEqual(row["solver_status"], "OPTIMAL")
        self.assertEqual(row["validation_status"], "VALIDATED")
        candidate = solution_from_dict(row["candidate_solution"])
        self.assertNotIn(("extra", 1), candidate.recovered)
        self.assertEqual(candidate.route_of_job[1], "R02")
        self.assertEqual(_candidate_mask_violations(mask, candidate), [])
        self.assertEqual(validate_recovery_solution(self.inst, candidate), ())

    def test_solver_keeps_recovery_with_guaranteed_fixed_user(self):
        inst, graph, current, action = _fixture(closure=True, guaranteed=True)
        mask = build_joint_action_mask(graph, inst, current, action, (1, "R02"))
        self.assertNotIn(("extra", 1), _released(mask, "released_q"))
        fixed = next(row for row in mask["fixed_other_q"] if row["model_key"] == ["extra", 1])
        self.assertEqual(fixed["fixed_value"], 1)
        row = _solve_once(inst, current, action, mask)
        self.assertIn(row["solver_status"], ("OPTIMAL", "FEASIBLE"))
        self.assertEqual(row["validation_status"], "VALIDATED")
        candidate = solution_from_dict(row["candidate_solution"])
        self.assertIn(("extra", 1), candidate.recovered)
        self.assertEqual(candidate.assignment[(2, "R01", 2)], 1)
        self.assertLessEqual(candidate.recovery_count, inst.recovery_limit)
        self.assertEqual(_candidate_mask_violations(mask, candidate), [])
        self.assertEqual(validate_recovery_solution(inst, candidate), ())

    def test_solver_rejects_invalid_released_y_before_solve(self):
        original = self.build((1, "R02"))
        for change in ("missing", "duplicate", "domain", "current", "symbol", "type"):
            mask = deepcopy(original)
            if change == "missing":
                mask["released_y"].pop()
            elif change == "duplicate":
                mask["released_y"].append(deepcopy(mask["released_y"][0]))
            elif change == "domain":
                mask["released_y"][0]["allowed_values"] = [1]
            elif change == "current":
                mask["released_y"][0]["current_value"] = 1 - mask["released_y"][0]["current_value"]
            elif change == "symbol":
                mask["released_y"][0]["model_symbol"] = "not_a_model_variable"
            else:
                mask["released_y"] = None
            with self.subTest(change=change), patch("j_rqs.recovery_solver._new_solver", side_effect=AssertionError("Solver must not start")):
                with self.assertRaises(ValueError):
                    solve_recovery_instance(self.inst, CONFIG, RecoveryScenario(hint_solution=self.current), mask=mask)


def run_kim02_smoke(output_directory):
    """Three independent states, at most one solve per mode and state."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    graph_path = ROOT / "work/phase5_full_process_kg/kim02_full_process_graph.json"
    pool = ROOT / "work/phase5_m2_state_pool"
    protocol_path = pool / "build_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    instance_path = Path(protocol["instance_path"])
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if sha(instance_path) != protocol["instance_sha256"]:
        raise AssertionError("Instance hash mismatch")
    inst = instance_from_dict(json.loads(instance_path.read_text(encoding="utf-8"))["instance"])
    graph = ProcessKnowledgeGraph.load_json(graph_path)
    graph_before = json.dumps(graph.to_dict(), sort_keys=True)
    with (pool / "state_pool_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {r["state_id"]: r for r in csv.DictReader(stream)}
    records = []
    for state_id in ("state_00", "state_02", "state_03"):
        state_path = pool / "states" / (state_id + ".json")
        if sha(state_path) != manifest[state_id]["file_sha256"]:
            raise AssertionError("State hash mismatch")
        current = solution_from_dict(json.loads(state_path.read_text(encoding="utf-8")))
        if validate_recovery_solution(inst, current):
            raise AssertionError("Invalid smoke input")
        actions = propose_joint_actions(graph, inst, current)
        mask_a, action = None, None
        rejected = []
        for candidate_action in actions:
            try:
                mask_a = build_joint_action_mask(graph, inst, current, candidate_action)
                action = candidate_action
                break
            except ValueError as error:
                rejected.append(str(error))
        entry = {"state_id": state_id, "input_file_sha256": sha(state_path), "action_count": len(actions),
                 "rejected_actions": rejected, "graph_object_id": id(graph)}
        if action is None:
            entry.update(status="SKIPPED", reason="NO_STATIC_ACTION", mode_A=None, mode_B=None)
        else:
            entry.update(q_in=action["q_in"], q_out=action["q_out"], mode_A=_solve_once(inst, current, action, mask_a))
            mask_b = None
            route_rejections = []
            for job_id in sorted(int(j) for j in action["alternative_routes"]):
                for alternative in sorted(action["alternative_routes"][str(job_id)], key=lambda r: r["route_id"]):
                    try:
                        mask_b = build_joint_action_mask(graph, inst, current, action, (job_id, alternative["route_id"]))
                        break
                    except ValueError as error:
                        if not str(error).startswith(("NO_ROUTE_CANDIDATE", "UNSUPPORTED_ROUTE")):
                            raise
                        route_rejections.append(str(error))
                if mask_b is not None:
                    break
            entry["route_candidate_rejections"] = route_rejections
            entry["mode_B"] = _solve_once(inst, current, action, mask_b) if mask_b is not None else {
                "status": "SKIPPED", "reason": "NO_ROUTE_CANDIDATE"}
        records.append(entry)
        with (output / (state_id + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(entry, stream, ensure_ascii=False, indent=2)
    synthetic, synthetic_graph, current, action = _fixture()
    mask_b = build_joint_action_mask(synthetic_graph, synthetic, current, action, (1, "R02"))
    proof = _solve_once(synthetic, current, action, mask_b)
    if not all(proof[k] for k in ("mask_valid", "candidate_valid", "route_actually_changed", "cmax_actually_improved")):
        raise AssertionError("Synthetic route-switch proof failed")
    with (output / "synthetic_route_switch.json").open("x", encoding="utf-8") as stream:
        json.dump(proof, stream, ensure_ascii=False, indent=2)
    if json.dumps(graph.to_dict(), sort_keys=True) != graph_before:
        raise AssertionError("Graph changed during smoke")
    experiments = []
    raw_files = {}
    for record in records:
        raw_path = output / f"{record['state_id']}.json"
        raw_files[record["state_id"]] = {"path": str(raw_path.resolve()), "sha256": sha(raw_path)}
        for mode_name, mode_label in (("mode_A", "A"), ("mode_B", "B")):
            run = record.get(mode_name) or {}
            experiments.append({
                "state_id": record["state_id"], "mode": mode_label,
                "current_cmax": run.get("before_cmax"),
                "solver_status": run.get("solver_status", run.get("status", "SKIPPED")),
                "candidate_found": run.get("candidate_returned", False),
                "independent_validation_passed": run.get("candidate_valid", False),
                "exact_mask_validation_passed": run.get("candidate_mask_valid", False),
                "validation_status": run.get("validation_status", run.get("status", "SKIPPED")),
                "route_changed": run.get("route_actually_changed"),
                "recovery_set_changed": run.get("recovery_set_changed"),
                "candidate_cmax": run.get("candidate_cmax"),
                "cmax_improvement": run.get("cmax_improvement"),
                "solver_wall_time_s": run.get("solver_wall_time_s"),
                "call_elapsed_s": run.get("call_elapsed_s"),
                "released_variables": run.get("released_counts"),
                "q_in": record.get("q_in"), "q_out": record.get("q_out"),
                "raw_record_path": str(raw_path.resolve()), "raw_record_sha256": sha(raw_path),
                "failure_reason": run.get("reason"),
            })
    summary = {"configuration": {"workers": 1, "random_seed": 101, "time_limit_s": 3,
                                  "scope": "restricted_neighborhood_not_global_KIM02_optimum"},
               "graph_sha256": sha(graph_path), "raw_record_files": raw_files,
               "experiment_count": len(experiments), "experiments": experiments}
    with (output / "validation_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    unittest.main()
