"""Bounded integration tests for the dynamic joint-action ALNS operator."""

import csv
import hashlib
import json
import time
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import j_rqs.kg_alns as kg_alns_module
from j_rqs.joint_actions import propose_joint_actions
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_model import RecoverySolution
from j_rqs.recovery_validation import (
    recompute_recovery_metrics,
    validate_recovery_solution,
)
from tests.test_joint_action_masks import _fixture
from tests.test_kg_alns import trivial_case
from tests.test_recovery_model import category, instance, job, machine, operation, route


ROOT = Path(__file__).resolve().parents[1]


def _config(**overrides):
    values = dict(
        total_time_limit_s=3.0,
        max_iterations=1,
        initial_time_limit_s=0.2,
        repair_time_limit_s=0.5,
        enabled_operators=("kg_joint",),
        adaptive_weights=False,
        exploration_probability=0.0,
        stagnation_threshold=20,
        seed=101,
    )
    values.update(overrides)
    return KGALNSConfig(**values)


def _signature(solution):
    return (
        tuple(sorted(solution.route_of_job.items())),
        tuple(sorted(solution.recovered)),
        tuple(sorted(solution.assignment.items())),
        tuple(sorted(solution.starts.items())),
    )


class KGJointALNSIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.inst, self.graph, self.current, self.action = _fixture()

    def assert_valid_result(self, result):
        self.assertEqual(result.validation_issues, ())
        self.assertEqual(
            validate_recovery_solution(self.inst, result.current_solution), ()
        )
        self.assertEqual(
            validate_recovery_solution(self.inst, result.best_solution), ()
        )

    def test_legacy_operator_path_remains_compatible(self):
        self.assertNotIn("kg_joint", KGALNSConfig().enabled_operators)
        self.assertEqual(
            _config(enabled_operators=("random", "kg_joint")).enabled_operators,
            ("random", "kg_joint"),
        )
        result = run_kg_alns(
            self.inst,
            _config(enabled_operators=("random",), max_iterations=2),
            initial_solution=self.current,
        )
        self.assertEqual(result.iterations, 2)
        self.assertTrue(all(row["operator"] == "random" for row in result.trace))
        self.assertTrue(all("kg_action_status" not in row for row in result.trace))
        self.assert_valid_result(result)

    def test_kg_only_three_rounds_use_latest_current_and_alternate_modes(self):
        observed = []
        original = propose_joint_actions

        def recording_proposals(graph, instance, current):
            observed.append(_signature(current))
            return original(graph, instance, current)

        with patch("j_rqs.kg_alns.propose_joint_actions", side_effect=recording_proposals):
            result = run_kg_alns(
                self.inst,
                _config(max_iterations=3, kg_joint_route_policy="alternate"),
                initial_solution=self.current,
                graph=self.graph,
            )
        self.assertEqual(result.iterations, 3)
        self.assertEqual(len(observed), 3)
        self.assertEqual(
            [row["kg_requested_mode"] for row in result.trace],
            ["A", "B", "A"],
        )
        self.assertNotEqual(observed[-1], observed[0])
        self.assert_valid_result(result)

    def test_fixed_mode_applies_exact_mask_with_all_y_fixed(self):
        result = run_kg_alns(
            self.inst, _config(kg_joint_route_policy="fixed"),
            initial_solution=self.current, graph=self.graph,
        )
        row = result.trace[0]
        self.assertEqual(row["kg_requested_mode"], "A")
        self.assertEqual(row["kg_actual_mode"], "A")
        self.assertEqual(row["kg_released_y"], 0)
        self.assertTrue(row["kg_mask_valid"])
        self.assertEqual(row["kg_mask_audit_status"], "APPLIED")
        self.assertIn(row["repair_status"], ("OPTIMAL", "FEASIBLE"))
        self.assertEqual(
            result.to_payload(self.inst)["trace"][0]["kg_actual_mode"], "A"
        )
        self.assert_valid_result(result)

    def test_single_route_mode_releases_two_y_and_updates_current(self):
        result = run_kg_alns(
            self.inst, _config(kg_joint_route_policy="single_route"),
            initial_solution=self.current, graph=self.graph,
        )
        row = result.trace[0]
        self.assertEqual(row["kg_actual_mode"], "B")
        self.assertEqual(row["kg_released_y"], 2)
        self.assertTrue(row["candidate_feasible"])
        self.assertTrue(row["accepted"])
        self.assertTrue(row["best_updated"])
        self.assertNotEqual(_signature(result.current_solution), _signature(self.current))
        self.assertLess(
            result.current_solution.reported_makespan,
            self.current.reported_makespan,
        )
        self.assert_valid_result(result)

    def test_no_action_never_calls_repair_and_records_zero_reward(self):
        inst, current = trivial_case()
        graph = ProcessKnowledgeGraph.from_recovery_instance(inst)
        with patch(
            "j_rqs.kg_alns.generate_neighborhood_candidate",
            side_effect=AssertionError("repair must not run"),
        ):
            result = run_kg_alns(
                inst, _config(max_iterations=3),
                initial_solution=current, graph=graph,
            )
        self.assertEqual(result.iterations, 3)
        self.assertTrue(all(row["kg_action_count"] == 0 for row in result.trace))
        self.assertTrue(all(row["kg_action_status"] == "NO_JOINT_ACTION" for row in result.trace))
        self.assertTrue(all(row["reward"] == 0 for row in result.trace))
        counters = result.operator_stats["counters"]["kg_joint"]
        self.assertEqual(
            (counters["uses"], counters["feasible"], counters["accepted"]),
            (3, 0, 0),
        )
        self.assertEqual(result.current_solution, current)
        self.assertEqual(result.best_solution, current)
        self.assertEqual(validate_recovery_solution(inst, result.best_solution), ())

    def test_graph_stale_action_and_illegal_mask_errors_are_not_hidden(self):
        with self.assertRaisesRegex(ValueError, "requires a ProcessKnowledgeGraph"):
            run_kg_alns(
                self.inst, _config(), initial_solution=self.current,
            )
        wrong_graph = deepcopy(self.graph)
        wrong_graph.metadata["instance_id"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "graph instance_id mismatch"):
            run_kg_alns(
                self.inst, _config(), initial_solution=self.current,
                graph=wrong_graph,
            )
        shifted = RecoverySolution(
            dict(self.current.route_of_job), self.current.recovered,
            dict(self.current.assignment),
            {key: start + 1 for key, start in self.current.starts.items()},
            recompute_recovery_metrics(self.inst, self.current)[0] + 1,
            self.current.recovery_count, "legal_shifted_schedule",
        )
        self.assertEqual(validate_recovery_solution(self.inst, shifted), ())
        with patch("j_rqs.kg_alns.propose_joint_actions", return_value=[self.action]):
            with self.assertRaisesRegex(ValueError, "STALE_JOINT_ACTION"):
                run_kg_alns(
                    self.inst, _config(), initial_solution=shifted,
                    graph=self.graph,
                )
        with patch(
            "j_rqs.kg_alns.build_joint_action_mask",
            side_effect=ValueError("Incomplete variable coverage"),
        ):
            with self.assertRaisesRegex(ValueError, "Incomplete variable coverage"):
                run_kg_alns(
                    self.inst, _config(), initial_solution=self.current,
                    graph=self.graph,
                )

    def test_unsupported_mode_b_does_not_fall_back_to_mode_a(self):
        inst, graph, current, _ = _fixture(unsupported=True)
        with patch(
            "j_rqs.kg_alns.generate_neighborhood_candidate",
            side_effect=AssertionError("repair must not run"),
        ):
            result = run_kg_alns(
                inst, _config(kg_joint_route_policy="single_route"),
                initial_solution=current, graph=graph,
            )
        row = result.trace[0]
        self.assertEqual(row["kg_requested_mode"], "B")
        self.assertIsNone(row["kg_actual_mode"])
        self.assertEqual(row["kg_action_status"], "NO_SUPPORTED_ACTION")
        self.assertEqual(row["reward"], 0)
        no_route_instance = instance(
            "NO_ROUTE_JOINT_ACTION",
            (
                job(1, route("R01", operation(1, "target", ((1, 2), (2, 2))))),
                job(2, route("R01", operation(1, "target", ((1, 2), (2, 2))))),
            ),
            (machine(1, "target"), machine(2, "target")),
            (category("target"),),
            {"target": frozenset({2})},
            {"target": frozenset({1})},
            1,
        )
        no_route_current = RecoverySolution(
            {1: "R01", 2: "R01"}, frozenset(),
            {(1, "R01", 1): 2, (2, "R01", 1): 2},
            {(1, "R01", 1): 0, (2, "R01", 1): 2},
            4, 0, "no_route_current",
        )
        no_route_graph = ProcessKnowledgeGraph.from_recovery_instance(
            no_route_instance
        )
        with patch(
            "j_rqs.kg_alns.generate_neighborhood_candidate",
            side_effect=AssertionError("repair must not run"),
        ):
            result = run_kg_alns(
                no_route_instance,
                _config(kg_joint_route_policy="single_route"),
                initial_solution=no_route_current, graph=no_route_graph,
            )
        self.assertEqual(
            result.trace[0]["kg_action_status"], "NO_ROUTE_CANDIDATE"
        )

    def test_time_exhausted_after_action_generation_does_not_start_repair(self):
        original = propose_joint_actions

        def slow_proposals(graph, instance, current):
            time.sleep(0.12)
            return original(graph, instance, current)

        with patch("j_rqs.kg_alns.propose_joint_actions", side_effect=slow_proposals):
            with patch(
                "j_rqs.kg_alns.generate_neighborhood_candidate",
                side_effect=AssertionError("repair must not start after deadline"),
            ):
                result = run_kg_alns(
                    self.inst,
                    _config(total_time_limit_s=0.1),
                    initial_solution=self.current,
                    graph=self.graph,
                )
        self.assertEqual(result.iterations, 1)
        self.assertEqual(
            result.trace[0]["kg_action_status"], "TIME_LIMIT_BEFORE_REPAIR"
        )
        self.assertEqual(result.termination_reason, "time_limit")


def run_kim02_joint_loop_smoke(output_directory):
    """Run the bounded four-iteration KIM02 loop and save compact local evidence."""
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    pool = ROOT / "work/phase5_m2_state_pool"
    protocol_path = pool / "build_protocol.json"
    manifest_path = pool / "state_pool_manifest.csv"
    graph_path = ROOT / "work/phase5_full_process_kg/kim02_full_process_graph.json"
    state_path = pool / "states/state_03.json"
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    instance_path = Path(protocol["instance_path"])
    if sha(instance_path) != protocol["instance_sha256"]:
        raise AssertionError("Instance hash mismatch")
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        manifest = {row["state_id"]: row for row in csv.DictReader(stream)}
    if sha(state_path) != manifest["state_03"]["file_sha256"]:
        raise AssertionError("state_03 hash mismatch")
    instance = instance_from_dict(
        json.loads(instance_path.read_text(encoding="utf-8"))["instance"]
    )
    initial = solution_from_dict(json.loads(state_path.read_text(encoding="utf-8")))
    graph = ProcessKnowledgeGraph.load_json(graph_path)
    graph_object_id = id(graph)
    observed_graph_ids = []
    original_propose = kg_alns_module.propose_joint_actions

    def observed_proposals(current_graph, current_instance, current_solution):
        observed_graph_ids.append(id(current_graph))
        return original_propose(current_graph, current_instance, current_solution)

    config = KGALNSConfig(
        enabled_operators=("kg_joint",),
        kg_joint_route_policy="alternate",
        max_iterations=4,
        total_time_limit_s=20,
        repair_time_limit_s=2,
        seed=101,
        adaptive_weights=False,
        exploration_probability=0.0,
    )
    with patch(
        "j_rqs.kg_alns.propose_joint_actions",
        side_effect=observed_proposals,
    ):
        result = run_kg_alns(
            instance, config, initial_solution=initial, graph=graph
        )
    if validate_recovery_solution(instance, result.current_solution):
        raise AssertionError("Final current solution failed validation")
    if validate_recovery_solution(instance, result.best_solution):
        raise AssertionError("Final best solution failed validation")
    same_graph = (
        len(observed_graph_ids) == result.iterations
        and all(value == graph_object_id for value in observed_graph_ids)
    )
    if not same_graph:
        raise AssertionError("ProcessKnowledgeGraph object was not reused")
    iterations = []
    for row in result.trace:
        iterations.append({
            "iteration": row["iteration"],
            "current_changed": bool(row["accepted"] and row["structure_changed"]),
            "kg_action_count": row["kg_action_count"],
            "q_in": row["kg_action_q_in"],
            "q_out": row["kg_action_q_out"],
            "requested_mode": row["kg_requested_mode"],
            "actual_mode": row["kg_actual_mode"],
            "route_change": row["kg_route_change"],
            "released_y": row["kg_released_y"],
            "released_x": row["kg_released_x"],
            "released_q": row["kg_released_q"],
            "repair_status": row["repair_status"],
            "candidate_feasible": row["candidate_feasible"],
            "accepted": row["accepted"],
            "best_updated": row["best_updated"],
            "current_cmax_before": row["current_cmax_before"],
            "current_cmax_after": row["current_cmax_after"],
            "best_cmax_after": row["best_cmax_after"],
        })
    summary = {
        "configuration": {
            "enabled_operators": ["kg_joint"],
            "kg_joint_route_policy": "alternate",
            "max_iterations": 4,
            "total_time_limit_s": 20,
            "repair_time_limit_s": 2,
            "workers": 1,
            "seed": 101,
            "adaptive_weights": False,
        },
        "inputs": {
            "instance_sha256": sha(instance_path),
            "state_03_sha256": sha(state_path),
            "graph_sha256": sha(graph_path),
        },
        "graph_loaded_once": True,
        "graph_object_reused": same_graph,
        "graph_call_count": len(observed_graph_ids),
        "iterations_executed": result.iterations,
        "termination_reason": result.termination_reason,
        "initial_cmax": initial.reported_makespan,
        "initial_recovery_count": initial.reported_recovery_count,
        "best_cmax": result.best_solution.reported_makespan,
        "best_recovery_count": result.best_solution.reported_recovery_count,
        "iterations": iterations,
    }
    (output / "kg_joint_loop_result.json").write_text(
        json.dumps(result.to_payload(instance), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "smoke_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "best_solution.json").write_text(
        json.dumps(solution_to_dict(result.best_solution), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    unittest.main()
