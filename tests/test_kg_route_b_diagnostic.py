from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from j_rqs.joint_action_masks import build_joint_action_mask, validate_joint_action_mask
from j_rqs.joint_actions import propose_joint_actions
from j_rqs.kg_alns import _select_joint_action_mask
from j_rqs.recovery_solver import (
    RecoveryScenario,
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution
from tests.test_joint_action_masks import _fixture
from j_rqs.kg_route_b_diagnostic import _find_second_legal_route


class RouteBDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.instance, self.graph, self.initial, _ = _fixture()
        actions = propose_joint_actions(
            self.graph, self.instance, self.initial
        )
        action, mask, route_change, status = _select_joint_action_mask(
            self.graph, self.instance, self.initial, actions,
            attempt=0, requested_mode="B",
        )
        self.assertEqual(status, "MASK_READY")
        self.action = action
        self.mask = mask
        self.route_change = tuple(route_change)
        validate_joint_action_mask(self.instance, self.initial, mask)

    def config(self):
        return RecoverySolverConfig(
            time_limit_s=1.0, workers=1, random_seed=101,
        )

    def test_default_interface_without_force_remains_usable(self):
        outcome = solve_recovery_instance(
            self.instance, self.config(),
            RecoveryScenario(hint_solution=self.initial),
        )
        self.assertIn(
            outcome.status,
            {"OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN", "PRE_INFEASIBLE"},
        )

    def test_force_without_mask_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "requires a non-null variable mask"):
            solve_recovery_instance(
                self.instance, self.config(),
                RecoveryScenario(hint_solution=self.initial),
                diagnostic_force_route=self.route_change,
            )

    def test_force_route_must_match_mask_and_be_released(self):
        bad = (self.route_change[0], "R999")
        with self.assertRaisesRegex(ValueError, "equal mask route_change"):
            solve_recovery_instance(
                self.instance, self.config(),
                RecoveryScenario(hint_solution=self.initial), mask=self.mask,
                diagnostic_force_route=bad,
            )
        tampered = dict(self.mask)
        tampered["released_y"] = [
            row for row in self.mask["released_y"]
            if tuple(row["model_key"]) != self.route_change
        ]
        with self.assertRaisesRegex(ValueError, "both old and new y"):
            solve_recovery_instance(
                self.instance, self.config(),
                RecoveryScenario(hint_solution=self.initial), mask=tampered,
                diagnostic_force_route=self.route_change,
            )

    def test_force_constraints_are_written_to_proto_and_candidate_uses_route(self):
        audit = {}
        outcome = solve_recovery_instance(
            self.instance, self.config(),
            RecoveryScenario(hint_solution=self.initial), mask=self.mask,
            mask_audit=audit, diagnostic_force_route=self.route_change,
        )
        self.assertIn(
            outcome.status,
            {"OPTIMAL", "FEASIBLE", "INFEASIBLE", "UNKNOWN", "PRE_INFEASIBLE"},
        )
        self.assertTrue(audit["proto_constraints_verified"])
        self.assertTrue(audit["diagnostic_force_route"]["forced_route_constraint_verified"])
        self.assertEqual(len(audit["diagnostic_force_route"]["constraints"]), 2)
        if outcome.solution is not None:
            self.assertEqual(
                outcome.solution.route_of_job[self.route_change[0]],
                self.route_change[1],
            )
            self.assertEqual(validate_recovery_solution(self.instance, outcome.solution), ())

    def test_other_mask_groups_are_not_changed_by_force_mode(self):
        audit = {}
        solve_recovery_instance(
            self.instance, self.config(),
            RecoveryScenario(hint_solution=self.initial), mask=self.mask,
            mask_audit=audit, diagnostic_force_route=self.route_change,
        )
        self.assertEqual(audit["counts"], self.mask["static_validation"]["counts"])
        self.assertEqual(
            audit["variables"],
            [
                row for row in audit["variables"]
                if row["group"] in {
                    "fixed_y", "released_y", "fixed_other_q",
                    "fixed_other_x", "released_q", "allowed_x",
                }
            ],
        )

    def test_d3_fixed_route_uses_same_instance_budget_and_validation(self):
        job_id, new_route = self.route_change
        outcome = solve_recovery_instance(
            self.instance, self.config(),
            RecoveryScenario(
                fixed_routes={job_id: new_route},
                hint_solution=self.initial,
            ),
        )
        if outcome.solution is not None:
            self.assertEqual(outcome.solution.route_of_job[job_id], new_route)
            self.assertEqual(validate_recovery_solution(self.instance, outcome.solution), ())
            self.assertLessEqual(
                len(outcome.solution.recovered), self.instance.recovery_limit
            )

    def test_unknown_status_is_preserved(self):
        from j_rqs.kg_route_b_diagnostic import _status_record
        fake = SimpleNamespace(
            status="UNKNOWN", stage1_status="UNKNOWN", stage2_status="",
            makespan_optimal=False, recovery_count_optimal=False,
            makespan_bound=12.0, recovery_count_bound=None, solution=None,
            wall_time_s=0.4, notes=("timeout",),
        )
        row = _status_record(
            fake, self.instance, SimpleNamespace(solution=self.initial), "a", self.action,
            self.route_change, self.mask, {}, False,
        )
        self.assertEqual(row["solver_status"], "UNKNOWN")
        self.assertFalse(row["candidate_found"])

    def test_existing_output_is_not_overwritten(self):
        from j_rqs.kg_route_b_diagnostic import run_diagnostic
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing"
            path.mkdir()
            with self.assertRaises(FileExistsError):
                run_diagnostic(path)

    def test_d4_skips_only_expected_route_errors(self):
        action = {"alternative_routes": {"1": [{"route_id": "R02"}]}}
        with patch(
            "j_rqs.kg_route_b_diagnostic.build_joint_action_mask",
            side_effect=ValueError("NO_ROUTE_CANDIDATE: unsupported"),
        ):
            route, mask = _find_second_legal_route(
                self.graph, self.instance, self.initial, action, (1, "R01"),
            )
        self.assertIsNone(route)
        self.assertIsNone(mask)
        with patch(
            "j_rqs.kg_route_b_diagnostic.build_joint_action_mask",
            side_effect=ValueError("UNSUPPORTED_ROUTE: test"),
        ):
            route, mask = _find_second_legal_route(
                self.graph, self.instance, self.initial, action, (1, "R01"),
            )
        self.assertIsNone(route)
        self.assertIsNone(mask)

    def test_d4_propagates_unexpected_value_error(self):
        action = {"alternative_routes": {"1": [{"route_id": "R02"}]}}
        with patch(
            "j_rqs.kg_route_b_diagnostic.build_joint_action_mask",
            side_effect=ValueError("GRAPH_CORRUPTION"),
        ):
            with self.assertRaisesRegex(ValueError, "GRAPH_CORRUPTION"):
                _find_second_legal_route(
                    self.graph, self.instance, self.initial, action,
                    (1, "R01"),
                )

    def test_d4_normal_enumeration_still_returns_first_legal_route(self):
        action = {"alternative_routes": {"1": [{"route_id": "R02"}]}}
        expected_mask = object()
        with patch(
            "j_rqs.kg_route_b_diagnostic.build_joint_action_mask",
            return_value=expected_mask,
        ), patch(
            "j_rqs.kg_route_b_diagnostic.validate_joint_action_mask",
        ) as validator:
            route, mask = _find_second_legal_route(
                self.graph, self.instance, self.initial, action, (1, "R01"),
            )
        self.assertEqual(route, (1, "R02"))
        self.assertIs(mask, expected_mask)
        validator.assert_called_once()


if __name__ == "__main__":
    unittest.main()
