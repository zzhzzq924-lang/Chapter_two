"""Tests for the fixed KG-ALNS controlled-pilot protocol."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from j_rqs.kg_controlled_pilot import (
    PilotInputs,
    build_t0_mask,
    loop_configs,
    run_controlled_pilot,
    run_loop_experiments,
    run_single_step_experiments,
)
from j_rqs.phase5_experiments import solution_to_dict
from j_rqs.recovery_solver import RecoverySolveOutcome
from tests.test_joint_action_masks import _fixture


class KGControlledPilotTests(unittest.TestCase):
    def setUp(self):
        instance, graph, initial, _ = _fixture()
        self.inputs = PilotInputs(
            instance=instance,
            initial=initial,
            graph=graph,
            hashes={"state_03_sha256": "synthetic"},
            paths={},
        )

    def test_t0_fixes_and_exactly_covers_all_y_x_q(self):
        mask = build_t0_mask(self.inputs.instance, self.inputs.initial)
        self.assertEqual(mask["released_y"], [])
        self.assertEqual(mask["allowed_x"], [])
        self.assertEqual(mask["released_q"], [])
        for group in ("fixed_y", "fixed_other_x", "fixed_other_q"):
            self.assertTrue(mask[group])
            self.assertTrue(all(
                row["current_value"] == row["fixed_value"]
                for row in mask[group]
            ))
        keys = [
            (row["variable_type"], tuple(row["model_key"]))
            for group in (
                "fixed_y", "released_y", "fixed_other_x", "allowed_x",
                "fixed_other_q", "released_q",
            )
            for row in mask[group]
        ]
        self.assertEqual(len(keys), len(set(keys)))

    def test_t0_real_solve_keeps_y_x_q_and_validates(self):
        result = run_single_step_experiments(self.inputs)["records"]["T0"]
        self.assertTrue(result["candidate_exists"])
        self.assertTrue(result["mask_audit_ok"])
        self.assertTrue(result["independent_validation"]["validation_ok"])
        changes = result["actual_decision_changes"]
        self.assertEqual(changes["route_changes"], 0)
        self.assertEqual(changes["assignment_changes"], 0)
        self.assertEqual(changes["recovery_changes"], 0)
        self.assertEqual(result["repair_api_call_count"], 1)

    def test_a_b_share_initial_and_action_with_valid_masks_and_candidates(self):
        seen_initials = []
        from j_rqs import kg_controlled_pilot as module
        original = module.generate_neighborhood_candidate

        def recording_repair(instance, incumbent, *args, **kwargs):
            seen_initials.append(solution_to_dict(incumbent))
            return original(instance, incumbent, *args, **kwargs)

        with patch(
            "j_rqs.kg_controlled_pilot.generate_neighborhood_candidate",
            side_effect=recording_repair,
        ):
            result = run_single_step_experiments(self.inputs)
        self.assertEqual(len(seen_initials), 2)
        expected = solution_to_dict(self.inputs.initial)
        self.assertTrue(all(payload == expected for payload in seen_initials))
        self.assertEqual(result["records"]["A"]["action"], result["records"]["B"]["action"])
        for label in ("A", "B"):
            row = result["records"][label]
            self.assertTrue(row["mask_audit_ok"])
            self.assertFalse(row["scope_fallback"])
            self.assertTrue(row["independent_validation"]["validation_ok"])
            self.assertEqual(row["mask_candidate_violations"], [])

    def test_loop_group_configs_and_initial_solution_are_identical(self):
        configs = loop_configs()
        self.assertEqual(tuple(configs), (
            "G1_Random", "G2_Legacy", "G3_KG_Fixed",
            "G4_KG_Route", "G5_KG_Alternate",
        ))
        self.assertFalse(configs["G1_Random"][0].compute_associations)
        self.assertFalse(configs["G1_Random"][1])
        self.assertFalse(configs["G2_Legacy"][1])
        self.assertTrue(all(configs[name][1] for name in (
            "G3_KG_Fixed", "G4_KG_Route", "G5_KG_Alternate"
        )))
        loops = run_loop_experiments(self.inputs)
        expected = solution_to_dict(self.inputs.initial)
        for row in loops["groups"].values():
            self.assertEqual(row["initial_solution"], expected)
            self.assertEqual(row["iterations"], 4)
            self.assertGreaterEqual(row["repair_api_call_count"], 0)

    def test_requested_route_is_separate_from_actual_route_change(self):
        result = run_single_step_experiments(self.inputs)
        row = result["records"]["B"]
        self.assertIsNotNone(row["requested_route_change"])
        self.assertIn("route_changes", row["actual_decision_changes"])
        self.assertNotEqual(
            row["requested_route_change"],
            row["actual_decision_changes"],
        )

    def test_missing_candidate_uses_null_metrics_and_real_call_count(self):
        fake = RecoverySolveOutcome(
            status="UNKNOWN", makespan=None, recovery_count=None,
            solution=None, wall_time_s=0.01,
        )

        def unknown_with_applied_mask(*args, **kwargs):
            kwargs["mask_audit"].update({
                "status": "APPLIED",
                "coverage_exact": True,
                "proto_constraints_verified": True,
            })
            return fake

        with patch(
            "j_rqs.kg_controlled_pilot.solve_recovery_instance",
            side_effect=unknown_with_applied_mask,
        ):
            result = run_single_step_experiments(self.inputs)["records"]["T0"]
        self.assertFalse(result["candidate_exists"])
        self.assertIsNone(result["candidate_cmax"])
        self.assertIsNone(result["candidate_recovery_count"])
        self.assertIsNone(result["improvement"])
        self.assertEqual(result["repair_api_call_count"], 1)

    def test_existing_output_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                run_controlled_pilot(folder)
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
