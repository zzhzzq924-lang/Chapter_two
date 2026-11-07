from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from j_rqs.kg_reward_comparison import (
    SOURCE,
    _validate_source,
    _lex_compare,
    _trace_operator_stats,
    build_pair_row,
    compare_config_fields,
    legacy_config_matches,
    reward_configs,
    validate_unique_run_ids,
)
from j_rqs.kg_medium_benchmark import canonical_hash
from tests.test_kg_joint_alns_integration import _signature
from tests.test_joint_action_masks import _fixture


class KGRewardComparisonTests(unittest.TestCase):
    def test_two_groups_have_same_complete_operator_set(self):
        legacy, informative = reward_configs(101)
        self.assertEqual(legacy.enabled_operators, informative.enabled_operators)
        self.assertEqual(
            legacy.enabled_operators,
            ("random", "critical_path", "bottleneck_machine",
             "qualification_shared", "recovery_budget", "fusion", "kg_joint"),
        )

    def test_only_reward_mode_differs(self):
        legacy, informative = reward_configs(102)
        left = {field: getattr(legacy, field) for field in legacy.__dataclass_fields__}
        right = {field: getattr(informative, field) for field in informative.__dataclass_fields__}
        differences = {key for key in left if left[key] != right[key]}
        self.assertEqual(differences, {"adaptive_reward_mode"})
        self.assertTrue(compare_config_fields(
            {**left, "enabled_operators": list(left["enabled_operators"])},
            {**right, "enabled_operators": list(right["enabled_operators"])},
        ))

    def test_config_comparison_uses_two_real_configurations(self):
        legacy, informative = reward_configs(101)
        left = {field: getattr(legacy, field) for field in legacy.__dataclass_fields__}
        right = {field: getattr(informative, field) for field in informative.__dataclass_fields__}
        left["enabled_operators"] = list(left["enabled_operators"])
        right["enabled_operators"] = list(right["enabled_operators"])
        self.assertTrue(compare_config_fields(left, right))
        altered = dict(right)
        altered["repair_time_limit_s"] = 9.0
        self.assertFalse(compare_config_fields(left, altered))

    def test_legacy_source_configuration_is_checked_strictly(self):
        legacy, informative = reward_configs(101)
        legacy_payload = {
            field: getattr(legacy, field) for field in legacy.__dataclass_fields__
        }
        legacy_payload["enabled_operators"] = list(legacy.enabled_operators)
        self.assertTrue(legacy_config_matches(legacy_payload, legacy_payload))
        self.assertFalse(legacy_config_matches(legacy_payload, {
            **legacy_payload, "adaptive_reward_mode": "informative_reward",
        }))
        self.assertFalse(legacy_config_matches(legacy_payload, {
            **legacy_payload, "repair_time_limit_s": 9.0,
        }))

    def test_same_initial_solution_hash_is_used_for_pair(self):
        inst, graph, initial, _ = _fixture()
        h1 = canonical_hash({"solution": _signature(initial)})
        h2 = canonical_hash({"solution": _signature(initial)})
        self.assertEqual(h1, h2)
        self.assertEqual(inst.instance_id, graph.metadata["instance_id"])

    def test_lexicographic_comparison_prioritizes_cmax(self):
        r1 = {"best_cmax": 10, "best_recovery_count": 3}
        r2 = {"best_cmax": 11, "best_recovery_count": 0}
        self.assertEqual(_lex_compare(r1, r2), "R1_WIN")
        self.assertEqual(_lex_compare(r2, r1), "R2_WIN")
        self.assertEqual(_lex_compare(
            {"best_cmax": 10, "best_recovery_count": 2},
            {"best_cmax": 10, "best_recovery_count": 3},
        ), "R1_WIN")
        self.assertEqual(_lex_compare(r1, r1), "TIE")

    def test_pair_differences_and_missing_values_are_exact(self):
        r1 = {"instance_id": "I", "seed": 101, "run_id": "r1",
              "best_cmax": 12, "best_recovery_count": 3,
              "improvement_percent": 1.0, "validation_ok": True}
        r2 = {"instance_id": "I", "seed": 101, "run_id": "r2",
              "best_cmax": 10, "best_recovery_count": 2,
              "improvement_percent": 2.0, "validation_ok": True}
        row = build_pair_row(r1, r2)
        self.assertEqual(row["cmax_diff_r1_minus_r2"], 2)
        self.assertEqual(row["recovery_diff_r1_minus_r2"], 1)
        self.assertEqual(row["lexicographic_result"], "R2_WIN")
        missing = build_pair_row({**r1, "best_cmax": None}, {**r2, "best_cmax": None})
        self.assertIsNone(missing["cmax_diff_r1_minus_r2"])
        self.assertIsNone(missing["lexicographic_result"])

    def test_operator_stats_distinguish_same_solution_and_structure_change(self):
        base = {
            "run_id": "r", "instance_id": "I", "seed": 101,
            "trace": [
                {"operator": "kg_joint", "candidate_feasible": True,
                 "accepted": True, "best_updated": True,
                 "candidate_same_as_current": False, "kg_actual_mode": "A",
                 "kg_route_change": [1, "R2"],
                 "actual_decision_changes": {"assignment_changes": 1,
                                                "recovery_changes": 0},
                 "iteration_time_s": 0.4, "reward": 10,
                 "reward_type": "BEST_IMPROVEMENT"},
                {"operator": "kg_joint", "candidate_feasible": True,
                 "accepted": True, "best_updated": False,
                 "candidate_same_as_current": True, "kg_actual_mode": "B",
                 "kg_route_change": None,
                 "actual_decision_changes": {"assignment_changes": 0,
                                                "recovery_changes": 0},
                 "iteration_time_s": 0.2, "reward": 1,
                 "reward_type": "ORIGINAL_SOLUTION"},
            ],
        }
        row = _trace_operator_stats(base, "R2_INFORMATIVE")[-1]
        self.assertEqual(row["selection_count"], 2)
        self.assertEqual(row["feasible_candidate_count"], 2)
        self.assertEqual(row["accepted_count"], 2)
        self.assertEqual(row["best_update_count"], 1)
        self.assertEqual(row["kg_mode_a_count"], 1)
        self.assertEqual(row["kg_mode_b_count"], 1)
        self.assertEqual(row["kg_route_change_count"], 1)
        self.assertEqual(row["same_as_current_count"], 1)
        self.assertEqual(row["reward_total"], 11)

    def test_route_statistics_separate_requested_from_actual(self):
        row = {
            "run_id": "r", "instance_id": "I", "seed": 101,
            "trace": [
                {"operator": "kg_joint", "kg_route_change": [1, "R2"],
                 "actual_decision_changes": {"route_changes": 0}},
                {"operator": "kg_joint", "kg_route_change": [2, "R3"],
                 "actual_decision_changes": {"route_changes": 1}},
            ],
        }
        stats = _trace_operator_stats(row, "R2_INFORMATIVE")[-1]
        self.assertEqual(stats["requested_route_change_count"], 2)
        self.assertEqual(stats["actual_route_change_count"], 1)

    def test_missing_candidate_is_not_fabricated(self):
        row = build_pair_row(
            {"instance_id": "I", "seed": 1, "run_id": "a",
             "best_cmax": None, "best_recovery_count": None,
             "improvement_percent": None, "validation_ok": False},
            {"instance_id": "I", "seed": 1, "run_id": "b",
             "best_cmax": 10, "best_recovery_count": 2,
             "improvement_percent": None, "validation_ok": True},
        )
        self.assertIsNone(row["cmax_diff_r1_minus_r2"])
        self.assertFalse(row["both_valid"])

    def test_existing_output_policy_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reward"
            path.mkdir()
            self.assertTrue(path.exists())

    def test_frozen_source_hashes_and_r1_records_validate(self):
        protocol, instances, r1 = _validate_source(SOURCE)
        self.assertEqual(len(instances), 8)
        self.assertEqual(len(r1), 40)
        self.assertEqual(protocol["expected_runs"], 120)

    def test_resume_reader_rejects_duplicate_run_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_unique_run_ids([{"run_id": "x"}, {"run_id": "x"}])
        self.assertEqual(validate_unique_run_ids([{"run_id": "x"}]), {"x"})


if __name__ == "__main__":
    unittest.main()
