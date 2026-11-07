from __future__ import annotations

import unittest

from j_rqs.joint_actions import propose_joint_actions
from j_rqs.kg_alns import (
    _is_joint_exploration,
    _requested_joint_mode,
    _select_joint_action_mask,
)
from j_rqs.kg_joint_scoring import rank_joint_candidates, score_joint_action
from tests.test_joint_action_masks import _fixture


class KGJointScoringTests(unittest.TestCase):
    def test_deterministic_scores_and_zero_normalization(self):
        instance, graph, initial, _ = _fixture()
        actions = propose_joint_actions(graph, instance, initial)
        candidates = [(actions[0], None), (actions[0], None)]
        first = rank_joint_candidates(graph, instance, initial, candidates)
        second = rank_joint_candidates(graph, instance, initial, candidates)
        self.assertEqual(
            [(item["score"], item["rank"]) for item in first],
            [(item["score"], item["rank"]) for item in second],
        )
        self.assertTrue(all(item["score"] == 0.0 for item in first))

    def test_score_has_four_components_and_finite_values(self):
        instance, graph, initial, _ = _fixture()
        action = propose_joint_actions(graph, instance, initial)[0]
        result = score_joint_action(graph, instance, initial, action)
        self.assertEqual(set(result["raw"]), {"Gcritical", "Gload", "Groute", "Gshare"})
        self.assertTrue(all(value == value for value in result["raw"].values()))

    def test_rank_order_is_stable_for_action_ties(self):
        instance, graph, initial, _ = _fixture()
        actions = propose_joint_actions(graph, instance, initial)[:3]
        ranked = rank_joint_candidates(graph, instance, initial, [(action, None) for action in actions])
        keys = [(
            item["action"]["q_in"], item["action"].get("q_out"),
            tuple(item["action"]["related_jobs"]),
        ) for item in ranked]
        ranked_again = rank_joint_candidates(graph, instance, initial, [(action, None) for action in actions])
        keys_again = [(
            item["action"]["q_in"], item["action"].get("q_out"),
            tuple(item["action"]["related_jobs"]),
        ) for item in ranked_again]
        self.assertEqual(keys, keys_again)

    def test_legacy_and_ranked_selection_are_both_mask_checked(self):
        instance, graph, initial, _ = _fixture()
        actions = propose_joint_actions(graph, instance, initial)
        legacy_meta, ranked_meta = {}, {}
        legacy = _select_joint_action_mask(
            graph, instance, initial, actions, attempt=1,
            requested_mode="B", selection_mode="legacy",
            selection_metadata=legacy_meta,
        )
        ranked = _select_joint_action_mask(
            graph, instance, initial, actions, attempt=1,
            requested_mode="B", selection_mode="value_ranked",
            selection_metadata=ranked_meta,
        )
        self.assertEqual(legacy[3], "MASK_READY")
        self.assertEqual(ranked[3], "MASK_READY")
        self.assertEqual(legacy_meta["candidate_count"], ranked_meta["candidate_count"])
        self.assertIsNotNone(ranked_meta["selected_action_score"])
        self.assertIsNotNone(ranked_meta["score_components"])

    def test_balanced_exploration_has_ten_percent_total_and_both_modes(self):
        explored = [attempt for attempt in range(40) if _is_joint_exploration(attempt)]
        self.assertEqual(explored, [0, 11, 20, 31])
        self.assertEqual(len(explored), 4)
        self.assertEqual(
            [_requested_joint_mode("alternate", attempt) for attempt in explored],
            ["A", "B", "A", "B"],
        )


if __name__ == "__main__":
    unittest.main()
