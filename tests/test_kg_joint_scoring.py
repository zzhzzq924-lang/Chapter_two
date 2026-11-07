from __future__ import annotations

import unittest

from j_rqs.joint_action_masks import (
    alternative_route_machine_domains,
    build_joint_action_mask,
)
from j_rqs.joint_actions import propose_joint_actions
from j_rqs.kg_alns import (
    _is_joint_exploration,
    _requested_joint_mode,
    _select_joint_action_mask,
)
from j_rqs.kg_joint_scoring import (
    _route_lower_bound,
    rank_joint_candidates,
    score_joint_action,
)
from tests.test_kg_alns import partial_case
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

    def test_budget_exchange_new_route_domains_match_exact_mask(self):
        instance, graph, current, action = _fixture()
        route_change = (1, "R02")
        qin = tuple(action["q_in_key"])
        qout = tuple(action["q_out_key"])
        self.assertIsNotNone(qout)
        domains = alternative_route_machine_domains(
            instance, current, qin, qout, route_change
        )
        mask = build_joint_action_mask(
            graph, instance, current, action, route_change=route_change
        )
        mask_domains = {}
        for row in mask["allowed_x"]:
            key = tuple(row["operation_key"])
            if key[:2] == route_change:
                mask_domains[key] = tuple(row["allowed_machines"])
        self.assertEqual(domains, mask_domains)

    def test_route_lower_bound_respects_partial_order_dag(self):
        instance, current = partial_case()
        domains = {
            (1, "R", 1): (1,),
            (1, "R", 2): (2,),
            (1, "R", 3): (3,),
        }
        self.assertEqual(_route_lower_bound(instance, 1, "R", domains), 5.0)

    def test_scored_b_route_domains_match_exact_mask(self):
        instance, graph, current, action = _fixture()
        route_change = (1, "R02")
        scored = score_joint_action(
            graph, instance, current, action, route_change=route_change
        )
        mask = build_joint_action_mask(
            graph, instance, current, action, route_change=route_change
        )
        expected = {
            ":".join(map(str, row["operation_key"])): row["allowed_machines"]
            for row in mask["allowed_x"]
            if tuple(row["operation_key"][:2]) == route_change
        }
        self.assertEqual(scored["score_route_machine_domains"]["new_route"], expected)


if __name__ == "__main__":
    unittest.main()
