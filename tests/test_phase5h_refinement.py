"""Focused correctness tests for the phase-five H refinement switches."""

from __future__ import annotations

import random
import unittest
from unittest.mock import patch

from j_rqs.alns_operator_selection import AdaptiveOperatorSelector
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.recovery_local_repair import (
    NeighborhoodCandidate,
    generate_neighborhood_candidate,
)
from j_rqs.recovery_model import RecoverySolution
from j_rqs.recovery_solver import RecoverySolveOutcome, RecoverySolverConfig
from j_rqs.recovery_validation import validate_recovery_solution
from tests.test_kg_alns import shared_case, solution, trivial_case


class Phase5HRefinementTests(unittest.TestCase):
    def config(self, **overrides) -> KGALNSConfig:
        values = dict(
            total_time_limit_s=2.0,
            max_iterations=2,
            initial_time_limit_s=0.5,
            repair_time_limit_s=0.3,
            neighborhood_size=1,
            enabled_operators=("random",),
            weight_update_period=1,
            seed=17,
        )
        values.update(overrides)
        return KGALNSConfig(**values)

    def test_scoped_route_switch_has_consistent_qualification(self) -> None:
        inst, incumbent = shared_case()
        generated = generate_neighborhood_candidate(
            inst,
            incumbent,
            (1,),
            RecoverySolverConfig(
                workers=1, random_seed=2, time_limit_s=2.0
            ),
            repair_scope_mode="knowledge_scoped_repair",
        )
        self.assertTrue(generated.feasible)
        self.assertFalse(generated.scope_fallback)
        self.assertEqual(generated.candidate.route_of_job[1], "RS")
        self.assertEqual(generated.candidate.assignment[(1, "RS", 1)], 2)
        self.assertIn(("SHARED", 2), generated.candidate.recovered)
        self.assertIn(("SHARED", 2), generated.released_qualification_pairs)
        self.assertEqual(validate_recovery_solution(inst, generated.candidate), ())

    def test_unsafe_scope_uses_explicit_legacy_fallback_and_logs_reason(self) -> None:
        inst, incumbent = trivial_case()
        unsafe = RecoverySolution(
            route_of_job=dict(incumbent.route_of_job),
            recovered=frozenset({("UNKNOWN", 1)}),
            assignment=dict(incumbent.assignment),
            starts=dict(incumbent.starts),
            reported_makespan=incumbent.reported_makespan,
            reported_recovery_count=1,
        )
        generated = generate_neighborhood_candidate(
            inst,
            unsafe,
            (1,),
            RecoverySolverConfig(
                workers=1, random_seed=2, time_limit_s=1.0
            ),
            repair_scope_mode="knowledge_scoped_repair",
        )
        self.assertTrue(generated.scope_fallback)
        self.assertTrue(generated.scope_fallback_reason)
        self.assertTrue(any("fell back explicitly" in note
                            for note in generated.notes))
        self.assertEqual(generated.released_qualification_pairs, ())

    def test_optimal_feasible_and_unknown_repair_statuses_are_preserved(self) -> None:
        inst, incumbent = trivial_case()
        for status in ("OPTIMAL", "FEASIBLE", "UNKNOWN"):
            with self.subTest(status=status):
                candidate = incumbent if status != "UNKNOWN" else None
                fake = NeighborhoodCandidate(
                    selected_jobs=(1,),
                    candidate=candidate,
                    outcome=RecoverySolveOutcome(
                        status,
                        incumbent.reported_makespan if candidate else None,
                        incumbent.reported_recovery_count if candidate else None,
                        solution=candidate,
                    ),
                )
                with patch(
                    "j_rqs.kg_alns.generate_neighborhood_candidate",
                    return_value=fake,
                ):
                    result = run_kg_alns(
                        inst,
                        self.config(max_iterations=1),
                        initial_solution=incumbent,
                    )
                self.assertEqual(result.trace[0]["repair_status"], status)
                if status == "UNKNOWN":
                    self.assertFalse(result.trace[0]["candidate_feasible"])
                self.assertFalse(result.best_proven_optimal)

    def test_v0_defaults_match_explicit_legacy_switches(self) -> None:
        inst, incumbent = shared_case()
        default = run_kg_alns(
            inst, self.config(max_iterations=3), initial_solution=incumbent
        )
        explicit = run_kg_alns(
            inst,
            self.config(
                max_iterations=3,
                repair_scope_mode="global_resequence",
                adaptive_reward_mode="legacy",
            ),
            initial_solution=incumbent,
        )
        fields = (
            "operator", "selected_jobs", "candidate_cmax",
            "candidate_recovery_count", "accepted", "best_updated", "reward",
        )
        self.assertEqual(
            [tuple(row[field] for field in fields) for row in default.trace],
            [tuple(row[field] for field in fields) for row in explicit.trace],
        )
        self.assertEqual(default.best_solution, explicit.best_solution)

    def test_probabilities_remain_legal_after_zero_reward_updates(self) -> None:
        selector = AdaptiveOperatorSelector(
            ("A", "B", "C"), minimum_weight=0.05,
            exploration_probability=0.05,
        )
        selector.record(
            "A", feasible=True, accepted=True, best_updated=False,
            reward=0.0, reward_type="ORIGINAL_SOLUTION",
        )
        selector.update_weights(1.0)
        probabilities = selector.probabilities()
        self.assertTrue(all(value >= 0 for value in probabilities.values()))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=5)
        choices = [selector.choose(random.Random(seed)) for seed in range(30)]
        self.assertTrue(set(choices).issubset({"A", "B", "C"}))

    def test_knowledge_off_skips_association_analysis(self) -> None:
        inst, incumbent = trivial_case()
        with patch(
            "j_rqs.kg_alns.analyze_decision_associations",
            side_effect=AssertionError("association analysis must be skipped"),
        ):
            result = run_kg_alns(
                inst,
                self.config(
                    max_iterations=1,
                    enabled_operators=("random",),
                    compute_associations=False,
                ),
                initial_solution=incumbent,
            )
        self.assertEqual(len(result.trace), 1)
        self.assertFalse(result.trace[0]["knowledge_analysis_enabled"])
        self.assertLess(result.trace[0]["association_time_s"], 0.001)
        self.assertIn("knowledge analysis skipped", result.trace[0]["selection_reasons"][0])

    def test_unselected_shared_user_cannot_lose_fixed_qualification(self) -> None:
        inst, _ = shared_case()
        incumbent = solution(
            inst,
            {1: "RS", 2: "RS"},
            {(1, "RS", 1): 2, (2, "RS", 1): 2},
            {(1, "RS", 1): 0, (2, "RS", 1): 2},
            frozenset({("SHARED", 2)}),
        )
        generated = generate_neighborhood_candidate(
            inst,
            incumbent,
            (1,),
            RecoverySolverConfig(
                workers=1, random_seed=3, time_limit_s=1.0
            ),
            repair_scope_mode="knowledge_scoped_repair",
        )
        self.assertIn(("SHARED", 2), generated.fixed_qualification_pairs)
        self.assertNotIn(("SHARED", 2), generated.released_qualification_pairs)
        self.assertIn(("SHARED", 2), generated.candidate.recovered)
        self.assertEqual(generated.candidate.assignment[(2, "RS", 1)], 2)


if __name__ == "__main__":
    unittest.main()
