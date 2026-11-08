import unittest
from unittest.mock import patch

from j_rqs.kg_alns import (
    KGALNSConfig,
    run_kg_alns,
    solution_structure_signature,
)
from j_rqs.kg_alns_trace_capture_m03_101 import _operator_stats
from j_rqs.knowledge_neighborhoods import NeighborhoodSelection
from j_rqs.recovery_local_repair import NeighborhoodCandidate
from j_rqs.recovery_solver import RecoverySolveOutcome
from tests.test_kg_alns import shared_case


class DiversityB2Tests(unittest.TestCase):
    def _fake_selection(self, kind, instance, solution, associations, size, seed,
                        weights=None):
        jobs = (1,) if kind == "fusion" else (2,)
        return NeighborhoodSelection(kind, size, jobs, tuple(), ("test",))

    def _fake_repair(self, instance, current, selected_jobs, solver_config, **kwargs):
        outcome = RecoverySolveOutcome(
            status="FEASIBLE",
            makespan=current.reported_makespan,
            recovery_count=current.reported_recovery_count,
            solution=current,
            wall_time_s=0.001,
        )
        return NeighborhoodCandidate(
            tuple(selected_jobs), current, outcome,
            actual_decision_changes={
                "route_changes": 0, "assignment_changes": 0,
                "recovery_changes": 0, "start_changes": 0,
            },
        )

    def test_first_ineffective_neighborhood_does_not_trigger(self):
        instance, current = shared_case()
        config = KGALNSConfig(
            total_time_limit_s=1.0, max_iterations=1,
            initial_time_limit_s=0.1, repair_time_limit_s=0.1,
            neighborhood_size=1, enabled_operators=("fusion",),
            adaptive_weights=False, diversity_control_enabled=True, seed=7,
        )
        with patch("j_rqs.kg_alns.select_neighborhood", side_effect=self._fake_selection), \
             patch("j_rqs.kg_alns.generate_neighborhood_candidate", side_effect=self._fake_repair):
            result = run_kg_alns(instance, config, initial_solution=current)
        self.assertFalse(result.trace[0]["diversity_triggered"])
        self.assertEqual(result.trace[0]["diversity_original_jobs"], [1])

    def test_same_state_ineffective_repeat_triggers_reselection(self):
        instance, current = shared_case()
        config = KGALNSConfig(
            total_time_limit_s=1.0, max_iterations=2,
            initial_time_limit_s=0.1, repair_time_limit_s=0.1,
            neighborhood_size=1, enabled_operators=("fusion",),
            adaptive_weights=False, diversity_control_enabled=True, seed=7,
            diversity_resample_attempts=1,
        )
        with patch("j_rqs.kg_alns.select_neighborhood", side_effect=self._fake_selection), \
             patch("j_rqs.kg_alns.generate_neighborhood_candidate", side_effect=self._fake_repair):
            result = run_kg_alns(instance, config, initial_solution=current)
        self.assertFalse(result.trace[0]["diversity_triggered"])
        self.assertTrue(result.trace[1]["diversity_triggered"])
        self.assertEqual(result.trace[1]["diversity_original_jobs"], [1])
        self.assertEqual(result.trace[1]["diversity_resampled_jobs"], [2])
        self.assertEqual(result.trace[1]["diversity_reselection_strategy"], "random_fallback")
        self.assertEqual(result.trace[1]["selected_jobs"], [2])

    def test_state_change_has_distinct_signature(self):
        instance, current = shared_case()
        shifted = type(current)(
            dict(current.route_of_job), current.recovered,
            dict(current.assignment),
            {key: value + 1 for key, value in current.starts.items()},
            current.reported_makespan + 1, current.reported_recovery_count,
            "shifted",
        )
        self.assertNotEqual(
            solution_structure_signature(current),
            solution_structure_signature(shifted),
        )

    def test_b1_switch_off_preserves_trace_shape_and_no_trigger(self):
        instance, current = shared_case()
        config = KGALNSConfig(
            total_time_limit_s=1.0, max_iterations=2,
            initial_time_limit_s=0.1, repair_time_limit_s=0.1,
            neighborhood_size=1, enabled_operators=("fusion",),
            adaptive_weights=False, diversity_control_enabled=False, seed=7,
        )
        with patch("j_rqs.kg_alns.select_neighborhood", side_effect=self._fake_selection), \
             patch("j_rqs.kg_alns.generate_neighborhood_candidate", side_effect=self._fake_repair):
            result = run_kg_alns(instance, config, initial_solution=current)
        self.assertTrue(all(not row["diversity_triggered"] for row in result.trace))
        self.assertTrue(all(row["selected_jobs"] == [1] for row in result.trace))

    def test_budget_and_repair_call_count_unchanged_by_switch(self):
        instance, current = shared_case()
        for enabled in (False, True):
            config = KGALNSConfig(
                total_time_limit_s=1.0, max_iterations=2,
                initial_time_limit_s=0.1, repair_time_limit_s=0.1,
                neighborhood_size=1, enabled_operators=("fusion",),
                adaptive_weights=False, diversity_control_enabled=enabled,
                seed=7,
            )
            with patch("j_rqs.kg_alns.select_neighborhood", side_effect=self._fake_selection), \
                 patch("j_rqs.kg_alns.generate_neighborhood_candidate", side_effect=self._fake_repair) as repair:
                result = run_kg_alns(instance, config, initial_solution=current)
            self.assertEqual(repair.call_count, 2)
            self.assertLessEqual(result.best_solution.recovery_count, instance.recovery_limit)

    def test_trace_statistics_use_assignment_changes_and_label_selection_boundary(self):
        row = {
            "algorithm": "KG-ALNS-B1",
            "trace": [{
                "operator": "random", "candidate_feasible": True,
                "candidate_same_as_current": False,
                "actual_decision_changes": {"assignment_changes": 3},
                "selection_time_s": 5.0, "repair_time_s": 4.0,
                "iteration_time_s": 5.1,
            }],
        }
        stats = _operator_stats(row)
        random_row = next(item for item in stats if item["operator"] == "random")
        self.assertEqual(random_row["machine_changes"], 3)
        self.assertEqual(random_row["average_selection_plus_repair_time_s"], 5.0)
        self.assertEqual(random_row["average_pure_selection_time_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
