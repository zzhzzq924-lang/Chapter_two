import unittest

from j_rqs.kg_joint_shadow_top3 import _same_solution, summarize
from j_rqs.recovery_model import RecoverySolution


class KGJointShadowTop3Tests(unittest.TestCase):
    def test_summary_separates_rank_and_mode(self):
        rows = [
            {"candidate_rank": 1, "mode": "A", "same_as_current": True,
             "validation_ok": True, "actual_route_changed": False,
             "actual_assignment_changed": False, "actual_recovery_changed": False,
             "best_improved": False, "repair_time_s": 1.0},
            {"candidate_rank": 2, "mode": "A", "same_as_current": False,
             "validation_ok": True, "actual_route_changed": True,
             "actual_assignment_changed": True, "actual_recovery_changed": False,
             "best_improved": True, "repair_time_s": 2.0},
        ]
        result = summarize(rows)
        self.assertEqual(result["by_rank"]["1"]["same_as_current"], 1)
        self.assertEqual(result["by_rank"]["2"]["best_improved"], 1)
        self.assertEqual(result["by_mode"]["A"]["count"], 2)

    def test_summary_does_not_count_invalid_candidate_as_different(self):
        row = {"candidate_rank": 1, "mode": "B", "same_as_current": False,
               "validation_ok": False, "actual_route_changed": True,
               "actual_assignment_changed": True, "actual_recovery_changed": True,
               "best_improved": False, "repair_time_s": 2.0}
        result = summarize([row])
        self.assertEqual(result["by_rank"]["1"]["different_solution"], 0)
        self.assertEqual(result["totals"]["valid"], 0)

    def test_solution_identity_is_structural(self):
        solution = RecoverySolution(
            route_of_job={1: "R1"}, recovered=frozenset(),
            assignment={(1, "R1", 1): 2}, starts={(1, "R1", 1): 0},
            reported_makespan=1, reported_recovery_count=0, source="test",
        )
        self.assertTrue(_same_solution(solution, solution))


if __name__ == "__main__":
    unittest.main()
