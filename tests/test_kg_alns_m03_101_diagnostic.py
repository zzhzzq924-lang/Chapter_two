import unittest

from j_rqs.kg_alns_m03_101_diagnostic import _lex_key, _scope_from_ordinary, _solution_diff
from j_rqs.kg_reward_comparison import SOURCE, _validate_source


class M03DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, instances, _ = _validate_source(SOURCE)
        cls.instance = instances["KG_MED_M03"]["bundle"].instance
        cls.initial = instances["KG_MED_M03"]["initial_101"].solution

    def test_lex_key_and_same_solution_diff(self):
        self.assertEqual(_lex_key(self.initial), (66, 3))
        diff = _solution_diff(self.initial, self.initial)
        self.assertTrue(diff["same_as_current"])
        self.assertEqual(diff["route_changes"], 0)
        self.assertEqual(diff["machine_changes"], 0)

    def test_solution_diff_detects_structure_change(self):
        self.assertFalse(_solution_diff(self.initial, None)["same_as_current"])

    def test_ordinary_scope_is_explicit(self):
        scope = _scope_from_ordinary(self.instance, (1, 2, 3))
        self.assertEqual(scope["release_mode"], "ordinary_job_neighborhood")
        self.assertGreater(scope["released_route_count"], 0)
        self.assertGreater(scope["released_x_count"], 0)
        self.assertEqual(scope["released_q_ids"], "ALL_RECOVERY_VARIABLES")


if __name__ == "__main__":
    unittest.main()
