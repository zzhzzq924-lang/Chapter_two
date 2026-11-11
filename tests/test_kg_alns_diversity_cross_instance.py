import dataclasses
import unittest

from j_rqs.kg_alns_diversity_cross_instance import (
    ALGORITHMS,
    CASES,
    _config_for,
    _winner,
)


class DiversityCrossInstanceTests(unittest.TestCase):
    def test_cases_and_algorithm_count_are_frozen(self):
        self.assertEqual(
            CASES,
            (("KG_MED_M02", 102), ("KG_MED_M04", 102),
             ("KG_MED_M05", 102), ("KG_MED_M07", 102)),
        )
        self.assertEqual(ALGORITHMS, ("KG-ALNS-B1", "KG-ALNS-B2", "Random-ALNS"))

    def test_b1_b2_only_differ_by_diversity_switch(self):
        b1 = dataclasses.asdict(_config_for("KG-ALNS-B1", 102))
        b2 = dataclasses.asdict(_config_for("KG-ALNS-B2", 102))
        self.assertFalse(b1["diversity_control_enabled"])
        self.assertTrue(b2["diversity_control_enabled"])
        b1.pop("diversity_control_enabled")
        b2.pop("diversity_control_enabled")
        self.assertEqual(b1, b2)

    def test_random_configuration_is_original_random_operator(self):
        random = _config_for("Random-ALNS", 102)
        self.assertEqual(random.enabled_operators, ("random",))
        self.assertFalse(random.compute_associations)
        self.assertEqual(random.seed, 102)
        self.assertEqual(random.total_time_limit_s, 180.0)
        self.assertEqual(random.repair_time_limit_s, 2.0)

    def test_lexicographic_winner(self):
        better = {"best_objective": [50, 3]}
        worse = {"best_objective": [51, 1]}
        equal = {"best_objective": [50, 3]}
        self.assertEqual(_winner(better, worse), "LEFT_WIN")
        self.assertEqual(_winner(better, equal), "TIE")
        self.assertEqual(_winner(worse, better), "RIGHT_WIN")


if __name__ == "__main__":
    unittest.main()

