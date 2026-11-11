import dataclasses
import unittest

from j_rqs.kg_alns_diversity_formal_seeds104_105 import (
    ALGORITHMS,
    CASES,
    _config_for,
    _winner,
)


class FormalSeeds104105Tests(unittest.TestCase):
    def test_case_matrix_is_exactly_pre_specified(self):
        self.assertEqual(len(CASES), 16)
        self.assertEqual({seed for _, seed in CASES}, {104, 105})
        self.assertEqual({instance for instance, _ in CASES}, {f"KG_MED_M{i:02d}" for i in range(1, 9)})
        self.assertEqual(ALGORITHMS, ("KG-ALNS-B1", "KG-ALNS-B2", "Random-ALNS"))

    def test_b1_b2_only_change_diversity_switch(self):
        b1 = dataclasses.asdict(_config_for("KG-ALNS-B1", 104))
        b2 = dataclasses.asdict(_config_for("KG-ALNS-B2", 104))
        self.assertFalse(b1["diversity_control_enabled"])
        self.assertTrue(b2["diversity_control_enabled"])
        b1.pop("diversity_control_enabled")
        b2.pop("diversity_control_enabled")
        self.assertEqual(b1, b2)

    def test_random_configuration_is_unchanged(self):
        config = _config_for("Random-ALNS", 105)
        self.assertEqual(config.enabled_operators, ("random",))
        self.assertFalse(config.compute_associations)
        self.assertEqual(config.seed, 105)
        self.assertEqual(config.total_time_limit_s, 180.0)
        self.assertEqual(config.repair_time_limit_s, 2.0)
        self.assertEqual(config.max_iterations, 10000)

    def test_lexicographic_comparison(self):
        self.assertEqual(_winner({"best_objective": [30, 3]}, {"best_objective": [31, 1]}), "LEFT_WIN")
        self.assertEqual(_winner({"best_objective": [30, 1]}, {"best_objective": [30, 2]}), "LEFT_WIN")
        self.assertEqual(_winner({"best_objective": [30, 2]}, {"best_objective": [30, 2]}), "TIE")


if __name__ == "__main__":
    unittest.main()

