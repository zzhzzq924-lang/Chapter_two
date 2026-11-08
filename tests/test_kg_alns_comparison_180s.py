import unittest

from j_rqs.kg_alns_comparison_180s import (
    CHECKPOINTS,
    _algorithm_config,
    _checkpoint_from_trace,
    _lex_compare,
)


class KGALNSComparison180Tests(unittest.TestCase):
    def test_all_search_configs_use_180_seconds_and_workers_one(self):
        for algorithm in ("Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1"):
            config = _algorithm_config(algorithm, 101)
            self.assertEqual(config.total_time_limit_s, 180.0)
            self.assertEqual(config.repair_time_limit_s, 2.0)
            self.assertEqual(config.seed, 101)
        self.assertEqual(_algorithm_config("KG-ALNS-B1", 101).kg_joint_selection_mode, "value_ranked")

    def test_kg_config_is_seven_operator_configuration(self):
        config = _algorithm_config("KG-ALNS-B1", 101)
        self.assertIn("kg_joint", config.enabled_operators)
        self.assertEqual(len(config.enabled_operators), 7)
        self.assertEqual(config.adaptive_reward_mode, "informative_reward")

    def test_checkpoint_uses_trace_without_interpolation(self):
        initial = type("Initial", (), {"reported_makespan": 20, "reported_recovery_count": 3})()
        result = type("Result", (), {"trace": (
            {"cumulative_time_s": 55.0, "best_cmax_after": 18, "best_recovery_after": 3, "iteration": 5},
            {"cumulative_time_s": 65.0, "best_cmax_after": 17, "best_recovery_after": 2, "iteration": 6},
        )})()
        checkpoint = _checkpoint_from_trace(result, initial, 60)
        self.assertEqual(checkpoint["cmax"], 18)
        self.assertEqual(checkpoint["recovery_count"], 3)
        self.assertEqual(checkpoint["source_time_s"], 55.0)
        self.assertEqual(checkpoint["source"], "trace_best_so_far")

    def test_cp_sat_intermediate_is_not_fabricated(self):
        from j_rqs.kg_alns_comparison_180s import _na_checkpoints
        checkpoints = _na_checkpoints()
        self.assertEqual(set(map(int, checkpoints)), set(CHECKPOINTS))
        self.assertTrue(all(row["source"].startswith("N/A") for row in checkpoints.values()))

    def test_lexicographic_comparison(self):
        self.assertEqual(_lex_compare((10, 3), (11, 3)), "LEFT_WIN")
        self.assertEqual(_lex_compare((10, 3), (10, 3)), "TIE")
        self.assertEqual(_lex_compare((11, 3), (10, 3)), "RIGHT_WIN")
        self.assertIsNone(_lex_compare(None, (10, 3)))


if __name__ == "__main__":
    unittest.main()
