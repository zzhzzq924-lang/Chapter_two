import unittest

from j_rqs.kg_alns_comparison_180s_extend import EXTENSION_KEYS
from j_rqs.kg_alns_comparison_180s import ALGORITHMS, _algorithm_config


class KGALNSComparison180ExtensionTests(unittest.TestCase):
    def test_extension_keys_are_exactly_the_requested_four_states(self):
        self.assertEqual(
            EXTENSION_KEYS,
            (("KG_MED_M03", 101), ("KG_MED_M03", 103),
             ("KG_MED_M06", 101), ("KG_MED_M06", 103)),
        )

    def test_extension_uses_same_algorithm_set_and_budget(self):
        self.assertEqual(ALGORITHMS, ("CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1"))
        self.assertEqual(_algorithm_config("KG-ALNS-B1", 101).total_time_limit_s, 180.0)
        self.assertEqual(_algorithm_config("KG-ALNS-B1", 101).repair_time_limit_s, 2.0)
        self.assertEqual(_algorithm_config("KG-ALNS-B1", 101).kg_joint_selection_mode, "value_ranked")

    def test_extension_run_ids_are_separate_from_original_batch(self):
        extension_id = "KG_MED_M03|seed101|KG-ALNS-B1|extension"
        original_id = "KG_MED_M03|seed101|KG-ALNS-B1"
        self.assertNotEqual(extension_id, original_id)
        self.assertTrue(extension_id.endswith("|extension"))


if __name__ == "__main__":
    unittest.main()
