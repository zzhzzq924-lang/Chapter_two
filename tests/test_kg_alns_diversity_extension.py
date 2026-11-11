import unittest

from j_rqs.kg_alns_diversity_extension import (
    _build_summary,
    _load_baselines,
    _load_existing_b2,
    _load_states,
    _source_for_entry,
)


class DiversityExtensionTests(unittest.TestCase):
    def test_frozen_inputs_and_historical_coverage(self):
        _, states = _load_states()
        baselines = _load_baselines(states)
        existing = _load_existing_b2(states)
        self.assertEqual(len(states), 8)
        self.assertEqual(len(baselines), 32)
        self.assertEqual(len(existing), 4)

    def test_neighborhood_source_classification(self):
        self.assertEqual(_source_for_entry({"operator": "kg_joint"}), "kg_joint_exact_mask")
        self.assertEqual(_source_for_entry({"operator": "random"}), "random_operator")
        self.assertEqual(
            _source_for_entry({"operator": "fusion", "diversity_triggered": True, "diversity_reselection_strategy": "random_fallback"}),
            "random_fallback",
        )
        self.assertEqual(_source_for_entry({"operator": "fusion"}), "knowledge_direct")

    def test_summary_uses_lexicographic_objective(self):
        rows = []
        for algorithm, cmax in (("CP-SAT", 20), ("Ordinary-ALNS", 18), ("Random-ALNS", 17), ("KG-ALNS-B1", 19), ("KG-ALNS-B2", 16)):
            rows.append({
                "instance_id": "KG_MED_M01", "seed": 101, "algorithm": algorithm,
                "cmax": cmax, "recovery_count": 3, "validation_ok": True,
                "total_time_s": 180.0,
            })
        for case in (("KG_MED_M01", 103), ("KG_MED_M03", 101), ("KG_MED_M03", 103), ("KG_MED_M06", 101), ("KG_MED_M06", 103), ("KG_MED_M08", 101), ("KG_MED_M08", 103)):
            for algorithm in ("CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1", "KG-ALNS-B2"):
                rows.append({"instance_id": case[0], "seed": case[1], "algorithm": algorithm, "cmax": 20, "recovery_count": 3, "validation_ok": True, "total_time_s": 180.0})
        summary = _build_summary(rows)
        first = summary["pairs"][0]
        self.assertEqual(first["b1_vs_b2"], "RIGHT_WIN")
        self.assertEqual(first["b2_vs_random"], "LEFT_WIN")


if __name__ == "__main__":
    unittest.main()

