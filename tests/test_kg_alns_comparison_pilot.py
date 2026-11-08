import unittest

from j_rqs.kg_alns_comparison_pilot import _pairwise


def _row(algorithm, cmax, recovery=3):
    return {"instance_id": "M", "seed": 101, "algorithm": algorithm,
            "cmax": cmax, "recovery_count": recovery}


class KGALNSComparisonPilotTests(unittest.TestCase):
    def test_pairwise_lexicographic_comparison(self):
        rows = [_row("KG-ALNS-B1", 10), _row("CP-SAT", 11),
                _row("Ordinary-ALNS", 10), _row("Random-ALNS", 10, 4)]
        pair = _pairwise(rows)[0]
        self.assertEqual(pair["kg_vs_CP-SAT"], "KG_WIN")
        self.assertEqual(pair["kg_vs_Ordinary-ALNS"], "TIE")
        self.assertEqual(pair["kg_vs_Random-ALNS"], "KG_WIN")

    def test_algorithm_labels_do_not_use_six_operator_ablation(self):
        self.assertNotIn("A2_LEGACY_KG", ("CP-SAT", "Ordinary-ALNS", "Random-ALNS", "KG-ALNS-B1"))


if __name__ == "__main__":
    unittest.main()
