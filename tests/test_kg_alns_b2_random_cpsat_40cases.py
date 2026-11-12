import tempfile
import unittest
from pathlib import Path

from j_rqs.kg_alns_b2_random_cpsat_40cases import (
    ALGORITHMS, ALL_CASES, NEW_ALNS_CASES, _checkpoint, _load_history,
)


class KGALNSB2RandomCP40Tests(unittest.TestCase):
    def test_matrix_and_historical_counts(self):
        self.assertEqual(len(ALL_CASES), 40)
        self.assertEqual(len(ALGORITHMS), 3)
        history = _load_history()
        self.assertEqual(sum(k[2] == "KG-ALNS-B2" for k in history), 28)
        self.assertEqual(sum(k[2] == "Random-ALNS" for k in history), 28)
        self.assertEqual(sum(k[2] == "CP-SAT" for k in history), 8)
        self.assertEqual(len(NEW_ALNS_CASES), 12)

    def test_checkpoint_without_trace_is_na(self):
        initial = type("S", (), {"reported_makespan": 10, "reported_recovery_count": 2})()
        result = _checkpoint([], initial, 60)
        self.assertEqual(result["source"], "N/A_NO_TRACE")
        self.assertIsNone(result["cmax"])

    def test_checkpoint_uses_trace_not_interpolation(self):
        initial = type("S", (), {"reported_makespan": 10, "reported_recovery_count": 2})()
        trace = [{"cumulative_time_s": 12, "iteration": 1,
                  "best_cmax_after": 9, "best_recovery_after": 2}]
        result = _checkpoint(trace, initial, 60)
        self.assertEqual(result["cmax"], 9)
        self.assertEqual(result["source_iteration"], 1)

    def test_no_duplicate_historical_keys(self):
        history = _load_history()
        self.assertEqual(len(history), len(set(history)))


if __name__ == "__main__":
    unittest.main()
