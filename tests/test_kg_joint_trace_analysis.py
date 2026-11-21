import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
REPORT = ROOT / "reports" / "zenodo_ipps_batch"


class KGJointTraceAnalysisTests(unittest.TestCase):
    def test_summary_bounds_and_non_joint_exclusion(self):
        rows = list(csv.DictReader((REPORT / "kg_joint_trace_summary.csv").open(encoding="utf-8-sig")))
        self.assertEqual(len(rows), 10)
        for row in rows:
            calls = int(row["kg_joint_calls"])
            self.assertLessEqual(int(row["valid_candidates"]), calls)
            self.assertLessEqual(int(row["accepted"]), int(row["valid_candidates"]))
            self.assertLessEqual(int(row["best_updates"]), int(row["valid_candidates"]))
            self.assertLessEqual(int(row["structure_changes"]), int(row["valid_candidates"]))

    def test_representative_event_is_single_trace_location(self):
        event = json.loads((REPORT / "kg_joint_representative_event.json").read_text(encoding="utf-8"))
        self.assertEqual(event["kg_mask_valid"], True)
        self.assertTrue(event["candidate_feasible"])
        self.assertTrue(event["accepted"])
        self.assertTrue(event["best_updated"])
        self.assertGreater(event["route_changes"] + event["assignment_changes"] + event["recovery_changes"], 0)
        self.assertIn("source_trace_key", event)

    def test_missing_operation_level_values_are_not_fabricated(self):
        event = json.loads((REPORT / "kg_joint_representative_event.json").read_text(encoding="utf-8"))
        self.assertNotIn("changed_operation_ids", event)
        self.assertNotIn("before_assignment", event)
        self.assertNotIn("after_assignment", event)


if __name__ == "__main__":
    unittest.main()
