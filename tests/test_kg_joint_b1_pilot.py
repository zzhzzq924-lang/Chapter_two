from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from j_rqs.kg_joint_b1_pilot import _score_mask_machine_check, run_smoke


class KGJointB1PilotSmokeTests(unittest.TestCase):
    def test_smoke_writes_protocol_and_verified_initial_record_without_alns(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "smoke"
            record = run_smoke(target)
            protocol = json.loads((target / "protocol.json").read_text(encoding="utf-8"))
            stored = json.loads((target / "smoke_record.json").read_text(encoding="utf-8"))
            self.assertEqual(record, stored)
            self.assertFalse(record["alns_executed"])
            self.assertTrue(record["initial_validation_ok"])
            self.assertEqual(len(protocol["input_hashes"]), 8)
            self.assertIn("101", protocol["input_hashes"][0]["initial_solution_sha256"])

    def test_machine_domain_check_records_mismatch_without_reconciling_it(self):
        record = _score_mask_machine_check(
            {"candidate_machines": [{"operation_key": [1, "R1", 1],
                                     "allowed_machines": [2, 7]}]},
            {"current_action": {"1:R1:1": [2, 7]}},
            {"allowed_x": [{"operation_key": [1, "R1", 1],
                            "allowed_machines": [2, 7, 9]}]},
        )
        self.assertEqual(record["mismatch_count"], 1)
        self.assertEqual(record["mismatches"][0]["score_allowed_machines"], [2, 7])
        self.assertEqual(record["mismatches"][0]["mask_allowed_machines"], [2, 7, 9])


if __name__ == "__main__":
    unittest.main()
