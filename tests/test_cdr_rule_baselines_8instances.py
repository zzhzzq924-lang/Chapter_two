"""Smoke tests for the eight-instance CDR baseline driver."""

from __future__ import annotations

import inspect
import unittest

import j_rqs.cdr_rule_baselines_8instances as driver


class CDRRuleBaselinesEightInstanceTests(unittest.TestCase):
    def test_frozen_scope_and_rule_set(self) -> None:
        self.assertEqual(driver.INSTANCE_LABELS, tuple(f"M{i:02d}" for i in range(1, 9)))
        self.assertEqual(driver.ALGORITHMS, ("CDR2", "CDR3", "CDR4"))
        self.assertEqual(driver.REUSED_INSTANCES, {"M03", "M06", "M08"})
        self.assertEqual(driver.FROZEN_COMMIT, "bcd6f62bf25258b42a6ca8ac6b06db151a7459a9")

    def test_driver_does_not_call_external_solvers_or_other_algorithms(self) -> None:
        source = inspect.getsource(driver)
        self.assertNotIn("recovery_solver", source)
        self.assertNotIn("kg_alns", source)
        self.assertNotIn("random_alns", source)
        self.assertNotIn("ortools", source)

    def test_lexicographic_objective(self) -> None:
        self.assertEqual(driver._lexicographic({"cmax": 10, "recovery_count": 2}), (10, 2))
        self.assertLess(
            driver._lexicographic({"cmax": 10, "recovery_count": 2}),
            driver._lexicographic({"cmax": 11, "recovery_count": 0}),
        )
        self.assertLess(
            driver._lexicographic({"cmax": 10, "recovery_count": 1}),
            driver._lexicographic({"cmax": 10, "recovery_count": 2}),
        )


if __name__ == "__main__":
    unittest.main()
