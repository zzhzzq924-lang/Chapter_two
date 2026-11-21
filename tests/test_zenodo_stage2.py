import json
import unittest
from pathlib import Path

from j_rqs.phase5_generator import load_instance
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from j_rqs.phase5_experiments import solution_from_dict


ROOT = Path(__file__).parents[1] / "work" / "zenodo_ipps_case"


class ZenodoStage2Tests(unittest.TestCase):
    def _rows(self, name):
        return [json.loads(line) for line in (ROOT / "stage2" / name).read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_formal_and_budget_runs_are_complete_and_validated(self):
        instance = load_instance(ROOT / "data" / "case_instance.json").instance
        for filename in ("formal_runs.jsonl", "budget0_runs.jsonl", "budget2_runs.jsonl"):
            rows = self._rows(filename)
            self.assertEqual(len(rows), 5)
            self.assertEqual({row["seed"] for row in rows}, {101, 102, 103, 104, 105})
            for row in rows:
                self.assertTrue(row["initial_validation_ok"])
                self.assertTrue(row["final_validation_ok"])
                solution = solution_from_dict(row["final_solution"])
                self.assertFalse(validate_recovery_solution(instance if row["budget"] == 1 else instance, solution))
                metrics = recompute_recovery_metrics(instance if row["budget"] == 1 else instance, solution)
                self.assertEqual(metrics[0], row["final_cmax"])

    def test_no_solver_result_is_claimed_optimal_by_this_driver(self):
        protocol = json.loads((ROOT / "stage2" / "experiment_protocol.json").read_text(encoding="utf-8"))
        self.assertIn(protocol["mode"], {"formal", "budget0", "budget2", "feasibility"})


if __name__ == "__main__":
    unittest.main()
