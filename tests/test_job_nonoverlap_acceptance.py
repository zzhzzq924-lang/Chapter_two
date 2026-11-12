import unittest

from j_rqs.metaheuristic_decoder import Individual, decode, encode_solution
from j_rqs.recovery_model import RecoverySolution
from j_rqs.recovery_validation import validate_recovery_solution
from tests.test_job_nonoverlap import parallel_instance, two_job_parallel_instance


class JobNonOverlapAcceptanceTests(unittest.TestCase):
    def test_different_jobs_can_overlap_on_different_machines(self):
        inst = two_job_parallel_instance()
        solution = RecoverySolution(
            {1: "R1", 2: "R1"}, frozenset(),
            {(1, "R1", 1): 1, (1, "R1", 2): 2,
             (2, "R1", 1): 3, (2, "R1", 2): 4},
            {(1, "R1", 1): 0, (1, "R1", 2): 5,
             (2, "R1", 1): 0, (2, "R1", 2): 5}, 12, 0,
        )
        self.assertFalse(validate_recovery_solution(inst, solution))

    def test_both_serial_orders_are_accepted(self):
        inst = parallel_instance()
        for starts in (
            {(1, "R1", 1): 0, (1, "R1", 2): 5},
            {(1, "R1", 1): 7, (1, "R1", 2): 0},
        ):
            solution = RecoverySolution(
                {1: "R1"}, frozenset(),
                {(1, "R1", 1): 1, (1, "R1", 2): 2}, starts, 12, 0,
            )
            self.assertFalse(validate_recovery_solution(inst, solution))

    def test_qualification_budget_is_not_exceeded(self):
        inst = parallel_instance()
        self.assertEqual(inst.recovery_limit, 0)
        self.assertFalse(validate_recovery_solution(inst, RecoverySolution(
            {1: "R1"}, frozenset(),
            {(1, "R1", 1): 1, (1, "R1", 2): 2},
            {(1, "R1", 1): 0, (1, "R1", 2): 5}, 12, 0,
        )))

    def test_invalid_legacy_overlapping_start_gene_is_rejected(self):
        inst = parallel_instance()
        individual = Individual(
            {1: 0}, {(1, "R1", 1): (1,), (1, "R1", 2): (2,)},
            {(1, "R1", 1): 0.0, (1, "R1", 2): 0.0},
            {(1, "R1", 1): 0, (1, "R1", 2): 0},
        )
        self.assertIsNone(decode(inst, individual))


if __name__ == "__main__":
    unittest.main()
