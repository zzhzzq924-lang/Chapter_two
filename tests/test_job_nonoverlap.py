import unittest

from j_rqs.cdr_scheduler import construct_cdr
from j_rqs.metaheuristic_decoder import encode_solution, decode
from j_rqs.recovery_model import (
    ProcessCategory, RecoveryCapabilityState, RecoveryInstance, RecoveryJob,
    RecoveryMachine, RecoveryOperation, RecoveryRoute, RecoverySolution,
)
from j_rqs.recovery_solver import RecoverySolverConfig, solve_recovery_instance
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution


def parallel_instance(two_routes=False):
    cats = (ProcessCategory("A", "f", "a"), ProcessCategory("B", "f", "b"))
    route = RecoveryRoute(
        "R1",
        (RecoveryOperation(1, "A", ((1, 5),)), RecoveryOperation(2, "B", ((2, 7),))),
        precedences=(),
    )
    routes = (route,)
    if two_routes:
        routes = (route, RecoveryRoute(
            "R2",
            (RecoveryOperation(1, "A", ((1, 5),)), RecoveryOperation(2, "B", ((2, 7),))),
            precedences=(),
        ))
    jobs = (RecoveryJob(1, routes),)
    machines = (
        RecoveryMachine(1, "M1", frozenset({"A"})),
        RecoveryMachine(2, "M2", frozenset({"B"})),
    )
    return RecoveryInstance(
        "JOB_NONOVERLAP",
        jobs, machines,
        cats,
        RecoveryCapabilityState({"A": frozenset({1}), "B": frozenset({2})}, {"A": frozenset(), "B": frozenset()}),
        0,
    )


def two_job_parallel_instance():
    cats = (ProcessCategory("A", "f", "a"), ProcessCategory("B", "f", "b"),
            ProcessCategory("C", "f", "c"), ProcessCategory("D", "f", "d"))
    r1 = RecoveryRoute("R1", (RecoveryOperation(1, "A", ((1, 5),)), RecoveryOperation(2, "B", ((2, 7),))), precedences=())
    r2 = RecoveryRoute("R1", (RecoveryOperation(1, "C", ((3, 5),)), RecoveryOperation(2, "D", ((4, 7),))), precedences=())
    machines = (RecoveryMachine(1, "M1", frozenset({"A"})), RecoveryMachine(2, "M2", frozenset({"B"})),
                RecoveryMachine(3, "M3", frozenset({"C"})), RecoveryMachine(4, "M4", frozenset({"D"})))
    cap = RecoveryCapabilityState({"A": frozenset({1}), "B": frozenset({2}), "C": frozenset({3}), "D": frozenset({4})}, {x: frozenset() for x in ("A", "B", "C", "D")})
    return RecoveryInstance("JOB_PARALLEL", (RecoveryJob(1, (r1,)), RecoveryJob(2, (r2,))), machines, cats, cap, 0)


class JobNonOverlapTests(unittest.TestCase):
    def test_solver_serializes_unrelated_operations(self):
        out = solve_recovery_instance(parallel_instance(), RecoverySolverConfig(time_limit_s=5, workers=1))
        self.assertIsNotNone(out.solution)
        self.assertEqual(out.makespan, 12)
        self.assertNotEqual(out.solution.starts[(1, "R1", 1)], out.solution.starts[(1, "R1", 2)])
        self.assertFalse(validate_recovery_solution(parallel_instance(), out.solution))

    def test_validator_reports_job_overlap(self):
        sol = RecoverySolution(
            {1: "R1"}, frozenset(),
            {(1, "R1", 1): 1, (1, "R1", 2): 2},
            {(1, "R1", 1): 0, (1, "R1", 2): 0},
            7, 0,
        )
        self.assertIn("JOB_OPERATION_OVERLAP", {x.code for x in validate_recovery_solution(parallel_instance(), sol)})

    def test_either_serial_order_is_valid(self):
        inst = parallel_instance()
        for starts in ({(1, "R1", 1): 0, (1, "R1", 2): 5},
                       {(1, "R1", 1): 7, (1, "R1", 2): 0}):
            sol = RecoverySolution({1: "R1"}, frozenset(),
                {(1, "R1", 1): 1, (1, "R1", 2): 2}, starts, 12, 0)
            self.assertNotIn("JOB_OPERATION_OVERLAP", {x.code for x in validate_recovery_solution(inst, sol)})

    def test_different_jobs_can_run_in_parallel(self):
        out = solve_recovery_instance(two_job_parallel_instance(), RecoverySolverConfig(time_limit_s=5, workers=1))
        self.assertIn(0, (out.solution.starts[(2, "R1", 1)], out.solution.starts[(2, "R1", 2)]))
        self.assertFalse(validate_recovery_solution(two_job_parallel_instance(), out.solution))

    def test_unselected_route_intervals_do_not_constrain_selected_route(self):
        inst = parallel_instance(two_routes=True)
        out = solve_recovery_instance(inst, RecoverySolverConfig(time_limit_s=5, workers=1))
        self.assertIsNotNone(out.solution)
        self.assertIn(out.solution.route_of_job[1], {"R1", "R2"})
        self.assertFalse(validate_recovery_solution(inst, out.solution))

    def test_decoder_and_cdr_obey_job_nonoverlap(self):
        inst = parallel_instance()
        out = solve_recovery_instance(inst, RecoverySolverConfig(time_limit_s=5, workers=1))
        decoded = decode(inst, encode_solution(inst, out.solution))
        self.assertIsNotNone(decoded)
        self.assertFalse(validate_recovery_solution(inst, decoded))
        for alg in ("CDR2", "CDR3", "CDR4"):
            result = construct_cdr(inst, alg)
            self.assertTrue(result.validation_ok)
            self.assertLessEqual(result.recovery_count or 0, inst.recovery_limit)


if __name__ == "__main__":
    unittest.main()
