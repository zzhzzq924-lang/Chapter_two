"""Unit tests for the deterministic CDR rule scheduler."""

from __future__ import annotations

import inspect
import unittest

from j_rqs.cdr_scheduler import construct_cdr
from j_rqs.phase5_generator import instance_hash
from j_rqs.recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
)
from j_rqs.recovery_validation import validate_recovery_solution


def _base_instance(
    jobs: tuple[RecoveryJob, ...],
    machines: tuple[RecoveryMachine, ...],
    current: dict[str, frozenset[int]],
    recoverable: dict[str, frozenset[int]],
    limit: int,
) -> RecoveryInstance:
    return RecoveryInstance(
        "CDR_TEST", jobs, machines,
        (ProcessCategory("r", "TURNING", "R"), ProcessCategory("s", "MILLING", "S")),
        RecoveryCapabilityState(current, recoverable), limit,
    )


def _one_op_job(job_id: int, category: str = "r", times=((1, 3),)) -> RecoveryJob:
    return RecoveryJob(
        job_id,
        (RecoveryRoute("R1", (RecoveryOperation(1, category, tuple(times)),)),),
    )


class CDRSchedulerTests(unittest.TestCase):
    def test_all_three_return_valid_solution(self) -> None:
        inst = _base_instance(
            (_one_op_job(1), _one_op_job(2)),
            (RecoveryMachine(1, "M1", frozenset({"r"})),),
            {"r": frozenset({1})}, {"r": frozenset()}, 0,
        )
        for algorithm in ("CDR2", "CDR3", "CDR4"):
            result = construct_cdr(inst, algorithm)
            self.assertEqual(result.status, "FEASIBLE")
            self.assertTrue(result.validation_ok)
            self.assertEqual(validate_recovery_solution(inst, result.solution), ())

    def test_route_and_machine_choices_are_legal(self) -> None:
        inst = _base_instance(
            (_one_op_job(1, times=((1, 3), (2, 1))),),
            (
                RecoveryMachine(1, "M1", frozenset({"r"})),
                RecoveryMachine(2, "M2", frozenset({"r"})),
            ),
            {"r": frozenset({1})}, {"r": frozenset({2})}, 1,
        )
        result = construct_cdr(inst, "CDR2")
        self.assertEqual(result.status, "FEASIBLE")
        key = (1, "R1", 1)
        self.assertIn(result.solution.assignment[key], (1, 2))
        self.assertIn(result.solution.route_of_job[1], ("R1",))

    def test_dag_precedence_is_respected(self) -> None:
        route = RecoveryRoute(
            "R1",
            (
                RecoveryOperation(1, "r", ((1, 5),)),
                RecoveryOperation(2, "r", ((1, 2),)),
                RecoveryOperation(3, "s", ((2, 1),)),
            ),
            precedences=((1, 3), (2, 3)),
        )
        inst = _base_instance(
            (RecoveryJob(1, (route,)),),
            (
                RecoveryMachine(1, "M1", frozenset({"r"})),
                RecoveryMachine(2, "M2", frozenset({"s"})),
            ),
            {"r": frozenset({1}), "s": frozenset({2})}, {}, 0,
        )
        result = construct_cdr(inst, "CDR4")
        self.assertEqual(result.status, "FEASIBLE")
        self.assertGreaterEqual(result.solution.starts[(1, "R1", 3)], 7)

    def test_machine_intervals_do_not_overlap(self) -> None:
        inst = _base_instance(
            (_one_op_job(1), _one_op_job(2)),
            (RecoveryMachine(1, "M1", frozenset({"r"})),),
            {"r": frozenset({1})}, {}, 0,
        )
        result = construct_cdr(inst, "CDR3")
        self.assertEqual(result.status, "FEASIBLE")
        self.assertEqual(result.solution.starts[(1, "R1", 1)], 0)
        self.assertEqual(result.solution.starts[(2, "R1", 1)], 3)

    def test_recovery_is_shared_and_counted_once(self) -> None:
        inst = _base_instance(
            (_one_op_job(1, times=((2, 3),)), _one_op_job(2, times=((2, 4),))),
            (RecoveryMachine(1, "M1", frozenset({"r"})), RecoveryMachine(2, "M2", frozenset({"r"}))),
            {"r": frozenset({1})}, {"r": frozenset({2})}, 1,
        )
        result = construct_cdr(inst, "CDR2")
        self.assertEqual(result.status, "FEASIBLE")
        self.assertEqual(result.solution.recovered, frozenset({("r", 2)}))
        self.assertEqual(result.recovery_count, 1)

    def test_recovery_budget_is_enforced(self) -> None:
        inst = _base_instance(
            (_one_op_job(1, "r", ((1, 5), (2, 1))), _one_op_job(2, "s", ((1, 5), (3, 1)))),
            (
                RecoveryMachine(1, "M1", frozenset({"r", "s"})),
                RecoveryMachine(2, "M2", frozenset({"r"})),
                RecoveryMachine(3, "M3", frozenset({"s"})),
            ),
            {"r": frozenset({1}), "s": frozenset({1})},
            {"r": frozenset({2}), "s": frozenset({3})}, 1,
        )
        result = construct_cdr(inst, "CDR3")
        self.assertEqual(result.status, "FEASIBLE")
        self.assertLessEqual(result.recovery_count, 1)

    def test_infeasible_budget_returns_status(self) -> None:
        inst = _base_instance(
            (_one_op_job(1, "r", ((2, 1),)), _one_op_job(2, "s", ((3, 1),))),
            (
                RecoveryMachine(1, "M1", frozenset({"r", "s"})),
                RecoveryMachine(2, "M2", frozenset({"r"})),
                RecoveryMachine(3, "M3", frozenset({"s"})),
            ),
            {"r": frozenset(), "s": frozenset()},
            {"r": frozenset({2}), "s": frozenset({3})}, 1,
        )
        result = construct_cdr(inst, "CDR4")
        self.assertEqual(result.status, "NO_FEASIBLE_SOLUTION")
        self.assertIsNone(result.solution)

    def test_srt_and_mrq_route_rules_are_distinct(self) -> None:
        route_short = RecoveryRoute("R1", (RecoveryOperation(1, "r", ((1, 10),)),))
        route_fast_recovery = RecoveryRoute("R2", (RecoveryOperation(1, "r", ((2, 1),)),))
        inst = _base_instance(
            (RecoveryJob(1, (route_short, route_fast_recovery)),),
            (
                RecoveryMachine(1, "M1", frozenset({"r"})),
                RecoveryMachine(2, "M2", frozenset({"r"})),
            ),
            {"r": frozenset({1})}, {"r": frozenset({2})}, 1,
        )
        self.assertEqual(construct_cdr(inst, "CDR2").solution.route_of_job[1], "R2")
        self.assertEqual(construct_cdr(inst, "CDR3").solution.route_of_job[1], "R1")
        self.assertEqual(construct_cdr(inst, "CDR4").solution.route_of_job[1], "R1")

    def test_sptm_lum_ectm_rules_are_recorded(self) -> None:
        inst = _base_instance(
            (_one_op_job(1, times=((1, 1), (2, 10))), _one_op_job(2, times=((1, 1), (2, 10)))),
            (
                RecoveryMachine(1, "M1", frozenset({"r"})),
                RecoveryMachine(2, "M2", frozenset({"r"})),
            ),
            {"r": frozenset({1, 2})}, {}, 0,
        )
        self.assertEqual(construct_cdr(inst, "CDR2").rule_statistics["machine_rule"], "SPTM")
        self.assertEqual(construct_cdr(inst, "CDR3").rule_statistics["machine_rule"], "LUM")
        self.assertEqual(construct_cdr(inst, "CDR4").rule_statistics["machine_rule"], "ECTM")

    def test_determinism_and_input_immutability(self) -> None:
        inst = _base_instance(
            (_one_op_job(1), _one_op_job(2)),
            (RecoveryMachine(1, "M1", frozenset({"r"})),),
            {"r": frozenset({1})}, {}, 0,
        )
        before = instance_hash(inst)
        left = construct_cdr(inst, "CDR4")
        right = construct_cdr(inst, "CDR4")
        self.assertEqual(instance_hash(inst), before)
        self.assertEqual(left.solution.route_of_job, right.solution.route_of_job)
        self.assertEqual(left.solution.assignment, right.solution.assignment)
        self.assertEqual(left.solution.starts, right.solution.starts)

    def test_cdr_path_does_not_import_cpsat(self) -> None:
        import j_rqs.cdr_scheduler as module
        source = inspect.getsource(module)
        self.assertNotIn("recovery_solver", source)
        self.assertNotIn("ortools", source)


if __name__ == "__main__":
    unittest.main()
