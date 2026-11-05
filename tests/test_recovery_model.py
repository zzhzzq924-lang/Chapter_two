"""T1-T8 tests for the canonical qualification-recovery model."""

from __future__ import annotations

import unittest
import csv
import json
import tempfile
from pathlib import Path

from j_rqs.instances_c import ALL_C
from j_rqs.recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
    RecoverySolution,
)
from j_rqs.recovery_solver import (
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_output import write_result_csv, write_result_json
from j_rqs.recovery_validation import validate_recovery_solution


CONFIG = RecoverySolverConfig(workers=1, random_seed=0, time_limit_s=10.0)


def category(category_id: str = "r") -> ProcessCategory:
    return ProcessCategory(category_id, "TURNING", "ROT_FINE")


def machine(machine_id: int, *category_ids: str) -> RecoveryMachine:
    return RecoveryMachine(
        machine_id, f"M{machine_id}", frozenset(category_ids)
    )


def operation(
    index: int, category_id: str, times: tuple[tuple[int, int], ...]
) -> RecoveryOperation:
    return RecoveryOperation(index, category_id, times)


def route(route_id: str, *operations: RecoveryOperation) -> RecoveryRoute:
    return RecoveryRoute(route_id, tuple(operations))


def job(job_id: int, *routes: RecoveryRoute) -> RecoveryJob:
    return RecoveryJob(job_id, tuple(routes))


def instance(
    instance_id: str,
    jobs: tuple[RecoveryJob, ...],
    machines: tuple[RecoveryMachine, ...],
    categories: tuple[ProcessCategory, ...],
    current: dict[str, frozenset[int]],
    recoverable: dict[str, frozenset[int]],
    recovery_limit: int,
) -> RecoveryInstance:
    return RecoveryInstance(
        instance_id=instance_id,
        jobs=jobs,
        machines=machines,
        categories=categories,
        capability=RecoveryCapabilityState(current, recoverable),
        recovery_limit=recovery_limit,
    )


class RecoveryModelTests(unittest.TestCase):
    def assert_valid(self, instance_, outcome) -> None:
        self.assertIsNotNone(outcome.solution)
        self.assertIn(outcome.status, ("OPTIMAL", "FEASIBLE"))
        self.assertEqual(outcome.violations, ())
        self.assertEqual(
            validate_recovery_solution(instance_, outcome.solution), ()
        )

    def test_t1_no_recovery_uses_only_currently_qualified_machine(self) -> None:
        r = category()
        inst = instance(
            "T1",
            (job(1, route("R1", operation(1, "r", ((1, 10), (2, 1))))),),
            (machine(1, "r"), machine(2, "r")),
            (r,),
            {"r": frozenset({1})},
            {"r": frozenset({2})},
            0,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual((outcome.makespan, outcome.recovery_count), (10, 0))
        self.assertEqual(outcome.solution.assignment[(1, "R1", 1)], 1)
        self.assertEqual(outcome.solution.recovered, frozenset())

    def test_t2_single_recovery_is_selected_when_faster(self) -> None:
        r = category()
        inst = instance(
            "T2",
            (job(1, route("R1", operation(1, "r", ((1, 10), (2, 2))))),),
            (machine(1, "r"), machine(2, "r")),
            (r,),
            {"r": frozenset({1})},
            {"r": frozenset({2})},
            1,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual((outcome.makespan, outcome.recovery_count), (2, 1))
        self.assertEqual(outcome.solution.assignment[(1, "R1", 1)], 2)
        self.assertEqual(outcome.solution.recovered, frozenset({("r", 2)}))

    def test_t3_shared_recovery_is_counted_once_for_two_jobs(self) -> None:
        r = category("rS")
        shared_operation = operation(1, "rS", ((1, 100), (3, 2)))
        inst = instance(
            "T3",
            (
                job(1, route("R1", shared_operation)),
                job(2, route("R1", shared_operation)),
            ),
            (machine(1, "rS"), machine(2, "rS"), machine(3, "rS")),
            (r,),
            {"rS": frozenset({1})},
            {"rS": frozenset({3})},
            1,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual((outcome.makespan, outcome.recovery_count), (4, 1))
        self.assertEqual(outcome.solution.recovered, frozenset({("rS", 3)}))
        served = [
            key for key, machine_id in outcome.solution.assignment.items()
            if machine_id == 3
        ]
        self.assertEqual(len(served), 2)

    def test_t4_forbidden_recovery_machine_is_never_used(self) -> None:
        r = category()
        inst = instance(
            "T4",
            (job(1, route("R1", operation(1, "r", ((1, 20), (2, 1))))),),
            (machine(1, "r"), machine(2, "r")),
            (r,),
            {"r": frozenset({1})},
            {},
            1,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual((outcome.makespan, outcome.recovery_count), (20, 0))
        self.assertEqual(outcome.solution.assignment[(1, "R1", 1)], 1)

        invalid = RecoverySolution(
            route_of_job={1: "R1"},
            recovered=frozenset(),
            assignment={(1, "R1", 1): 2},
            starts={(1, "R1", 1): 0},
            reported_makespan=1,
            reported_recovery_count=0,
        )
        codes = {v.code for v in validate_recovery_solution(inst, invalid)}
        self.assertIn("MACHINE_NOT_AUTHORIZED", codes)

    def test_t5_route_choice_and_recovery_are_optimized_jointly(self) -> None:
        r_a, r_b = category("rA"), category("rB")
        inst = instance(
            "T5",
            (
                job(
                    1,
                    route("R1", operation(1, "rA", ((1, 10),))),
                    route("R2", operation(1, "rB", ((2, 2),))),
                ),
            ),
            (machine(1, "rA"), machine(2, "rB")),
            (r_a, r_b),
            {"rA": frozenset({1})},
            {"rB": frozenset({2})},
            1,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual(outcome.solution.route_of_job[1], "R2")
        self.assertEqual((outcome.makespan, outcome.recovery_count), (2, 1))
        self.assertEqual(outcome.solution.recovered, frozenset({("rB", 2)}))

    def test_t6a_equal_cmax_prefers_zero_recovery(self) -> None:
        cats = (category("rA"), category("rB"), category("rC"))
        inst = instance(
            "T6A",
            (
                job(
                    1,
                    route("R1", operation(1, "rA", ((1, 5),))),
                    route("R2", operation(1, "rB", ((2, 5),))),
                    route("R3", operation(1, "rC", ((3, 5),))),
                ),
            ),
            (machine(1, "rA"), machine(2, "rB"), machine(3, "rC")),
            cats,
            {"rA": frozenset({1}), "rB": frozenset({2})},
            {"rC": frozenset({3})},
            1,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual(outcome.makespan, 5)
        self.assertEqual(outcome.recovery_count, 0)
        self.assertIn(outcome.solution.route_of_job[1], {"R1", "R2"})
        self.assertTrue(outcome.makespan_optimal)
        self.assertTrue(outcome.recovery_count_optimal)

    def test_t6b_lower_cmax_dominates_recovery_count(self) -> None:
        cats = (category("rA"), category("rB"), category("rC"))
        inst = instance(
            "T6B",
            (
                job(
                    1,
                    route("R1", operation(1, "rA", ((1, 5),))),
                    route("R2", operation(1, "rB", ((2, 5),))),
                    route("R3", operation(1, "rC", ((3, 3),))),
                ),
            ),
            (machine(1, "rA"), machine(2, "rB"), machine(3, "rC")),
            cats,
            {"rA": frozenset({1}), "rB": frozenset({2})},
            {"rC": frozenset({3})},
            1,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        self.assertEqual(outcome.solution.route_of_job[1], "R3")
        self.assertEqual((outcome.makespan, outcome.recovery_count), (3, 1))

    def test_t7_validator_detects_route_mixing_overlap_and_precedence(self) -> None:
        cats = (category("r1"), category("r2"))
        inst = instance(
            "T7",
            (
                job(
                    1,
                    route(
                        "R1",
                        operation(1, "r1", ((1, 2),)),
                        operation(2, "r2", ((2, 2),)),
                    ),
                    route("R2", operation(1, "r1", ((1, 4),))),
                ),
                job(2, route("S1", operation(1, "r1", ((1, 2),)))),
            ),
            (machine(1, "r1"), machine(2, "r2")),
            cats,
            {"r1": frozenset({1}), "r2": frozenset({2})},
            {},
            0,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        solution = outcome.solution

        extra_assignment = dict(solution.assignment)
        extra_starts = dict(solution.starts)
        extra_assignment[(1, "R2", 1)] = 1
        extra_starts[(1, "R2", 1)] = 0
        route_mixing = RecoverySolution(
            route_of_job=dict(solution.route_of_job),
            recovered=solution.recovered,
            assignment=extra_assignment,
            starts=extra_starts,
            reported_makespan=solution.reported_makespan,
            reported_recovery_count=solution.reported_recovery_count,
        )
        self.assertIn(
            "UNSELECTED_OPERATION_ASSIGNED",
            {v.code for v in validate_recovery_solution(inst, route_mixing)},
        )

        overlap_starts = dict(solution.starts)
        overlap_starts[(1, "R1", 1)] = 0
        overlap_starts[(2, "S1", 1)] = 0
        overlap = RecoverySolution(
            route_of_job=dict(solution.route_of_job),
            recovered=solution.recovered,
            assignment=dict(solution.assignment),
            starts=overlap_starts,
            reported_makespan=solution.reported_makespan,
            reported_recovery_count=solution.reported_recovery_count,
        )
        self.assertIn(
            "MACHINE_OVERLAP",
            {v.code for v in validate_recovery_solution(inst, overlap)},
        )

        precedence_starts = dict(solution.starts)
        precedence_starts[(1, "R1", 2)] = 0
        precedence = RecoverySolution(
            route_of_job=dict(solution.route_of_job),
            recovered=solution.recovered,
            assignment=dict(solution.assignment),
            starts=precedence_starts,
            reported_makespan=solution.reported_makespan,
            reported_recovery_count=solution.reported_recovery_count,
        )
        self.assertIn(
            "PRECEDENCE_VIOLATED",
            {v.code for v in validate_recovery_solution(inst, precedence)},
        )

    def test_t8_legacy_c_instances_convert_and_solve(self) -> None:
        for name, factory in ALL_C.items():
            legacy = factory()
            convertible = sum(
                len(legacy.capability.qualifiable_costs(recipe.recipe_id))
                for recipe in legacy.recipes
            )
            converted = RecoveryInstance.from_ipps_instance(
                legacy, recovery_limit=convertible
            )
            with self.subTest(instance=name):
                outcome = solve_recovery_instance(converted, CONFIG)
                self.assert_valid(converted, outcome)
                self.assertIn(outcome.status, ("OPTIMAL", "FEASIBLE"))

    def test_standard_json_and_csv_output(self) -> None:
        r = category()
        inst = instance(
            "OUTPUT",
            (job(1, route("R1", operation(1, "r", ((1, 3),)))),),
            (machine(1, "r"),),
            (r,),
            {"r": frozenset({1})},
            {},
            0,
        )
        outcome = solve_recovery_instance(inst, CONFIG)
        self.assert_valid(inst, outcome)
        with tempfile.TemporaryDirectory() as folder:
            json_path = write_result_json(
                Path(folder) / "result.json", inst, outcome
            )
            csv_path = write_result_csv(
                Path(folder) / "result.csv", inst, outcome
            )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["instance_id"], "OUTPUT")
            self.assertEqual(payload["makespan"], 3)
            self.assertTrue(payload["validation"]["ok"])
            self.assertEqual(payload["routes"], {"1": "R1"})
            self.assertEqual(len(payload["operations"]), 1)
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["machine_id"], "1")
            self.assertEqual(rows[0]["validation_ok"], "True")


if __name__ == "__main__":
    unittest.main()
