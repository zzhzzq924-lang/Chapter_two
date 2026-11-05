"""Phase-3 tests: associations, neighbourhoods and local CP-SAT repair."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from j_rqs.decision_associations import analyze_decision_associations
from j_rqs.knowledge_neighborhoods import (
    NEIGHBORHOOD_TYPES,
    select_neighborhood,
)
from j_rqs.neighborhood_experiment import (
    run_single_neighborhood,
    single_round_payload,
)
from j_rqs.recovery_local_repair import repair_neighborhood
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
    RecoverySolveOutcome,
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution


CONFIG = RecoverySolverConfig(workers=1, random_seed=0, time_limit_s=10.0)


def cat(category_id: str) -> ProcessCategory:
    return ProcessCategory(category_id, "FAMILY", category_id.upper())


def machine(machine_id: int, *categories: str) -> RecoveryMachine:
    return RecoveryMachine(machine_id, f"M{machine_id}", frozenset(categories))


def op(index: int, category_id: str,
       times: tuple[tuple[int, int], ...]) -> RecoveryOperation:
    return RecoveryOperation(index, category_id, times)


def route(route_id: str, *operations: RecoveryOperation,
          precedences: tuple[tuple[int, int], ...] | None = None
          ) -> RecoveryRoute:
    return RecoveryRoute(route_id, tuple(operations),
                         precedences=precedences)


def job(job_id: int, *routes: RecoveryRoute) -> RecoveryJob:
    return RecoveryJob(job_id, tuple(routes))


def instance(instance_id: str, jobs: tuple[RecoveryJob, ...],
             machines: tuple[RecoveryMachine, ...],
             categories: tuple[ProcessCategory, ...],
             current: dict[str, frozenset[int]],
             recoverable: dict[str, frozenset[int]],
             B: int) -> RecoveryInstance:
    return RecoveryInstance(
        instance_id, jobs, machines, categories,
        RecoveryCapabilityState(current, recoverable), B,
        tags=("SYNTHETIC",),
    )


def solution(instance_, routes: dict[int, str],
             assignments: dict[tuple[int, str, int], int],
             starts: dict[tuple[int, str, int], int],
             recovered: frozenset[tuple[str, int]] = frozenset()
             ) -> RecoverySolution:
    ends = []
    for key, machine_id in assignments.items():
        job_id, route_id, index = key
        operation = instance_.job(job_id).route(route_id).operations[index - 1]
        ends.append(starts[key] + operation.processing_time(machine_id))
    return RecoverySolution(
        route_of_job=routes, recovered=recovered, assignment=assignments,
        starts=starts, reported_makespan=max(ends, default=0),
        reported_recovery_count=len(recovered),
    )


class AssociationAndNeighborhoodTests(unittest.TestCase):
    def partial_order_instance(self) -> tuple[RecoveryInstance, RecoverySolution]:
        categories = (cat("A"), cat("B"), cat("C"))
        inst = instance(
            "PARTIAL",
            (job(1, route(
                "R1",
                op(1, "A", ((1, 2),)),
                op(2, "B", ((2, 3),)),
                op(3, "C", ((3, 3),)),
                precedences=((1, 2), (1, 3)),
            )),),
            (machine(1, "A"), machine(2, "B"), machine(3, "C")),
            categories,
            {"A": frozenset({1}), "B": frozenset({2}),
             "C": frozenset({3})},
            {},
            0,
        )
        sol = solution(
            inst, {1: "R1"},
            {(1, "R1", 1): 1, (1, "R1", 2): 2, (1, "R1", 3): 3},
            {(1, "R1", 1): 0, (1, "R1", 2): 2, (1, "R1", 3): 2},
        )
        return inst, sol

    def test_critical_path_supports_partial_order_and_multiple_paths(self) -> None:
        inst, sol = self.partial_order_instance()
        associations = analyze_decision_associations(inst, sol)
        self.assertEqual(associations.critical.makespan, 5)
        self.assertEqual(associations.critical.critical_path_count, 2)
        self.assertEqual(associations.critical.critical_jobs, (1,))
        self.assertEqual(associations.critical.critical_machines, (1, 2, 3))
        edge_types = {edge["type"] for edge in associations.critical.critical_edges}
        self.assertEqual(edge_types, {"PROCESS"})

    def test_machine_bottleneck_statistics(self) -> None:
        categories = (cat("A"),)
        inst = instance(
            "MACHINES",
            (
                job(1, route("R", op(1, "A", ((1, 10), (2, 2))))),
                job(2, route("R", op(1, "A", ((1, 10), (2, 2))))),
            ),
            (machine(1, "A"), machine(2, "A")),
            categories,
            {"A": frozenset({1, 2})},
            {},
            0,
        )
        sol = solution(
            inst, {1: "R", 2: "R"},
            {(1, "R", 1): 1, (2, "R", 1): 1},
            {(1, "R", 1): 0, (2, "R", 1): 10},
        )
        associations = analyze_decision_associations(inst, sol)
        m1 = next(row for row in associations.machines if row.machine_id == 1)
        self.assertEqual(m1.processing_load, 20)
        self.assertEqual(m1.task_count, 2)
        self.assertEqual(m1.utilization, 1.0)
        self.assertEqual(m1.competing_jobs, (1, 2))
        self.assertEqual(m1.competition_pairs, ((1, 2),))
        self.assertIn(1, associations.critical.critical_machines)

    def sharing_instance(self) -> tuple[RecoveryInstance, RecoverySolution]:
        categories = (cat("SHARED"), cat("ALT"))
        inst = instance(
            "SHARING",
            (
                job(1,
                    route("RS", op(1, "SHARED", ((2, 2),))),
                    route("RA", op(1, "ALT", ((1, 10),)))),
                job(2,
                    route("RS", op(1, "SHARED", ((2, 2),))),
                    route("RA", op(1, "ALT", ((1, 10),)))),
            ),
            (machine(1, "ALT"), machine(2, "SHARED")),
            categories,
            {"ALT": frozenset({1})},
            {"SHARED": frozenset({2})},
            1,
        )
        incumbent = solution(
            inst, {1: "RA", 2: "RA"},
            {(1, "RA", 1): 1, (2, "RA", 1): 1},
            {(1, "RA", 1): 0, (2, "RA", 1): 10},
        )
        return inst, incumbent

    def test_potential_and_actual_qualification_sharing_are_distinct(self) -> None:
        inst, incumbent = self.sharing_instance()
        before = analyze_decision_associations(inst, incumbent)
        shared_before = next(
            row for row in before.qualifications
            if (row.category_id, row.machine_id) == ("SHARED", 2)
        )
        self.assertEqual(shared_before.potential_jobs, (1, 2))
        self.assertEqual(shared_before.actual_jobs, ())
        outcome = solve_recovery_instance(inst, CONFIG)
        after = analyze_decision_associations(inst, outcome.solution)
        shared_after = next(
            row for row in after.qualifications
            if (row.category_id, row.machine_id) == ("SHARED", 2)
        )
        self.assertEqual(shared_after.actual_jobs, (1, 2))
        self.assertTrue(shared_after.is_recovered)
        self.assertEqual(after.budget.used_quota, 1)

    def test_recovery_quota_analysis(self) -> None:
        inst, _incumbent = self.sharing_instance()
        outcome = solve_recovery_instance(inst, CONFIG)
        associations = analyze_decision_associations(inst, outcome.solution)
        self.assertEqual(associations.budget.recovery_limit, 1)
        self.assertEqual(associations.budget.used_quota, 1)
        self.assertEqual(associations.budget.remaining_quota, 0)
        self.assertEqual(
            associations.budget.active_recovered, (("SHARED", 2),)
        )

    def budget_replacement_instance(self) -> tuple[RecoveryInstance, RecoverySolution]:
        categories = (cat("A"), cat("B"), cat("C"), cat("D"))
        inst = instance(
            "BUDGET",
            (
                job(1,
                    route("R1", op(1, "A", ((2, 2),))),
                    route("R2", op(1, "C", ((1, 4),)))),
                job(2,
                    route("R1", op(1, "B", ((3, 1),))),
                    route("R2", op(1, "D", ((4, 10),)))),
            ),
            (machine(1, "C"), machine(2, "A"),
             machine(3, "B"), machine(4, "D")),
            categories,
            {"C": frozenset({1}), "D": frozenset({4})},
            {"A": frozenset({2}), "B": frozenset({3})},
            1,
        )
        incumbent = solution(
            inst, {1: "R1", 2: "R2"},
            {(1, "R1", 1): 2, (2, "R2", 1): 4},
            {(1, "R1", 1): 0, (2, "R2", 1): 0},
            frozenset({("A", 2)}),
        )
        return inst, incumbent

    def test_full_budget_allows_legal_replacement(self) -> None:
        inst, incumbent = self.budget_replacement_instance()
        self.assertEqual(
            validate_recovery_solution(inst, incumbent), ()
        )
        result = repair_neighborhood(
            inst, incumbent, selected_jobs=[1, 2], config=CONFIG
        )
        self.assertTrue(result.accepted)
        self.assertEqual(result.new_makespan, 4)
        self.assertEqual(result.new_recovery_count, 1)
        self.assertEqual(result.solution.recovered, frozenset({("B", 3)}))
        self.assertEqual(result.validation_issues, ())

    def test_nonreleased_job_keeps_shared_recovery_qualification(self) -> None:
        categories = (cat("S"), cat("ALT"))
        inst = instance(
            "FIXED_Q",
            (
                job(1,
                    route("RS", op(1, "S", ((2, 2),))),
                    route("RA", op(1, "ALT", ((1, 1),)))),
                job(2, route("RS", op(1, "S", ((2, 2),)))),
            ),
            (machine(1, "ALT"), machine(2, "S")),
            categories,
            {"ALT": frozenset({1})},
            {"S": frozenset({2})},
            1,
        )
        incumbent = solution(
            inst, {1: "RS", 2: "RS"},
            {(1, "RS", 1): 2, (2, "RS", 1): 2},
            {(1, "RS", 1): 0, (2, "RS", 1): 2},
            frozenset({("S", 2)}),
        )
        result = repair_neighborhood(
            inst, incumbent, selected_jobs=[1], config=CONFIG
        )
        self.assertEqual(result.validation_issues, ())
        self.assertIn(("S", 2), result.solution.recovered)
        self.assertEqual(result.solution.route_of_job[2], "RS")
        self.assertEqual(result.solution.assignment[(2, "RS", 1)], 2)
        self.assertLessEqual(result.new_makespan, result.previous_makespan)

    def test_failure_falls_back_to_incumbent(self) -> None:
        inst, incumbent = self.sharing_instance()
        fake = RecoverySolveOutcome(
            status="UNKNOWN", makespan=None, recovery_count=None
        )
        with patch(
            "j_rqs.recovery_local_repair.solve_recovery_instance",
            return_value=fake,
        ):
            result = repair_neighborhood(
                inst, incumbent, selected_jobs=[1, 2], config=CONFIG
            )
        self.assertFalse(result.accepted)
        self.assertTrue(result.fell_back)
        self.assertEqual(result.solution, incumbent)
        self.assertEqual(result.new_makespan, result.previous_makespan)

    def test_all_neighborhood_types_match_requested_size(self) -> None:
        inst, incumbent = self.sharing_instance()
        associations = analyze_decision_associations(inst, incumbent)
        for kind in NEIGHBORHOOD_TYPES:
            selection = select_neighborhood(
                kind, inst, incumbent, associations, size=2, seed=7
            )
            self.assertEqual(len(selection.selected_jobs), 2, kind)
            self.assertEqual(len(set(selection.selected_jobs)), 2, kind)
        critical = select_neighborhood(
            "critical_path", inst, incumbent, associations, size=1, seed=0
        )
        self.assertEqual(len(critical.selected_jobs), 1)

    def test_selected_reasons_and_scores_are_logged(self) -> None:
        inst, incumbent = self.sharing_instance()
        associations = analyze_decision_associations(inst, incumbent)
        selection = select_neighborhood(
            "fusion", inst, incumbent, associations, size=2, seed=0
        )
        self.assertTrue(selection.reasons)
        self.assertEqual(len(selection.scores), inst.num_jobs)
        self.assertTrue(all(row.reasons or row.fusion >= 0
                            for row in selection.scores))

    def test_single_round_experiment_interface(self) -> None:
        inst, incumbent = self.sharing_instance()
        result = run_single_neighborhood(
            inst, incumbent, graph=None,
            neighborhood_type="bottleneck_machine",
            size=2, repair_time_limit_s=3.0, seed=2,
        )
        payload = single_round_payload(inst, result)
        self.assertEqual(payload["neighborhood_type"], "bottleneck_machine")
        self.assertEqual(len(payload["selected_jobs"]), 2)
        self.assertIn("current_makespan", payload)
        self.assertIn("repair_status", payload)
        self.assertIn("released_decision_counts", payload["repair"])
        self.assertTrue(payload["validation_ok"])


if __name__ == "__main__":
    unittest.main()
