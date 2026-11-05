"""Tests for the model invariants and the independent joint-solution checker.

These tests construct *invalid* solutions by hand and assert that the checker
catches each required failure mode (section 4.3 of the stage-2 brief).
"""

from __future__ import annotations

import unittest

from j_rqs import instances as I
from j_rqs.model import JointSolution, validate_joint_solution


def codes(instance, solution) -> set[str]:
    return {issue.code for issue in validate_joint_solution(instance, solution)}


class InstanceInvariantTests(unittest.TestCase):
    def test_machine_ids_must_be_contiguous(self) -> None:
        with self.assertRaises(ValueError):
            I.make_instance(
                "bad_machine_ids",
                machines={
                    1: ("M1", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1),
                    3: ("M3", "DRILL", ("DRILLING",), ("HOLE",), 1),
                },
                recipes=[("r", "TURNING", "ROT_SURFACE")],
                routes={1: [("R1", [("r", [(1, 5)])])]},
                eligible={"r": [1]},
                qualifiable={"r": {}},
                budget=0,
            )

    def test_qualification_cannot_target_incompatible_machine(self) -> None:
        """Physical compatibility is derived; paying must not create capability."""
        with self.assertRaises(ValueError):
            I.make_instance(
                "bad_incompatible",
                machines={
                    1: ("M1", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1),
                    2: ("M2", "GRINDER", ("GRINDING",), ("FLAT",), 1),
                },
                recipes=[("r", "TURNING", "ROT_SURFACE")],
                routes={1: [("R1", [("r", [(1, 5)])])]},
                eligible={"r": [1]},
                qualifiable={"r": {2: 4}},  # M2 cannot do TURNING/ROT_SURFACE
                budget=10,
            )

    def test_machine_cannot_be_eligible_and_qualifiable(self) -> None:
        with self.assertRaises(ValueError):
            I.make_instance(
                "bad_overlap",
                machines={
                    1: ("M1", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1),
                    2: ("M2", "LD", ("TURNING",), ("ROT_SURFACE",), 1),
                },
                recipes=[("r", "TURNING", "ROT_SURFACE")],
                routes={1: [("R1", [("r", [(1, 5)])])]},
                eligible={"r": [1, 2]},
                qualifiable={"r": {2: 4}},
                budget=10,
            )

    def test_zero_cost_qualification_rejected(self) -> None:
        with self.assertRaises(ValueError):
            I.make_instance(
                "bad_zero_cost",
                machines={
                    1: ("M1", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1),
                    2: ("M2", "LD", ("TURNING",), ("ROT_SURFACE",), 1),
                },
                recipes=[("r", "TURNING", "ROT_SURFACE")],
                routes={1: [("R1", [("r", [(1, 5)])])]},
                eligible={"r": [1]},
                qualifiable={"r": {2: 0}},
                budget=10,
            )

    def test_operation_option_must_be_usable(self) -> None:
        with self.assertRaises(ValueError):
            I.make_instance(
                "bad_op_option",
                machines={
                    1: ("M1", "LATHE", ("TURNING",), ("ROT_SURFACE",), 1),
                    2: ("M2", "DRILL", ("DRILLING",), ("HOLE",), 1),
                },
                recipes=[("r", "TURNING", "ROT_SURFACE")],
                routes={1: [("R1", [("r", [(1, 5), (2, 7)])])]},  # M2 not usable
                eligible={"r": [1]},
                qualifiable={"r": {}},
                budget=0,
            )


class CheckerRejectionTests(unittest.TestCase):
    """Each required failure mode must be detectable by the semantic checker."""

    def setUp(self) -> None:
        self.instance = I.degenerate_fjsp()
        self.good = JointSolution(
            route_of_job={1: "R1", 2: "R1"},
            activated=frozenset(),
            assignment={
                (1, "R1", 1): 1, (1, "R1", 2): 2,
                (2, "R1", 1): 3, (2, "R1", 2): 2,
            },
            starts={
                (1, "R1", 1): 0, (1, "R1", 2): 3,
                (2, "R1", 1): 0, (2, "R1", 2): 7,
            },
        )

    def test_good_solution_passes(self) -> None:
        self.assertEqual(codes(self.instance, self.good), set())

    def test_unselected_route_operation_executed(self) -> None:
        """Route mixing: execute an operation that belongs to an unselected route."""
        instance = I.qualification_enables_a_route()
        mixing = JointSolution(
            route_of_job={1: "R1", 2: "R1"},  # job 1 stays on R1
            activated=frozenset(),
            assignment={(1, "R1", 1): 1, (1, "R2", 1): 3, (2, "R1", 1): 1},
            starts={(1, "R1", 1): 0, (1, "R2", 1): 0, (2, "R1", 1): 0},
        )
        self.assertIn("UNSELECTED_ROUTE_OPERATION_EXECUTED", codes(instance, mixing))

    def test_unknown_route_in_assignment(self) -> None:
        instance = I.degenerate_fjsp()
        assignment = dict(self.good.assignment)
        assignment[(2, "Rx", 1)] = 1
        starts = dict(self.good.starts)
        starts[(2, "Rx", 1)] = 0
        bad = JointSolution(
            route_of_job={1: "R1", 2: "R1"},
            activated=frozenset(),
            assignment=assignment,
            starts=starts,
        )
        self.assertIn("UNKNOWN_ROUTE_IN_ASSIGNMENT", codes(instance, bad))

    def test_missing_executed_operation(self) -> None:
        assignment = dict(self.good.assignment)
        starts = dict(self.good.starts)
        assignment.pop((2, "R1", 2))
        starts.pop((2, "R1", 2))
        bad = JointSolution(
            route_of_job={1: "R1", 2: "R1"}, activated=frozenset(),
            assignment=assignment, starts=starts,
        )
        self.assertIn("EXECUTED_OPERATION_UNASSIGNED", codes(self.instance, bad))

    def test_unactivated_qualifiable_machine_used(self) -> None:
        instance = I.private_recipe_is_essential()
        bad = JointSolution(
            route_of_job={1: "R1"},
            activated=frozenset(),  # nothing activated
            assignment={(1, "R1", 1): 1, (1, "R1", 2): 2},  # M2 is qualifiable
            starts={(1, "R1", 1): 0, (1, "R1", 2): 5},
        )
        self.assertIn(
            "UNACTIVATED_QUALIFIABLE_MACHINE_USED", codes(instance, bad)
        )

    def test_budget_exceeded(self) -> None:
        instance = I.private_recipe_is_essential()
        bad = JointSolution(
            route_of_job={1: "R1"},
            activated=frozenset({("rB", 2)}),  # cost 2, budget is 2 -> ok
            assignment={(1, "R1", 1): 1, (1, "R1", 2): 2},
            starts={(1, "R1", 1): 0, (1, "R1", 2): 5},
        )
        self.assertNotIn("BUDGET_EXCEEDED", codes(instance, bad))
        import dataclasses

        tighter = dataclasses.replace(instance, budget=1)
        self.assertIn("BUDGET_EXCEEDED", codes(tighter, bad))

    def test_redundant_qualification_rejected(self) -> None:
        instance = I.private_recipe_is_essential()
        bad = JointSolution(
            route_of_job={1: "R1"},
            activated=frozenset({("rA", 1)}),  # rA/M1 is already eligible
            assignment={(1, "R1", 1): 1, (1, "R1", 2): 1},
            starts={(1, "R1", 1): 0, (1, "R1", 2): 5},
        )
        self.assertIn("QUALIFICATION_REDUNDANT", codes(instance, bad))

    def test_machine_overlap_detected(self) -> None:
        bad = JointSolution(
            route_of_job={1: "R1", 2: "R1"},
            activated=frozenset(),
            assignment={
                (1, "R1", 1): 1, (1, "R1", 2): 2,
                (2, "R1", 1): 3, (2, "R1", 2): 2,
            },
            starts={
                (1, "R1", 1): 0, (1, "R1", 2): 3,
                (2, "R1", 1): 0, (2, "R1", 2): 4,  # overlaps [3,7) on M2
            },
        )
        self.assertIn("MACHINE_OVERLAP", codes(self.instance, bad))

    def test_precedence_violation_detected(self) -> None:
        bad = JointSolution(
            route_of_job={1: "R1", 2: "R1"},
            activated=frozenset(),
            assignment=dict(self.good.assignment),
            starts={
                (1, "R1", 1): 0, (1, "R1", 2): 2,  # op1 ends at 3 > 2
                (2, "R1", 1): 0, (2, "R1", 2): 5,
            },
        )
        self.assertIn("PRECEDENCE_VIOLATED", codes(self.instance, bad))

    def test_reported_values_are_cross_checked(self) -> None:
        bad = JointSolution(
            route_of_job={1: "R1", 2: "R1"},
            activated=frozenset(),
            assignment=dict(self.good.assignment),
            starts=dict(self.good.starts),
            reported_makespan=999,
            reported_cost=7,
        )
        found = codes(self.instance, bad)
        self.assertIn("REPORTED_MAKESPAN_MISMATCH", found)
        self.assertIn("REPORTED_COST_MISMATCH", found)

    def test_machine_not_an_option(self) -> None:
        assignment = dict(self.good.assignment)
        assignment[(1, "R1", 1)] = 3
        bad = JointSolution(
            route_of_job={1: "R1", 2: "R1"},
            activated=frozenset(),
            assignment=assignment,
            starts=dict(self.good.starts),
        )
        self.assertIn("MACHINE_NOT_AN_OPTION", codes(self.instance, bad))


if __name__ == "__main__":
    unittest.main()
