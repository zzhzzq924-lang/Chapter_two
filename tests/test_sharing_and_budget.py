"""Sharing semantics, budget accounting and the structural findings from M1."""

from __future__ import annotations

import unittest

from j_rqs import instances as I
from j_rqs.cpsat_solver import SolverConfig, build_and_solve
from j_rqs.exhaustive import enumerate_optimum
from j_rqs.generator import with_budget


def cmax_at_budget(instance, budget: int) -> int | None:
    outcome, _ = enumerate_optimum(with_budget(instance, budget))
    return outcome.optimum


class SharingSemanticsTests(unittest.TestCase):
    def test_one_activation_serves_several_operations_and_is_charged_once(self) -> None:
        shared, _private = I.sharing_multiplies_one_qualification()
        outcome = build_and_solve(shared, SolverConfig(workers=1))
        self.assertEqual(outcome.status, "OPTIMAL")
        solution = outcome.solution
        self.assertEqual(len(solution.activated), 1)
        recipe_id, machine_id = next(iter(solution.activated))
        self.assertEqual((recipe_id, machine_id), ("r*", 2))
        # one paid activation (cost 3) serves all three jobs' operations
        self.assertEqual(solution.reported_cost, 3)
        served = sum(
            1 for machine in solution.assignment.values() if machine == 2
        )
        self.assertEqual(served, 3)
        self.assertEqual(outcome.objective, 3)  # three unit-length operations on M2
        self.assertLessEqual(solution.reported_cost, shared.budget)

    def test_sharing_changes_what_a_budget_can_buy(self) -> None:
        shared, private = I.sharing_multiplies_one_qualification()
        self.assertEqual(shared.budget, private.budget)
        shared_outcome = build_and_solve(shared, SolverConfig(workers=1))
        private_outcome = build_and_solve(private, SolverConfig(workers=1))
        self.assertLess(shared_outcome.objective, private_outcome.objective)
        self.assertEqual(shared_outcome.objective, 3)
        self.assertEqual(private_outcome.objective, 18)
        self.assertLessEqual(private_outcome.solution.reported_cost, private.budget)

    def test_shared_and_private_instances_have_identical_capability_demands(self) -> None:
        shared, private = I.sharing_multiplies_one_qualification()

        def requirement_pairs(instance):
            pairs = []
            for job in instance.jobs:
                for route in job.routes:
                    for op in route.operations:
                        recipe = instance.recipe(op.recipe_id)
                        pairs.append((recipe.family, recipe.feature_class))
            return sorted(pairs)

        shared_pairs = requirement_pairs(shared)
        private_pairs = requirement_pairs(private)
        self.assertEqual(shared_pairs, private_pairs)
        self.assertEqual(max(shared.sharing_profile()["recipe_use_counts"].values()), 3)
        self.assertEqual(shared.sharing_profile()["num_shared_recipes"], 1)
        self.assertEqual(private.sharing_profile()["num_shared_recipes"], 0)


class StructuralFindingTests(unittest.TestCase):
    """The M1 findings, asserted against exhaustive optima (not solver incumbents)."""

    def test_private_recipe_qualification_can_be_essential(self) -> None:
        instance = I.private_recipe_is_essential()
        profile = instance.sharing_profile()
        self.assertEqual(profile["private_recipe_count"], 2)
        self.assertEqual(profile["num_shared_recipes"], 0)
        self.assertEqual(cmax_at_budget(instance, 0), 14)
        self.assertEqual(cmax_at_budget(instance, 2), 10)

    def test_expensive_qualification_can_be_uniquely_optimal(self) -> None:
        instance = I.expensive_qualification_is_essential()
        self.assertEqual(cmax_at_budget(instance, 2), 13)
        self.assertEqual(cmax_at_budget(instance, 9), 6)

    def test_cmax_of_budget_is_non_concave_without_sharing_or_routes(self) -> None:
        instance = I.nonconcavity_without_sharing_or_routes()
        self.assertEqual(instance.num_jobs, 1)
        self.assertEqual(len(instance.jobs[0].routes), 1)
        self.assertEqual(instance.sharing_profile()["num_shared_recipes"], 0)

        budgets = [0, 2, 6, 8, 12]
        values = [cmax_at_budget(instance, b) for b in budgets]
        self.assertEqual(values, [30, 21, 21, 12, 12])

        costs = [0, 2, 6, 8, 12]
        gains = [values[0] - v for v in values]
        rates = [
            (gains[i + 1] - gains[i]) / (costs[i + 1] - costs[i])
            for i in range(len(costs) - 1)
        ]
        self.assertEqual(rates, [4.5, 0.0, 4.5, 0.0])
        non_increasing = all(
            rates[i] >= rates[i + 1] for i in range(len(rates) - 1)
        )
        self.assertFalse(
            non_increasing,
            "the marginal gain per unit cost must not be non-increasing: "
            "non-concavity holds with no sharing and no route choice",
        )

    def test_budget_value_is_non_increasing(self) -> None:
        instance = I.nonconcavity_without_sharing_or_routes()
        values = [cmax_at_budget(instance, b) for b in (0, 2, 6, 8, 12)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_qualification_can_flip_a_route_choice(self) -> None:
        instance = I.qualification_enables_a_route()
        at_zero, _ = enumerate_optimum(with_budget(instance, 0))
        at_three, _ = enumerate_optimum(with_budget(instance, 3))
        self.assertEqual(at_zero.optimum, 18)
        self.assertEqual(at_three.optimum, 8)
        self.assertEqual(at_zero.best_solution.route_of_job[1], "R1")
        self.assertEqual(at_three.best_solution.route_of_job[1], "R2")


if __name__ == "__main__":
    unittest.main()
