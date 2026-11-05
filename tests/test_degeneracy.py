"""Degeneracy checks required by section 4.3 of the stage-2 brief.

* ``B = 0`` must behave exactly like the fixed-eligibility model;
* opening every qualifiable capability must reproduce the fixed-eligibility IPPS
  model (the budget is then non-binding);
* a single route with fixed eligibility and no qualifiable capability must reduce
  to ordinary FJSP.
"""

from __future__ import annotations

import unittest

from j_rqs import instances as I
from j_rqs.cpsat_solver import Scenario, SolverConfig, build_and_solve
from j_rqs.exhaustive import enumerate_optimum
from j_rqs.generator import (
    GeneratorSpec,
    generate_instance,
    total_capability_cost,
    with_budget,
)


class DegeneracyTests(unittest.TestCase):
    def test_zero_budget_equals_fixed_eligibility(self) -> None:
        instance = generate_instance(
            GeneratorSpec(
                instance_id="DEG_B0", seed=3, num_jobs=3, num_machines=4,
                routes_per_job=2, route_length_range=(2, 3), budget_ratio=0.5,
            )
        )
        zero = with_budget(instance, 0)
        # scenario with no capability available at all == eligibility-only model
        no_caps = Scenario(available_capabilities=frozenset())
        baseline = build_and_solve(zero, SolverConfig(workers=1), no_caps)
        restricted = build_and_solve(zero, SolverConfig(workers=1), no_caps)
        self.assertEqual(baseline.status, "OPTIMAL")
        self.assertEqual(baseline.objective, restricted.objective)
        self.assertEqual(baseline.solution.activated, frozenset())
        exhaustive, _ = enumerate_optimum(zero)
        self.assertEqual(baseline.objective, exhaustive.optimum)

    def test_zero_budget_can_be_infeasible_when_a_recipe_has_no_eligible_machine(
        self,
    ) -> None:
        instance = I.recipe_without_any_eligible_machine()  # rX has E = {}
        # job 1 is forced onto R2, which needs rX; with no capability available and
        # no budget, that route cannot be executed at all
        at_zero = build_and_solve(
            with_budget(instance, 0),
            SolverConfig(workers=1),
            Scenario(fixed_routes={1: "R2"}, available_capabilities=frozenset()),
        )
        self.assertEqual(at_zero.status, "PRE_INFEASIBLE")
        self.assertTrue(any("usable machine" in n for n in at_zero.notes))
        # the free model simply keeps job 1 on R1
        free_at_zero = build_and_solve(with_budget(instance, 0), SolverConfig(workers=1))
        self.assertEqual(free_at_zero.status, "OPTIMAL")
        self.assertEqual(free_at_zero.solution.route_of_job[1], "R1")
        # opening rX's capabilities makes R2 usable and cheap
        feasible = build_and_solve(with_budget(instance, 4), SolverConfig(workers=1))
        self.assertEqual(feasible.status, "OPTIMAL")
        self.assertEqual(feasible.solution.route_of_job[1], "R2")
        exhaustive, _ = enumerate_optimum(with_budget(instance, 4))
        self.assertEqual(feasible.objective, exhaustive.optimum)

    def test_open_everything_equals_fixed_eligibility_ipps(self) -> None:
        instance = generate_instance(
            GeneratorSpec(
                instance_id="DEG_FULL", seed=5, num_jobs=3, num_machines=4,
                routes_per_job=2, route_length_range=(2, 3), budget_ratio=0.3,
            )
        )
        full = with_budget(instance, total_capability_cost(instance))
        all_pairs = frozenset(
            (recipe.recipe_id, machine_id)
            for recipe in instance.recipes
            for machine_id in instance.capability.qualifiable_costs(recipe.recipe_id)
        )
        # free choice, but the budget allows every capability anyway
        free = build_and_solve(full, SolverConfig(workers=1))
        # fixed eligibility = E u Q, i.e. every qualifiable capability is imposed
        forced = build_and_solve(
            full,
            SolverConfig(workers=1),
            Scenario(forced_capabilities=all_pairs),
        )
        exhaustive, _ = enumerate_optimum(full)
        self.assertEqual(free.status, "OPTIMAL")
        self.assertEqual(forced.status, "OPTIMAL")
        self.assertEqual(free.objective, exhaustive.optimum)
        self.assertEqual(free.objective, forced.objective)

    def test_open_everything_never_worse_than_partial_budget(self) -> None:
        instance = generate_instance(
            GeneratorSpec(
                instance_id="DEG_MONO", seed=7, num_jobs=3, num_machines=4,
                routes_per_job=2, route_length_range=(2, 3), budget_ratio=0.2,
            )
        )
        previous = None
        for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
            scaled = generate_instance(
                GeneratorSpec(
                    instance_id=f"MONO_{ratio}", seed=7, num_jobs=3,
                    num_machines=4, routes_per_job=2, route_length_range=(2, 3),
                    budget_ratio=ratio,
                )
            )
            outcome = build_and_solve(scaled, SolverConfig(workers=1))
            self.assertEqual(outcome.status, "OPTIMAL")
            if previous is not None:
                self.assertLessEqual(outcome.objective, previous)
            previous = outcome.objective

    def test_budget_below_requirement_is_reported_as_infeasible(self) -> None:
        """Infeasibility must be reported, never turned into a fake schedule."""
        tight = I.budget_below_requirement(budget=3)
        outcome = build_and_solve(tight, SolverConfig(workers=1))
        self.assertIn(outcome.status, ("INFEASIBLE", "PRE_INFEASIBLE"))
        self.assertIsNone(outcome.solution)
        exhaustive, witnesses = enumerate_optimum(tight)
        self.assertEqual(exhaustive.status, "INFEASIBLE")
        self.assertEqual(witnesses, [])
        # the same instance is fine once the budget covers the qualification
        relaxed = I.budget_below_requirement(budget=5)
        ok = build_and_solve(relaxed, SolverConfig(workers=1))
        self.assertEqual(ok.status, "OPTIMAL")
        self.assertEqual(ok.objective, 4)

    def test_single_route_fixed_eligibility_reduces_to_fjsp(self) -> None:
        """DEG_fjsp: hand-derivable optimum.

        Job 1: turning (M1, 3) -> slot milling (M2, 4).
        Job 2: drilling on M3 (2) -> slot milling on M2 (3).
        Both slot-milling operations share machine M2; placing job 1's milling
        first and job 2's second gives max(2 + 3, 3 + 4) = 9, and this is optimal
        because job 1 cannot start its milling before t = 3 and job 2 needs
        drilling (minimum 2 on M3) before its milling.
        """
        instance = I.degenerate_fjsp()
        self.assertEqual(instance.budget, 0)
        for recipe in instance.recipes:
            self.assertEqual(
                instance.capability.qualifiable_costs(recipe.recipe_id), {}
            )
        outcome = build_and_solve(instance, SolverConfig(workers=1))
        exhaustive, _ = enumerate_optimum(instance)
        self.assertEqual(outcome.objective, 9)
        self.assertEqual(exhaustive.optimum, 9)


if __name__ == "__main__":
    unittest.main()
