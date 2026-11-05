"""Two independent paths must agree: CP-SAT model vs exhaustive enumeration."""

from __future__ import annotations

import unittest

from j_rqs import instances as I
from j_rqs.cpsat_solver import SolverConfig, build_and_solve
from j_rqs.exhaustive import enumerate_optimum
from j_rqs.generator import GeneratorSpec, generate_instance


def hand_instances():
    shared, private = I.sharing_multiplies_one_qualification()
    return [
        I.private_recipe_is_essential(),
        I.expensive_qualification_is_essential(),
        I.nonconcavity_without_sharing_or_routes(),
        I.qualification_enables_a_route(),
        I.recipe_without_any_eligible_machine(),
        I.degenerate_fjsp(),
        shared,
        private,
    ]


def generated_instances():
    result = []
    for share in (True, False):
        for seed in range(4):
            result.append(
                generate_instance(
                    GeneratorSpec(
                        instance_id=f"GEN_{'S' if share else 'P'}{seed}",
                        seed=seed,
                        num_jobs=3,
                        num_machines=4,
                        routes_per_job=2,
                        route_length_range=(2, 3),
                        share_recipes=share,
                        budget_ratio=0.4,
                    )
                )
            )
    return result


class CrossValidationTests(unittest.TestCase):
    def _assert_agree(self, instance) -> None:
        cpsat = build_and_solve(instance, SolverConfig(workers=1, random_seed=0))
        exhaustive, witnesses = enumerate_optimum(instance)
        self.assertEqual(
            exhaustive.status, "OPTIMAL",
            f"{instance.instance_id}: exhaustive verifier did not finish",
        )
        self.assertEqual(
            [v.code for v in cpsat.violations], [],
            f"{instance.instance_id}: CP-SAT solution failed the checker",
        )
        self.assertEqual(
            cpsat.objective, exhaustive.optimum,
            f"{instance.instance_id}: CP-SAT {cpsat.objective} != exhaustive "
            f"{exhaustive.optimum}",
        )
        self.assertTrue(witnesses, f"{instance.instance_id}: no witness returned")

    def test_hand_built_instances_agree(self) -> None:
        for instance in hand_instances():
            with self.subTest(instance=instance.instance_id):
                self._assert_agree(instance)

    def test_generated_instances_agree(self) -> None:
        for instance in generated_instances():
            with self.subTest(instance=instance.instance_id):
                self._assert_agree(instance)

    def test_cpsat_reports_optimal_with_matching_bound(self) -> None:
        instance = I.qualification_enables_a_route()
        outcome = build_and_solve(instance, SolverConfig(workers=1))
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.objective, 8)
        self.assertEqual(outcome.best_bound, 8)

    def test_exhaustive_rejects_oversized_enumeration(self) -> None:
        from j_rqs.exhaustive import EnumerationTooLarge, ExhaustiveConfig

        instance = generate_instance(
            GeneratorSpec(
                instance_id="BIG",
                seed=1,
                num_jobs=4,
                num_machines=5,
                routes_per_job=3,
                route_length_range=(3, 4),
                budget_ratio=0.6,
            )
        )
        with self.assertRaises(EnumerationTooLarge):
            enumerate_optimum(instance, ExhaustiveConfig(max_assignments=1000))
