"""Focused tests for the frozen Phase 5E experiment protocol."""

from __future__ import annotations

import unittest

from j_rqs.phase5e_experiments import (
    ABLATION_SEEDS,
    FIXED_SEEDS,
    HURINK_FORMAL_CASES,
    KIM_FORMAL_IDS,
    build_hurink_case,
    build_kim_case,
    formal_plan,
    hurink_paths,
    kim_path,
    paired_bootstrap,
    same_independent_shared_base,
    service_statistics,
    sha256_file,
)


class Phase5EFormalProtocolTests(unittest.TestCase):
    def test_frozen_plan_has_required_coverage_and_replication(self) -> None:
        plan = formal_plan()
        self.assertTrue(plan["frozen_before_formal_solve"])
        self.assertEqual(len(HURINK_FORMAL_CASES), 10)
        self.assertEqual(
            {family for _name, family in HURINK_FORMAL_CASES},
            {"edata", "rdata", "vdata"},
        )
        self.assertGreaterEqual(len(KIM_FORMAL_IDS), 6)
        self.assertGreaterEqual(len(FIXED_SEEDS), 10)
        self.assertGreaterEqual(len(ABLATION_SEEDS), 5)

    def test_public_sources_exist_and_have_hashes(self) -> None:
        for name, family in HURINK_FORMAL_CASES:
            for path in hurink_paths(name, family):
                self.assertTrue(path.exists(), path)
                self.assertEqual(len(sha256_file(path)), 64)
        for index in KIM_FORMAL_IDS:
            path = kim_path(index)
            self.assertTrue(path.exists(), path)
            self.assertEqual(len(sha256_file(path)), 64)

    def test_kim_independent_and_shared_domains_match(self) -> None:
        for index in KIM_FORMAL_IDS:
            for budget in (0, 3):
                independent = build_kim_case(
                    index, "independent", budget
                ).instance
                shared = build_kim_case(index, "shared", budget).instance
                ok, errors = same_independent_shared_base(
                    independent, shared
                )
                self.assertTrue(ok, (index, budget, errors))

    def test_kim_unused_parser_categories_do_not_break_qualification_build(self) -> None:
        # Structured OR files can declare categories outside the selected
        # operation graph.  At least one formal instance exercises that case.
        for index in KIM_FORMAL_IDS:
            build = build_kim_case(index, "independent", 0)
            used = {
                operation.category_id
                for job in build.instance.jobs
                for route in job.routes
                for operation in route.operations
            }
            self.assertEqual(
                used,
                {category.category_id for category in build.instance.categories},
            )

    def test_hurink_formal_layer_keeps_singleton_original_machine(self) -> None:
        name, family = HURINK_FORMAL_CASES[0]
        build = build_hurink_case(name, family, 0)
        for category in build.instance.categories:
            self.assertEqual(
                len(
                    build.instance.capability.currently_qualified_machines(
                        category.category_id
                    )
                ),
                1,
            )
        self.assertTrue(build.audit["all_sdata_machines_matched"])
        self.assertTrue(build.audit["all_times_preserved"])

    def test_paired_bootstrap_is_deterministic(self) -> None:
        first = paired_bootstrap([2, 0, -1, 3, 1], repetitions=500)
        second = paired_bootstrap([2, 0, -1, 3, 1], repetitions=500)
        self.assertEqual(first, second)
        self.assertEqual(first["n"], 5)
        self.assertLessEqual(first["ci_low"], first["ci_high"])

    def test_service_statistics_count_shared_activation_once(self) -> None:
        metrics = service_statistics([
            {"service_job_count": 3, "operation_count": 4},
            {"service_job_count": 1, "operation_count": 2},
        ])
        self.assertEqual(metrics["activated_qualifications"], 2)
        self.assertEqual(metrics["recovered_operations"], 6)
        self.assertEqual(metrics["multi_job_activation_count"], 1)
        self.assertEqual(metrics["max_service_job_count"], 3)


if __name__ == "__main__":
    unittest.main()
