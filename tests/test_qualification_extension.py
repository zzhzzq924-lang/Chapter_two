"""Tests for Omega-style Hurink and shared Kim qualification models."""

from __future__ import annotations

import unittest
from pathlib import Path

from j_rqs.benchmark_adapters import parse_fjs_benchmark
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.paired_instance_generator import (
    build_master_from_instance,
    create_paired_variants,
    validate_paired_variants,
)
from j_rqs.qualification_data_generator import (
    build_budget_variants,
    build_ipps_primary_qualification_model,
    build_omega_hurink_qualification_layer,
)
from j_rqs.qualification_sharing_metrics import (
    compute_sharing_metrics,
    create_shared_vs_split_qualification_pair,
)
from j_rqs.recovery_solver import RecoverySolverConfig, solve_recovery_instance
from j_rqs.recovery_validation import validate_recovery_solution


OMEGA_DATA = Path(
    r"D:\河海研究生\大论文\第二章\代码"
    r"\Job_Shop_Scheduling_Benchmark_Environments_and_Instances-main"
    r"\data\fjsp\hurink"
)
IPPS_EXAMPLE = (
    Path(r"D:\河海研究生\大论文\第二章\ipps-drl-main")
    / "data"
    / "example"
    / "problem.ipps"
)
IPPS_KIM01 = (
    Path(r"D:\河海研究生\大论文\第二章\ipps-drl-main")
    / "data"
    / "test"
    / "kim"
    / "problem"
    / "problem01.ipps"
)


def structural_signature(instance):
    return (
        instance.num_jobs,
        instance.num_machines,
        tuple(
            (
                job.job_id,
                tuple(
                    (
                        route.route_id,
                        tuple(
                            (operation.index, operation.times)
                            for operation in route.operations
                        ),
                        route.precedence_pairs,
                    )
                    for route in job.routes
                ),
            )
            for job in instance.jobs
        ),
    )


def normalized_resource_signature(instance):
    """Ignore administrative category ids while retaining the actual domain."""
    rows = []
    for job in instance.jobs:
        for route in job.routes:
            for operation in route.operations:
                rows.append(
                    (
                        job.job_id,
                        route.route_id,
                        operation.index,
                        operation.times,
                        tuple(sorted(
                            instance.capability.currently_qualified_machines(
                                operation.category_id
                            )
                        )),
                        tuple(sorted(
                            instance.capability.recoverable_machines(
                                operation.category_id
                            )
                        )),
                    )
                )
    return tuple(rows)


class QualificationExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sdata = OMEGA_DATA / "sdata" / "la01.fjs"
        cls.flexible = {
            family: OMEGA_DATA / family / "la01.fjs"
            for family in ("edata", "rdata", "vdata")
        }

    def test_hurink_sdata_mapping_for_all_families(self) -> None:
        if not self.sdata.exists():
            self.skipTest("local sdata source is unavailable")
        for family, path in self.flexible.items():
            build = build_omega_hurink_qualification_layer(
                self.sdata,
                path,
                recovery_limit=0,
                instance_id=f"TEST_{family.upper()}",
            )
            self.assertTrue(build.audit["all_sdata_machines_matched"])
            self.assertEqual(build.audit["operation_count"], 50)
            for category in build.instance.categories:
                self.assertEqual(
                    len(build.instance.capability.currently_qualified_machines(
                        category.category_id
                    )),
                    1,
                )

    def test_hurink_e_q_partition_is_disjoint(self) -> None:
        if not self.sdata.exists():
            self.skipTest("local sdata source is unavailable")
        build = build_omega_hurink_qualification_layer(
            self.sdata,
            self.flexible["vdata"],
            recovery_limit=3,
            instance_id="TEST_V",
        )
        for category in build.instance.categories:
            eligible = build.instance.capability.currently_qualified_machines(
                category.category_id
            )
            qualifiable = build.instance.capability.recoverable_machines(
                category.category_id
            )
            self.assertEqual(len(eligible), 1)
            self.assertFalse(eligible & qualifiable)

    def test_hurink_original_machine_and_times_survive(self) -> None:
        if not self.sdata.exists():
            self.skipTest("local sdata source is unavailable")
        base = parse_fjs_benchmark(self.sdata)
        flexible = parse_fjs_benchmark(self.flexible["edata"])
        build = build_omega_hurink_qualification_layer(
            self.sdata,
            self.flexible["edata"],
            recovery_limit=0,
            instance_id="TEST_E",
        )
        for base_job, flex_job, build_job in zip(
            base.jobs, flexible.jobs, build.instance.jobs
        ):
            for original, source, operation in zip(
                base_job.routes[0].operations,
                flex_job.routes[0].operations,
                build_job.routes[0].operations,
            ):
                original_machine, original_time = original.times[0]
                self.assertEqual(operation.times, source.times)
                self.assertEqual(
                    build.instance.capability.currently_qualified_machines(
                        operation.category_id
                    ),
                    frozenset({original_machine}),
                )
                self.assertEqual(
                    operation.processing_time(original_machine),
                    original_time,
                )

    def test_hurink_budget_variants_are_strict(self) -> None:
        if not self.sdata.exists():
            self.skipTest("local sdata source is unavailable")
        build = build_omega_hurink_qualification_layer(
            self.sdata,
            self.flexible["edata"],
            recovery_limit=0,
            instance_id="TEST_BUDGET",
        )
        variants = build_budget_variants(build, (0, 1, 2, 3))
        reference = variants[0]
        for variant in variants:
            self.assertEqual(variant.jobs, reference.jobs)
            self.assertEqual(variant.machines, reference.machines)
            self.assertEqual(variant.categories, reference.categories)
            self.assertEqual(variant.capability, reference.capability)
        self.assertEqual([variant.recovery_limit for variant in variants], [0, 1, 2, 3])

    def test_hurink_b0_is_feasible_and_solves(self) -> None:
        if not self.sdata.exists():
            self.skipTest("local sdata source is unavailable")
        build = build_omega_hurink_qualification_layer(
            self.sdata,
            self.flexible["edata"],
            recovery_limit=0,
            instance_id="TEST_E_B0",
        )
        outcome = solve_recovery_instance(
            build.instance,
            RecoverySolverConfig(
                time_limit_s=5.0, workers=1, random_seed=0
            ),
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.makespan, 666)
        self.assertEqual(
            validate_recovery_solution(build.instance, outcome.solution), ()
        )

    def test_ipps_independent_and_shared_keep_or_join_structure(self) -> None:
        if not IPPS_EXAMPLE.exists():
            self.skipTest("local public IPPS repository is unavailable")
        independent = build_ipps_primary_qualification_model(
            IPPS_EXAMPLE,
            category_mode="independent",
            recovery_limit=2,
            instance_id="IPPS_IND",
        ).instance
        shared = build_ipps_primary_qualification_model(
            IPPS_EXAMPLE,
            category_mode="shared",
            recovery_limit=2,
            instance_id="IPPS_SHARED",
        ).instance
        self.assertEqual(
            structural_signature(independent),
            structural_signature(shared),
        )

    def test_ipps_category_counts_and_machine_consistency(self) -> None:
        if not IPPS_EXAMPLE.exists():
            self.skipTest("local public IPPS repository is unavailable")
        independent = build_ipps_primary_qualification_model(
            IPPS_EXAMPLE,
            category_mode="independent",
            recovery_limit=2,
            instance_id="IPPS_IND",
        ).instance
        shared = build_ipps_primary_qualification_model(
            IPPS_EXAMPLE,
            category_mode="shared",
            recovery_limit=2,
            instance_id="IPPS_SHARED",
        ).instance
        self.assertEqual(len(independent.categories), 5)
        self.assertEqual(len(shared.categories), 3)
        for category in shared.categories:
            eligible = shared.capability.currently_qualified_machines(
                category.category_id
            )
            qualifiable = shared.capability.recoverable_machines(
                category.category_id
            )
            self.assertEqual(len(eligible), 1)
            self.assertFalse(eligible & qualifiable)

    def test_ipps_independent_and_shared_have_identical_b0_domains(self) -> None:
        if not IPPS_EXAMPLE.exists():
            self.skipTest("local public IPPS repository is unavailable")
        builds = {
            mode: build_ipps_primary_qualification_model(
                IPPS_EXAMPLE,
                category_mode=mode,
                recovery_limit=0,
                instance_id=f"IPPS_{mode}_B0",
            )
            for mode in ("independent", "shared")
        }
        self.assertEqual(
            normalized_resource_signature(builds["independent"].instance),
            normalized_resource_signature(builds["shared"].instance),
        )
        outcomes = {}
        for mode, build in builds.items():
            build = build_ipps_primary_qualification_model(
                IPPS_EXAMPLE,
                category_mode=mode,
                recovery_limit=0,
                instance_id=f"IPPS_{mode}_B0",
            )
            outcome = solve_recovery_instance(
                build.instance,
                RecoverySolverConfig(
                    time_limit_s=3.0, workers=1, random_seed=0
                ),
            )
            outcomes[mode] = outcome
            self.assertEqual(outcome.status, "OPTIMAL")
            self.assertEqual(outcome.makespan, 8)
            self.assertEqual(outcome.recovery_count, 0)
            self.assertEqual(
                validate_recovery_solution(
                    build.instance, outcome.solution
                ),
                (),
            )
        self.assertEqual(
            outcomes["shared"].makespan,
            outcomes["independent"].makespan,
        )

    def test_ipps_shared_category_members_have_one_consistency_state(self) -> None:
        if not IPPS_EXAMPLE.exists():
            self.skipTest("local public IPPS repository is unavailable")
        shared = build_ipps_primary_qualification_model(
            IPPS_EXAMPLE,
            category_mode="shared",
            recovery_limit=2,
            instance_id="IPPS_SHARED_AUDIT",
        ).instance
        category_rows = {
            category.category_id: []
            for category in shared.categories
        }
        for job in shared.jobs:
            for route in job.routes:
                for operation in route.operations:
                    category_rows[operation.category_id].append(
                        (
                            operation.times,
                            shared.capability.currently_qualified_machines(
                                operation.category_id
                            ),
                            shared.capability.recoverable_machines(
                                operation.category_id
                            ),
                        )
                    )
        self.assertTrue(any(len(rows) > 1 for rows in category_rows.values()))
        for category_id, rows in category_rows.items():
            eligible = {
                shared.capability.currently_qualified_machines(category_id)
                for _times, _current, _recoverable in rows
            }
            recoverable = {
                shared.capability.recoverable_machines(category_id)
                for _times, _current, _recoverable in rows
            }
            self.assertEqual(len(eligible), 1, category_id)
            self.assertEqual(len(recoverable), 1, category_id)

    def test_ipps_ad_pairing_and_kg_alns_interface(self) -> None:
        if not IPPS_EXAMPLE.exists():
            self.skipTest("local public IPPS repository is unavailable")
        build = build_ipps_primary_qualification_model(
            IPPS_EXAMPLE,
            category_mode="shared",
            recovery_limit=2,
            instance_id="IPPS_PAIR",
        )
        master = build_master_from_instance(
            build.instance,
            source_type="SYNTHETIC_QUALIFICATION_EXTENSION",
            original_source=str(IPPS_EXAMPLE),
            extension_notes="OR/JOIN unchanged",
        )
        variants = create_paired_variants(master)
        validation = validate_paired_variants(master, variants)
        self.assertTrue(validation["ok"], validation["errors"])
        outcomes = {
            key: solve_recovery_instance(
                variant.instance,
                RecoverySolverConfig(
                    time_limit_s=3.0, workers=1, random_seed=0
                ),
            )
            for key, variant in variants.items()
        }
        self.assertTrue(all(
            outcome.status == "OPTIMAL"
            for outcome in outcomes.values()
        ))
        alns = run_kg_alns(
            variants["D"].instance,
            KGALNSConfig(
                total_time_limit_s=0.3,
                max_iterations=1,
                repair_time_limit_s=0.08,
                neighborhood_size=2,
                enabled_operators=("random", "critical_path", "fusion"),
                seed=23,
            ),
            initial_solution=outcomes["D"].solution,
        )
        self.assertEqual(alns.status, "COMPLETED")
        self.assertEqual(alns.validation_issues, ())

    def test_shared_category_is_restored_once_for_multiple_jobs(self) -> None:
        pair = create_shared_vs_split_qualification_pair(
            num_jobs=3,
            recovery_limit=1,
        )
        shared = pair["shared"]
        outcome = solve_recovery_instance(
            shared,
            RecoverySolverConfig(
                time_limit_s=5.0, workers=1, random_seed=0
            ),
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.recovery_count, 1)
        metrics = compute_sharing_metrics(shared, outcome.solution)
        self.assertEqual(metrics.recovered_operations, 3)
        self.assertEqual(metrics.multi_job_activation_count, 1)
        self.assertEqual(metrics.activated_usage[0].job_count, 3)
        self.assertEqual(
            validate_recovery_solution(shared, outcome.solution), ()
        )

    def test_kim_shared_model_preserves_base_domain_and_changes_counts(self) -> None:
        if not IPPS_KIM01.exists():
            self.skipTest("local public IPPS repository is unavailable")
        builds = {
            mode: build_ipps_primary_qualification_model(
                IPPS_KIM01,
                category_mode=mode,
                recovery_limit=5,
                instance_id=f"KIM01_{mode.upper()}_B5",
            )
            for mode in ("independent", "shared")
        }
        self.assertEqual(
            normalized_resource_signature(builds["independent"].instance),
            normalized_resource_signature(builds["shared"].instance),
        )
        self.assertLess(
            len(builds["shared"].instance.categories),
            len(builds["independent"].instance.categories),
        )
        build = builds["shared"]
        outcome = solve_recovery_instance(
            build.instance,
            RecoverySolverConfig(
                time_limit_s=20.0, workers=1, random_seed=0
            ),
        )
        metrics = compute_sharing_metrics(
            build.instance, outcome.solution
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.recovery_count, 5)
        self.assertEqual(
            validate_recovery_solution(build.instance, outcome.solution), ()
        )
        self.assertEqual(
            metrics.recovery_count,
            len(set(outcome.solution.recovered)),
        )


if __name__ == "__main__":
    unittest.main()
