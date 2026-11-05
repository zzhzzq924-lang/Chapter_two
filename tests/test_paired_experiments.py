"""Tests for benchmark inventory, paired masters, nesting, and sharing."""

from __future__ import annotations

import tempfile
import unittest
import hashlib
import json
from pathlib import Path

from j_rqs.benchmark_adapters import (
    adapt_peng_operation_table,
    add_synthetic_qualification_extension,
    discover_local_benchmarks,
    load_peng_public_dataset,
    parse_fjs_benchmark,
    parse_standard_fjsp_text,
    parse_ipps_file,
)
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.paired_instance_generator import (
    build_master_from_instance,
    build_master_from_phase5,
    build_nested_flexibility_levels,
    create_route_qualification_synergy_master,
    create_paired_variants,
    duplicate_with_budget,
    instance_is_subset,
    load_master,
    load_variant,
    preconfigure_qualifications,
    validate_paired_variants,
    write_master,
    write_variant,
)
from j_rqs.phase5_generator import (
    Phase5GeneratorSpec,
    generate_phase5_instance,
    instance_to_dict,
)
from j_rqs.process_examples import synthetic_process_rules
from j_rqs.process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
    ProcessKnowledgeGraph,
)
from j_rqs.qualification_sharing_metrics import (
    compare_sharing_metrics,
    compute_sharing_metrics,
    create_shared_vs_split_qualification_pair,
)
from j_rqs.recovery_solver import RecoverySolverConfig, solve_recovery_instance
from j_rqs.recovery_validation import validate_recovery_solution
from j_rqs.route_reasoning import build_recovery_instance_from_candidates
from j_rqs.route_reasoning import generate_candidate_routes


ROOT = Path(__file__).resolve().parents[1]
FJSP_PUBLIC = Path(r"D:\河海研究生\大论文\第二章\fjsp-drl-main\data_test\Public")
IPPS_PUBLIC = Path(r"D:\河海研究生\大论文\第二章\ipps-drl-main")


class PairedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = generate_phase5_instance(
            Phase5GeneratorSpec(
                instance_id="PAIRED_TEST_MASTER",
                seed=91,
                num_jobs=3,
                num_machines=6,
                routes_per_job=3,
                features_per_job=(2, 2),
                sharing_strength=0.8,
                current_qualification_ratio=0.7,
                recovery_qualification_ratio=0.6,
                recovery_limit=2,
                precedence_complexity=0.4,
                base_time_range=(2, 6),
            )
        )
        cls.master = build_master_from_phase5(cls.bundle)
        cls.paired = create_paired_variants(cls.master)
        cls.paired_outcomes = {
            key: solve_recovery_instance(
                variant.instance,
                RecoverySolverConfig(
                    time_limit_s=5.0, workers=1, random_seed=0
                ),
            )
            for key, variant in cls.paired.items()
        }
        cls.shared_pair = create_shared_vs_split_qualification_pair(
            num_jobs=3, recovery_limit=1
        )
        cls.sharing_outcomes = {
            key: solve_recovery_instance(
                instance,
                RecoverySolverConfig(
                    time_limit_s=3.0, workers=1, random_seed=0
                ),
            )
            for key, instance in cls.shared_pair.items()
        }

    def test_local_benchmark_inventory_marks_public_source(self) -> None:
        inventory = discover_local_benchmarks(ROOT)
        ids = {entry.benchmark_id for entry in inventory.entries}
        self.assertIn("PENG_2025_IPPS_TABLE_DATA", ids)
        peng = next(
            entry for entry in inventory.entries
            if entry.benchmark_id == "PENG_2025_IPPS_TABLE_DATA"
        )
        self.assertIn("386", peng.version_or_instance)
        self.assertTrue(peng.operation_machine_times)
        self.assertFalse(peng.legal_alternative_routes)
        self.assertFalse(peng.current_qualifications)

    def test_missing_hurink_and_dp_are_reported_not_invented(self) -> None:
        inventory = discover_local_benchmarks(ROOT)
        missing = " ".join(inventory.missing_standard_families)
        self.assertIn("Hurink", missing)
        self.assertIn("Brandimarte", missing)
        self.assertIn("OR/JOIN", missing)

    def test_peng_job_operation_table_is_parsed_consistently(self) -> None:
        payload = load_peng_public_dataset(
            ROOT
            / "work"
            / "m3_recheck"
            / "public_instances"
            / "public_dataset.json"
        )
        job1 = adapt_peng_operation_table(payload, 1)
        self.assertEqual(job1[1], ((8, 34), (14, 39)))
        self.assertEqual(len(job1), 11)

    def test_inventory_hash_matches_source_file(self) -> None:
        inventory = discover_local_benchmarks(ROOT)
        entry = next(
            row for row in inventory.entries
            if row.benchmark_id == "PENG_2025_IPPS_TABLE_DATA"
        )
        digest = hashlib.sha256(
            (ROOT / entry.path).read_bytes()
        ).hexdigest()
        self.assertEqual(entry.sha256, digest)

    def test_external_fetch_failure_is_recorded(self) -> None:
        path = (
            ROOT
            / "work"
            / "phase5_paired_benchmarks"
            / "external_fetch_attempt.json"
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "FAILED")
        self.assertFalse(payload["fallback_data_created"])
        self.assertIn("SSL", payload["failure_reason"])

    def test_standard_fjsp_text_adapter_runs(self) -> None:
        instance = parse_standard_fjsp_text(
            "2 3 2 2 1 3 2 4 1 3 2 1 1 1 5",
            instance_id="FJSP_FORMAT_FIXTURE",
            source_reference="local non-public test fixture",
            source_type="FORMAT_TEST_FIXTURE_NOT_PUBLIC",
        )
        outcome = solve_recovery_instance(
            instance,
            RecoverySolverConfig(
                time_limit_s=2.0, workers=1, random_seed=0
            ),
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.makespan, 6)
        self.assertEqual(
            validate_recovery_solution(instance, outcome.solution), ()
        )

    def test_public_hurink_family_fjsp_parses_and_solves(self) -> None:
        path = FJSP_PUBLIC / "e_la01.fjs"
        if not path.exists():
            self.skipTest("local public FJSP repository is unavailable")
        instance = parse_fjs_benchmark(
            path, instance_id="HURINK_E_LA01", source_reference=str(path)
        )
        self.assertEqual((instance.num_jobs, instance.num_machines), (10, 5))
        self.assertEqual(
            [len(job.routes[0].operations) for job in instance.jobs],
            [5] * 10,
        )
        outcome = solve_recovery_instance(
            instance,
            RecoverySolverConfig(
                time_limit_s=5.0, workers=1, random_seed=0
            ),
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.makespan, 609)
        self.assertEqual(
            validate_recovery_solution(instance, outcome.solution), ()
        )

    def test_local_public_fjsp_collection_families(self) -> None:
        if not FJSP_PUBLIC.exists():
            self.skipTest("local public FJSP repository is unavailable")
        names = [path.name for path in FJSP_PUBLIC.glob("*.fjs")]
        self.assertEqual(len([n for n in names if n.startswith("e_la")]), 40)
        self.assertEqual(len([n for n in names if n.startswith("r_la")]), 40)
        self.assertEqual(len([n for n in names if n.startswith("v_la")]), 40)
        self.assertEqual(len([n for n in names if n.startswith("Mk")]), 10)

    def test_synthetic_qualification_extension_preserves_public_tasks(self) -> None:
        path = FJSP_PUBLIC / "e_la01.fjs"
        if not path.exists():
            self.skipTest("local public FJSP repository is unavailable")
        original = parse_fjs_benchmark(path, instance_id="HURINK_E_LA01")
        extended, selected = add_synthetic_qualification_extension(
            original,
            instance_id="HURINK_E_LA01_SYNTHETIC_Q",
            recovery_limit=2,
        )
        self.assertIn("SYNTHETIC_QUALIFICATION_EXTENSION", extended.tags)
        self.assertEqual(len(selected), 2)
        for job in original.jobs:
            self.assertEqual(
                extended.job(job.job_id).routes,
                job.routes,
            )
        self.assertEqual(extended.machines, original.machines)

    def test_public_ipps_example_preserves_or_and_join_semantics(self) -> None:
        path = IPPS_PUBLIC / "data" / "example" / "problem.ipps"
        if not path.exists():
            self.skipTest("local public IPPS repository is unavailable")
        parsed = parse_ipps_file(path, instance_id="IPPS_EXAMPLE")
        self.assertEqual(parsed.num_nodes, 9)
        self.assertEqual(parsed.route_counts, {1: 2, 2: 1})
        self.assertEqual(parsed.join_checks, ())
        outcome = solve_recovery_instance(
            parsed.instance,
            RecoverySolverConfig(
                time_limit_s=3.0, workers=1, random_seed=0
            ),
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.makespan, 4)
        self.assertEqual(
            validate_recovery_solution(parsed.instance, outcome.solution), ()
        )

    def test_public_ipps_kim_problem01_parses_and_solves(self) -> None:
        path = (
            IPPS_PUBLIC
            / "data"
            / "test"
            / "kim"
            / "problem"
            / "problem01.ipps"
        )
        if not path.exists():
            self.skipTest("local public IPPS repository is unavailable")
        parsed = parse_ipps_file(path, instance_id="KIM_PROBLEM01")
        self.assertEqual(parsed.num_nodes, 91)
        self.assertEqual(parsed.route_counts, {1: 1, 2: 2, 3: 1, 4: 2, 5: 1, 6: 2})
        self.assertEqual(parsed.join_checks, ())
        outcome = solve_recovery_instance(
            parsed.instance,
            RecoverySolverConfig(
                time_limit_s=10.0, workers=1, random_seed=0
            ),
        )
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.makespan, 200)
        self.assertEqual(
            validate_recovery_solution(parsed.instance, outcome.solution), ()
        )

    def test_master_round_trip_preserves_instance_and_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "master.json"
            write_master(path, self.master)
            loaded = load_master(path)
        self.assertEqual(loaded.instance_hash, self.master.instance_hash)
        self.assertEqual(loaded.baseline_routes, self.master.baseline_routes)

    def test_all_four_variants_come_from_same_master(self) -> None:
        self.assertEqual(
            {variant.master_id for variant in self.paired.values()},
            {self.master.master_id},
        )
        validation = validate_paired_variants(self.master, self.paired)
        self.assertTrue(validation["ok"], validation["errors"])

    def test_fixed_route_groups_use_the_same_baseline(self) -> None:
        a = self.paired["A"].instance
        c = self.paired["C"].instance
        for job_id, route_id in self.master.baseline_routes:
            self.assertEqual(a.job(job_id).route_ids, (route_id,))
            self.assertEqual(c.job(job_id).route_ids, (route_id,))

    def test_no_recovery_groups_have_zero_budget(self) -> None:
        self.assertEqual(self.paired["A"].instance.recovery_limit, 0)
        self.assertEqual(self.paired["B"].instance.recovery_limit, 0)

    def test_route_and_recovery_groups_have_expected_domains(self) -> None:
        b = self.paired["B"].instance
        d = self.paired["D"].instance
        for job in self.master.instance.jobs:
            self.assertEqual(
                set(b.job(job.job_id).route_ids),
                set(job.route_ids),
            )
            self.assertEqual(
                set(d.job(job.job_id).route_ids),
                set(job.route_ids),
            )
        self.assertEqual(
            self.paired["C"].instance.recovery_limit,
            self.paired["D"].instance.recovery_limit,
        )

    def test_machine_and_qualification_data_are_common(self) -> None:
        for variant in self.paired.values():
            self.assertEqual(
                variant.instance.machines,
                self.master.instance.machines,
            )
            self.assertEqual(
                variant.instance.categories,
                self.master.instance.categories,
            )
            self.assertEqual(
                variant.instance.capability,
                self.master.instance.capability,
            )

    def test_all_four_pairs_have_feasible_valid_schedules(self) -> None:
        for key, outcome in self.paired_outcomes.items():
            self.assertIsNotNone(outcome.solution, key)
            self.assertTrue(
                outcome.status in ("OPTIMAL", "FEASIBLE"),
                (key, outcome.status),
            )
            self.assertEqual(
                validate_recovery_solution(
                    self.paired[key].instance, outcome.solution
                ),
                (),
            )

    def test_all_paired_variants_accept_kg_alns_solver_entry(self) -> None:
        for key, outcome in self.paired_outcomes.items():
            result = run_kg_alns(
                self.paired[key].instance,
                KGALNSConfig(
                    total_time_limit_s=0.25,
                    max_iterations=1,
                    repair_time_limit_s=0.05,
                    neighborhood_size=2,
                    enabled_operators=("random",),
                    seed=5,
                ),
                initial_solution=outcome.solution,
            )
            self.assertEqual(result.status, "COMPLETED", key)
            self.assertEqual(result.validation_issues, (), key)
            self.assertIsNotNone(result.best_solution, key)

    def test_optimal_cmax_obeys_identical_feasible_set_inclusion(self) -> None:
        for key, outcome in self.paired_outcomes.items():
            self.assertEqual(outcome.status, "OPTIMAL", key)
        cmax = {
            key: outcome.makespan
            for key, outcome in self.paired_outcomes.items()
        }
        self.assertLessEqual(cmax["B"], cmax["A"])
        self.assertLessEqual(cmax["C"], cmax["A"])
        self.assertLessEqual(cmax["D"], cmax["B"])
        self.assertLessEqual(cmax["D"], cmax["C"])

    def test_route_qualification_synergy_across_scales(self) -> None:
        for num_jobs in (5, 8, 12):
            master = create_route_qualification_synergy_master(
                num_jobs, seed=41 + num_jobs
            )
            variants = create_paired_variants(master)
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
            cmax = {key: outcome.makespan for key, outcome in outcomes.items()}
            self.assertEqual(
                cmax["B"] + cmax["C"] - cmax["A"] - cmax["D"],
                2,
            )

    def test_nested_flexibility_is_monotone(self) -> None:
        nested = build_nested_flexibility_levels(self.master)
        for left, right in zip(nested, nested[1:]):
            ok, errors = instance_is_subset(
                left.instance, right.instance
            )
            self.assertTrue(ok, errors)
        self.assertEqual(nested[0].instance.recovery_limit, 0)
        self.assertLessEqual(
            nested[0].metadata["actual_routes"],
            nested[1].metadata["actual_routes"],
        )
        self.assertLessEqual(
            nested[1].metadata["recoverable_pairs"],
            nested[2].metadata["recoverable_pairs"],
        )

    def test_machine_times_do_not_change_between_flexibility_levels(self) -> None:
        nested = build_nested_flexibility_levels(self.master)
        parent = nested[-1].instance
        for variant in nested[:-1]:
            ok, errors = instance_is_subset(variant.instance, parent)
            self.assertTrue(ok, errors)

    def test_budget_variants_keep_everything_except_budget(self) -> None:
        instances = [
            duplicate_with_budget(self.master, budget)
            for budget in (0, 1, 2, 3)
        ]
        reference = instances[-1]
        for instance in instances:
            self.assertEqual(instance.machines, reference.machines)
            self.assertEqual(instance.categories, reference.categories)
            self.assertEqual(instance.capability, reference.capability)
            for job in reference.jobs:
                self.assertEqual(
                    instance.job(job.job_id).routes,
                    reference.job(job.job_id).routes,
                )

    def test_preconfigured_strategy_is_deterministic_and_preserves_times(self) -> None:
        source = duplicate_with_budget(self.master, 2)
        first, selected_first = preconfigure_qualifications(
            source, budget=2, instance_id="PRE_1"
        )
        second, selected_second = preconfigure_qualifications(
            source, budget=2, instance_id="PRE_2"
        )
        self.assertEqual(selected_first, selected_second)
        self.assertEqual(len(selected_first), 2)
        for job in source.jobs:
            for route in job.routes:
                for operation in route.operations:
                    self.assertEqual(
                        first.job(job.job_id).route(route.route_id).operation(
                            operation.index
                        ).times,
                        operation.times,
                    )
        for category_id, machine_id in selected_first:
            self.assertTrue(
                first.is_currently_qualified(category_id, machine_id)
            )
            self.assertFalse(first.is_recoverable(category_id, machine_id))

    def test_shared_qualification_activation_serves_multiple_jobs(self) -> None:
        instance = self.shared_pair["shared"]
        outcome = self.sharing_outcomes["shared"]
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.recovery_count, 1)
        metrics = compute_sharing_metrics(instance, outcome.solution)
        self.assertEqual(metrics.recovery_count, 1)
        self.assertEqual(metrics.activated_usage[0].job_count, 3)
        self.assertEqual(metrics.activated_usage[0].operation_count, 3)
        self.assertEqual(metrics.multi_job_activation_count, 1)
        self.assertEqual(metrics.makespan, 6)

    def test_split_qualification_counterfactual_changes_only_administration(self) -> None:
        shared_instance = self.shared_pair["shared"]
        split_instance = self.shared_pair["split"]
        shared_outcome = self.sharing_outcomes["shared"]
        split_outcome = self.sharing_outcomes["split"]
        shared_metrics = compute_sharing_metrics(
            shared_instance, shared_outcome.solution
        )
        split_metrics = compute_sharing_metrics(
            split_instance, split_outcome.solution
        )
        comparison = compare_sharing_metrics({
            "shared": shared_metrics,
            "split": split_metrics,
        })
        self.assertEqual(shared_outcome.makespan, 6)
        self.assertEqual(split_outcome.makespan, 20)
        self.assertLess(
            comparison["cmax_difference_shared_minus_split"], 0
        )
        self.assertEqual(shared_metrics.recovery_count, 1)
        self.assertEqual(split_metrics.recovery_count, 1)

    def test_knowledge_graph_routes_reach_cpsat_and_kg_alns(self) -> None:
        rules = synthetic_process_rules()
        jobs = (
            JobDemand(
                1,
                (
                    FeatureDemand("datum", "DATUM", 3),
                    FeatureDemand("slot", "SLOT", 2, 2, "STEEL"),
                ),
            ),
            JobDemand(
                2,
                (FeatureDemand("rot", "ROT", 2, 2, "STEEL"),),
            ),
        )
        graph = ProcessKnowledgeGraph.build(rules, jobs)
        results = {
            job.job_id: generate_candidate_routes(graph, rules, job)
            for job in jobs
        }
        instance = build_recovery_instance_from_candidates(
            rules,
            results,
            recovery_limit=1,
            instance_id="KG_PAIRED_TEST",
        )
        master = build_master_from_instance(
            instance,
            source_type="FULLY_SYNTHETIC_KG",
            original_source="synthetic_process_rules",
            extension_notes="KG generated route validation",
        )
        variants = create_paired_variants(master)
        outcome = solve_recovery_instance(
            variants["D"].instance,
            RecoverySolverConfig(
                time_limit_s=3.0, workers=1, random_seed=0
            ),
        )
        self.assertIsNotNone(outcome.solution)
        alns = run_kg_alns(
            variants["D"].instance,
            KGALNSConfig(
                total_time_limit_s=0.4,
                max_iterations=2,
                repair_time_limit_s=0.1,
                neighborhood_size=2,
                enabled_operators=("random", "critical_path", "fusion"),
                seed=3,
            ),
            initial_solution=outcome.solution,
        )
        self.assertEqual(alns.validation_issues, ())

    def test_variant_round_trip_preserves_hash_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "D.json"
            write_variant(path, self.paired["D"])
            loaded = load_variant(path)
        self.assertEqual(
            loaded.instance_hash, self.paired["D"].instance_hash
        )
        self.assertEqual(loaded.source_type, self.master.source_type)
        self.assertEqual(
            instance_to_dict(loaded.instance),
            instance_to_dict(self.paired["D"].instance),
        )


if __name__ == "__main__":
    unittest.main()
