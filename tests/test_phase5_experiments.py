"""Tests for the phase-five generator, runners, resume ledger, and summaries."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from j_rqs.phase5_experiments import (
    ABLATION_ALGORITHMS,
    AlgorithmSpec,
    COMPARISON_ALGORITHMS,
    ExperimentProtocol,
    SharedInitial,
    append_result_jsonl,
    enrich_records_with_metrics,
    load_shared_initial,
    load_completed_run_ids,
    make_run_id,
    prepare_shared_initial,
    read_jsonl,
    run_one_experiment,
    summarize_records,
    write_records_csv,
    write_shared_initial,
)
from j_rqs.phase5_generator import (
    Phase5GeneratorSpec,
    generate_phase5_instance,
    instance_to_dict,
    load_instance,
    validate_generated_instance,
    write_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution


def tiny_bundle(seed: int = 17):
    return generate_phase5_instance(
        Phase5GeneratorSpec(
            instance_id=f"PHASE5_TEST_{seed}",
            seed=seed,
            num_jobs=3,
            num_machines=6,
            routes_per_job=2,
            features_per_job=(2, 2),
            sharing_strength=0.8,
            current_qualification_ratio=0.8,
            recovery_qualification_ratio=0.5,
            recovery_limit=1,
            precedence_complexity=0.3,
            base_time_range=(2, 5),
        )
    )


class Phase5ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = tiny_bundle()
        cls.protocol = ExperimentProtocol(
            total_time_limit_s=0.6,
            shared_initial_time_limit_s=1.0,
            max_iterations=3,
            repair_time_limit_s=0.2,
            neighborhood_size=2,
            weight_update_period=2,
        )
        cls.shared_initial = prepare_shared_initial(
            cls.bundle.instance, cls.protocol, seed=2
        )

    def test_generator_supports_all_scales(self) -> None:
        for jobs in (5, 8, 12, 20):
            bundle = generate_phase5_instance(
                Phase5GeneratorSpec(
                    instance_id=f"SCALE_{jobs}",
                    seed=100 + jobs,
                    num_jobs=jobs,
                    num_machines=min(16, max(6, jobs)),
                    routes_per_job=2,
                    features_per_job=(2, 2),
                    sharing_strength=0.5,
                    current_qualification_ratio=0.7,
                    recovery_qualification_ratio=0.5,
                    recovery_limit=2,
                    precedence_complexity=0.4,
                )
            )
            self.assertTrue(validate_generated_instance(bundle)["ok"])
            self.assertEqual(bundle.instance.num_jobs, jobs)

    def test_instance_hash_survives_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "instance.json"
            write_instance(path, self.bundle)
            loaded = load_instance(path)
        self.assertEqual(loaded.instance_hash, self.bundle.instance_hash)
        self.assertEqual(
            instance_to_dict(loaded.instance),
            instance_to_dict(self.bundle.instance),
        )

    def test_shared_initial_survives_json_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "initial.json"
            write_shared_initial(path, self.shared_initial)
            loaded = load_shared_initial(path)
        self.assertEqual(loaded.status, self.shared_initial.status)
        self.assertEqual(
            validate_recovery_solution(self.bundle.instance, loaded.solution),
            (),
        )
        self.assertEqual(
            loaded.solution,
            self.shared_initial.solution,
        )

    def test_sharing_control_changes_potential_reuse(self) -> None:
        low = generate_phase5_instance(
            Phase5GeneratorSpec(
                "LOW_SHARE", 41, 8, 8, 3, (3, 3), 0.0, 0.6, 0.4, 2, 0.5
            )
        )
        high = generate_phase5_instance(
            Phase5GeneratorSpec(
                "HIGH_SHARE", 41, 8, 8, 3, (3, 3), 1.0, 0.6, 0.4, 2, 0.5
            )
        )
        self.assertLessEqual(
            high.statistics["feature_pool_size"],
            low.statistics["feature_pool_size"],
        )
        self.assertGreaterEqual(
            high.statistics["max_jobs_per_category"],
            low.statistics["max_jobs_per_category"],
        )

    def test_qualification_pairs_respect_basic_capability(self) -> None:
        instance = self.bundle.instance
        for category_id, machines in instance.capability.currently_qualified.items():
            for machine_id in machines:
                self.assertTrue(
                    instance.has_basic_capability(machine_id, category_id)
                )
        for category_id, machines in instance.capability.recoverable.items():
            for machine_id in machines:
                self.assertTrue(
                    instance.has_basic_capability(machine_id, category_id)
                )

    def test_every_operation_has_a_usable_machine_option(self) -> None:
        instance = self.bundle.instance
        for job in instance.jobs:
            for route in job.routes:
                for operation in route.operations:
                    self.assertTrue(
                        instance.usable_machines(operation, allow_recovery=True)
                    )

    def test_partial_order_routes_are_acyclic_and_valid(self) -> None:
        bundle = generate_phase5_instance(
            Phase5GeneratorSpec(
                "PARTIAL", 77, 4, 6, 3, (3, 3), 0.6, 0.7, 0.3, 2, 0.8
            )
        )
        routes = [
            route for job in bundle.instance.jobs for route in job.routes
        ]
        self.assertTrue(any(
            len(route.precedence_pairs) < (
                len(route.operations) * (len(route.operations) - 1) / 2
            )
            for route in routes
        ))
        self.assertTrue(validate_generated_instance(bundle)["ok"])

    def test_all_algorithms_read_the_same_frozen_instance(self) -> None:
        before = instance_to_dict(self.bundle.instance)
        records = []
        for algorithm in COMPARISON_ALGORITHMS:
            record = run_one_experiment(
                self.bundle.instance,
                self.bundle.instance_hash,
                self.bundle.statistics,
                algorithm,
                self.protocol,
                3,
                experiment_group="same_instance",
                shared_initial=self.shared_initial,
            )
            records.append(record)
        self.assertEqual(instance_to_dict(self.bundle.instance), before)
        self.assertEqual(
            {row["instance_hash"] for row in records},
            {self.bundle.instance_hash},
        )

    def test_random_seed_is_reproducible_with_shared_initial(self) -> None:
        algorithm = COMPARISON_ALGORITHMS[-1]
        first = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            algorithm,
            self.protocol,
            9,
            experiment_group="repro",
            shared_initial=self.shared_initial,
        )
        second = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            algorithm,
            self.protocol,
            9,
            experiment_group="repro",
            shared_initial=self.shared_initial,
        )
        fields = (
            "operator",
            "selected_jobs",
            "accepted",
            "candidate_cmax",
            "candidate_recovery_count",
            "best_updated",
        )
        self.assertEqual(
            [tuple(row[field] for field in fields) for row in first["trace"]],
            [tuple(row[field] for field in fields) for row in second["trace"]],
        )

    def test_refinement_modes_are_part_of_configuration_hash(self) -> None:
        base = AlgorithmSpec(
            "V0", "alns", ("random",),
            repair_scope_mode="global_resequence",
            adaptive_reward_mode="legacy",
        )
        scoped = AlgorithmSpec(
            "V1", "alns", ("random",),
            repair_scope_mode="knowledge_scoped_repair",
            adaptive_reward_mode="legacy",
        )
        rewarded = AlgorithmSpec(
            "V2", "alns", ("random",),
            repair_scope_mode="global_resequence",
            adaptive_reward_mode="informative_reward",
        )
        hashes = {
            spec.config_hash(self.protocol)
            for spec in (base, scoped, rewarded)
        }
        self.assertEqual(len(hashes), 3)
        self.assertEqual(
            scoped.configuration(self.protocol)["repair_scope_mode"],
            "knowledge_scoped_repair",
        )
        self.assertEqual(
            rewarded.configuration(self.protocol)["adaptive_reward_mode"],
            "informative_reward",
        )

    def test_time_budget_is_recorded_and_bounded(self) -> None:
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[-1],
            self.protocol,
            4,
            experiment_group="timing",
            shared_initial=self.shared_initial,
        )
        self.assertLessEqual(record["actual_time_s"], 1.2)
        self.assertGreaterEqual(record["end_to_end_time_s"], record["actual_time_s"])
        self.assertEqual(record["time_budget_s"], self.protocol.total_time_limit_s)

    def test_cpsat_status_is_not_promoted(self) -> None:
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[0],
            self.protocol,
            2,
            experiment_group="status",
        )
        self.assertIn(
            record["status"], ("OPTIMAL", "FEASIBLE", "UNKNOWN", "INFEASIBLE")
        )
        if record["status"] != "OPTIMAL":
            self.assertFalse(record["proven_optimal"])

    def test_ablation_does_not_change_feasible_domain(self) -> None:
        before = instance_to_dict(self.bundle.instance)
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            ABLATION_ALGORITHMS[2],
            self.protocol,
            5,
            experiment_group="ablation_domain",
            shared_initial=self.shared_initial,
        )
        self.assertEqual(instance_to_dict(self.bundle.instance), before)
        self.assertEqual(record["instance_hash"], self.bundle.instance_hash)

    def test_no_initial_solution_never_fakes_objective(self) -> None:
        missing = SharedInitial(None, "UNKNOWN", 0.01, False, ("no solution",))
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[1],
            self.protocol,
            1,
            experiment_group="no_initial",
            shared_initial=missing,
        )
        self.assertEqual(record["status"], "NO_FEASIBLE_INITIAL")
        self.assertIsNone(record["makespan"])
        self.assertIsNone(record["recovery_count"])
        self.assertFalse(record["validation_ok"])

    def test_resume_skips_completed_run(self) -> None:
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[1],
            self.protocol,
            6,
            experiment_group="resume",
            shared_initial=self.shared_initial,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.jsonl"
            append_result_jsonl(path, record)
            completed = load_completed_run_ids(path)
            if record["run_id"] not in completed:
                append_result_jsonl(path, record)
            self.assertEqual(len(read_jsonl(path)), 1)

    def test_duplicate_run_id_is_detected(self) -> None:
        record = {
            "run_id": make_run_id(
                self.bundle.instance_hash,
                COMPARISON_ALGORITHMS[1],
                self.protocol,
                7,
                "duplicate",
            ),
            "algorithm": "Random-ALNS",
            "instance_id": self.bundle.instance.instance_id,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.jsonl"
            append_result_jsonl(path, record)
            append_result_jsonl(path, record)
            with self.assertRaises(ValueError):
                read_jsonl(path)

    def test_summary_can_be_rebuilt_from_raw_records(self) -> None:
        records = []
        for seed, cmax in ((1, 20), (2, 18)):
            records.append({
                "run_id": f"r{seed}",
                "instance_id": "I1",
                "algorithm": "KG-ALNS",
                "seed": seed,
                "actual_time_s": 0.2,
                "end_to_end_time_s": 0.3,
                "validation_ok": True,
                "proven_optimal": False,
                "makespan": cmax,
                "recovery_count": 1,
            })
        summaries = summarize_records(records)
        self.assertEqual(len(summaries), 1)
        self.assertAlmostEqual(summaries[0]["cmax_mean"], 19.0)
        self.assertEqual(summaries[0]["cmax_best"], 18)
        self.assertEqual(summaries[0]["feasible_runs"], 2)

    def test_csv_export_keeps_run_traceability(self) -> None:
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[-1],
            self.protocol,
            8,
            experiment_group="csv",
            shared_initial=self.shared_initial,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "records.csv"
            write_records_csv(path, [record])
            content = path.read_text(encoding="utf-8")
        self.assertIn(record["run_id"], content)
        self.assertIn(self.bundle.instance_hash, content)
        self.assertIn("KG-ALNS", content)

    def test_derived_metrics_do_not_modify_raw_record(self) -> None:
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[-1],
            self.protocol,
            10,
            experiment_group="metrics",
            shared_initial=self.shared_initial,
        )
        source = json.loads(json.dumps(record))
        source["metrics"] = None
        enriched = enrich_records_with_metrics(
            [source], {self.bundle.instance.instance_id: self.bundle.instance}
        )
        self.assertIsNone(source["metrics"])
        self.assertIsNotNone(enriched[0]["metrics"])
        self.assertGreaterEqual(
            len(enriched[0]["metrics"]["machine_load"]),
            self.bundle.instance.num_machines,
        )

    def test_accepted_shared_initial_and_result_validate_independently(self) -> None:
        self.assertIsNotNone(self.shared_initial.solution)
        self.assertEqual(
            validate_recovery_solution(
                self.bundle.instance, self.shared_initial.solution
            ),
            (),
        )
        record = run_one_experiment(
            self.bundle.instance,
            self.bundle.instance_hash,
            self.bundle.statistics,
            COMPARISON_ALGORITHMS[-1],
            self.protocol,
            5,
            experiment_group="validation",
            shared_initial=self.shared_initial,
        )
        self.assertTrue(record["validation_ok"])
        self.assertEqual(record["violations"], [])


if __name__ == "__main__":
    unittest.main()
