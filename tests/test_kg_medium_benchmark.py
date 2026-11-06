from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from j_rqs.kg_medium_benchmark import (
    ALGORITHM_ORDER,
    INSTANCE_ROWS,
    SCHEMA_VERSION,
    SEEDS,
    algorithm_config,
    append_run,
    canonical_hash,
    config_payload,
    file_hash,
    freeze_instance_and_graph,
    instance_specs,
    paired_comparisons,
    read_runs,
    run_benchmark,
    summarize_runs,
)
from j_rqs.knowledge_neighborhoods import NEIGHBORHOOD_TYPES
from j_rqs.phase5_generator import Phase5GeneratorSpec, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph


class KGMediumBenchmarkTests(unittest.TestCase):
    def small_spec(self) -> Phase5GeneratorSpec:
        return Phase5GeneratorSpec(
            instance_id="KG_MED_TEST", seed=991, num_jobs=2,
            num_machines=5, routes_per_job=2, features_per_job=(1, 1),
            sharing_strength=0.6, current_qualification_ratio=0.55,
            recovery_qualification_ratio=0.65, recovery_limit=3,
            precedence_complexity=0.5, base_time_range=(3, 10),
            time_heterogeneity=0.25,
            source="SYNTHETIC_GENERIC_MACHINING",
        )

    def test_formal_instance_parameters_and_seeds_are_fixed(self):
        self.assertEqual(len(instance_specs()), 8)
        self.assertEqual(SEEDS, (101, 102, 103, 104, 105))
        self.assertEqual(
            [(s.num_jobs, s.num_machines, s.seed) for s in instance_specs()],
            [(row[1], row[2], row[3]) for row in INSTANCE_ROWS],
        )
        for spec in instance_specs():
            self.assertEqual(spec.routes_per_job, 3)
            self.assertEqual(spec.recovery_limit, 3)
            self.assertEqual(spec.source, "SYNTHETIC_GENERIC_MACHINING")

    def test_instance_json_hash_and_graph_identity_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            bundle, graph, row = freeze_instance_and_graph(output, self.small_spec())
            loaded = load_instance(output / "instances" / "KG_MED_TEST.json")
            loaded_graph = ProcessKnowledgeGraph.load_json(
                output / "graphs" / "KG_MED_TEST.json"
            )
            self.assertEqual(bundle.instance_hash, loaded.instance_hash)
            self.assertEqual(row["instance_file_sha256"], file_hash(
                output / "instances" / "KG_MED_TEST.json"
            ))
            self.assertEqual(graph.metadata["instance_id"], "KG_MED_TEST")
            self.assertEqual(loaded_graph.metadata["instance_id"], "KG_MED_TEST")

    def test_algorithm_operator_membership_and_knowledge_inputs(self):
        a1 = algorithm_config("A1_RANDOM", 101)
        a2 = algorithm_config("A2_LEGACY_KG", 101)
        a3 = algorithm_config("A3_FULL_KG_JOINT", 101)
        self.assertEqual(a1.enabled_operators, ("random",))
        self.assertFalse(a1.compute_associations)
        self.assertEqual(a2.enabled_operators, tuple(NEIGHBORHOOD_TYPES))
        self.assertNotIn("kg_joint", a2.enabled_operators)
        self.assertEqual(a3.enabled_operators[:-1], tuple(NEIGHBORHOOD_TYPES))
        self.assertEqual(a3.enabled_operators[-1], "kg_joint")
        self.assertTrue(a2.compute_associations)
        self.assertTrue(a3.compute_associations)

    def test_algorithm_time_and_adaptation_configuration(self):
        for algorithm in ALGORITHM_ORDER:
            config = algorithm_config(algorithm, 104)
            self.assertEqual(config.seed, 104)
            self.assertEqual(config.total_time_limit_s, 60.0)
            self.assertEqual(config.repair_time_limit_s, 2.0)
            self.assertEqual(config.max_iterations, 10000)
            self.assertEqual(config.weight_update_period, 5)
            self.assertEqual(config.reaction_factor, 0.3)
            self.assertEqual(config.stagnation_threshold, 10)
            self.assertEqual(config.repair_scope_mode, "global_resequence")

    def test_shared_initial_identifier_is_algorithm_independent(self):
        instance_id, seed, initial_sha = "KG_MED_M01", 101, "abc123"
        identities = {
            (instance_id, seed, initial_sha)
            for _algorithm in ALGORITHM_ORDER
        }
        self.assertEqual(len(identities), 1)
        hashes = {
            canonical_hash(config_payload(algorithm_config(name, seed)))
            for name in ALGORITHM_ORDER
        }
        self.assertEqual(len(hashes), 3)

    def test_summary_metric_formulas(self):
        records = [
            {"instance_id": "I", "algorithm": "A", "validation_ok": True,
             "best_cmax": 10, "best_recovery_count": 2, "alns_time_s": 2,
             "improvement_percent": 20},
            {"instance_id": "I", "algorithm": "A", "validation_ok": True,
             "best_cmax": 14, "best_recovery_count": 0, "alns_time_s": 4,
             "improvement_percent": 0},
            {"instance_id": "I", "algorithm": "A", "validation_ok": False,
             "best_cmax": None, "best_recovery_count": None, "alns_time_s": 6,
             "improvement_percent": None},
        ]
        summary = summarize_runs(records)[0]
        self.assertEqual(summary["valid_count"], 2)
        self.assertEqual(summary["cmax_mean"], 12)
        self.assertAlmostEqual(summary["cmax_sample_stdev"], 2.8284271247461903)
        self.assertEqual(summary["actual_runtime_mean_s"], 4)
        self.assertEqual(summary["improvement_rate_mean_percent"], 10)

    def test_paired_delta_formulas_and_missing_values(self):
        records = [
            {"instance_id": "KG_MED_M01", "seed": 101,
             "algorithm": "A1_RANDOM", "validation_ok": True,
             "best_cmax": 120, "best_recovery_count": 2},
            {"instance_id": "KG_MED_M01", "seed": 101,
             "algorithm": "A2_LEGACY_KG", "validation_ok": True,
             "best_cmax": 110, "best_recovery_count": 1},
            {"instance_id": "KG_MED_M01", "seed": 101,
             "algorithm": "A3_FULL_KG_JOINT", "validation_ok": True,
             "best_cmax": 100, "best_recovery_count": 1},
        ]
        row = paired_comparisons(records)[0]
        self.assertEqual(row["A3_minus_A2_delta_cmax"], 10)
        self.assertEqual(row["A3_minus_A1_delta_cmax"], 20)
        missing = paired_comparisons([])[0]
        self.assertIsNone(missing["A3_minus_A2_delta_cmax"])

    def test_no_initial_record_is_not_fabricated_by_summary(self):
        records = [{
            "instance_id": "I", "algorithm": "A", "validation_ok": False,
            "best_cmax": None, "best_recovery_count": None,
            "alns_time_s": 0.0, "improvement_percent": None,
            "status": "NO_FEASIBLE_INITIAL",
        }]
        summary = summarize_runs(records)[0]
        self.assertEqual(summary["valid_count"], 0)
        self.assertIsNone(summary["cmax_mean"])
        self.assertIsNone(summary["recovery_mean"])

    def test_jsonl_resume_reader_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            row = {
                "record_complete": True, "run_id": "one",
                "protocol_hash": "p",
            }
            append_run(path, row)
            self.assertEqual(len(read_runs(path, protocol_hash="p")), 1)
            append_run(path, row)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_runs(path, protocol_hash="p")

    def test_resume_refuses_mismatched_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            (output / "protocol.json").write_text(
                json.dumps({"schema": SCHEMA_VERSION, "inputs": []}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                run_benchmark(output, resume=True)


if __name__ == "__main__":
    unittest.main()
