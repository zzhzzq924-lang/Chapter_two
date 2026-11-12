"""K1-K12 tests for the process KG and route reasoning stage."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from j_rqs.process_examples import (
    synthetic_end_to_end_job,
    synthetic_process_rules,
)
from j_rqs.process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
    MethodSpec,
    ProcessKnowledgeGraph,
    ProcessRuleSet,
    QualificationSpec,
)
from j_rqs.recovery_model import ProcessCategory, RecoveryMachine
from j_rqs.recovery_output import build_result_payload
from j_rqs.recovery_solver import (
    RecoverySolverConfig,
    solve_recovery_instance,
)
from j_rqs.recovery_validation import validate_recovery_solution
from j_rqs.route_reasoning import (
    RouteCandidate,
    build_recovery_instance_from_candidates,
    deduplicate_candidates,
    generate_candidate_routes,
    generate_candidate_routes_rule_baseline,
)


CONFIG = RecoverySolverConfig(workers=1, random_seed=0, time_limit_s=10.0)


def shared_rule_set() -> ProcessRuleSet:
    categories = (
        ProcessCategory("cat_shared", "TURNING", "ROT_SHARED"),
        ProcessCategory("cat_alt", "MILLING", "ROT_ALT"),
    )
    methods = (
        MethodSpec("m_shared", "Shared turning", "cat_shared",
                   frozenset({"ROT"}), 3, 3),
        MethodSpec("m_alt", "Alternative mill", "cat_alt",
                   frozenset({"ROT"}), 3, 3),
    )
    machines = (
        RecoveryMachine(1, "M1-shared-slow", frozenset({"cat_shared"})),
        RecoveryMachine(2, "M2-alt", frozenset({"cat_alt"})),
        RecoveryMachine(3, "M3-shared-recoverable", frozenset({"cat_shared"})),
    )
    qualifications = (
        QualificationSpec("cat_shared", 1, True, False),
        QualificationSpec("cat_shared", 3, False, True),
        QualificationSpec("cat_alt", 2, True, False),
    )
    machine_times = (
        ("m_shared", 1, 10), ("m_shared", 3, 2),
        ("m_alt", 2, 5),
    )
    return ProcessRuleSet(categories, methods, machines, qualifications,
                          machine_times)


def two_shared_jobs() -> tuple[JobDemand, JobDemand]:
    return (
        JobDemand(1, (FeatureDemand("f_rot", "ROT", 3),)),
        JobDemand(2, (FeatureDemand("f_rot", "ROT", 3),)),
    )


class ProcessKGRouteTests(unittest.TestCase):
    def test_k1_single_method_match(self) -> None:
        rules = synthetic_process_rules()
        job = JobDemand(1, (FeatureDemand("f_hole", "HOLE", 2),))
        graph = ProcessKnowledgeGraph.build(rules, [job])
        self.assertEqual(graph.allowed_method_ids(1, "f_hole"), ["m_hole_drill"])
        result = generate_candidate_routes(graph, rules, job)
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(
            {op.method_id for op in result.candidates[0].operations},
            {"m_hole_drill"},
        )
        self.assertTrue(result.candidates[0].reasons)

    def test_k2_multiple_method_alternatives(self) -> None:
        rules = synthetic_process_rules()
        job = JobDemand(
            1, (FeatureDemand("f_rot", "ROT", 2, 2, "STEEL"),)
        )
        graph = ProcessKnowledgeGraph.build(rules, [job])
        result = generate_candidate_routes(graph, rules, job)
        self.assertGreaterEqual(len(result.candidates), 2)
        finishing_methods = {
            max(
                (op.method_id for op in candidate.operations),
                key=lambda mid: rules.method(mid).achievable_precision * -1,
            )
            for candidate in result.candidates
        }
        self.assertTrue(
            {"m_finish_turn", "m_alt_mill_rot"} <= finishing_methods
        )

    def test_k3_prerequisite_completion(self) -> None:
        rules = synthetic_process_rules()
        job = JobDemand(
            1, (FeatureDemand("f_rot", "ROT", 1, 1, "STEEL"),)
        )
        graph = ProcessKnowledgeGraph.build(rules, [job])
        result = generate_candidate_routes(graph, rules, job)
        candidate = next(
            candidate for candidate in result.candidates
            if any(op.method_id == "m_grind_rot"
                   for op in candidate.operations)
        )
        methods = {op.method_id for op in candidate.operations}
        self.assertEqual(
            methods, {"m_rough_turn", "m_finish_turn", "m_grind_rot"}
        )
        closure = candidate.precedence_closure()
        self.assertIn(
            (("f_rot", "m_rough_turn"), ("f_rot", "m_finish_turn")),
            closure,
        )
        self.assertIn(
            (("f_rot", "m_finish_turn"), ("f_rot", "m_grind_rot")),
            closure,
        )

    def test_k4_illegal_process_rule_excluded(self) -> None:
        rules = synthetic_process_rules()
        job = JobDemand(
            1, (FeatureDemand("f_rot", "ROT", 2, 2, "CAST_IRON"),)
        )
        graph = ProcessKnowledgeGraph.build(rules, [job])
        self.assertEqual(graph.allowed_method_ids(1, "f_rot"), [])
        result = generate_candidate_routes(graph, rules, job)
        self.assertEqual(result.candidates, ())
        self.assertTrue(
            any(row.get("reason") == "NO_MATCHING_METHOD"
                for row in result.excluded)
        )
        self.assertTrue(
            any("MATERIAL_MISMATCH" in row.get("reason", "")
                for row in result.excluded)
        )

    def test_k5_partial_order_preserves_precedence_without_workpiece_overlap(self) -> None:
        rules = synthetic_process_rules()
        job = JobDemand(
            1,
            (
                FeatureDemand("datum", "DATUM", 3),
                FeatureDemand("slot", "SLOT", 3),
                FeatureDemand("flat", "FLAT", 3),
            ),
        )
        graph = ProcessKnowledgeGraph.build(rules, [job])
        result = generate_candidate_routes(graph, rules, job)
        self.assertTrue(result.candidates)
        full = next(
            candidate for candidate in result.candidates
            if len(candidate.operations) == 5
        )
        closure = full.precedence_closure()
        datum = ("datum", "m_datum_drill")
        slot_rough = ("slot", "m_rough_mill")
        flat_rough = ("flat", "m_rough_mill")
        self.assertIn((datum, slot_rough), closure)
        self.assertIn((datum, flat_rough), closure)
        self.assertNotIn((slot_rough, flat_rough), closure)
        self.assertNotIn((flat_rough, slot_rough), closure)

        instance = build_recovery_instance_from_candidates(
            rules, {1: result}, recovery_limit=0, instance_id="K5"
        )
        outcome = solve_recovery_instance(instance, CONFIG)
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.violations, ())
        route = instance.job(1).route(outcome.solution.route_of_job[1])
        operation_index = {
            (op.feature_id, op.method_id): op.index for op in route.operations
        }
        slot_start = outcome.solution.starts[
            (1, route.route_id, operation_index[slot_rough])
        ]
        flat_start = outcome.solution.starts[
            (1, route.route_id, operation_index[flat_rough])
        ]
        self.assertNotEqual(slot_start, flat_start)
        self.assertGreaterEqual(abs(slot_start - flat_start), 3)
        self.assertEqual(outcome.makespan, 8)

    def test_k6_equivalent_topological_orders_are_deduplicated(self) -> None:
        rules = synthetic_process_rules()
        job = JobDemand(
            1,
            (
                FeatureDemand("datum", "DATUM", 3),
                FeatureDemand("slot", "SLOT", 3),
                FeatureDemand("flat", "FLAT", 3),
            ),
        )
        graph = ProcessKnowledgeGraph.build(rules, [job])
        candidate = generate_candidate_routes(graph, rules, job).candidates[1]
        reversed_operations = tuple(reversed(candidate.operations))
        same = RouteCandidate(
            candidate.job_id, reversed_operations, candidate.precedences,
            candidate.reasons,
        )
        datum = ("datum", "m_datum_drill")
        slot_rough = ("slot", "m_rough_mill")
        flat_rough = ("flat", "m_rough_mill")
        with_transitive_edge = RouteCandidate(
            candidate.job_id, candidate.operations,
            tuple(sorted(set(candidate.precedences)
                         | {(datum, ("slot", "m_finish_mill")),
                            (datum, ("flat", "m_finish_mill"))})),
            candidate.reasons,
        )
        candidates = [
            c for c in (candidate, same, with_transitive_edge)
            if all(key in {op.key for op in c.operations}
                   for edge in c.precedences for key in edge)
            and not c.has_cycle()
        ]
        self.assertEqual(len(deduplicate_candidates(candidates)), 1)

    def test_k7_and_k8_machine_recoverability_filter(self) -> None:
        categories = (ProcessCategory("cat_shared", "TURNING", "ROT"),)
        methods = (
            MethodSpec("m_shared", "shared", "cat_shared",
                       frozenset({"ROT"}), 3, 3),
        )
        machines = (
            RecoveryMachine(1, "current", frozenset({"cat_shared"})),
            RecoveryMachine(2, "recoverable", frozenset({"cat_shared"})),
            RecoveryMachine(3, "unavailable", frozenset({"cat_shared"})),
        )
        qualifications = (
            QualificationSpec("cat_shared", 1, True, False),
            QualificationSpec("cat_shared", 2, False, True),
        )
        times = (("m_shared", 1, 10), ("m_shared", 2, 2),
                 ("m_shared", 3, 1))
        rules = ProcessRuleSet(categories, methods, machines, qualifications,
                               times)
        job = JobDemand(1, (FeatureDemand("f", "ROT", 3),))
        graph = ProcessKnowledgeGraph.build(rules, [job])
        result = generate_candidate_routes(graph, rules, job)
        machines_seen = {
            machine.machine_id
            for operation in result.candidates[0].operations
            for machine in operation.machines
        }
        self.assertIn(1, machines_seen)
        self.assertIn(2, machines_seen)   # K7: h=1 retained
        self.assertNotIn(3, machines_seen)  # K8: a=0,h=0 excluded
        status = graph.qualification_status("cat_shared", 2)
        self.assertEqual(status, {"a": False, "h": True,
                                  "state": "RECOVERABLE"})

    def test_k9_cross_job_shared_recovery(self) -> None:
        rules = shared_rule_set()
        jobs = two_shared_jobs()
        graph = ProcessKnowledgeGraph.build(rules, list(jobs))
        results = {
            job.job_id: generate_candidate_routes(graph, rules, job)
            for job in jobs
        }
        operation_nodes = []
        for job in jobs:
            result = results[job.job_id]
            index = next(
                idx for idx, candidate in enumerate(result.candidates, start=1)
                if any(op.method_id == "m_shared"
                       for op in candidate.operations)
            )
            operation_nodes.append(
                ProcessKnowledgeGraph.operation_node(
                    job.job_id, f"J{job.job_id}_R{index:02d}",
                    "f_rot", "m_shared",
                )
            )
        shared = graph.shared_qualification("cat_shared", operation_nodes)
        self.assertTrue(any(row["machine_id"] == 3 and row["h"]
                            for row in shared))

        instance = build_recovery_instance_from_candidates(
            rules, results, recovery_limit=1, instance_id="K9"
        )
        outcome = solve_recovery_instance(instance, CONFIG)
        self.assertEqual(outcome.status, "OPTIMAL")
        self.assertEqual(outcome.makespan, 4)
        self.assertEqual(outcome.recovery_count, 1)
        self.assertEqual(outcome.solution.recovered, frozenset({("cat_shared", 3)}))
        self.assertEqual(outcome.violations, ())

    def test_k10_recovery_limit_respected_with_multiple_jobs(self) -> None:
        rules = synthetic_process_rules()
        jobs = (
            JobDemand(1, (FeatureDemand("f_rot", "ROT", 2, 2, "STEEL"),
                          FeatureDemand("f_slot", "SLOT", 2, 2, "STEEL"))),
            JobDemand(2, (FeatureDemand("f_rot", "ROT", 2, 2, "STEEL"),
                          FeatureDemand("f_slot", "SLOT", 2, 2, "STEEL"))),
        )
        graph = ProcessKnowledgeGraph.build(rules, list(jobs))
        results = {
            job.job_id: generate_candidate_routes(graph, rules, job)
            for job in jobs
        }
        instance = build_recovery_instance_from_candidates(
            rules, results, recovery_limit=1, instance_id="K10"
        )
        outcome = solve_recovery_instance(instance, CONFIG)
        self.assertIsNotNone(outcome.solution)
        self.assertEqual(outcome.violations, ())
        self.assertLessEqual(outcome.recovery_count, 1)
        self.assertEqual(validate_recovery_solution(instance, outcome.solution), ())

    def test_k11_end_to_end_generation_and_scheduling(self) -> None:
        rules = synthetic_process_rules()
        job = synthetic_end_to_end_job()
        graph = ProcessKnowledgeGraph.build(rules, [job])
        result = generate_candidate_routes(graph, rules, job)
        self.assertGreaterEqual(len(result.candidates), 2)
        instance = build_recovery_instance_from_candidates(
            rules, {1: result}, recovery_limit=1, instance_id="K11"
        )
        outcome = solve_recovery_instance(instance, CONFIG)
        self.assertIn(outcome.status, ("OPTIMAL", "FEASIBLE"))
        self.assertEqual(outcome.violations, ())
        payload = build_result_payload(instance, outcome)
        self.assertTrue(payload["validation"]["ok"])
        self.assertTrue(payload["routes"])
        self.assertTrue(payload["operations"])

    def test_k12_graph_and_rule_baseline_agree_after_rule_update(self) -> None:
        rules = synthetic_process_rules()
        jobs = (
            JobDemand(1, (FeatureDemand("f_hole", "HOLE", 2),)),
            JobDemand(2, (FeatureDemand("f_rot", "ROT", 2, 2, "STEEL"),)),
            JobDemand(3, (FeatureDemand("f_rot", "ROT", 1, 1, "STEEL"),)),
            JobDemand(4, (
                FeatureDemand("datum", "DATUM", 3),
                FeatureDemand("slot", "SLOT", 3),
                FeatureDemand("flat", "FLAT", 3),
            )),
        )
        graph = ProcessKnowledgeGraph.build(rules, jobs)
        original_signatures = {}
        for job in jobs:
            kg_result = generate_candidate_routes(graph, rules, job)
            rule_result = generate_candidate_routes_rule_baseline(rules, job)
            original_signatures[job.job_id] = kg_result.semantic_signatures()
            for candidate in kg_result.candidates:
                self.assertFalse(candidate.has_cycle())
                self.assertTrue(all(operation.machines
                                    for operation in candidate.operations))
            self.assertEqual(
                kg_result.semantic_signatures(),
                rule_result.semantic_signatures(),
            )

        updated_methods = tuple(
            replace(method, supported_materials=frozenset({"ALUMINUM"}))
            if method.method_id == "m_alt_mill_rot" else method
            for method in rules.methods
        )
        updated_rules = ProcessRuleSet(
            rules.categories, updated_methods, rules.machines,
            rules.qualifications, rules.machine_times,
            rules.method_precedences, rules.ruleset_id + "_UPDATED",
        )
        updated_graph = ProcessKnowledgeGraph.build(updated_rules, jobs)
        for job in jobs:
            kg_result = generate_candidate_routes(
                updated_graph, updated_rules, job
            )
            rule_result = generate_candidate_routes_rule_baseline(
                updated_rules, job
            )
            self.assertEqual(
                kg_result.semantic_signatures(),
                rule_result.semantic_signatures(),
            )
            if job.job_id == 2:
                self.assertNotEqual(
                    kg_result.semantic_signatures(),
                    original_signatures[job.job_id],
                )

    def test_schema_queries_and_export_import(self) -> None:
        rules = synthetic_process_rules()
        job = synthetic_end_to_end_job()
        graph = ProcessKnowledgeGraph.build(rules, [job])
        self.assertTrue(graph.nodes_of_type("Job"))
        self.assertTrue(graph.nodes_of_type("Qualification"))
        self.assertTrue(all("q" not in node.attributes
                            for node in graph.nodes_of_type("Qualification")))
        schema_relations = graph.nodes_of_type("RelationType")
        self.assertTrue(any(node.attributes["name"] ==
                            "REQUIREMENT_ALLOWS_METHOD"
                            for node in schema_relations))
        self.assertTrue(graph.edges_of(
            relation_type="REQUIREMENT_ALLOWS_METHOD"
        ))
        before_nodes, before_edges = len(graph.nodes), len(graph.edges)
        with tempfile.TemporaryDirectory() as folder:
            path = graph.write_json(Path(folder) / "kg.json")
            loaded = ProcessKnowledgeGraph.load_json(path)
        self.assertEqual((len(loaded.nodes), len(loaded.edges)),
                         (before_nodes, before_edges))
        self.assertEqual(
            loaded.allowed_method_ids(1, "f_rot"),
            graph.allowed_method_ids(1, "f_rot"),
        )


if __name__ == "__main__":
    unittest.main()
