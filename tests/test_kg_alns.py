"""Tests for the complete KG-ALNS main loop and adaptive components."""

from __future__ import annotations

import csv
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from j_rqs.alns_acceptance import (
    accept_candidate,
    lexicographic_key,
    strictly_better,
)
from j_rqs.alns_operator_selection import AdaptiveOperatorSelector
from j_rqs.kg_alns import (
    KGALNSConfig,
    _classify_reward,
    run_kg_alns,
    run_kg_alns_from_kg,
    write_kg_alns_outputs,
)
from j_rqs.process_examples import synthetic_process_rules
from j_rqs.process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
)
from j_rqs.recovery_local_repair import (
    NeighborhoodCandidate,
    generate_neighborhood_candidate,
)
from j_rqs.recovery_model import (
    ProcessCategory,
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
    RecoverySolution,
)
from j_rqs.recovery_solver import RecoverySolveOutcome, RecoverySolverConfig
from j_rqs.recovery_validation import validate_recovery_solution


def category(category_id: str) -> ProcessCategory:
    return ProcessCategory(category_id, "FAMILY", category_id.upper())


def machine(machine_id: int, *categories: str) -> RecoveryMachine:
    return RecoveryMachine(machine_id, f"M{machine_id}", frozenset(categories))


def operation(index: int, category_id: str,
              times: tuple[tuple[int, int], ...]) -> RecoveryOperation:
    return RecoveryOperation(index, category_id, times)


def route(route_id: str, *operations: RecoveryOperation,
          precedences: tuple[tuple[int, int], ...] | None = None
          ) -> RecoveryRoute:
    return RecoveryRoute(route_id, tuple(operations),
                         precedences=precedences)


def job(job_id: int, *routes: RecoveryRoute) -> RecoveryJob:
    return RecoveryJob(job_id, tuple(routes))


def instance(instance_id: str, jobs: tuple[RecoveryJob, ...],
             machines: tuple[RecoveryMachine, ...],
             categories: tuple[ProcessCategory, ...],
             current: dict[str, frozenset[int]],
             recoverable: dict[str, frozenset[int]],
             B: int) -> RecoveryInstance:
    return RecoveryInstance(
        instance_id, jobs, machines, categories,
        RecoveryCapabilityState(current, recoverable), B,
        tags=("SYNTHETIC", "KG_ALNS_TEST"),
    )


def solution(instance_, routes: dict[int, str],
             assignments: dict[tuple[int, str, int], int],
             starts: dict[tuple[int, str, int], int],
             recovered: frozenset[tuple[str, int]] = frozenset()
             ) -> RecoverySolution:
    ends = []
    for key, machine_id in assignments.items():
        job_id, route_id, index = key
        op = instance_.job(job_id).route(route_id).operations[index - 1]
        ends.append(starts[key] + op.processing_time(machine_id))
    return RecoverySolution(
        route_of_job=routes, recovered=recovered, assignment=assignments,
        starts=starts, reported_makespan=max(ends, default=0),
        reported_recovery_count=len(recovered),
    )


def shared_case() -> tuple[RecoveryInstance, RecoverySolution]:
    categories = (category("SHARED"), category("ALT"))
    inst = instance(
        "ALNS_SHARED",
        (
            job(1,
                route("RS", operation(1, "SHARED", ((2, 2),))),
                route("RA", operation(1, "ALT", ((1, 10),)))),
            job(2,
                route("RS", operation(1, "SHARED", ((2, 2),))),
                route("RA", operation(1, "ALT", ((1, 10),)))),
        ),
        (machine(1, "ALT"), machine(2, "SHARED")),
        categories,
        {"ALT": frozenset({1})},
        {"SHARED": frozenset({2})},
        1,
    )
    incumbent = solution(
        inst, {1: "RA", 2: "RA"},
        {(1, "RA", 1): 1, (2, "RA", 1): 1},
        {(1, "RA", 1): 0, (2, "RA", 1): 10},
    )
    return inst, incumbent


def partial_case() -> tuple[RecoveryInstance, RecoverySolution]:
    categories = (category("A"), category("B"), category("C"))
    inst = instance(
        "ALNS_PARTIAL",
        (job(1, route(
            "R",
            operation(1, "A", ((1, 2),)),
            operation(2, "B", ((2, 3),)),
            operation(3, "C", ((3, 3),)),
            precedences=((1, 2), (1, 3)),
        )),),
        (machine(1, "A"), machine(2, "B"), machine(3, "C")),
        categories,
        {"A": frozenset({1}), "B": frozenset({2}),
         "C": frozenset({3})},
        {},
        0,
    )
    incumbent = solution(
        inst, {1: "R"},
        {(1, "R", 1): 1, (1, "R", 2): 2, (1, "R", 3): 3},
        {(1, "R", 1): 0, (1, "R", 2): 2, (1, "R", 3): 2},
    )
    return inst, incumbent


def trivial_case() -> tuple[RecoveryInstance, RecoverySolution]:
    inst = instance(
        "ALNS_TRIVIAL",
        (job(1, route("R", operation(1, "A", ((1, 2),)))),),
        (machine(1, "A"),),
        (category("A"),),
        {"A": frozenset({1})},
        {},
        0,
    )
    incumbent = solution(
        inst, {1: "R"}, {(1, "R", 1): 1}, {(1, "R", 1): 0}
    )
    return inst, incumbent


class KGALNSTests(unittest.TestCase):
    def config(self, **overrides) -> KGALNSConfig:
        values = dict(
            total_time_limit_s=2.0,
            max_iterations=6,
            initial_time_limit_s=0.5,
            repair_time_limit_s=0.3,
            neighborhood_size=2,
            enabled_operators=(
                "random", "critical_path", "bottleneck_machine",
                "qualification_shared", "recovery_budget", "fusion",
            ),
            weight_update_period=2,
            reaction_factor=0.5,
            initial_temperature_cmax=5.0,
            initial_temperature_recovery=2.0,
            cooling_rate=0.9,
            stagnation_threshold=3,
            seed=3,
        )
        values.update(overrides)
        return KGALNSConfig(**values)

    def test_roulette_selection_uses_weights(self) -> None:
        selector = AdaptiveOperatorSelector(
            ("A", "B"), {"A": 9.0, "B": 1.0},
            exploration_probability=0.0,
        )
        rng = random.Random(11)
        choices = [selector.choose(rng) for _ in range(1000)]
        self.assertGreater(choices.count("A"), choices.count("B"))
        self.assertGreater(choices.count("B"), 0)

    def test_weight_update_and_unused_operator(self) -> None:
        selector = AdaptiveOperatorSelector(("A", "B"),
                                            {"A": 1.0, "B": 1.0})
        selector.record("A", feasible=True, accepted=True,
                        best_updated=True, reward=10.0)
        selector.record("A", feasible=True, accepted=True,
                        best_updated=False, reward=4.0)
        updates = selector.update_weights(0.5)
        by_operator = {row["operator"]: row for row in updates}
        self.assertAlmostEqual(by_operator["A"]["weight_after"], 4.0)
        self.assertAlmostEqual(by_operator["B"]["weight_after"], 1.0)
        self.assertEqual(by_operator["B"]["uses_in_period"], 0)

    def test_fixed_weights_do_not_update_or_boost(self) -> None:
        inst, incumbent = shared_case()
        result = run_kg_alns(
            inst,
            self.config(
                enabled_operators=("random", "critical_path"),
                adaptive_weights=False,
                max_iterations=4,
                stagnation_threshold=1,
                total_time_limit_s=3.0,
            ),
            initial_solution=incumbent,
        )
        self.assertEqual(result.weight_history, ())
        self.assertEqual(result.final_weights["random"], 1.0)
        self.assertEqual(result.final_weights["critical_path"], 1.0)
        self.assertTrue(all(not row["weight_updated"] for row in result.trace))
        self.assertTrue(all(
            "boost_underused_operators" not in row["stagnation_actions"]
            for row in result.trace
        ))

    def test_strict_lexicographic_comparison(self) -> None:
        better_cmax = RecoverySolution(
            {}, frozenset({("a", 1), ("b", 2), ("c", 3)}), {}, {},
            reported_makespan=99, reported_recovery_count=3,
        )
        lower_cost_same_cmax = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=99, reported_recovery_count=0,
        )
        worse_cmax = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=100, reported_recovery_count=0,
        )
        self.assertEqual(lexicographic_key(better_cmax), (99, 3))
        self.assertTrue(strictly_better(lower_cost_same_cmax, better_cmax))
        self.assertTrue(strictly_better(better_cmax, worse_cmax))

    def test_acceptance_probability_keeps_cmax_priority(self) -> None:
        current = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=100, reported_recovery_count=5,
        )
        candidate_zero = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=101, reported_recovery_count=0,
        )
        candidate_many = RecoverySolution(
            {}, frozenset({("x", 1)}), {}, {},
            reported_makespan=101, reported_recovery_count=1,
        )
        d1 = accept_candidate(
            candidate_zero, current, temperature_cmax=0.1,
            temperature_recovery=0.1, rng=random.Random(1),
        )
        d2 = accept_candidate(
            candidate_many, current, temperature_cmax=0.1,
            temperature_recovery=0.1, rng=random.Random(1),
        )
        self.assertAlmostEqual(d1.probability, d2.probability)
        self.assertEqual(d1.reason, "WORSE_CMAX_SA_REJECTED")

    def test_nonimproving_solution_can_be_accepted(self) -> None:
        current = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=10, reported_recovery_count=0,
        )
        worse = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=11, reported_recovery_count=0,
        )
        decision = accept_candidate(
            worse, current, temperature_cmax=1e9,
            temperature_recovery=1e9, rng=random.Random(0),
        )
        self.assertTrue(decision.accepted)
        self.assertGreater(decision.probability, 0.99)

    def test_kg_alns_improves_and_best_is_monotone(self) -> None:
        inst, incumbent = shared_case()
        result = run_kg_alns(
            inst, self.config(), initial_solution=incumbent
        )
        self.assertEqual(result.status, "COMPLETED")
        self.assertIsNotNone(result.best_solution)
        self.assertLessEqual(
            lexicographic_key(result.best_solution),
            lexicographic_key(incumbent),
        )
        previous = lexicographic_key(incumbent)
        for row in result.trace:
            current_best = (row["best_cmax_after"],
                            row["best_recovery_after"])
            self.assertLessEqual(current_best, previous)
            previous = current_best
        self.assertEqual(result.validation_issues, ())
        self.assertEqual(
            validate_recovery_solution(inst, result.best_solution), ()
        )
        self.assertLessEqual(result.best_solution.recovery_count, 1)

    def test_failed_repair_keeps_current_solution(self) -> None:
        inst, incumbent = shared_case()
        fake = NeighborhoodCandidate(
            selected_jobs=(1, 2), candidate=None,
            outcome=RecoverySolveOutcome("UNKNOWN", None, None),
        )
        with patch("j_rqs.kg_alns.generate_neighborhood_candidate",
                   return_value=fake):
            result = run_kg_alns(
                inst, self.config(max_iterations=2),
                initial_solution=incumbent,
            )
        self.assertEqual(result.current_solution, incumbent)
        self.assertEqual(result.best_solution, incumbent)
        self.assertTrue(all(not row["accepted"] for row in result.trace))

    def test_iteration_limit(self) -> None:
        inst, incumbent = shared_case()
        result = run_kg_alns(
            inst, self.config(max_iterations=1, total_time_limit_s=5.0),
            initial_solution=incumbent,
        )
        self.assertEqual(result.iterations, 1)
        self.assertEqual(result.termination_reason, "max_iterations")

    def test_time_budget_limit(self) -> None:
        inst, incumbent = shared_case()
        result = run_kg_alns(
            inst, self.config(max_iterations=100, total_time_limit_s=0.05,
                              repair_time_limit_s=0.02),
            initial_solution=incumbent,
        )
        self.assertLessEqual(result.total_time_s, 0.3)
        self.assertLessEqual(result.iterations, 100)

    def test_neighbourhood_size_limit_is_recorded(self) -> None:
        inst, incumbent = shared_case()
        result = run_kg_alns(
            inst, self.config(neighborhood_size=1, max_iterations=3),
            initial_solution=incumbent,
        )
        self.assertTrue(result.trace)
        self.assertTrue(all(row["neighborhood_size"] == 1
                            for row in result.trace))
        self.assertTrue(all(len(row["selected_jobs"]) == 1
                            for row in result.trace))

    def test_strict_local_timing_keeps_unreleased_starts(self) -> None:
        inst, incumbent = shared_case()
        generated = generate_neighborhood_candidate(
            inst,
            incumbent,
            (1,),
            RecoverySolverConfig(
                workers=1, random_seed=4, time_limit_s=2.0
            ),
            local_timing_mode="strict_local",
        )
        self.assertTrue(generated.feasible)
        self.assertIsNotNone(generated.candidate)
        for key, value in incumbent.starts.items():
            if key[0] != 1:
                self.assertEqual(generated.candidate.starts[key], value)

        result = run_kg_alns(
            inst,
            self.config(
                enabled_operators=("random",),
                neighborhood_size=1,
                max_iterations=1,
                local_timing_mode="strict_local",
            ),
            initial_solution=incumbent,
        )
        self.assertTrue(result.trace)
        self.assertEqual(
            result.trace[0]["local_timing_mode"], "strict_local"
        )

    def test_knowledge_scope_keeps_unselected_shared_qualification(self) -> None:
        inst, _ = shared_case()
        incumbent = solution(
            inst,
            {1: "RS", 2: "RS"},
            {(1, "RS", 1): 2, (2, "RS", 1): 2},
            {(1, "RS", 1): 0, (2, "RS", 1): 2},
            frozenset({("SHARED", 2)}),
        )
        generated = generate_neighborhood_candidate(
            inst,
            incumbent,
            (1,),
            RecoverySolverConfig(
                workers=1, random_seed=4, time_limit_s=2.0
            ),
            repair_scope_mode="knowledge_scoped_repair",
        )
        self.assertTrue(generated.feasible)
        self.assertFalse(generated.scope_fallback)
        self.assertIn(("SHARED", 2), generated.fixed_qualification_pairs)
        self.assertNotIn(("SHARED", 2), generated.released_qualification_pairs)
        self.assertIn(("SHARED", 2), generated.candidate.recovered)
        self.assertEqual(generated.candidate.assignment[(2, "RS", 1)], 2)
        self.assertEqual(validate_recovery_solution(inst, generated.candidate), ())

    def test_knowledge_scope_is_logged_but_global_timing_remains_free(self) -> None:
        inst, incumbent = shared_case()
        result = run_kg_alns(
            inst,
            self.config(
                enabled_operators=("random",),
                neighborhood_size=1,
                max_iterations=1,
                repair_scope_mode="knowledge_scoped_repair",
            ),
            initial_solution=incumbent,
        )
        row = result.trace[0]
        self.assertEqual(row["local_timing_mode"], "global_resequence")
        self.assertEqual(row["repair_scope_mode"], "knowledge_scoped_repair")
        self.assertIn("released_qualification_pairs", row)
        self.assertIn("fixed_qualification_pairs", row)
        self.assertIn("actual_decision_changes", row)

    def test_informative_reward_distinguishes_original_and_diversity(self) -> None:
        inst, incumbent = trivial_case()
        config = self.config(adaptive_reward_mode="informative_reward")
        reward_type, reward, same, changed = _classify_reward(
            incumbent, incumbent, incumbent,
            feasible=True, accepted=True,
            mode="informative_reward", config=config,
        )
        self.assertEqual(reward_type, "ORIGINAL_SOLUTION")
        self.assertEqual(reward, 0.0)
        self.assertTrue(same)
        self.assertFalse(changed)

        shifted = RecoverySolution(
            route_of_job=dict(incumbent.route_of_job),
            recovered=incumbent.recovered,
            assignment=dict(incumbent.assignment),
            starts={key: value + 1 for key, value in incumbent.starts.items()},
            reported_makespan=incumbent.reported_makespan,
            reported_recovery_count=incumbent.reported_recovery_count,
        )
        reward_type, reward, same, changed = _classify_reward(
            shifted, incumbent, incumbent,
            feasible=True, accepted=True,
            mode="informative_reward", config=config,
        )
        self.assertEqual(reward_type, "STRUCTURAL_DIVERSITY")
        self.assertEqual(reward, config.reward_diversity)
        self.assertFalse(same)
        self.assertTrue(changed)

    def test_informative_reward_counts_recovery_only_improvement(self) -> None:
        current = RecoverySolution(
            {}, frozenset({("A", 1), ("B", 2)}), {}, {},
            reported_makespan=10, reported_recovery_count=2,
        )
        candidate = RecoverySolution(
            {}, frozenset({("A", 1)}), {}, {},
            reported_makespan=10, reported_recovery_count=1,
        )
        better_best = RecoverySolution(
            {}, frozenset(), {}, {},
            reported_makespan=9, reported_recovery_count=0,
        )
        config = self.config(adaptive_reward_mode="informative_reward")
        reward_type, reward, _, _ = _classify_reward(
            candidate, current, better_best,
            feasible=True, accepted=True,
            mode="informative_reward", config=config,
        )
        self.assertEqual(reward_type, "RECOVERY_ONLY_IMPROVEMENT")
        self.assertEqual(reward, config.reward_recovery_only)

    def test_seed_reproducibility(self) -> None:
        inst, incumbent = shared_case()
        config = self.config(max_iterations=3, total_time_limit_s=3.0, seed=9)
        first = run_kg_alns(inst, config, initial_solution=incumbent)
        second = run_kg_alns(inst, config, initial_solution=incumbent)
        fields = (
            "operator", "selected_jobs", "accepted", "candidate_cmax",
            "candidate_recovery_count", "best_updated",
        )
        self.assertEqual(
            [tuple(row[field] for field in fields) for row in first.trace],
            [tuple(row[field] for field in fields) for row in second.trace],
        )

    def test_stagnation_trigger_and_action(self) -> None:
        inst, incumbent = trivial_case()
        result = run_kg_alns(
            inst,
            self.config(
                enabled_operators=("random",),
                neighborhood_size=1,
                max_iterations=5,
                total_time_limit_s=3.0,
                stagnation_threshold=2,
                reset_to_best_on_stagnation=True,
            ),
            initial_solution=incumbent,
        )
        self.assertTrue(any(row["stagnation_triggered"]
                            for row in result.trace))
        triggered = next(row for row in result.trace
                         if row["stagnation_triggered"])
        self.assertIn("reset_current_to_best",
                      triggered["stagnation_actions"])

    def test_partial_order_route_remains_valid(self) -> None:
        inst, incumbent = partial_case()
        result = run_kg_alns(
            inst, self.config(max_iterations=2, neighborhood_size=1),
            initial_solution=incumbent,
        )
        self.assertEqual(result.validation_issues, ())
        final_route = inst.job(1).route(
            result.best_solution.route_of_job[1]
        )
        self.assertEqual(final_route.precedence_pairs, ((1, 2), (1, 3)))

    def test_better_initial_may_remain_unchanged(self) -> None:
        inst, incumbent = trivial_case()
        result = run_kg_alns(
            inst, self.config(max_iterations=3, neighborhood_size=1),
            initial_solution=incumbent,
        )
        self.assertEqual(lexicographic_key(result.best_solution),
                         lexicographic_key(incumbent))
        self.assertEqual(result.validation_issues, ())

    def test_json_csv_trace_and_weight_export(self) -> None:
        rules = synthetic_process_rules()
        jobs = (JobDemand(
            1, (FeatureDemand("hole", "HOLE", 2),)
        ),)
        config = self.config(
            enabled_operators=("random",),
            neighborhood_size=1,
            max_iterations=2,
            total_time_limit_s=3.0,
            initial_time_limit_s=1.0,
            weight_update_period=1,
        )
        bundle = run_kg_alns_from_kg(
            rules, jobs, recovery_limit=0, config=config,
            instance_id="ALNS_EXPORT",
        )
        with tempfile.TemporaryDirectory() as folder:
            payload = write_kg_alns_outputs(folder, bundle)
            result_path = Path(folder) / "kg_alns_result.json"
            trace_path = Path(folder) / "kg_alns_trace.csv"
            weight_path = Path(folder) / "kg_alns_weights.csv"
            graph_path = Path(folder) / "knowledge_graph.json"
            self.assertTrue(result_path.exists())
            self.assertTrue(trace_path.exists())
            self.assertTrue(weight_path.exists())
            self.assertTrue(graph_path.exists())
            loaded = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["algorithm"], "KG-ALNS")
            self.assertEqual(loaded["status"], "COMPLETED")
            with trace_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), bundle.result.iterations)
            required_columns = {
                "released_decision_counts_json",
                "current_cmax_after",
                "current_recovery_after",
                "best_cmax_after",
                "best_recovery_after",
                "delta_cmax",
                "delta_recovery_count",
                "reward",
                "validation_time_s",
                "acceptance_time_s",
                "iteration_time_s",
                "weight_updated",
            }
            self.assertTrue(required_columns.issubset(rows[0]))
            released = json.loads(rows[0]["released_decision_counts_json"])
            self.assertGreaterEqual(released["jobs"], 1)
            self.assertGreaterEqual(released["route_choice_variables"], 1)
            self.assertTrue(payload["validation"]["ok"])


if __name__ == "__main__":
    unittest.main()
