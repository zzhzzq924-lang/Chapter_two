"""Complete knowledge-guided adaptive large neighbourhood search (KG-ALNS)."""

from __future__ import annotations

import json
import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from .alns_acceptance import (
    AcceptanceDecision,
    accept_candidate,
    cool_temperature,
    lexicographic_key,
    strictly_better,
)
from .alns_logging import write_json, write_trace_csv, write_weight_history_csv
from .alns_operator_selection import AdaptiveOperatorSelector
from .decision_associations import analyze_decision_associations
from .joint_actions import propose_joint_actions
from .joint_action_masks import (
    build_joint_action_mask,
    validate_joint_action_mask,
)
from .kg_joint_scoring import rank_joint_candidates
from .knowledge_neighborhoods import (
    NEIGHBORHOOD_TYPES,
    FusionWeights,
    select_neighborhood,
)
from .process_knowledge_graph import JobDemand, ProcessKnowledgeGraph, ProcessRuleSet
from .recovery_local_repair import (
    generate_neighborhood_candidate,
    released_decision_counts,
)
from .recovery_model import RecoveryInstance, RecoverySolution
from .recovery_output import build_result_payload
from .recovery_solver import (
    RecoverySolveOutcome,
    RecoverySolverConfig,
    solve_recovery_instance,
)
from .recovery_validation import validate_recovery_solution
from .route_reasoning import (
    RouteGenerationResult,
    build_recovery_instance_from_candidates,
    generate_candidate_routes,
)


@dataclass(frozen=True, slots=True)
class KGALNSConfig:
    total_time_limit_s: float = 20.0
    max_iterations: int = 50
    initial_time_limit_s: float = 1.0
    repair_time_limit_s: float = 0.75
    neighborhood_size: int | None = None
    min_neighborhood_size: int = 2
    max_neighborhood_size: int = 6
    enabled_operators: tuple[str, ...] = NEIGHBORHOOD_TYPES
    initial_operator_weights: Mapping[str, float] | None = None
    minimum_operator_weight: float = 0.05
    exploration_probability: float = 0.05
    adaptive_weights: bool = True
    weight_update_period: int = 5
    reaction_factor: float = 0.3
    reward_best: float = 10.0
    reward_improve: float = 4.0
    reward_accepted: float = 1.0
    initial_temperature_cmax: float = 10.0
    initial_temperature_recovery: float = 1.0
    cooling_rate: float = 0.97
    minimum_temperature: float = 0.05
    accept_equal: bool = True
    stagnation_threshold: int = 10
    stagnation_size_increment: int = 1
    stagnation_temperature_restart_factor: float = 1.0
    stagnation_operator_boost: float = 0.5
    reset_to_best_on_stagnation: bool = True
    fusion_weights: FusionWeights | None = None
    seed: int = 0
    local_timing_mode: str = "global_resequence"
    repair_scope_mode: str = "global_resequence"
    adaptive_reward_mode: str = "legacy"
    # Keep association analysis enabled by default for exact V0/V3
    # reproducibility. Knowledge-off runs may use schedule-only operators.
    compute_associations: bool = True
    reward_recovery_only: float = 2.0
    reward_diversity: float = 0.25
    kg_joint_route_policy: str = "alternate"
    kg_joint_selection_mode: str = "legacy"
    # Optional B2 mechanism.  It is deliberately disabled by default so the
    # B1 search path, including its random stream and repair calls, is
    # unchanged unless a caller explicitly opts in.
    diversity_control_enabled: bool = False
    diversity_repeat_limit: int = 1
    diversity_resample_attempts: int = 3
    diversity_memory_size: int = 64

    def __post_init__(self) -> None:
        if self.total_time_limit_s <= 0:
            raise ValueError("total_time_limit_s must be positive")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be >= 0")
        if self.initial_time_limit_s <= 0 or self.repair_time_limit_s <= 0:
            raise ValueError("initial/repair time limits must be positive")
        if not self.enabled_operators:
            raise ValueError("at least one operator must be enabled")
        unknown = set(self.enabled_operators) - (set(NEIGHBORHOOD_TYPES) | {"kg_joint"})
        if unknown:
            raise ValueError(f"unknown operators: {sorted(unknown)}")
        if self.weight_update_period <= 0:
            raise ValueError("weight_update_period must be positive")
        if self.local_timing_mode not in ("global_resequence", "strict_local"):
            raise ValueError(
                "local_timing_mode must be 'global_resequence' or "
                "'strict_local'"
            )
        if self.repair_scope_mode not in (
            "global_resequence", "knowledge_scoped_repair"
        ):
            raise ValueError(
                "repair_scope_mode must be 'global_resequence' or "
                "'knowledge_scoped_repair'"
            )
        if self.adaptive_reward_mode not in ("legacy", "informative_reward"):
            raise ValueError(
                "adaptive_reward_mode must be 'legacy' or "
                "'informative_reward'"
            )
        if not self.compute_associations and not set(self.enabled_operators) <= {
            "random", "critical_path", "bottleneck_machine"
        }:
            raise ValueError(
                "knowledge-off runs require schedule-only operators"
            )
        if self.reward_recovery_only < 0 or self.reward_diversity < 0:
            raise ValueError("informative rewards must be non-negative")
        if self.kg_joint_route_policy not in ("fixed", "single_route", "alternate"):
            raise ValueError(
                "kg_joint_route_policy must be 'fixed', 'single_route' or 'alternate'"
            )
        if self.kg_joint_selection_mode not in ("legacy", "value_ranked"):
            raise ValueError(
                "kg_joint_selection_mode must be 'legacy' or 'value_ranked'"
            )
        if self.diversity_repeat_limit < 1:
            raise ValueError("diversity_repeat_limit must be >= 1")
        if self.diversity_resample_attempts < 1:
            raise ValueError("diversity_resample_attempts must be >= 1")
        if self.diversity_memory_size < 1:
            raise ValueError("diversity_memory_size must be >= 1")


@dataclass(frozen=True, slots=True)
class KGALNSResult:
    status: str
    instance_id: str
    initial_solution: RecoverySolution | None
    initial_status: str
    initial_time_s: float
    initial_proven_optimal: bool
    best_solution: RecoverySolution | None
    current_solution: RecoverySolution | None
    best_proven_optimal: bool
    best_recovery_count_optimal: bool
    iterations: int
    trace: tuple[dict, ...]
    weight_history: tuple[dict, ...]
    operator_stats: dict
    final_weights: dict
    total_time_s: float
    termination_reason: str
    validation_issues: tuple[str, ...] = ()

    def to_payload(self, instance: RecoveryInstance) -> dict:
        best = self.best_solution
        if best is not None:
            fake_outcome = RecoverySolveOutcome(
                status="KG_ALNS_BEST",
                makespan=best.reported_makespan,
                recovery_count=best.reported_recovery_count,
                solution=best,
                violations=validate_recovery_solution(instance, best),
                makespan_optimal=self.best_proven_optimal,
                recovery_count_optimal=self.best_recovery_count_optimal,
            )
            final_schedule = build_result_payload(instance, fake_outcome)
        else:
            final_schedule = None
        return {
            "algorithm": "KG-ALNS",
            "status": self.status,
            "instance_id": self.instance_id,
            "initial": {
                "status": self.initial_status,
                "time_s": round(self.initial_time_s, 6),
                "makespan": (
                    self.initial_solution.reported_makespan
                    if self.initial_solution else None
                ),
                "recovery_count": (
                    self.initial_solution.reported_recovery_count
                    if self.initial_solution else None
                ),
                "proven_optimal": self.initial_proven_optimal,
            },
            "best": {
                "makespan": best.reported_makespan if best else None,
                "recovery_count": (
                    best.reported_recovery_count if best else None
                ),
                "proven_optimal": self.best_proven_optimal,
                "recovery_count_optimal": self.best_recovery_count_optimal,
                "routes": (
                    {str(k): v for k, v in sorted(best.route_of_job.items())}
                    if best else {}
                ),
                "recovered": (
                    [list(pair) for pair in sorted(best.recovered)]
                    if best else []
                ),
            },
            "iterations": self.iterations,
            "total_time_s": round(self.total_time_s, 6),
            "termination_reason": self.termination_reason,
            "operator_stats": self.operator_stats,
            "final_weights": self.final_weights,
            "weight_history": list(self.weight_history),
            "trace": list(self.trace),
            "validation": {
                "ok": not self.validation_issues,
                "issues": list(self.validation_issues),
            },
            "final_schedule": final_schedule,
        }


@dataclass(frozen=True, slots=True)
class KGFromGraphResult:
    result: KGALNSResult
    instance: RecoveryInstance
    graph: ProcessKnowledgeGraph
    route_results: Mapping[int, RouteGenerationResult]
    jobs: tuple[JobDemand, ...]


def _initial_solution(
    instance: RecoveryInstance,
    config: KGALNSConfig,
    initial_solution: RecoverySolution | None,
) -> tuple[RecoverySolution | None, str, float, bool]:
    started = time.perf_counter()
    if initial_solution is not None:
        issues = validate_recovery_solution(instance, initial_solution)
        if issues:
            raise ValueError("external initial solution failed validation")
        return (
            initial_solution,
            "EXTERNAL_VALID",
            time.perf_counter() - started,
            False,
        )
    outcome = solve_recovery_instance(
        instance,
        RecoverySolverConfig(
            workers=1,
            random_seed=config.seed,
            time_limit_s=min(
                config.initial_time_limit_s,
                config.total_time_limit_s,
            ),
        ),
    )
    elapsed = time.perf_counter() - started
    if outcome.solution is None:
        return None, outcome.status, elapsed, False
    issues = validate_recovery_solution(instance, outcome.solution)
    if issues:
        return None, "INITIAL_VALIDATION_FAILED", elapsed, False
    return (
        outcome.solution,
        outcome.status,
        elapsed,
        outcome.status == "OPTIMAL",
    )


def _adaptive_size(
    instance: RecoveryInstance, config: KGALNSConfig, boost: int
) -> int:
    if config.neighborhood_size is not None:
        base = int(config.neighborhood_size)
    else:
        base = max(
            config.min_neighborhood_size,
            min(config.max_neighborhood_size,
                int(math.ceil(instance.num_jobs / 3))),
        )
    return max(
        1,
        min(instance.num_jobs, base + max(0, int(boost))),
    )


def _solution_signature(solution: RecoverySolution) -> tuple:
    """Canonical structural signature independent of mapping insertion order."""
    return (
        tuple(sorted(solution.route_of_job.items())),
        tuple(sorted(solution.recovered)),
        tuple(sorted(solution.assignment.items())),
        tuple(sorted(solution.starts.items())),
    )


def solution_structure_signature(solution: RecoverySolution) -> str:
    """Stable digest covering route, machine, qualification and start state."""
    payload = {
        "routes": [[int(job_id), str(route_id)] for job_id, route_id in
                   sorted(solution.route_of_job.items())],
        "assignment": [[list(key), int(machine_id)] for key, machine_id in
                       sorted(solution.assignment.items())],
        "recovered": [[str(category_id), int(machine_id)] for category_id, machine_id
                      in sorted(solution.recovered)],
        "starts": [[list(key), int(start)] for key, start in
                   sorted(solution.starts.items())],
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


_DIVERSITY_KNOWLEDGE_OPERATORS = frozenset({
    "critical_path", "bottleneck_machine", "qualification_shared",
    "recovery_budget", "fusion",
})


def _diversify_selection(
    operator: str,
    instance: RecoveryInstance,
    solution: RecoverySolution,
    associations,
    size: int,
    rng: random.Random,
    weights: FusionWeights | None,
    original: tuple[int, ...],
    attempts: int,
) -> tuple[tuple[int, ...], tuple[str, ...], str, int]:
    """Try bounded selection alternatives; no repair solver is called here."""
    for _ in range(attempts):
        candidate = select_neighborhood(
            operator, instance, solution, associations,
            size=size, seed=rng.randrange(2**31), weights=weights,
        )
        selected = tuple(candidate.selected_jobs)
        if selected != original:
            return selected, tuple(candidate.reasons), "same_operator", attempts

    # Deterministic knowledge rankings can remain unchanged for a fixed state.
    # Only after the repeated/ineffective condition is met do we use the
    # existing random sampler as a bounded fallback.
    candidate = select_neighborhood(
        "random", instance, solution, associations,
        size=size, seed=rng.randrange(2**31), weights=weights,
    )
    selected = tuple(candidate.selected_jobs)
    if selected != original:
        return selected, tuple(candidate.reasons), "random_fallback", attempts
    return original, tuple(), "no_alternative", attempts


def _classify_reward(
    candidate: RecoverySolution | None,
    current_before: RecoverySolution,
    best_before: RecoverySolution,
    *,
    feasible: bool,
    accepted: bool,
    mode: str,
    config: KGALNSConfig,
) -> tuple[str, float, bool, bool]:
    """Return (type, reward, same_as_current, structure_changed).

    Acceptance remains entirely controlled by simulated annealing.  This
    helper only assigns an adaptive-selection signal, and informative mode
    deliberately gives no positive reward to an exact incumbent or to a
    worse accepted solution.
    """
    if not feasible or candidate is None:
        return "NO_FEASIBLE_OR_FAILED", 0.0, False, False
    same_structure = _solution_signature(candidate) == _solution_signature(
        current_before
    )
    structure_changed = not same_structure
    candidate_key = lexicographic_key(candidate)
    current_key = lexicographic_key(current_before)
    best_key = lexicographic_key(best_before)
    same_objective = candidate_key == current_key
    recovery_only = (
        candidate_key[0] == current_key[0]
        and candidate_key[1] < current_key[1]
    )
    if candidate_key < best_key:
        reward_type = (
            "BEST_RECOVERY_ONLY_IMPROVEMENT"
            if recovery_only else "BEST_UPDATE"
        )
        reward = config.reward_best
    elif candidate_key < current_key:
        if recovery_only:
            reward_type = "RECOVERY_ONLY_IMPROVEMENT"
            reward = config.reward_recovery_only
        else:
            reward_type = "CURRENT_IMPROVEMENT"
            reward = config.reward_improve
    elif same_objective and structure_changed:
        reward_type = "STRUCTURAL_DIVERSITY"
        reward = config.reward_diversity if accepted else 0.0
    elif same_structure:
        reward_type = "ORIGINAL_SOLUTION"
        reward = 0.0
    else:
        reward_type = (
            "NONIMPROVING_ACCEPTED" if accepted else "NONIMPROVING_REJECTED"
        )
        reward = 0.0

    if mode == "legacy":
        # Preserve V0 exactly, including the historical reward for any
        # accepted equal solution.  The diagnostic type is still retained.
        if candidate_key < best_key:
            reward = config.reward_best
        elif candidate_key < current_key:
            reward = config.reward_improve
        elif accepted:
            reward = config.reward_accepted
        else:
            reward = 0.0
    return reward_type, float(reward), same_structure, structure_changed


def _joint_action_sort_key(action: Mapping) -> tuple:
    q_out = action.get("q_out_key")
    return (
        tuple(action["q_in_key"]),
        (0,) if q_out is None else (1, *tuple(q_out)),
        tuple(action["related_jobs"]),
    )


def _mask_candidate_violations(mask: Mapping, solution: RecoverySolution) -> tuple[str, ...]:
    """Check an extracted candidate against every explicit mask domain."""
    violations = []
    groups = (
        "fixed_y", "released_y", "fixed_other_x", "allowed_x",
        "fixed_other_q", "released_q",
    )
    for group in groups:
        for row in mask.get(group, []):
            key = tuple(row["model_key"])
            kind = row["variable_type"]
            if kind == "y":
                value = int(solution.route_of_job.get(key[0]) == key[1])
            elif kind == "q":
                value = int(key in solution.recovered)
            else:
                value = int(solution.assignment.get(key[:3]) == key[3])
            allowed = (
                [row["fixed_value"]]
                if group.startswith("fixed") else row["allowed_values"]
            )
            if value not in allowed:
                violations.append(f"{group}:{key}={value} not in {allowed}")
    return tuple(violations)


def _requested_joint_mode(policy: str, attempt: int) -> str:
    if policy == "fixed":
        return "A"
    if policy == "single_route":
        return "B"
    return "A" if attempt % 2 == 0 else "B"


def _is_joint_exploration(attempt: int) -> bool:
    """Use two balanced legacy probes in every deterministic 20-call block."""
    return attempt % 20 in (0, 11)


def _select_joint_action_mask(
    graph: ProcessKnowledgeGraph,
    instance: RecoveryInstance,
    current: RecoverySolution,
    actions: list[dict],
    *,
    attempt: int,
    requested_mode: str,
    selection_mode: str = "legacy",
    associations=None,
    selection_metadata: dict | None = None,
) -> tuple[dict | None, dict | None, tuple[int, str] | None, str]:
    """Return the first supported mask, optionally using value-ranked proposals."""
    metadata = selection_metadata if selection_metadata is not None else {}
    metadata.update({
        "selection_mode": selection_mode,
        "candidate_count": 0,
        "score_time_s": 0.0,
        "selected_action_score": None,
        "selected_action_rank": None,
        "legacy_selected_action_rank": None,
        "score_components": None,
        "score_machine_domains": None,
        "indicator_scope": None,
        "selection_strategy": "legacy",
    })
    if not actions:
        return None, None, None, "NO_JOINT_ACTION"
    ordered = sorted(actions, key=_joint_action_sort_key)
    start = attempt % len(ordered)
    rotated = ordered[start:] + ordered[:start]
    candidates = []
    if requested_mode == "A":
        candidates = [(action, None) for action in rotated]
    else:
        for action in rotated:
            alternatives = []
            for raw_job, routes in action["alternative_routes"].items():
                job_id = int(raw_job)
                alternatives.extend(
                    (job_id, route["route_id"]) for route in routes
                )
            candidates.extend((action, route_change) for route_change in sorted(alternatives))
    metadata["candidate_count"] = len(candidates)
    use_ranked = selection_mode == "value_ranked" and not _is_joint_exploration(attempt)
    if selection_mode == "value_ranked":
        metadata["selection_strategy"] = (
            "value_ranked" if use_ranked else "legacy_exploration"
        )
    ranked = []
    if use_ranked:
        import time as _time
        started = _time.perf_counter()
        ranked = rank_joint_candidates(
            graph, instance, current, candidates, associations=associations
        )
        metadata["score_time_s"] = _time.perf_counter() - started
    else:
        ranked = [
            {"action": action, "route_change": list(route_change) if route_change else None,
             "legacy_rank": index + 1, "rank": index + 1, "score": None,
             "raw": None, "normalized": None}
            for index, (action, route_change) in enumerate(candidates)
        ]
    saw_route_candidate = False
    for item in ranked:
        action = item["action"]
        route_change = tuple(item["route_change"]) if item.get("route_change") else None
        if requested_mode == "A":
            mask = build_joint_action_mask(graph, instance, current, action)
            validate_joint_action_mask(instance, current, mask)
            metadata.update({
                "selected_action_score": item.get("score"),
                "selected_action_rank": item.get("rank"),
                "legacy_selected_action_rank": item.get("legacy_rank"),
                "score_components": item.get("raw"),
                "score_machine_domains": item.get("score_route_machine_domains"),
                "indicator_scope": item.get("indicator_scope"),
            })
            return action, mask, None, "MASK_READY"
        saw_route_candidate = True
        try:
            mask = build_joint_action_mask(
                graph, instance, current, action,
                route_change=route_change,
            )
        except ValueError as error:
            if str(error).startswith(("NO_ROUTE_CANDIDATE", "UNSUPPORTED_ROUTE")):
                continue
            raise
        validate_joint_action_mask(instance, current, mask)
        metadata.update({
            "selected_action_score": item.get("score"),
            "selected_action_rank": item.get("rank"),
            "legacy_selected_action_rank": item.get("legacy_rank"),
            "score_components": item.get("raw"),
            "score_machine_domains": item.get("score_route_machine_domains"),
            "indicator_scope": item.get("indicator_scope"),
        })
        return action, mask, route_change, "MASK_READY"
    return (
        None, None, None,
        "NO_SUPPORTED_ACTION" if saw_route_candidate else "NO_ROUTE_CANDIDATE",
    )


def run_kg_alns(
    instance: RecoveryInstance,
    config: KGALNSConfig | None = None,
    *,
    initial_solution: RecoverySolution | None = None,
    graph: ProcessKnowledgeGraph | None = None,
) -> KGALNSResult:
    config = config or KGALNSConfig()
    if "kg_joint" in config.enabled_operators:
        if graph is None:
            raise ValueError("kg_joint requires a ProcessKnowledgeGraph")
        if graph.metadata.get("instance_id") != instance.instance_id:
            raise ValueError("kg_joint graph instance_id mismatch")
    total_started = time.perf_counter()
    initial, initial_status, initial_time, initial_optimal = _initial_solution(
        instance, config, initial_solution
    )
    if initial is None:
        status = "INFEASIBLE" if initial_status == "INFEASIBLE" else "NO_INITIAL"
        return KGALNSResult(
            status=status, instance_id=instance.instance_id,
            initial_solution=None, initial_status=initial_status,
            initial_time_s=initial_time, initial_proven_optimal=False,
            best_solution=None, current_solution=None,
            best_proven_optimal=False, best_recovery_count_optimal=False,
            iterations=0, trace=(), weight_history=(), operator_stats={},
            final_weights={}, total_time_s=time.perf_counter() - total_started,
            termination_reason="no feasible initial solution",
        )

    current = initial
    best = initial
    best_proven_optimal = initial_optimal
    best_count_optimal = initial_optimal
    rng = random.Random(config.seed)
    selector = AdaptiveOperatorSelector(
        config.enabled_operators,
        config.initial_operator_weights,
        minimum_weight=config.minimum_operator_weight,
        exploration_probability=config.exploration_probability,
    )
    temperature_cmax = config.initial_temperature_cmax
    temperature_recovery = config.initial_temperature_recovery
    stagnation = 0
    size_boost = 0
    trace: list[dict] = []
    weight_history: list[dict] = []
    termination = "max_iterations"
    iteration = 0
    kg_joint_attempts = 0
    # B2 memory is keyed by the complete current structural state and the
    # selected ordinary-job set.  Entries are added only after an exact
    # incumbent return, so a merely repeated selection is not penalized.
    diversity_history: dict[tuple[str, tuple[int, ...]], int] = {}
    diversity_history_order: list[tuple[str, tuple[int, ...]]] = []
    diversity_trigger_counts: dict[tuple[str, tuple[int, ...]], int] = {}
    diversity_total_triggers = 0

    while iteration < config.max_iterations:
        elapsed = time.perf_counter() - total_started
        remaining = config.total_time_limit_s - elapsed
        if remaining <= 0.01:
            termination = "time_limit"
            break
        iteration += 1
        iter_started = time.perf_counter()
        association_started = time.perf_counter()
        associations = (
            analyze_decision_associations(instance, current, graph)
            if config.compute_associations else None
        )
        association_time = time.perf_counter() - association_started

        size = _adaptive_size(instance, config, size_boost)
        selection_probabilities_before = selector.probabilities()
        operator = selector.choose(rng)
        operator_weight = selector.weights[operator]
        operator_selection_probability = selection_probabilities_before.get(
            operator, 0.0
        )
        selection_started = time.perf_counter()
        selection_state_signature = solution_structure_signature(current)
        generated = None
        mask = None
        mask_audit: dict = {}
        selected_jobs: tuple[int, ...] = ()
        selection_reasons: list[str] = []
        kg_action_count = None
        kg_action_status = None
        kg_action_q_in = None
        kg_action_q_out = None
        kg_requested_mode = None
        kg_actual_mode = None
        kg_route_change = None
        kg_related_jobs = None
        kg_released_y = None
        kg_released_x = None
        kg_released_q = None
        kg_mask_valid = None
        kg_mask_audit_status = None
        kg_action_generation_time = 0.0
        kg_mask_generation_time = 0.0
        diversity_triggered = False
        diversity_original_jobs: tuple[int, ...] = ()
        diversity_resampled_jobs: tuple[int, ...] = ()
        diversity_reselection_strategy = "disabled"
        diversity_resample_attempts = 0
        diversity_history_key_seen = False
        repair_time = 0.0
        kg_selection_metadata = {
            "selection_mode": config.kg_joint_selection_mode,
            "candidate_count": 0,
            "score_time_s": 0.0,
            "selected_action_score": None,
            "selected_action_rank": None,
            "legacy_selected_action_rank": None,
            "score_components": None,
            "score_machine_domains": None,
            "indicator_scope": None,
            "selection_strategy": "legacy",
        }

        if operator == "kg_joint":
            attempt = kg_joint_attempts
            kg_joint_attempts += 1
            kg_requested_mode = _requested_joint_mode(
                config.kg_joint_route_policy, attempt
            )
            action_started = time.perf_counter()
            actions = propose_joint_actions(graph, instance, current)
            kg_action_generation_time = time.perf_counter() - action_started
            kg_action_count = len(actions)
            mask_started = time.perf_counter()
            action, mask, route_change, kg_action_status = (
                _select_joint_action_mask(
                    graph, instance, current, actions,
                    attempt=attempt, requested_mode=kg_requested_mode,
                    selection_mode=config.kg_joint_selection_mode,
                    associations=associations,
                    selection_metadata=kg_selection_metadata,
                )
            )
            kg_mask_generation_time = time.perf_counter() - mask_started
            if action is not None:
                selected_jobs = tuple(action["related_jobs"])
                kg_related_jobs = list(selected_jobs)
                kg_action_q_in = action["q_in"]
                kg_action_q_out = action["q_out"]
                kg_actual_mode = "B" if route_change is not None else "A"
                kg_route_change = (
                    list(route_change) if route_change is not None else None
                )
                counts = mask["static_validation"]["counts"]
                kg_released_y = counts["released_y"]
                kg_released_x = counts["allowed_x"]
                kg_released_q = counts["released_q"]
                kg_mask_valid = mask["static_validation"]["valid"]
                selection_reasons = [
                    f"dynamic joint action {kg_action_q_in} / {kg_action_q_out}"
                ]
                remaining = config.total_time_limit_s - (
                    time.perf_counter() - total_started
                )
                if remaining <= 0.01:
                    kg_action_status = "TIME_LIMIT_BEFORE_REPAIR"
                else:
                    generated = generate_neighborhood_candidate(
                        instance, current, selected_jobs,
                        RecoverySolverConfig(
                            workers=1, random_seed=rng.randrange(2**31),
                            time_limit_s=min(
                                config.repair_time_limit_s, remaining
                            ),
                        ),
                        local_timing_mode="global_resequence",
                        repair_scope_mode="knowledge_scoped_repair",
                        mask=mask,
                        mask_audit=mask_audit,
                    )
                    repair_time = generated.outcome.wall_time_s
                    kg_mask_audit_status = mask_audit.get("status")
        else:
            selection = select_neighborhood(
                operator, instance, current, associations,
                size=size, seed=rng.randrange(2**31),
                weights=config.fusion_weights,
            )
            if not selection.selected_jobs:
                termination = "empty_neighbourhood"
                break
            selected_jobs = tuple(selection.selected_jobs)
            selection_reasons = list(selection.reasons)
            diversity_original_jobs = selected_jobs
            diversity_key = (selection_state_signature, selected_jobs)
            diversity_history_key_seen = diversity_key in diversity_history
            if (
                config.diversity_control_enabled
                and operator in _DIVERSITY_KNOWLEDGE_OPERATORS
                and diversity_history_key_seen
                and diversity_trigger_counts.get(diversity_key, 0)
                < config.diversity_repeat_limit
            ):
                diversity_trigger_counts[diversity_key] = (
                    diversity_trigger_counts.get(diversity_key, 0) + 1
                )
                diversity_total_triggers += 1
                (
                    selected_jobs,
                    reselection_reasons,
                    diversity_reselection_strategy,
                    diversity_resample_attempts,
                ) = _diversify_selection(
                    operator, instance, current, associations, size,
                    rng, config.fusion_weights, selected_jobs,
                    config.diversity_resample_attempts,
                )
                diversity_resampled_jobs = selected_jobs
                if selected_jobs != diversity_original_jobs:
                    selection_reasons = list(reselection_reasons)
                else:
                    diversity_reselection_strategy = "no_alternative"
                diversity_triggered = True
            remaining = config.total_time_limit_s - (
                time.perf_counter() - total_started
            )
            if remaining <= 0.01:
                termination = "time_limit"
                break
            generated = generate_neighborhood_candidate(
                instance, current, selected_jobs,
                RecoverySolverConfig(
                    workers=1, random_seed=rng.randrange(2**31),
                    time_limit_s=min(config.repair_time_limit_s, remaining),
                ),
                local_timing_mode=config.local_timing_mode,
                repair_scope_mode=config.repair_scope_mode,
            )
            repair_time = generated.outcome.wall_time_s
        selection_time = time.perf_counter() - selection_started
        candidate = generated.candidate if generated is not None else None
        validation_started = time.perf_counter()
        candidate_issues = list(
            validate_recovery_solution(instance, candidate)
            if candidate is not None else ()
        )
        mask_issues = (
            _mask_candidate_violations(mask, candidate)
            if mask is not None and candidate is not None else ()
        )
        validation_errors = list(
            generated.validation_issues if generated is not None else ()
        )
        validation_errors.extend(
            f"{issue.code}: {issue.detail}" for issue in candidate_issues
        )
        validation_errors.extend(mask_issues)
        validation_time = time.perf_counter() - validation_started
        feasible = (
            candidate is not None and not candidate_issues and not mask_issues
            and generated is not None and generated.pinned_decisions_ok
        )
        if operator == "kg_joint":
            if generated is None:
                pass
            elif candidate is None:
                kg_action_status = "NO_FEASIBLE_CANDIDATE"
            elif not feasible:
                kg_action_status = "VALIDATION_FAILED"
            else:
                kg_action_status = "CANDIDATE_VALID"
        acceptance_started = time.perf_counter()
        if feasible:
            decision = accept_candidate(
                candidate, current,
                temperature_cmax=temperature_cmax,
                temperature_recovery=temperature_recovery,
                rng=rng,
                accept_equal=config.accept_equal,
            )
        else:
            decision = AcceptanceDecision(
                accepted=False, probability=0.0,
                reason="NO_FEASIBLE_CANDIDATE", delta_cmax=0,
                delta_recovery_count=0,
                temperature_cmax=temperature_cmax,
                temperature_recovery=temperature_recovery,
            )
        acceptance_time = time.perf_counter() - acceptance_started

        current_before = current
        best_before = best
        best_updated = False
        if feasible and strictly_better(candidate, best):
            best = candidate
            best_proven_optimal = False
            best_count_optimal = False
            best_updated = True
        if feasible and decision.accepted:
            current = candidate

        reward_type, informative_reward, candidate_same_as_current, structure_changed = (
            _classify_reward(
                candidate,
                current_before,
                best_before,
                feasible=feasible,
                accepted=decision.accepted,
                mode=config.adaptive_reward_mode,
                config=config,
            )
        )
        reward = informative_reward
        if (
            config.diversity_control_enabled
            and operator in _DIVERSITY_KNOWLEDGE_OPERATORS
            and feasible
            and candidate_same_as_current
        ):
            ineffective_key = (selection_state_signature, tuple(selected_jobs))
            if ineffective_key not in diversity_history:
                diversity_history[ineffective_key] = 1
                diversity_history_order.append(ineffective_key)
                while len(diversity_history_order) > config.diversity_memory_size:
                    expired = diversity_history_order.pop(0)
                    diversity_history.pop(expired, None)
            else:
                diversity_history[ineffective_key] += 1
        selector.record(
            operator, feasible=feasible, accepted=decision.accepted,
            best_updated=best_updated, reward=reward, reward_type=reward_type,
        )

        stagnation_triggered = False
        stagnation_actions: list[str] = []
        if best_updated:
            stagnation = 0
        else:
            stagnation += 1
            if stagnation >= config.stagnation_threshold:
                stagnation_triggered = True
                if config.reset_to_best_on_stagnation:
                    current = best
                    stagnation_actions.append("reset_current_to_best")
                temperature_cmax = max(
                    config.minimum_temperature,
                    config.initial_temperature_cmax
                    * config.stagnation_temperature_restart_factor,
                )
                temperature_recovery = max(
                    config.minimum_temperature,
                    config.initial_temperature_recovery
                    * config.stagnation_temperature_restart_factor,
                )
                stagnation_actions.append("temperature_restart")
                if size_boost + config.stagnation_size_increment <= (
                        config.max_neighborhood_size
                        - config.min_neighborhood_size):
                    size_boost += config.stagnation_size_increment
                    stagnation_actions.append("increase_neighbourhood_size")
                if config.adaptive_weights:
                    changed = selector.boost_underused(
                        config.stagnation_operator_boost
                    )
                    if changed:
                        stagnation_actions.append("boost_underused_operators")
                stagnation = 0

        weight_updates = ()
        if (config.adaptive_weights
                and iteration % config.weight_update_period == 0):
            weights_before = dict(selector.weights)
            weight_updates = selector.update_weights(
                config.reaction_factor,
                minimum_weight=config.minimum_operator_weight,
            )
            weight_history.append({
                "iteration": iteration,
                "selection_probabilities_before": {
                    key: round(value, 6)
                    for key, value in selection_probabilities_before.items()
                },
                "weights_before": {
                    key: round(value, 6)
                    for key, value in weights_before.items()
                },
                "updates": list(weight_updates),
                "weights_after": {
                    key: round(value, 6)
                    for key, value in selector.weights.items()
                },
                "selection_probabilities_after": selector.probabilities(),
            })

        temperature_cmax = cool_temperature(
            temperature_cmax, config.cooling_rate,
            config.minimum_temperature,
        )
        temperature_recovery = cool_temperature(
            temperature_recovery, config.cooling_rate,
            config.minimum_temperature,
        )
        cumulative = time.perf_counter() - total_started
        trace_entry = {
            "iteration": iteration,
            "operator": operator,
            "operator_weight": round(operator_weight, 6),
            "operator_selection_probability": round(
                operator_selection_probability, 6
            ),
            "operator_selection_probabilities": {
                key: round(value, 6)
                for key, value in selection_probabilities_before.items()
            },
            "adaptive_weights": config.adaptive_weights,
            "temperature_cmax": round(decision.temperature_cmax, 6),
            "temperature_recovery": round(
                decision.temperature_recovery, 6
            ),
            "neighborhood_size": size,
            "local_timing_mode": (
                "global_resequence" if operator == "kg_joint"
                else config.local_timing_mode
            ),
            "repair_scope_mode": (
                generated.repair_scope_mode if generated is not None
                else ("knowledge_scoped_repair" if operator == "kg_joint"
                      else config.repair_scope_mode)
            ),
            "knowledge_analysis_enabled": config.compute_associations,
            "selection_reasons": selection_reasons,
            "scope_fallback": (
                generated.scope_fallback if generated is not None else False
            ),
            "scope_fallback_reason": (
                generated.scope_fallback_reason if generated is not None else ""
            ),
            "selected_jobs": list(selected_jobs),
            "released_decision_counts": (
                {
                    "jobs": len(selected_jobs),
                    "route_choice_variables": kg_released_y or 0,
                    "assignment_variables": kg_released_x or 0,
                    "released_qualification_variables": kg_released_q or 0,
                }
                if operator == "kg_joint" else
                released_decision_counts(
                    instance,
                    selected_jobs,
                    generated.released_qualification_pairs
                    if generated is not None
                    and generated.repair_scope_mode == "knowledge_scoped_repair"
                    and not generated.scope_fallback else None,
                )
            ),
            "released_qualification_pairs": [
                list(pair) for pair in (
                    generated.released_qualification_pairs
                    if generated is not None else ()
                )
            ],
            "fixed_qualification_pairs": [
                list(pair) for pair in (
                    generated.fixed_qualification_pairs
                    if generated is not None else ()
                )
            ],
            "actual_decision_changes": dict(
                generated.actual_decision_changes or {}
                if generated is not None else {}
            ),
            "current_cmax_before": current_before.reported_makespan,
            "current_recovery_before": (
                current_before.reported_recovery_count
            ),
            "best_cmax_before": best_before.reported_makespan,
            "best_recovery_before": best_before.reported_recovery_count,
            "repair_status": (
                generated.outcome.status if generated is not None
                else kg_action_status
            ),
            "candidate_cmax": (
                candidate.reported_makespan if candidate else None
            ),
            "candidate_recovery_count": (
                candidate.reported_recovery_count if candidate else None
            ),
            "candidate_feasible": feasible,
            "accepted": decision.accepted,
            "acceptance_probability": round(decision.probability, 6),
            "acceptance_reason": decision.reason,
            "delta_cmax": decision.delta_cmax,
            "delta_recovery_count": decision.delta_recovery_count,
            "best_updated": best_updated,
            "current_cmax_after": current.reported_makespan,
            "current_recovery_after": current.reported_recovery_count,
            "best_cmax_after": best.reported_makespan,
            "best_recovery_after": best.reported_recovery_count,
            "reward": reward,
            "reward_type": reward_type,
            "candidate_same_as_current": candidate_same_as_current,
            "structure_changed": structure_changed,
            "association_time_s": round(association_time, 6),
            "selection_time_s": round(selection_time, 6),
            "repair_time_s": round(repair_time, 6),
            "validation_time_s": round(validation_time, 6),
            "acceptance_time_s": round(acceptance_time, 6),
            "iteration_time_s": round(time.perf_counter() - iter_started, 6),
            "cumulative_time_s": round(cumulative, 6),
            "weight_updated": bool(weight_updates),
            "stagnation_triggered": stagnation_triggered,
            "stagnation_actions": stagnation_actions,
            "diversity_control_enabled": config.diversity_control_enabled,
            "diversity_triggered": diversity_triggered,
            "diversity_original_jobs": list(diversity_original_jobs),
            "diversity_resampled_jobs": list(diversity_resampled_jobs),
            "diversity_reselection_strategy": diversity_reselection_strategy,
            "diversity_resample_attempts": diversity_resample_attempts,
            "diversity_history_key_seen": diversity_history_key_seen,
            "diversity_state_signature": selection_state_signature,
        }
        if operator == "kg_joint":
            trace_entry.update({
                "kg_action_count": kg_action_count,
                "kg_action_status": kg_action_status,
                "kg_action_q_in": kg_action_q_in,
                "kg_action_q_out": kg_action_q_out,
                "kg_requested_mode": kg_requested_mode,
                "kg_actual_mode": kg_actual_mode,
                "kg_route_change": kg_route_change,
                "kg_related_jobs": kg_related_jobs,
                "kg_released_y": kg_released_y,
                "kg_released_x": kg_released_x,
                "kg_released_q": kg_released_q,
                "kg_mask_valid": kg_mask_valid,
                "kg_mask_audit_status": kg_mask_audit_status,
                "kg_validation_errors": validation_errors,
                "kg_action_generation_time_s": round(
                    kg_action_generation_time, 6
                ),
                "kg_mask_generation_time_s": round(
                    kg_mask_generation_time, 6
                ),
                "selection_mode": kg_selection_metadata["selection_mode"],
                "selected_action_score": kg_selection_metadata["selected_action_score"],
                "selected_action_rank": kg_selection_metadata["selected_action_rank"],
                "legacy_selected_action_rank": kg_selection_metadata["legacy_selected_action_rank"],
                "score_components": kg_selection_metadata["score_components"],
                "score_machine_domains": kg_selection_metadata["score_machine_domains"],
                "indicator_scope": kg_selection_metadata["indicator_scope"],
                "selection_strategy": kg_selection_metadata["selection_strategy"],
                "score_time_s": round(kg_selection_metadata["score_time_s"], 6),
                "candidate_count": kg_selection_metadata["candidate_count"],
                "requested_route_change": bool(kg_route_change),
                "actual_route_change": bool(
                    (generated.actual_decision_changes or {}).get("route_changes", 0)
                    if generated is not None else False
                ),
                "kg_joint_iteration_time_s": round(
                    time.perf_counter() - iter_started, 6
                ),
            })
        trace.append(trace_entry)
        if cumulative >= config.total_time_limit_s:
            termination = "time_limit"
            break

    total_time = time.perf_counter() - total_started
    best_issues = validate_recovery_solution(instance, best)
    return KGALNSResult(
        status="COMPLETED",
        instance_id=instance.instance_id,
        initial_solution=initial,
        initial_status=initial_status,
        initial_time_s=initial_time,
        initial_proven_optimal=initial_optimal,
        best_solution=best,
        current_solution=current,
        best_proven_optimal=best_proven_optimal,
        best_recovery_count_optimal=best_count_optimal,
        iterations=iteration,
        trace=tuple(trace),
        weight_history=tuple(weight_history),
        operator_stats=selector.snapshot(),
        final_weights={
            key: round(value, 6)
            for key, value in selector.weights.items()
        },
        total_time_s=total_time,
        termination_reason=termination,
        validation_issues=tuple(
            f"{issue.code}: {issue.detail}" for issue in best_issues
        ),
    )


def run_kg_alns_from_kg(
    rules: ProcessRuleSet,
    jobs: tuple[JobDemand, ...],
    recovery_limit: int,
    config: KGALNSConfig,
    *,
    graph: ProcessKnowledgeGraph | None = None,
    instance_id: str = "KG_ALNS_INSTANCE",
) -> KGFromGraphResult:
    graph = graph or ProcessKnowledgeGraph.build(rules, jobs)
    route_results = {
        job.job_id: generate_candidate_routes(graph, rules, job)
        for job in jobs
    }
    if any(not result.candidates for result in route_results.values()):
        raise ValueError("knowledge graph produced no route for at least one job")
    instance = build_recovery_instance_from_candidates(
        rules, route_results, recovery_limit, instance_id
    )
    result = run_kg_alns(instance, config, graph=graph)
    return KGFromGraphResult(
        result=result, instance=instance, graph=graph,
        route_results=route_results, jobs=jobs,
    )


def write_kg_alns_outputs(
    folder: str | Path,
    bundle: KGFromGraphResult,
) -> dict:
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    payload = bundle.result.to_payload(bundle.instance)
    candidate_payload = {
        str(job_id): {
            "candidate_count": len(route_result.candidates),
            "candidates": [
                {
                    "route_id": f"J{job_id}_R{index:02d}",
                    "operations": [
                        {
                            "feature_id": operation.feature_id,
                            "method_id": operation.method_id,
                            "category_id": operation.category_id,
                            "candidate_machines": [
                                {
                                    "machine_id": machine.machine_id,
                                    "processing_time": machine.processing_time,
                                    "a": machine.currently_qualified,
                                    "h": machine.recoverable,
                                }
                                for machine in operation.machines
                            ],
                        }
                        for operation in candidate.operations
                    ],
                    "precedences": [
                        [list(before), list(after)]
                        for before, after in candidate.precedences
                    ],
                }
                for index, candidate in enumerate(
                    route_result.candidates, start=1
                )
            ],
            "excluded": list(route_result.excluded),
        }
        for job_id, route_result in bundle.route_results.items()
    }
    payload["input_requirements"] = [
        {
            "job_id": job.job_id,
            "features": [
                {
                    "feature_id": feature.feature_id,
                    "feature_type": feature.feature_type,
                    "precision_grade": feature.precision_grade,
                    "surface_grade": feature.surface_grade,
                    "material": feature.material,
                }
                for feature in job.features
            ],
        }
        for job in bundle.jobs
    ]
    payload["route_generation"] = candidate_payload
    write_json(target / "kg_alns_result.json", payload)
    write_trace_csv(target / "kg_alns_trace.csv", list(bundle.result.trace))
    write_weight_history_csv(
        target / "kg_alns_weights.csv", list(bundle.result.weight_history)
    )
    bundle.graph.write_json(target / "knowledge_graph.json")
    write_json(target / "candidate_summary.json", candidate_payload)
    return payload
