"""Deterministic, model-free ranking of KG joint-action proposals."""

from __future__ import annotations

from typing import Any, Mapping

from .decision_associations import DecisionAssociations, analyze_decision_associations
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_model import RecoveryInstance, RecoverySolution

SCORING_WEIGHTS = {
    "Gcritical": 0.40,
    "Gload": 0.30,
    "Groute": 0.20,
    "Gshare": 0.10,
}


def _processing_time(instance: RecoveryInstance, key: tuple, machine: int) -> int:
    operation = instance.job(key[0]).route(key[1]).operation(key[2])
    return int(dict(operation.times)[int(machine)])


def _critical_value(instance, current, action, associations) -> float:
    critical = set(associations.critical.critical_operations)
    value = 0.0
    for row in action.get("candidate_machines", []):
        key = tuple(row["operation_key"])
        if key not in critical:
            continue
        current_machine = int(current.assignment[key])
        current_time = _processing_time(instance, key, current_machine)
        options = [int(m) for m in row.get("allowed_machines", [])]
        times = [
            _processing_time(instance, key, machine)
            for machine in options
            if machine in dict(instance.job(key[0]).route(key[1]).operation(key[2]).times)
        ]
        if times:
            value += max(0, current_time - min(times))
    return float(value)


def _load_value(instance, current, action, associations) -> float:
    loads = {row.machine_id: float(row.processing_load) for row in associations.machines}
    before = max(loads.values(), default=0.0)
    after = dict(loads)
    for row in action.get("candidate_machines", []):
        key = tuple(row["operation_key"])
        old = int(current.assignment[key])
        allowed = [int(m) for m in row.get("allowed_machines", [])]
        if not allowed:
            continue
        old_t = _processing_time(instance, key, old)
        best = min(
            allowed,
            key=lambda machine: (
                _processing_time(instance, key, machine), machine
            ),
        )
        if best != old:
            after[old] = after.get(old, 0.0) - old_t
            after[best] = after.get(best, 0.0) + _processing_time(instance, key, best)
    return float(before - max(after.values(), default=0.0))


def _route_lower_bound(graph, instance, job_id: int, route_id: str, recovered, qin) -> float:
    route = instance.job(job_id).route(route_id)
    durations = {}
    for operation in route.operations:
        node = graph.operation_node(job_id, route_id, operation.feature_id, operation.method_id)
        candidates = graph.operation_candidate_machines(node)
        usable = []
        for candidate in candidates:
            status = graph.qualification_status(operation.category_id, candidate["machine_id"])
            pair = (operation.category_id, int(candidate["machine_id"]))
            if status["a"] or pair in recovered or pair == qin:
                usable.append(int(candidate["processing_time"]))
        if not usable:
            return float("inf")
        durations[operation.index] = min(usable)
    successors = {operation.index: [] for operation in route.operations}
    for before, after in route.precedence_pairs:
        successors[before].append(after)
    memo = {}
    def longest(index):
        if index in memo:
            return memo[index]
        memo[index] = durations[index] + max((longest(nxt) for nxt in successors[index]), default=0)
        return memo[index]
    return float(max((longest(index) for index in durations), default=0))


def _route_value(graph, instance, current, action, route_change) -> float:
    if route_change is None:
        return 0.0
    job_id, route_id = route_change
    qin = tuple(action["q_in_key"])
    recovered = set(current.recovered)
    new_lb = _route_lower_bound(graph, instance, int(job_id), route_id, recovered, qin)
    old_route = current.route_of_job[int(job_id)]
    old_lb = _route_lower_bound(graph, instance, int(job_id), old_route, recovered, qin)
    if new_lb == float("inf"):
        return -1e9
    if old_lb == float("inf"):
        return 0.0
    return float(old_lb - new_lb)


def _share_value(action, associations) -> float:
    critical = set(associations.critical.critical_operations)
    return float(sum(tuple(key) in critical for key in action.get("target_operations", [])))


def score_joint_action(
    graph: ProcessKnowledgeGraph,
    instance: RecoveryInstance,
    current: RecoverySolution,
    action: Mapping[str, Any],
    *,
    route_change=None,
    associations: DecisionAssociations | None = None,
) -> dict[str, Any]:
    associations = associations or analyze_decision_associations(instance, current, graph)
    raw = {
        "Gcritical": _critical_value(instance, current, action, associations),
        "Gload": _load_value(instance, current, action, associations),
        "Groute": _route_value(graph, instance, current, action, route_change),
        "Gshare": _share_value(action, associations),
    }
    return {"raw": raw, "route_change": list(route_change) if route_change else None}


def rank_joint_candidates(
    graph: ProcessKnowledgeGraph,
    instance: RecoveryInstance,
    current: RecoverySolution,
    candidates: list[tuple[Mapping[str, Any], tuple[int, str] | None]],
    *,
    associations: DecisionAssociations | None = None,
) -> list[dict[str, Any]]:
    associations = associations or analyze_decision_associations(instance, current, graph)
    scored = []
    for index, (action, route_change) in enumerate(candidates):
        item = score_joint_action(
            graph, instance, current, action,
            route_change=route_change, associations=associations,
        )
        item.update({"action": action, "legacy_rank": index + 1})
        scored.append(item)
    for name in SCORING_WEIGHTS:
        values = [float(item["raw"][name]) for item in scored]
        low, high = min(values, default=0.0), max(values, default=0.0)
        span = high - low
        for item in scored:
            item.setdefault("normalized", {})[name] = (item["raw"][name] - low) / span if span else 0.0
    for item in scored:
        item["score"] = sum(
            SCORING_WEIGHTS[name] * item["normalized"][name]
            for name in SCORING_WEIGHTS
        )
    scored.sort(key=lambda item: (
        -float(item["score"]),
        tuple(item["action"].get("q_in_key", ())),
        tuple(item["action"].get("q_out_key") or ()),
        tuple(item["action"].get("related_jobs", ())),
        tuple(item["route_change"] or ()),
    ))
    for rank, item in enumerate(scored, 1):
        item["rank"] = rank
    return scored
