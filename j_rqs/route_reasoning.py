"""Rule-based route generation from the process knowledge graph.

The generator does not consume finished routes: it matches methods to feature
requirements, adds mandatory prerequisites, builds a partial-order DAG, filters
candidate machines by qualification facts, and deduplicates equivalent DAGs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .process_knowledge_graph import (
    FeatureDemand,
    JobDemand,
    MethodSpec,
    ProcessKnowledgeGraph,
    ProcessRuleSet,
    method_match,
)
from .recovery_model import (
    RecoveryCapabilityState,
    RecoveryInstance,
    RecoveryJob,
    RecoveryMachine,
    RecoveryOperation,
    RecoveryRoute,
)

OperationSemanticKey = tuple[str, str]  # (feature_id, method_id)


@dataclass(frozen=True, slots=True)
class MachineOption:
    machine_id: int
    processing_time: int
    currently_qualified: bool
    recoverable: bool

    @property
    def usable(self) -> bool:
        return self.currently_qualified or self.recoverable


@dataclass(frozen=True, slots=True)
class CandidateOperation:
    feature_id: str
    method_id: str
    category_id: str
    machines: tuple[MachineOption, ...]
    reasons: tuple[str, ...] = ()

    @property
    def key(self) -> OperationSemanticKey:
        return (self.feature_id, self.method_id)


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    job_id: int
    operations: tuple[CandidateOperation, ...]
    precedences: tuple[tuple[OperationSemanticKey, OperationSemanticKey], ...]
    reasons: tuple[str, ...] = ()

    def operation(self, key: OperationSemanticKey) -> CandidateOperation:
        for operation in self.operations:
            if operation.key == key:
                return operation
        raise KeyError(f"route candidate has no operation {key}")

    def precedence_closure(self) -> frozenset[
            tuple[OperationSemanticKey, OperationSemanticKey]]:
        keys = {operation.key for operation in self.operations}
        successors = {key: set() for key in keys}
        for before, after in self.precedences:
            successors[before].add(after)
        closure: set[tuple[OperationSemanticKey, OperationSemanticKey]] = set()
        for start in keys:
            stack = list(successors[start])
            seen = set()
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                closure.add((start, node))
                stack.extend(successors[node])
        return frozenset(closure)

    def semantic_signature(self) -> tuple:
        operations = tuple(sorted(
            (
                operation.feature_id,
                operation.method_id,
                operation.category_id,
                tuple(
                    sorted(
                        (
                            machine.machine_id,
                            machine.processing_time,
                            machine.currently_qualified,
                            machine.recoverable,
                        )
                        for machine in operation.machines
                    )
                ),
            )
            for operation in self.operations
        ))
        return (
            operations,
            tuple(sorted(self.precedence_closure())),
        )

    def has_cycle(self) -> bool:
        keys = {operation.key for operation in self.operations}
        successors = {key: [] for key in keys}
        indegree = {key: 0 for key in keys}
        for before, after in self.precedences:
            if before == after:
                return True
            successors[before].append(after)
            indegree[after] += 1
        ready = [key for key in keys if indegree[key] == 0]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for nxt in successors[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
        return visited != len(keys)

    def to_recovery_route(self, route_id: str) -> RecoveryRoute:
        if self.has_cycle():
            raise ValueError(f"route {route_id} has a precedence cycle")
        ordered = sorted(self.operations, key=lambda op: op.key)
        index_by_key = {
            operation.key: position
            for position, operation in enumerate(ordered, start=1)
        }
        recovery_operations = tuple(
            RecoveryOperation(
                index=index_by_key[operation.key],
                category_id=operation.category_id,
                times=tuple(
                    (machine.machine_id, machine.processing_time)
                    for machine in operation.machines
                    if machine.usable
                ),
                method_id=operation.method_id,
                feature_id=operation.feature_id,
            )
            for operation in ordered
        )
        precedences = tuple(sorted({
            (index_by_key[before], index_by_key[after])
            for before, after in self.precedences
        }))
        return RecoveryRoute(
            route_id,
            recovery_operations,
            label=f"J{self.job_id}-partial-order-route",
            precedences=precedences,
        )


@dataclass(frozen=True, slots=True)
class RouteGenerationResult:
    job_id: int
    candidates: tuple[RouteCandidate, ...]
    excluded: tuple[dict, ...] = ()
    method_matches: tuple[dict, ...] = ()
    reasons: tuple[str, ...] = ()

    def semantic_signatures(self) -> frozenset[tuple]:
        return frozenset(candidate.semantic_signature()
                         for candidate in self.candidates)


def deduplicate_candidates(
    candidates: Iterable[RouteCandidate],
) -> tuple[RouteCandidate, ...]:
    """Deduplicate by operation/method/order semantics, not textual order."""
    unique: dict[tuple, RouteCandidate] = {}
    for candidate in candidates:
        unique.setdefault(candidate.semantic_signature(), candidate)
    return tuple(unique.values())


@dataclass(slots=True)
class _ReasoningSource:
    rules: ProcessRuleSet
    include_recoverable: bool = True

    def allowed_methods(self, feature: FeatureDemand) -> list[MethodSpec]:
        raise NotImplementedError

    def prerequisites(self, method_id: str) -> list[str]:
        raise NotImplementedError

    def precedences(self, method_id: str) -> list[str]:
        raise NotImplementedError

    def candidate_machines(self, method_id: str) -> list[MachineOption]:
        raise NotImplementedError


class _RuleSource(_ReasoningSource):
    def allowed_methods(self, feature: FeatureDemand) -> list[MethodSpec]:
        return [
            method for method in self.rules.methods
            if method_match(method, feature)[0]
        ]

    def prerequisites(self, method_id: str) -> list[str]:
        return list(self.rules.method(method_id).prerequisites)

    def precedences(self, method_id: str) -> list[str]:
        return sorted(
            after for before, after in self.rules.method_precedences
            if before == method_id
        )

    def candidate_machines(self, method_id: str) -> list[MachineOption]:
        method = self.rules.method(method_id)
        rows = []
        for machine in self.rules.machines:
            processing_time = self.rules.processing_time(
                method_id, machine.machine_id
            )
            if processing_time is None:
                continue
            spec = self.rules.qualification(
                method.category_id, machine.machine_id
            )
            usable = spec.currently_qualified or (
                self.include_recoverable and spec.recoverable
            )
            if usable:
                rows.append(MachineOption(
                    machine.machine_id, processing_time,
                    spec.currently_qualified, spec.recoverable,
                ))
        return sorted(rows, key=lambda option: option.machine_id)


class _GraphSource(_ReasoningSource):
    def __init__(self, graph: ProcessKnowledgeGraph,
                 rules: ProcessRuleSet, include_recoverable: bool):
        super().__init__(rules, include_recoverable)
        self.graph = graph

    def allowed_methods(self, feature: FeatureDemand) -> list[MethodSpec]:
        # The requirement node is job-specific; graph allowed_methods needs job id.
        raise NotImplementedError

    def allowed_methods_for(
        self, job_id: int, feature: FeatureDemand
    ) -> list[MethodSpec]:
        return [
            self.rules.method(method_id)
            for method_id in self.graph.allowed_method_ids(
                job_id, feature.feature_id
            )
        ]

    def prerequisites(self, method_id: str) -> list[str]:
        return self.graph.prerequisites_of(method_id)

    def precedences(self, method_id: str) -> list[str]:
        return self.graph.method_precedences(method_id)

    def candidate_machines(self, method_id: str) -> list[MachineOption]:
        rows = []
        for row in self.graph.candidate_machines_for_method(
                method_id, include_recoverable=self.include_recoverable):
            if row["usable"]:
                rows.append(MachineOption(
                    row["machine_id"], row["processing_time"],
                    row["a"], row["h"],
                ))
        return sorted(rows, key=lambda option: option.machine_id)


@dataclass(frozen=True, slots=True)
class _FeatureOption:
    feature: FeatureDemand
    finishing_method: str
    method_ids: tuple[str, ...]
    prerequisite_edges: tuple[tuple[str, str], ...]
    reasons: tuple[str, ...]


def _prerequisite_closure(
    source: _ReasoningSource, method_id: str
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    methods: set[str] = set()
    edges: set[tuple[str, str]] = set()
    stack = [method_id]
    while stack:
        current = stack.pop()
        if current in methods:
            continue
        methods.add(current)
        for prerequisite in source.prerequisites(current):
            edges.add((prerequisite, current))
            stack.append(prerequisite)
    return tuple(sorted(methods)), tuple(sorted(edges))


def _feature_options(
    source: _ReasoningSource,
    job_id: int,
    feature: FeatureDemand,
) -> tuple[list[_FeatureOption], list[dict]]:
    if isinstance(source, _GraphSource):
        allowed = source.allowed_methods_for(job_id, feature)
    else:
        allowed = source.allowed_methods(feature)
    if not allowed:
        rejected = []
        for method in source.rules.methods:
            if feature.feature_type not in method.feature_types:
                continue
            matches, reasons = method_match(method, feature)
            if not matches:
                rejected.append({
                    "job_id": job_id,
                    "feature_id": feature.feature_id,
                    "method_id": method.method_id,
                    "reason": "; ".join(reasons),
                })
        rejected.append({
            "job_id": job_id,
            "feature_id": feature.feature_id,
            "reason": "NO_MATCHING_METHOD",
        })
        return [], rejected
    options = []
    excluded = []
    for method in allowed:
        methods, edges = _prerequisite_closure(source, method.method_id)
        for prerequisite in sorted(methods):
            prerequisite_method = source.rules.method(prerequisite)
            if feature.feature_type not in prerequisite_method.feature_types:
                excluded.append({
                    "job_id": job_id,
                    "feature_id": feature.feature_id,
                    "method_id": method.method_id,
                    "reason": (
                        f"PREREQUISITE_FEATURE_MISMATCH: {prerequisite} "
                        f"does not support {feature.feature_type}"
                    ),
                })
                break
        else:
            reasons = list(method_match(method, feature)[1])
            reasons.extend(
                f"prerequisite {before} -> {after}"
                for before, after in edges
            )
            options.append(_FeatureOption(
                feature, method.method_id, methods, edges, tuple(reasons)
            ))
    # Same method set with same prerequisite closure is one option.
    unique = {}
    for option in options:
        key = (option.finishing_method, option.method_ids,
               option.prerequisite_edges)
        unique.setdefault(key, option)
    return list(unique.values()), excluded


def _assemble_candidates(
    source: _ReasoningSource,
    job: JobDemand,
) -> RouteGenerationResult:
    feature_options = []
    excluded: list[dict] = []
    matches: list[dict] = []
    for feature in job.features:
        options, rejected = _feature_options(source, job.job_id, feature)
        excluded.extend(rejected)
        feature_options.append(options)
        matches.extend({
            "job_id": job.job_id,
            "feature_id": feature.feature_id,
            "allowed_methods": sorted({
                option.finishing_method for option in options
            }),
        } for _ in [0])
    if any(not options for options in feature_options):
        return RouteGenerationResult(
            job.job_id, tuple(), tuple(excluded), tuple(matches),
            ("no legal method for at least one feature",),
        )

    raw_candidates: list[RouteCandidate] = []
    import itertools
    for combo in itertools.product(*feature_options):
        operation_specs: dict[OperationSemanticKey, tuple[
            FeatureDemand, str, tuple[str, ...]
        ]] = {}
        within_feature_edges: set[
            tuple[OperationSemanticKey, OperationSemanticKey]] = set()
        for option in combo:
            for method_id in option.method_ids:
                operation_specs[(option.feature.feature_id, method_id)] = (
                    option.feature, method_id, option.reasons
                )
            for before, after in option.prerequisite_edges:
                within_feature_edges.add((
                    (option.feature.feature_id, before),
                    (option.feature.feature_id, after),
                ))

        operations = []
        resource_failure = None
        for key in sorted(operation_specs):
            feature, method_id, reasons = operation_specs[key]
            method = source.rules.method(method_id)
            machines = source.candidate_machines(method_id)
            if not machines:
                resource_failure = {
                    "job_id": job.job_id,
                    "feature_id": feature.feature_id,
                    "method_id": method_id,
                    "reason": (
                        "NO_POTENTIALLY_USABLE_MACHINE: no a=1 or allowed h=1 "
                        "machine with processing time"
                    ),
                }
                break
            operations.append(CandidateOperation(
                feature_id=feature.feature_id,
                method_id=method_id,
                category_id=method.category_id,
                machines=tuple(machines),
                reasons=tuple(reasons) + tuple(
                    f"resource M{option.machine_id}: a={option.currently_qualified},"
                    f" h={option.recoverable}, time={option.processing_time}"
                    for option in machines
                ),
            ))
        if resource_failure is not None:
            excluded.append(resource_failure)
            continue

        precedences = set(within_feature_edges)
        # Method-level precedence applies to every occurrence of the methods.
        for key, (_feature, method_id, _reasons) in operation_specs.items():
            for after_method in source.precedences(method_id):
                for after_key in operation_specs:
                    if after_key[1] == after_method and after_key != key:
                        precedences.add((key, after_key))
        candidate = RouteCandidate(
            job_id=job.job_id,
            operations=tuple(sorted(operations, key=lambda op: op.key)),
            precedences=tuple(sorted(precedences)),
            reasons=tuple(
                reason for _key, (_f, _m, reasons) in
                sorted(operation_specs.items()) for reason in reasons
            ),
        )
        if candidate.has_cycle():
            excluded.append({
                "job_id": job.job_id,
                "reason": "PRECEDENCE_CYCLE_REJECTED",
                "operations": [list(key) for key in sorted(operation_specs)],
            })
            continue
        raw_candidates.append(candidate)

    unique: dict[tuple, RouteCandidate] = {}
    for candidate in raw_candidates:
        unique.setdefault(candidate.semantic_signature(), candidate)
    final = tuple(unique.values())
    if not final:
        excluded.append({
            "job_id": job.job_id,
            "reason": "NO_CANDIDATE_ROUTE_AFTER_RESOURCE_AND_PRECEDENCE_CHECKS",
        })
    return RouteGenerationResult(
        job_id=job.job_id,
        candidates=final,
        excluded=tuple(excluded),
        method_matches=tuple(matches),
        reasons=(f"generated and deduplicated {len(final)} routes",),
    )


def generate_candidate_routes(
    graph: ProcessKnowledgeGraph,
    rules: ProcessRuleSet,
    job: JobDemand,
    include_recoverable: bool = True,
    register_in_graph: bool = True,
) -> RouteGenerationResult:
    source = _GraphSource(graph, rules, include_recoverable)
    result = _assemble_candidates(source, job)
    if register_in_graph:
        for index, candidate in enumerate(result.candidates, start=1):
            route_id = f"J{job.job_id}_R{index:02d}"
            graph.register_route(
                job.job_id,
                route_id,
                [
                    (
                        operation.feature_id,
                        operation.method_id,
                        operation.category_id,
                        [
                            (
                                machine.machine_id,
                                machine.processing_time,
                                machine.currently_qualified,
                                machine.recoverable,
                            )
                            for machine in operation.machines
                        ],
                    )
                    for operation in candidate.operations
                ],
                candidate.precedences,
                candidate.reasons,
            )
    return result


def generate_candidate_routes_rule_baseline(
    rules: ProcessRuleSet,
    job: JobDemand,
    include_recoverable: bool = True,
) -> RouteGenerationResult:
    return _assemble_candidates(
        _RuleSource(rules, include_recoverable), job
    )


def build_recovery_instance_from_candidates(
    rules: ProcessRuleSet,
    generated: Mapping[int, RouteGenerationResult],
    recovery_limit: int,
    instance_id: str,
) -> RecoveryInstance:
    jobs = []
    for job_id in sorted(generated):
        candidates = generated[job_id].candidates
        routes = tuple(
            candidate.to_recovery_route(f"J{job_id}_R{index:02d}")
            for index, candidate in enumerate(candidates, start=1)
        )
        if not routes:
            raise ValueError(f"J{job_id}: no candidate route")
        jobs.append(RecoveryJob(job_id, routes))
    currently_qualified: dict[str, set[int]] = {
        category.category_id: set() for category in rules.categories
    }
    recoverable: dict[str, set[int]] = {
        category.category_id: set() for category in rules.categories
    }
    for spec in rules.qualifications:
        if spec.currently_qualified:
            currently_qualified[spec.category_id].add(spec.machine_id)
        if spec.recoverable:
            recoverable[spec.category_id].add(spec.machine_id)
    capability = RecoveryCapabilityState(
        currently_qualified={
            category_id: frozenset(machines)
            for category_id, machines in currently_qualified.items()
        },
        recoverable={
            category_id: frozenset(machines)
            for category_id, machines in recoverable.items()
        },
    )
    return RecoveryInstance(
        instance_id=instance_id,
        jobs=tuple(jobs),
        machines=rules.machines,
        categories=rules.categories,
        capability=capability,
        recovery_limit=int(recovery_limit),
        notes="synthetic knowledge-graph validation instance",
        tags=("KG_GENERATED",),
    )
