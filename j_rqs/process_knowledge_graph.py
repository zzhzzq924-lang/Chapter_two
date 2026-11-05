"""Process-resource-qualification knowledge graph (schema + instance layers).

The graph is an in-memory typed property graph. Rule-based construction stores
facts/rules and route generation registers its resulting route/operation nodes.
The optional RecoveryInstance importer materializes supplied candidate routes
as snapshot facts with explicit provenance; it does not infer upstream rules.

Important semantic boundary: ``a`` and ``h`` are knowledge facts; ``q`` is a
scheduling decision and is deliberately **not** stored as a node attribute.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .recovery_model import ProcessCategory, RecoveryMachine, RecoveryInstance


ENTITY_TYPES = (
    "Job",
    "Feature",
    "Requirement",
    "Method",
    "Operation",
    "Route",
    "ProcessCategory",
    "Machine",
    "Qualification",
)

RELATION_SPECS: dict[str, tuple[str, str]] = {
    "JOB_HAS_FEATURE": ("Job", "Feature"),
    "FEATURE_HAS_REQUIREMENT": ("Feature", "Requirement"),
    "REQUIREMENT_ALLOWS_METHOD": ("Requirement", "Method"),
    "METHOD_USES_CATEGORY": ("Method", "ProcessCategory"),
    "METHOD_REQUIRES_METHOD": ("Method", "Method"),
    "METHOD_PRECEDES_METHOD": ("Method", "Method"),
    "METHOD_ALTERNATIVE_TO": ("Method", "Method"),
    "METHOD_HAS_MACHINE_TIME": ("Method", "Machine"),
    "MACHINE_HAS_BASIC_CATEGORY": ("Machine", "ProcessCategory"),
    "QUALIFICATION_OF_MACHINE": ("Qualification", "Machine"),
    "QUALIFICATION_OF_CATEGORY": ("Qualification", "ProcessCategory"),
    "JOB_HAS_ROUTE": ("Job", "Route"),
    "ROUTE_CONTAINS_OPERATION": ("Route", "Operation"),
    "OPERATION_USES_METHOD": ("Operation", "Method"),
    "OPERATION_OF_CATEGORY": ("Operation", "ProcessCategory"),
    "OPERATION_PRECEDES_OPERATION": ("Operation", "Operation"),
    "OPERATION_CANDIDATE_ON_MACHINE": ("Operation", "Machine"),
    "SCHEMA_DOMAIN": ("RelationType", "EntityType"),
    "SCHEMA_RANGE": ("RelationType", "EntityType"),
}


@dataclass(frozen=True, slots=True)
class FeatureDemand:
    """A concrete feature requirement of a job (synthetic unless sourced)."""

    feature_id: str
    feature_type: str
    precision_grade: int
    surface_grade: int = 3
    material: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.feature_id:
            raise ValueError("feature_id must be non-empty")
        if not self.feature_type:
            raise ValueError(f"feature {self.feature_id}: feature_type is empty")
        if self.precision_grade not in (1, 2, 3):
            raise ValueError(
                f"feature {self.feature_id}: precision_grade must be 1,2,3"
            )
        if self.surface_grade not in (1, 2, 3):
            raise ValueError(
                f"feature {self.feature_id}: surface_grade must be 1,2,3"
            )


@dataclass(frozen=True, slots=True)
class JobDemand:
    job_id: int
    features: tuple[FeatureDemand, ...]

    def __post_init__(self) -> None:
        if int(self.job_id) < 1:
            raise ValueError("job_id must be >= 1")
        if not self.features:
            raise ValueError(f"J{self.job_id}: at least one feature is required")
        ids = [feature.feature_id for feature in self.features]
        if len(set(ids)) != len(ids):
            raise ValueError(f"J{self.job_id}: duplicate feature ids {ids}")


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """A legal manufacturing method and its constraints."""

    method_id: str
    name: str
    category_id: str
    feature_types: frozenset[str]
    achievable_precision: int
    achievable_surface: int = 3
    supported_materials: frozenset[str] = frozenset()
    prerequisites: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.method_id:
            raise ValueError("method_id must be non-empty")
        if not self.category_id:
            raise ValueError(f"method {self.method_id}: category_id is empty")
        if not self.feature_types:
            raise ValueError(f"method {self.method_id}: feature_types is empty")
        if self.achievable_precision not in (1, 2, 3):
            raise ValueError(
                f"method {self.method_id}: achievable_precision must be 1,2,3"
            )
        if self.achievable_surface not in (1, 2, 3):
            raise ValueError(
                f"method {self.method_id}: achievable_surface must be 1,2,3"
            )
        if self.method_id in self.prerequisites:
            raise ValueError(
                f"method {self.method_id}: cannot require itself"
            )


@dataclass(frozen=True, slots=True)
class QualificationSpec:
    """Knowledge facts a=current valid, h=recoverable (q is not stored)."""

    category_id: str
    machine_id: int
    currently_qualified: bool = False
    recoverable: bool = False

    def __post_init__(self) -> None:
        if self.currently_qualified and self.recoverable:
            raise ValueError(
                f"qualification {self.category_id}@M{self.machine_id}: "
                "a=1 and h=1 are mutually exclusive"
            )

    @property
    def state(self) -> str:
        if self.currently_qualified:
            return "CURRENT"
        if self.recoverable:
            return "RECOVERABLE"
        return "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class ProcessRuleSet:
    """The facts and process rules shared by KG generation and rule baseline."""

    categories: tuple[ProcessCategory, ...]
    methods: tuple[MethodSpec, ...]
    machines: tuple[RecoveryMachine, ...]
    qualifications: tuple[QualificationSpec, ...]
    machine_times: tuple[tuple[str, int, int], ...]  # method, machine, time
    method_precedences: tuple[tuple[str, str], ...] = ()
    ruleset_id: str = "SYNTHETIC_PROCESS_RULES"

    def __post_init__(self) -> None:
        category_ids = [category.category_id for category in self.categories]
        if len(set(category_ids)) != len(category_ids):
            raise ValueError(f"duplicate category ids {category_ids}")
        method_ids = [method.method_id for method in self.methods]
        if len(set(method_ids)) != len(method_ids):
            raise ValueError(f"duplicate method ids {method_ids}")
        category_by_id = {category.category_id: category
                          for category in self.categories}
        method_by_id = {method.method_id: method for method in self.methods}
        machine_ids = [machine.machine_id for machine in self.machines]
        if machine_ids != list(range(1, len(self.machines) + 1)):
            raise ValueError(f"machine ids must be contiguous, got {machine_ids}")
        machine_by_id = {machine.machine_id: machine for machine in self.machines}
        for method in self.methods:
            if method.category_id not in category_by_id:
                raise ValueError(
                    f"method {method.method_id}: unknown category "
                    f"{method.category_id}"
                )
            for prerequisite in method.prerequisites:
                if prerequisite not in method_by_id:
                    raise ValueError(
                        f"method {method.method_id}: unknown prerequisite "
                        f"{prerequisite}"
                    )
        for before, after in self.method_precedences:
            if before not in method_by_id or after not in method_by_id:
                raise ValueError(
                    f"method precedence references unknown method "
                    f"{before}->{after}"
                )
        seen_times = set()
        for method_id, machine_id, processing_time in self.machine_times:
            if method_id not in method_by_id:
                raise ValueError(
                    f"machine time references unknown method {method_id}"
                )
            if int(machine_id) not in machine_by_id:
                raise ValueError(
                    f"machine time references unknown machine {machine_id}"
                )
            if int(processing_time) <= 0:
                raise ValueError(
                    f"machine time {method_id}@M{machine_id} must be positive"
                )
            if (method_id, int(machine_id)) in seen_times:
                raise ValueError(
                    f"duplicate machine time {method_id}@M{machine_id}"
                )
            seen_times.add((method_id, int(machine_id)))
            category = category_by_id[method_by_id[method_id].category_id]
            if category.category_id not in machine_by_id[
                    int(machine_id)].basic_categories:
                raise ValueError(
                    f"machine M{machine_id} lacks basic category "
                    f"{category.category_id} used by {method_id}"
                )
        for qualification in self.qualifications:
            if qualification.category_id not in category_by_id:
                raise ValueError(
                    f"qualification references unknown category "
                    f"{qualification.category_id}"
                )
            if qualification.machine_id not in machine_by_id:
                raise ValueError(
                    f"qualification references unknown machine "
                    f"M{qualification.machine_id}"
                )
            if qualification.category_id not in machine_by_id[
                    qualification.machine_id].basic_categories:
                raise ValueError(
                    f"qualification {qualification.category_id}@M"
                    f"{qualification.machine_id}: machine lacks basic capability"
                )
        # prerequisite cycle check
        successors = {method.method_id: [] for method in self.methods}
        indegree = {method.method_id: 0 for method in self.methods}
        for method in self.methods:
            for prerequisite in method.prerequisites:
                successors[prerequisite].append(method.method_id)
                indegree[method.method_id] += 1
        ready = [mid for mid, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for nxt in successors[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
        if visited != len(self.methods):
            raise ValueError("method prerequisite graph contains a cycle")

    def category(self, category_id: str) -> ProcessCategory:
        return next(category for category in self.categories
                    if category.category_id == category_id)

    def method(self, method_id: str) -> MethodSpec:
        return next(method for method in self.methods
                    if method.method_id == method_id)

    def machine(self, machine_id: int) -> RecoveryMachine:
        return next(machine for machine in self.machines
                    if machine.machine_id == int(machine_id))

    def processing_time(self, method_id: str, machine_id: int) -> int | None:
        for candidate_method, candidate_machine, processing_time in self.machine_times:
            if (candidate_method == method_id
                    and int(candidate_machine) == int(machine_id)):
                return int(processing_time)
        return None

    def qualification(
        self, category_id: str, machine_id: int
    ) -> QualificationSpec:
        for spec in self.qualifications:
            if (spec.category_id == category_id
                    and int(spec.machine_id) == int(machine_id)):
                return spec
        return QualificationSpec(category_id, int(machine_id), False, False)


def method_match(
    method: MethodSpec, feature: FeatureDemand
) -> tuple[bool, tuple[str, ...]]:
    """Check precision, surface and optional material compatibility."""
    reasons: list[str] = []
    if feature.feature_type not in method.feature_types:
        reasons.append(
            f"FEATURE_TYPE_MISMATCH: {method.method_id} supports "
            f"{sorted(method.feature_types)}, not {feature.feature_type}"
        )
        return False, tuple(reasons)
    if method.achievable_precision > feature.precision_grade:
        reasons.append(
            f"PRECISION_MISMATCH: achievable {method.achievable_precision} "
            f"> required {feature.precision_grade}"
        )
        return False, tuple(reasons)
    if method.achievable_surface > feature.surface_grade:
        reasons.append(
            f"SURFACE_MISMATCH: achievable {method.achievable_surface} "
            f"> required {feature.surface_grade}"
        )
        return False, tuple(reasons)
    if (feature.material and method.supported_materials
            and feature.material not in method.supported_materials):
        reasons.append(
            f"MATERIAL_MISMATCH: {feature.material} not in "
            f"{sorted(method.supported_materials)}"
        )
        return False, tuple(reasons)
    reasons.append(
        f"MATCH: type={feature.feature_type}, precision "
        f"{method.achievable_precision}<={feature.precision_grade}, surface "
        f"{method.achievable_surface}<={feature.surface_grade}, material="
        f"{feature.material or 'ANY'}"
    )
    return True, tuple(reasons)


@dataclass(slots=True)
class KnowledgeNode:
    node_id: str
    node_type: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class KnowledgeEdge:
    subject_id: str
    relation_type: str
    object_id: str
    attributes: dict[str, Any] = field(default_factory=dict)


def _jsonable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, frozenset):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


class ProcessKnowledgeGraph:
    """Typed property graph with schema and instance layers."""

    def __init__(self) -> None:
        self.metadata: dict[str, Any] = {}
        self.nodes: dict[str, KnowledgeNode] = {}
        self.edges: list[KnowledgeEdge] = []
        self._out: dict[str, list[KnowledgeEdge]] = {}
        self._in: dict[str, list[KnowledgeEdge]] = {}
        self._reserved_decision_attributes = {"q"}

    # ---- schema ---------------------------------------------------------------------
    def ensure_schema(self) -> None:
        if "schema:EntityType" in self.nodes:
            return
        self.add_node("schema:EntityType", "EntityType",
                      name="EntityType")
        self.add_node("schema:RelationType", "RelationType",
                      name="RelationType")
        # Metamodel entity types used as domain/range of the schema relations.
        self.add_node("schema:Entity:EntityType", "EntityType",
                      name="EntityType")
        self.add_node("schema:Entity:RelationType", "EntityType",
                      name="RelationType")
        for entity_type in ENTITY_TYPES:
            self.add_node(
                f"schema:Entity:{entity_type}", "EntityType",
                name=entity_type,
            )
        for relation_type, (domain, range_type) in RELATION_SPECS.items():
            relation_node = f"schema:Relation:{relation_type}"
            self.add_node(
                relation_node, "RelationType",
                name=relation_type, domain=domain, range=range_type,
            )
            self.add_edge(
                relation_node, "SCHEMA_DOMAIN",
                f"schema:Entity:{domain}",
                attributes={"relation_type": relation_type},
            )
            self.add_edge(
                relation_node, "SCHEMA_RANGE",
                f"schema:Entity:{range_type}",
                attributes={"relation_type": relation_type},
            )

    # ---- storage --------------------------------------------------------------------
    def add_node(self, node_id: str, node_type: str,
                 attributes: Mapping[str, Any] | None = None,
                 **keyword_attributes: Any) -> str:
        attrs = dict(attributes or {})
        attrs.update(keyword_attributes)
        forbidden = self._reserved_decision_attributes & set(attrs)
        if forbidden:
            raise ValueError(
                f"node {node_id}: q is a scheduling decision and cannot be a "
                "permanent knowledge attribute"
            )
        if node_id in self.nodes:
            raise ValueError(f"duplicate node id {node_id}")
        self.nodes[node_id] = KnowledgeNode(node_id, node_type, attrs)
        self._out[node_id] = []
        self._in[node_id] = []
        return node_id

    def add_edge(self, subject_id: str, relation_type: str, object_id: str,
                 attributes: Mapping[str, Any] | None = None,
                 **keyword_attributes: Any) -> KnowledgeEdge:
        if subject_id not in self.nodes or object_id not in self.nodes:
            raise ValueError(
                f"edge {subject_id}-[{relation_type}]->{object_id}: missing node"
            )
        if any(
            edge.subject_id == subject_id
            and edge.relation_type == relation_type
            and edge.object_id == object_id
            for edge in self._out[subject_id]
        ):
            raise ValueError(
                f"duplicate edge {subject_id}-[{relation_type}]->{object_id}"
            )
        attrs = dict(attributes or {})
        attrs.update(keyword_attributes)
        edge = KnowledgeEdge(subject_id, relation_type, object_id, attrs)
        self.edges.append(edge)
        self._out[subject_id].append(edge)
        self._in[object_id].append(edge)
        return edge

    def node(self, node_id: str) -> KnowledgeNode:
        return self.nodes[node_id]

    def nodes_of_type(self, node_type: str) -> list[KnowledgeNode]:
        return [node for node in self.nodes.values()
                if node.node_type == node_type]

    def edges_of(
        self,
        subject_id: str | None = None,
        relation_type: str | None = None,
        object_id: str | None = None,
    ) -> list[KnowledgeEdge]:
        if subject_id is not None:
            source = self._out.get(subject_id, [])
        elif object_id is not None:
            source = self._in.get(object_id, [])
        else:
            source = self.edges
        return [
            edge for edge in source
            if (subject_id is None or edge.subject_id == subject_id)
            and (relation_type is None or edge.relation_type == relation_type)
            and (object_id is None or edge.object_id == object_id)
        ]

    def neighbors(self, node_id: str, relation_type: str) -> list[KnowledgeNode]:
        return [
            self.nodes[edge.object_id]
            for edge in self.edges_of(subject_id=node_id,
                                      relation_type=relation_type)
        ]

    # ---- instance construction ------------------------------------------------------
    @classmethod
    def build(
        cls,
        rules: ProcessRuleSet,
        jobs: Iterable[JobDemand],
    ) -> "ProcessKnowledgeGraph":
        graph = cls()
        graph.ensure_schema()
        for category in rules.categories:
            graph.add_node(
                cls.category_node(category.category_id),
                "ProcessCategory",
                category_id=category.category_id,
                family=category.family,
                feature_class=category.feature_class,
                description=category.description,
            )
        for method in rules.methods:
            graph.add_node(
                cls.method_node(method.method_id),
                "Method",
                method_id=method.method_id,
                name=method.name,
                category_id=method.category_id,
                feature_types=sorted(method.feature_types),
                achievable_precision=method.achievable_precision,
                achievable_surface=method.achievable_surface,
                supported_materials=sorted(method.supported_materials),
                prerequisites=list(method.prerequisites),
                description=method.description,
            )
            graph.add_edge(
                cls.method_node(method.method_id),
                "METHOD_USES_CATEGORY",
                cls.category_node(method.category_id),
            )
            for prerequisite in method.prerequisites:
                graph.add_edge(
                    cls.method_node(method.method_id),
                    "METHOD_REQUIRES_METHOD",
                    cls.method_node(prerequisite),
                    reason="mandatory prerequisite",
                )
        for before, after in rules.method_precedences:
            graph.add_edge(
                cls.method_node(before), "METHOD_PRECEDES_METHOD",
                cls.method_node(after)
            )
        for left in rules.methods:
            for right in rules.methods:
                if left.method_id >= right.method_id:
                    continue
                if (left.feature_types & right.feature_types
                        and left.achievable_precision == right.achievable_precision
                        and left.achievable_surface == right.achievable_surface):
                    graph.add_edge(
                        cls.method_node(left.method_id),
                        "METHOD_ALTERNATIVE_TO",
                        cls.method_node(right.method_id),
                        reason="same feature type and achievable grades",
                    )
                    graph.add_edge(
                        cls.method_node(right.method_id),
                        "METHOD_ALTERNATIVE_TO",
                        cls.method_node(left.method_id),
                        reason="same feature type and achievable grades",
                    )
        for machine in rules.machines:
            graph.add_node(
                cls.machine_node(machine.machine_id),
                "Machine",
                machine_id=machine.machine_id,
                name=machine.name,
                basic_categories=sorted(machine.basic_categories),
            )
            for category_id in sorted(machine.basic_categories):
                graph.add_edge(
                    cls.machine_node(machine.machine_id),
                    "MACHINE_HAS_BASIC_CATEGORY",
                    cls.category_node(category_id),
                )
        for method in rules.methods:
            for machine in rules.machines:
                processing_time = rules.processing_time(
                    method.method_id, machine.machine_id
                )
                if processing_time is not None:
                    graph.add_edge(
                        cls.method_node(method.method_id),
                        "METHOD_HAS_MACHINE_TIME",
                        cls.machine_node(machine.machine_id),
                        processing_time=processing_time,
                    )
        for machine in rules.machines:
            for category_id in sorted(machine.basic_categories):
                spec = rules.qualification(category_id, machine.machine_id)
                qual_id = cls.qualification_node(category_id, machine.machine_id)
                graph.add_node(
                    qual_id, "Qualification",
                    category_id=category_id,
                    machine_id=machine.machine_id,
                    a=bool(spec.currently_qualified),
                    h=bool(spec.recoverable),
                    state=spec.state,
                )
                graph.add_edge(qual_id, "QUALIFICATION_OF_MACHINE",
                               cls.machine_node(machine.machine_id))
                graph.add_edge(qual_id, "QUALIFICATION_OF_CATEGORY",
                               cls.category_node(category_id))
        jobs = list(jobs)
        existing_jobs = {job.job_id for job in jobs}
        if existing_jobs != set(range(1, len(jobs) + 1)):
            raise ValueError("job ids must be contiguous 1..n")
        for job in sorted(jobs, key=lambda item: item.job_id):
            graph.add_node(
                cls.job_node(job.job_id), "Job", job_id=job.job_id
            )
            for feature in job.features:
                feature_node = cls.feature_node(job.job_id, feature.feature_id)
                requirement_node = cls.requirement_node(
                    job.job_id, feature.feature_id
                )
                graph.add_node(
                    feature_node, "Feature",
                    feature_id=feature.feature_id,
                    feature_type=feature.feature_type,
                    job_id=job.job_id,
                )
                graph.add_node(
                    requirement_node, "Requirement",
                    job_id=job.job_id,
                    feature_id=feature.feature_id,
                    feature_type=feature.feature_type,
                    precision_grade=feature.precision_grade,
                    surface_grade=feature.surface_grade,
                    material=feature.material,
                    description=feature.description,
                )
                graph.add_edge(cls.job_node(job.job_id), "JOB_HAS_FEATURE",
                               feature_node)
                graph.add_edge(feature_node, "FEATURE_HAS_REQUIREMENT",
                               requirement_node)
                for method in rules.methods:
                    matches, reasons = method_match(method, feature)
                    if matches:
                        graph.add_edge(
                            requirement_node, "REQUIREMENT_ALLOWS_METHOD",
                            cls.method_node(method.method_id),
                            reasons=list(reasons),
                        )
        return graph

    @classmethod
    def from_recovery_instance(cls, instance: RecoveryInstance) -> "ProcessKnowledgeGraph":
        """Materialize the complete supplied route/resource snapshot once.

        No feature/method rules are invented or inferred. All supplied routes
        and candidates are retained, including unusable machine options; a/h
        distinguish qualification usability. This is not route generation or
        a proof of route feasibility under the global budget.
        """
        graph = cls()
        graph.ensure_schema()
        graph.metadata = {
            "instance_id": instance.instance_id,
            "origin": "instance_snapshot",
            "instance_notes": instance.notes,
            "instance_tags": list(instance.tags),
            "recovery_limit": instance.recovery_limit,
            "qualification_semantics": "as supplied by instance; consult notes/tags for synthetic provenance",
            "dynamic_solution_included": False,
            "upstream_rule_reconstruction": "NOT_AVAILABLE_FROM_RECOVERY_INSTANCE",
        }
        provenance = {"source": "instance", "origin": "instance_snapshot"}

        def node(node_id, node_type, **attributes):
            graph.add_node(node_id, node_type, **provenance, **attributes)

        def edge(subject, relation, obj, **attributes):
            graph.add_edge(subject, relation, obj, **provenance, **attributes)

        for category in instance.categories:
            node(cls.category_node(category.category_id), "ProcessCategory",
                 category_id=category.category_id, family=category.family,
                 feature_class=category.feature_class, description=category.description)
        for machine in instance.machines:
            mid = cls.machine_node(machine.machine_id)
            node(mid, "Machine", machine_id=machine.machine_id, name=machine.name)
            for category_id in sorted(machine.basic_categories):
                edge(mid, "MACHINE_HAS_BASIC_CATEGORY", cls.category_node(category_id))
                a = instance.is_currently_qualified(category_id, machine.machine_id)
                h = instance.is_recoverable(category_id, machine.machine_id)
                qid = cls.qualification_node(category_id, machine.machine_id)
                node(qid, "Qualification", category_id=category_id,
                     machine_id=machine.machine_id, a=a, h=h,
                     state="CURRENT" if a else "RECOVERABLE" if h else "UNAVAILABLE")
                edge(qid, "QUALIFICATION_OF_MACHINE", mid)
                edge(qid, "QUALIFICATION_OF_CATEGORY", cls.category_node(category_id))
        for job in instance.jobs:
            jid = cls.job_node(job.job_id)
            node(jid, "Job", job_id=job.job_id)
            for route in job.routes:
                rid = cls.route_node(job.job_id, route.route_id)
                node(rid, "Route", job_id=job.job_id, route_id=route.route_id,
                     label=route.label, legality="supplied candidate route; budget feasibility not evaluated")
                edge(jid, "JOB_HAS_ROUTE", rid)
                for operation in route.operations:
                    oid = cls.recovery_operation_node(job.job_id, route.route_id, operation.index)
                    node(oid, "Operation", job_id=job.job_id, route_id=route.route_id,
                         operation_index=operation.index, category_id=operation.category_id,
                         feature_id=operation.feature_id, method_id=operation.method_id)
                    edge(rid, "ROUTE_CONTAINS_OPERATION", oid)
                    edge(oid, "OPERATION_OF_CATEGORY", cls.category_node(operation.category_id))
                    for machine_id, processing_time in operation.times:
                        edge(oid, "OPERATION_CANDIDATE_ON_MACHINE", cls.machine_node(machine_id),
                             processing_time=processing_time,
                             a=instance.is_currently_qualified(operation.category_id, machine_id),
                             h=instance.is_recoverable(operation.category_id, machine_id))
                for before, after in route.precedence_pairs:
                    edge(cls.recovery_operation_node(job.job_id, route.route_id, before),
                         "OPERATION_PRECEDES_OPERATION",
                         cls.recovery_operation_node(job.job_id, route.route_id, after))
        return graph

    @staticmethod
    def recovery_operation_node(job_id: int, route_id: str, operation_index: int) -> str:
        """Snapshot operation identity; independent of absent feature/method IDs."""
        return f"operation:{int(job_id)}:{route_id}:index:{int(operation_index)}"

    # ---- node id helpers ------------------------------------------------------------
    @staticmethod
    def job_node(job_id: int) -> str:
        return f"job:{int(job_id)}"

    @staticmethod
    def feature_node(job_id: int, feature_id: str) -> str:
        return f"feature:{int(job_id)}:{feature_id}"

    @staticmethod
    def requirement_node(job_id: int, feature_id: str) -> str:
        return f"requirement:{int(job_id)}:{feature_id}"

    @staticmethod
    def method_node(method_id: str) -> str:
        return f"method:{method_id}"

    @staticmethod
    def category_node(category_id: str) -> str:
        return f"category:{category_id}"

    @staticmethod
    def machine_node(machine_id: int) -> str:
        return f"machine:{int(machine_id)}"

    @staticmethod
    def qualification_node(category_id: str, machine_id: int) -> str:
        return f"qualification:{category_id}:{int(machine_id)}"

    @staticmethod
    def operation_node(job_id: int, route_id: str,
                       feature_id: str, method_id: str) -> str:
        return f"operation:{int(job_id)}:{route_id}:{feature_id}:{method_id}"

    @staticmethod
    def route_node(job_id: int, route_id: str) -> str:
        return f"route:{int(job_id)}:{route_id}"

    # ---- queries --------------------------------------------------------------------
    def allowed_method_nodes(self, job_id: int,
                             feature_id: str) -> list[KnowledgeNode]:
        requirement = self.requirement_node(job_id, feature_id)
        return self.neighbors(requirement, "REQUIREMENT_ALLOWS_METHOD")

    def allowed_method_ids(self, job_id: int, feature_id: str) -> list[str]:
        return sorted(
            node.attributes["method_id"]
            for node in self.allowed_method_nodes(job_id, feature_id)
        )

    def method_nodes(self) -> list[KnowledgeNode]:
        return self.nodes_of_type("Method")

    def prerequisites_of(self, method_id: str) -> list[str]:
        return sorted(
            node.attributes["method_id"]
            for node in self.neighbors(
                self.method_node(method_id), "METHOD_REQUIRES_METHOD"
            )
        )

    def method_precedences(self, method_id: str) -> list[str]:
        return sorted(
            node.attributes["method_id"]
            for node in self.neighbors(
                self.method_node(method_id), "METHOD_PRECEDES_METHOD"
            )
        )

    def qualification_status(
        self, category_id: str, machine_id: int
    ) -> dict:
        node = self.nodes.get(self.qualification_node(category_id, machine_id))
        if node is None:
            return {"a": False, "h": False, "state": "NO_QUALIFICATION_ENTITY"}
        return {
            "a": bool(node.attributes.get("a")),
            "h": bool(node.attributes.get("h")),
            "state": node.attributes.get("state"),
        }

    def method_category(self, method_id: str) -> str:
        edges = self.edges_of(
            subject_id=self.method_node(method_id),
            relation_type="METHOD_USES_CATEGORY",
        )
        if len(edges) != 1:
            raise RuntimeError(f"method {method_id} has no unique category")
        return self.nodes[edges[0].object_id].attributes["category_id"]

    def candidate_machines_for_method(
        self, method_id: str, include_recoverable: bool = True
    ) -> list[dict]:
        category_id = self.method_category(method_id)
        candidates = []
        for edge in self.edges_of(
            subject_id=self.method_node(method_id),
            relation_type="METHOD_HAS_MACHINE_TIME",
        ):
            machine_id = self.nodes[edge.object_id].attributes["machine_id"]
            status = self.qualification_status(category_id, int(machine_id))
            usable = status["a"] or (include_recoverable and status["h"])
            candidates.append({
                "machine_id": int(machine_id),
                "processing_time": int(edge.attributes["processing_time"]),
                "a": status["a"], "h": status["h"],
                "usable": bool(usable),
                "status": status["state"],
            })
        return sorted(candidates, key=lambda row: row["machine_id"])

    def operation_candidate_machines(self, operation_node_id: str) -> list[dict]:
        return [
            {
                "machine_id": int(self.nodes[edge.object_id].attributes["machine_id"]),
                "processing_time": int(edge.attributes["processing_time"]),
                "a": bool(edge.attributes.get("a")),
                "h": bool(edge.attributes.get("h")),
            }
            for edge in self.edges_of(
                subject_id=operation_node_id,
                relation_type="OPERATION_CANDIDATE_ON_MACHINE",
            )
        ]

    def shared_qualification(
        self, category_id: str, operation_node_ids: Iterable[str]
    ) -> list[dict]:
        operation_ids = list(operation_node_ids)
        if len(operation_ids) < 2:
            return []
        machine_sets = []
        for operation_id in operation_ids:
            candidates = self.operation_candidate_machines(operation_id)
            machine_sets.append({
                candidate["machine_id"] for candidate in candidates
            })
        common = set.intersection(*machine_sets) if machine_sets else set()
        rows = []
        for machine_id in sorted(common):
            status = self.qualification_status(category_id, machine_id)
            if status["a"] or status["h"]:
                rows.append({
                    "category_id": category_id,
                    "machine_id": machine_id,
                    "operations": operation_ids,
                    "a": status["a"], "h": status["h"],
                    "sharing_kind": "CURRENT" if status["a"] else "RECOVERABLE",
                })
        return rows

    def register_route(
        self,
        job_id: int,
        route_id: str,
        operations: Iterable[tuple[str, str, str, Iterable[tuple[int, int, bool, bool]]]],
        precedences: Iterable[tuple[str, str]],
        reasons: Iterable[str] = (),
    ) -> str:
        """Register a generated route.

        ``operations`` rows are ``(feature_id, method_id, category_id,
        [(machine_id, time, a, h), ...])``.
        """
        job_node = self.job_node(job_id)
        route_node = self.route_node(job_id, route_id)
        self.add_node(
            route_node, "Route",
            job_id=int(job_id), route_id=route_id,
            generation_reasons=list(reasons),
        )
        self.add_edge(job_node, "JOB_HAS_ROUTE", route_node)
        operation_rows = list(operations)
        for feature_id, method_id, category_id, machines in operation_rows:
            op_node = self.operation_node(job_id, route_id, feature_id, method_id)
            self.add_node(
                op_node, "Operation",
                job_id=int(job_id), route_id=route_id,
                feature_id=feature_id, method_id=method_id,
                category_id=category_id,
            )
            self.add_edge(route_node, "ROUTE_CONTAINS_OPERATION", op_node)
            self.add_edge(op_node, "OPERATION_USES_METHOD",
                          self.method_node(method_id))
            self.add_edge(op_node, "OPERATION_OF_CATEGORY",
                          self.category_node(category_id))
            for machine_id, processing_time, a, h in machines:
                self.add_edge(
                    op_node, "OPERATION_CANDIDATE_ON_MACHINE",
                    self.machine_node(machine_id),
                    processing_time=int(processing_time), a=bool(a), h=bool(h),
                )
        for before_key, after_key in precedences:
            self.add_edge(
                self.operation_node(job_id, route_id, *before_key),
                "OPERATION_PRECEDES_OPERATION",
                self.operation_node(job_id, route_id, *after_key),
            )
        return route_node

    # ---- import/export --------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": "ProcessKnowledgeGraph/v1",
            **({"metadata": _jsonable(self.metadata)} if self.metadata else {}),
            "nodes": [
                {
                    "node_id": node.node_id,
                    "node_type": node.node_type,
                    "attributes": _jsonable(node.attributes),
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "subject_id": edge.subject_id,
                    "relation_type": edge.relation_type,
                    "object_id": edge.object_id,
                    "attributes": _jsonable(edge.attributes),
                }
                for edge in self.edges
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProcessKnowledgeGraph":
        graph = cls()
        graph.metadata = dict(payload.get("metadata", {}))
        for row in payload.get("nodes", []):
            graph.add_node(
                row["node_id"], row["node_type"],
                row.get("attributes", {}),
            )
        for row in payload.get("edges", []):
            graph.add_edge(
                row["subject_id"], row["relation_type"], row["object_id"],
                row.get("attributes", {}),
            )
        return graph

    def write_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "ProcessKnowledgeGraph":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )
