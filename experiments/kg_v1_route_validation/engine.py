"""Auditable single-part generation on the existing typed knowledge graph."""
from collections import Counter
from dataclasses import asdict
from graphlib import TopologicalSorter, CycleError
from itertools import product
from time import perf_counter_ns

from j_rqs.process_knowledge_graph import (
    FeatureDemand, JobDemand, MethodSpec, ProcessKnowledgeGraph, ProcessRuleSet,
    QualificationSpec, method_match,
)
from j_rqs.recovery_model import ProcessCategory, RecoveryMachine
from j_rqs.route_reasoning import (
    CandidateOperation, MachineOption, RouteCandidate, RouteGenerationResult,
    build_recovery_instance_from_candidates,
)
from j_rqs.phase5_generator import instance_from_dict, instance_to_dict

CHECKS = ("cover", "rule", "dag", "resource")


def build(data):
    methods = data["methods"]
    job = JobDemand(1, tuple(
        FeatureDemand(f, v["kind"], v["grade"], v["surface"], v["material"])
        for f, v in data["features"].items()))
    # ProcessKnowledgeGraph.build requires prerequisite nodes to exist first.
    order = TopologicalSorter({m: v["requires"] for m, v in methods.items()})
    try:
        ids = list(order.static_order())
    except CycleError as exc:
        raise ValueError("prerequisite cycle") from exc
    if set(ids) != set(methods):
        raise ValueError(f"unknown prerequisite {set(ids) - set(methods)}")
    specs = []
    for m in ids:
        v = methods[m]
        specs.append(MethodSpec(m, v["name"], v["category"], frozenset([v["kind"]]),
                                v["grade"], v["surface"],
                                frozenset([v["material"]]) if v["material"] else frozenset(),
                                tuple(v["requires"])))
    machines = data["machines"]
    categories = sorted({v["category"] for v in methods.values()} |
                        {r for row in machines.values() for r in row})
    if any(s not in ("A", "H", "U") for row in machines.values() for s in row.values()):
        raise ValueError("invalid qualification state")
    rules = ProcessRuleSet(
        tuple(ProcessCategory(r, "仿真加工", r) for r in categories), tuple(specs),
        tuple(RecoveryMachine(k, f"M{k}", frozenset(row)) for k, row in machines.items()),
        tuple(QualificationSpec(r, k, s == "A", s == "H")
              for k, row in machines.items() for r, s in row.items()),
        tuple((m, k, t) for m, v in methods.items() for k, t in v["times"].items()),
        tuple(data["before"]))
    graph = ProcessKnowledgeGraph.build(rules, [job])
    graph.metadata.update(source="constructed", time_unit="s", title=data["title"])
    for rel, head, tail in [
        ("FEATURE_CAN_USE", "Feature", "Method"),
        ("INCOMPATIBLE", "Method", "Method"),
        ("METHOD_CONTAINS_OPERATION", "Method", "Operation"),
        ("METHOD_NEEDS_OPERATION", "Method", "Operation"),
    ]:
        node = "schema:Relation:" + rel
        graph.add_node(node, "RelationType", name=rel, domain=head, range=tail)
        graph.add_edge(node, "SCHEMA_DOMAIN", "schema:Entity:" + head)
        graph.add_edge(node, "SCHEMA_RANGE", "schema:Entity:" + tail)
    for f, row in data["features"].items():
        for m in sorted(set(row["choices"])):
            graph.add_edge(graph.feature_node(1, f), "FEATURE_CAN_USE", graph.method_node(m))
    for left, right in data["conflicts"]:
        graph.add_edge(graph.method_node(left), "INCOMPATIBLE", graph.method_node(right))
    return graph, rules, job


def related(g, node, rel, attr):
    return {n.attributes[attr] for n in g.neighbors(node, rel)}


def matches(g, rules, job):
    options, log = {}, []
    for feature in job.features:
        f = feature.feature_id
        fn = g.feature_node(job.job_id, f)
        linked = related(g, fn, "FEATURE_CAN_USE", "method_id")
        allowed = set(g.allowed_method_ids(job.job_id, f))
        options[f] = sorted(linked & allowed)
        for m in sorted(linked | allowed):
            log.append(dict(feature=f, method=m, retained=m in options[f],
                            reasons=(method_match(rules.method(m), feature)[1] if m in linked
                                     else ("NO_FEATURE_CAN_USE_EDGE",))))
    return options, log


def resources(g, m):
    category = g.method_category(m)
    options, rows = [], []
    for row in g.candidate_machines_for_method(m):
        k = row["machine_id"]
        if category not in related(g, g.machine_node(k), "MACHINE_HAS_BASIC_CATEGORY", "category_id"):
            raise ValueError("machine lacks basic capability")
        rows.append(dict(row, qualification=g.qualification_node(category, k)))
        if row["usable"]:
            options.append(MachineOption(k, row["processing_time"], row["a"], row["h"]))
    return tuple(options), rows


def expand(g, job_id, choice):
    stack = sorted(choice.items(), reverse=True)
    selected = set(stack)
    additions, edges = [], set()
    while stack:
        f, m = stack.pop()
        for pre in g.prerequisites_of(m):
            edges.add(((f, pre), (f, m)))
            if (f, pre) not in selected:
                stack.append((f, pre))
                selected.add((f, pre))
                additions.append(dict(feature=f, required_by=m, added=pre))
    ops, audit = [], []
    for f, m in sorted(selected):
        for after in g.method_precedences(m):
            edges.update(((f, m), key) for key in selected if key[1] == after)
        usable, rows = resources(g, m)
        ops.append(CandidateOperation(f, m, g.method_category(m), usable))
        audit.append(dict(feature=f, method=m, candidates=rows))
    return RouteCandidate(job_id, tuple(ops), tuple(sorted(edges))), additions, audit


def validate(g, choice, route):
    """Check a submitted route, never repairing it during validation."""
    errors = {test: [] for test in CHECKS}
    keys = {op.key for op in route.operations}
    job = g.job_node(route.job_id)
    required = related(g, job, "JOB_HAS_FEATURE", "feature_id")
    if set(choice) != required or {f for f, m in keys} != required:
        errors["cover"].append("FEATURE_COVERAGE")
    if len(keys) != len(route.operations):
        errors["rule"].append("DUPLICATE_OPERATION")
    expected = set()
    for f in sorted(required):
        fn = g.feature_node(route.job_id, f)
        reqs = g.neighbors(fn, "FEATURE_HAS_REQUIREMENT")
        m = choice.get(f)
        if len(reqs) != 1 or (f, m) not in keys or m not in g.allowed_method_ids(route.job_id, f):
            errors["cover"].append(f"UNMET_REQUIREMENT:{f}")
        if (m not in related(g, fn, "FEATURE_CAN_USE", "method_id")
                or m not in g.allowed_method_ids(route.job_id, f)):
            errors["rule"].append(f"METHOD_NOT_APPLICABLE:{f}:{m}")
            continue
        pending = [m]
        while pending:
            step = pending.pop()
            if (f, step) not in expected:
                expected.add((f, step))
                pending.extend(g.prerequisites_of(step))
    if expected != keys:
        errors["rule"].append("MISSING_PREREQUISITE_OR_UNRELATED_OPERATION")
    edges = set(route.precedences)
    if any(a not in keys or b not in keys or a == b for a, b in edges):
        errors["dag"].append("INVALID_EDGE_OR_SELF_LOOP")
    elif route.has_cycle():
        errors["dag"].append("CYCLE")
    closure = set() if errors["dag"] else route.precedence_closure()
    required_edges = set()
    for op in route.operations:
        f, m = op.key
        mid = g.method_node(m)
        if mid not in g.nodes or f not in required:
            errors["rule"].append(f"UNKNOWN_OPERATION:{op.key}")
            continue
        attr = g.node(mid).attributes
        req = g.node(g.requirement_node(route.job_id, f)).attributes
        if (op.category_id != g.method_category(m) or req["feature_type"] not in attr["feature_types"]
                or (attr["supported_materials"] and req["material"] not in attr["supported_materials"])):
            errors["rule"].append(f"OPERATION_MISMATCH:{op.key}")
        if related(g, mid, "INCOMPATIBLE", "method_id") & {b for a, b in keys}:
            errors["rule"].append(f"CLAMP_CONFLICT:{m}")
        needs = {((f, p), op.key) for p in g.prerequisites_of(m)}
        needs.update((op.key, k) for k in keys if k[1] in g.method_precedences(m))
        required_edges.update(needs)
        if not errors["dag"] and not needs.issubset(closure):
            errors["rule"].append(f"MISSING_REQUIRED_ORDER:{op.key}")
        usable, _ = resources(g, m)
        if not usable or set(op.machines) != set(usable):
            errors["resource"].append(f"EMPTY_OR_INCORRECT_MACHINE_SET:{op.key}")
    if not errors["dag"] and not errors["rule"]:
        implied = RouteCandidate(route.job_id, route.operations, tuple(required_edges))
        if not closure.issubset(implied.precedence_closure()):
            errors["rule"].append("UNSUPPORTED_EXTRA_ORDER")
    return errors


def signature(choice, route):
    return (tuple(sorted(choice.items())), *route.semantic_signature())


def describe(g, choice, route, index):
    # A topological display index is not a new precedence edge.
    order = TopologicalSorter({op.key: sorted(a for a, b in route.precedences if b == op.key)
                               for op in route.operations})
    ids = {k: f"O{route.job_id}{index}{i}" for i, k in enumerate(order.static_order(), 1)}
    rid = f"P{route.job_id}{index}"
    g.register_route(route.job_id, rid, [
        (op.feature_id, op.method_id, op.category_id,
         [(v.machine_id, v.processing_time, v.currently_qualified, v.recoverable) for v in op.machines])
        for op in route.operations], route.precedences)
    ops = []
    for key, label in ids.items():
        op = route.operation(key)
        oid = g.operation_node(route.job_id, rid, *key)
        g.add_edge(g.method_node(key[1]), "METHOD_CONTAINS_OPERATION", oid, display_id=label)
        for p in g.prerequisites_of(key[1]):
            g.add_edge(g.method_node(key[1]), "METHOD_NEEDS_OPERATION",
                       g.operation_node(route.job_id, rid, key[0], p))
        ops.append(dict(id=label, graph_id=oid, name=g.node(g.method_node(key[1])).attributes["name"],
                        **asdict(op), basic_options=resources(g, key[1])[1]))
    return dict(job=route.job_id, route=rid, methods=choice, operations=ops,
                dag=[[ids[a], ids[b]] for a, b in route.precedences])


def generate(data):
    g, rules, job = build(data)
    start = perf_counter_ns()
    choices, log = matches(g, rules, job)
    counts = Counter()
    candidates, accepted, seen = [], {}, set()
    for values in product(*choices.values()):
        counts["initial_method_combinations"] += 1
        choice = dict(zip(choices, values))
        route, added, audit = expand(g, job.job_id, choice)
        counts["generated_candidates"] += 1
        counts["added_prerequisite_operations"] += len(added)
        errors = validate(g, choice, route)
        sig = signature(choice, route)
        why = next((k for k in CHECKS if errors[k]), None)
        if sig in seen:
            result = "removed_duplicates"
        elif why:
            result = "rejected_by_" + why
        else:
            result = "valid_routes"
            accepted[sig] = (choice, route)
        seen.add(sig)
        counts[result] += 1
        candidates.append(dict(choice=choice, prerequisites=added, resources=audit,
                               route=asdict(route), errors=errors, result=result))
    routes = [describe(g, c, r, i) for i, (c, r) in enumerate(accepted.values(), 1)]
    elapsed = (perf_counter_ns() - start) / 1e6
    fields = ["initial_method_combinations", "generated_candidates",
              "added_prerequisite_operations", "removed_duplicates",
              *["rejected_by_" + k for k in CHECKS], "valid_routes"]
    metrics = {k: counts[k] for k in fields}
    metrics.update(unique_candidates=len(seen), generation_time_ms=elapsed)
    return dict(graph=g, rules=rules, job=job, metrics=metrics, routes=routes, accepted=accepted,
                trace=dict(options=choices, matches=log, candidates=candidates))


def convert(name, result):
    valid = tuple(r for c, r in result["accepted"].values())
    bundle = RouteGenerationResult(1, valid)
    obj = build_recovery_instance_from_candidates(result["rules"], {1: bundle}, 1, name)
    payload = instance_to_dict(obj)
    loaded = instance_from_dict(payload)
    mapping = {}
    for desc, src, dst in zip(result["routes"], valid, loaded.job(1).routes, strict=True):
        keys = {o.index: (o.feature_id, o.method_id) for o in dst.operations}
        assert len(keys) == len(src.operations)
        assert {(keys[a], keys[b]) for a, b in dst.precedence_pairs} == set(src.precedences)
        for op in dst.operations:
            original = src.operation(keys[op.index])
            assert original.category_id == op.category_id
            assert set(loaded.usable_machines(op)) == set(op.machines)
            assert {(v.machine_id, v.processing_time, v.currently_qualified, v.recoverable)
                    for v in original.machines} == {
                (k, t, loaded.is_currently_qualified(op.category_id, k),
                 loaded.is_recoverable(op.category_id, k)) for k, t in op.times}
        mapping[desc["route"]] = dict(route=dst.route_id, indices={
            op["id"]: next(i for i, k in keys.items() if k == (op["feature_id"], op["method_id"]))
            for op in desc["operations"]})
    return dict(instance=payload, mapping=mapping)
