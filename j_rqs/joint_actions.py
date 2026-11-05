"""State-dependent joint proposals over an existing ProcessKnowledgeGraph."""
from .decision_associations import analyze_decision_associations
from .recovery_validation import validate_recovery_solution


def select_alternative_machine(machine_times):
    """N-D1 rule: minimum processing time, then minimum machine ID."""
    return min(machine_times, key=lambda machine: (machine_times[machine], machine))


def _qualification_id(pair):
    return f"{pair[0]}@M{pair[1]}"


def _query_routes(graph, instance):
    """Query and check the complete supplied graph without recreating it."""
    routes = {}
    operations = {}
    for job_node in graph.nodes_of_type("Job"):
        job_id = job_node.attributes["job_id"]
        job = instance.job(job_id)
        route_nodes = graph.neighbors(job_node.node_id, "JOB_HAS_ROUTE")
        if {n.attributes["route_id"] for n in route_nodes} != set(job.route_ids):
            raise ValueError(f"Incomplete graph routes for job {job_id}")
        routes[job_id] = []
        for route_node in route_nodes:
            route_id = route_node.attributes["route_id"]
            instance_route = job.route(route_id)
            rows = []
            for operation in graph.neighbors(route_node.node_id, "ROUTE_CONTAINS_OPERATION"):
                key = (job_id, route_id, operation.attributes["operation_index"])
                category_nodes = graph.neighbors(operation.node_id, "OPERATION_OF_CATEGORY")
                if len(category_nodes) != 1 or key in operations:
                    raise ValueError(f"Ambiguous graph operation {key}")
                category_id = category_nodes[0].attributes["category_id"]
                original = instance_route.operation(key[2])
                candidates = graph.operation_candidate_machines(operation.node_id)
                if category_id != original.category_id or len(candidates) != len(original.times) or {
                    (c["machine_id"], c["processing_time"]) for c in candidates
                } != set(original.times):
                    raise ValueError(f"Graph/instance operation mismatch {key}")
                for candidate in candidates:
                    machine = candidate["machine_id"]
                    status = graph.qualification_status(category_id, machine)
                    if status["a"] != instance.is_currently_qualified(category_id, machine) or status["h"] != instance.is_recoverable(category_id, machine):
                        raise ValueError(f"Graph/instance qualification mismatch {category_id} {machine}")
                    candidate.update(qualification_id=_qualification_id((category_id, machine)),
                                     qualification_node_id=graph.qualification_node(category_id, machine),
                                     a=status["a"], h=status["h"])
                row = {"operation_key": list(key), "graph_node_id": operation.node_id,
                       "category_id": category_id, "category_node_id": category_nodes[0].node_id,
                       "candidate_machines": candidates}
                rows.append(row)
                operations[key] = row
            if {r["operation_key"][2] for r in rows} != {o.index for o in instance_route.operations}:
                raise ValueError(f"Incomplete graph operations for {route_id}")
            routes[job_id].append({"route_id": route_id, "graph_node_id": route_node.node_id,
                                  "operations": sorted(rows, key=lambda r: r["operation_key"][2])})
    if set(routes) != {j.job_id for j in instance.jobs}:
        raise ValueError("Incomplete graph jobs")
    return routes, operations


def propose_joint_actions(graph, instance, current_solution):
    """Query static facts and combine them with this call's current decisions.

    Returns proposals with Boolean qualification and assignment alternatives.
    All routes remain descriptive. The graph and current solution are read-only.
    """
    if graph.metadata.get("instance_id") != instance.instance_id:
        raise ValueError("Graph instance_id mismatch")
    violations = validate_recovery_solution(instance, current_solution)
    if violations:
        raise ValueError(f"Invalid current solution: {violations}")
    routes, operations = _query_routes(graph, instance)
    associations = analyze_decision_associations(instance, current_solution, graph=graph)
    recovered = set(current_solution.recovered)
    remaining = instance.recovery_limit - len(recovered)
    current_operations = {key: row for key, row in operations.items()
                          if current_solution.route_of_job[key[0]] == key[1]}
    users = {}
    for key, row in current_operations.items():
        pair = (row["category_id"], current_solution.assignment[key])
        if pair in recovered:
            users.setdefault(pair, []).append(key)

    # Precompute supported exchange dependencies solely from current actual users.
    exchanges = []
    if remaining > 0:
        exchanges.append((None, [], []))
    else:
        for qout in sorted(recovered):
            actual_users = sorted(users.get(qout, []))
            reassignment = []
            supported = True
            for key in actual_users:
                available = {}
                row = current_operations[key]
                for candidate in row["candidate_machines"]:
                    machine = candidate["machine_id"]
                    pair = (row["category_id"], machine)
                    if machine != current_solution.assignment[key] and (
                        candidate["a"] or pair in recovered - {qout}
                    ):
                        available[machine] = candidate["processing_time"]
                if not available:
                    supported = False
                    break
                alternative = select_alternative_machine(available)
                reassignment.append({"operation_key": list(key), "graph_node_id": row["graph_node_id"],
                    "current_machine": current_solution.assignment[key], "alternative_machine": alternative,
                    "allowed_machines": [current_solution.assignment[key], alternative],
                    "A_alternatives": [{"machine_id": m, "processing_time": t} for m, t in sorted(available.items())],
                    "selection_rule": "minimum processing time then machine ID"})
            if supported:
                exchanges.append((qout, actual_users, reassignment))

    actions = []
    for qualification in sorted(graph.nodes_of_type("Qualification"), key=lambda n: n.node_id):
        attrs = qualification.attributes
        qin = (attrs["category_id"], attrs["machine_id"])
        status = graph.qualification_status(*qin)
        if not status["h"] or status["a"] or qin in recovered:
            continue
        potential = [row for row in operations.values() if row["category_id"] == qin[0]
                     and any(c["machine_id"] == qin[1] for c in row["candidate_machines"])]
        potential_jobs = sorted({row["operation_key"][0] for row in potential})
        if len(potential_jobs) < 2:
            continue
        shared = graph.shared_qualification(qin[0], [row["graph_node_id"] for row in potential])
        if not any(row["machine_id"] == qin[1] and row["h"] for row in shared):
            raise ValueError(f"Shared qualification query mismatch {qin}")
        target_keys = sorted(tuple(row["operation_key"]) for row in potential
                             if current_solution.route_of_job[row["operation_key"][0]] == row["operation_key"][1])
        if not target_keys:
            continue
        for qout, actual_users, reassignments in exchanges:
            # The fixed-route prototype cannot combine conflicting requirements
            # on the same operation. Preserve this N-D1 eligibility condition.
            if set(target_keys) & set(actual_users):
                continue
            keys = sorted(set(target_keys) | set(actual_users))
            related_jobs = sorted({key[0] for key in keys})
            candidates = [{"operation_key": list(key), "role": "TARGET_QUALIFICATION",
                "allowed_machines": list(dict.fromkeys([current_solution.assignment[key], qin[1]])),
                "graph_candidates": operations[key]["candidate_machines"]} for key in target_keys]
            candidates.extend({"operation_key": r["operation_key"], "role": "EXCHANGE_USER_REASSIGNMENT",
                "allowed_machines": r["allowed_machines"],
                "graph_candidates": operations[tuple(r["operation_key"])]["candidate_machines"]} for r in reassignments)
            alternative_routes = {str(job): [route for route in routes[job]
                if route["route_id"] != current_solution.route_of_job[job]] for job in related_jobs}
            evidence_nodes = {qualification.node_id}
            for job in related_jobs:
                evidence_nodes.add(graph.job_node(job))
                for route in routes[job]:
                    evidence_nodes.add(route["graph_node_id"])
                    for row in route["operations"]:
                        evidence_nodes.update([row["graph_node_id"], row["category_node_id"]])
                        for c in row["candidate_machines"]:
                            evidence_nodes.update([graph.machine_node(c["machine_id"]), c["qualification_node_id"]])
            if qout is not None:
                evidence_nodes.add(graph.qualification_node(*qout))
            edges = [{"subject_id": e.subject_id, "relation_type": e.relation_type, "object_id": e.object_id}
                     for e in graph.edges if e.subject_id in evidence_nodes and e.object_id in evidence_nodes]
            actions.append({"q_in": _qualification_id(qin), "q_out": _qualification_id(qout) if qout else None,
                "q_in_key": list(qin), "q_out_key": list(qout) if qout else None,
                "related_jobs": related_jobs, "related_operations": [list(key) for key in keys],
                "target_operations": [list(key) for key in target_keys],
                "current_routes": {str(job): current_solution.route_of_job[job] for job in related_jobs},
                "alternative_routes": alternative_routes, "candidate_machines": candidates,
                "budget_state": {"B": instance.recovery_limit, "used": len(recovered), "remaining": remaining},
                "graph_evidence": {"node_ids": sorted(evidence_nodes), "relation_keys": edges,
                    "shared_qualification_query": shared, "potential_shared_job_ids": potential_jobs},
                "state_evidence": {"current_recovered": [list(p) for p in sorted(recovered)],
                    "q_out_actual_users": [list(key) for key in actual_users], "exchange_reassignments": reassignments,
                    "assignments": [{"operation_key": list(key), "machine_id": current_solution.assignment[key]} for key in keys],
                    "critical": associations.to_dict()["critical"], "machine_loads": associations.to_dict()["machines"]},
                "data_origin": {"static_relations": graph.metadata.get("origin"), "dynamic_decisions": "current_solution",
                    "qualification_provenance": graph.metadata.get("instance_tags", []), "upstream_rules_inferred": False},
                "forced_exchange": False, "route_switch_selected": False})
    return actions
