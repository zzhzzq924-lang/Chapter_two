"""Exact fixed-route and single-route masks for state-dependent joint actions."""

from copy import deepcopy

from .decision_associations import analyze_decision_associations
from .joint_actions import _query_routes
from .recovery_validation import validate_recovery_solution


REASONS = {
    "TARGET_QUALIFICATION", "BUDGET_EXCHANGE", "Q_OUT_ACTUAL_USER",
    "ROUTE_CURRENT_ACTIVATION", "ROUTE_ALTERNATIVE_ACTIVATION",
    "RECOVERED_QUALIFICATION_LOST_USER",
}
GROUPS = {
    "fixed_y": ("y", True), "released_y": ("y", False),
    "fixed_other_x": ("x", True), "allowed_x": ("x", False),
    "fixed_other_q": ("q", True), "released_q": ("q", False),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pair_id(pair):
    return f"{pair[0]}@M{pair[1]}" if pair is not None else None


def _instance_operations(instance):
    return {
        (job.job_id, route.route_id, op.index): {
            "category_id": op.category_id,
            "candidate_machines": [
                {"machine_id": machine, "processing_time": time,
                 "a": instance.is_currently_qualified(op.category_id, machine),
                 "h": instance.is_recoverable(op.category_id, machine)}
                for machine, time in op.times
            ],
        }
        for job in instance.jobs for route in job.routes for op in route.operations
    }


def _current_value(solution, kind, key):
    if kind == "y":
        return int(solution.route_of_job.get(key[0]) == key[1])
    if kind == "q":
        return int(key in solution.recovered)
    return int(solution.assignment.get(key[:3]) == key[3])


def _model_variables(instance):
    variables = {"y": {}, "x": {}, "q": {}}
    for job in instance.jobs:
        for route in job.routes:
            variables["y"][(job.job_id, route.route_id)] = f"y_j{job.job_id}_{route.route_id}"
            for op in route.operations:
                for machine in op.machines:
                    key = (job.job_id, route.route_id, op.index, machine)
                    variables["x"][key] = f"x_j{job.job_id}_{route.route_id}_o{op.index}_m{machine}"
    for category, machine in instance.recovery_pairs:
        variables["q"][(category, machine)] = f"q_{category}_m{machine}"
    return variables


def _actual_users(solution, operations):
    users = {pair: [] for pair in solution.recovered}
    for key, machine in solution.assignment.items():
        pair = (operations[key]["category_id"], machine)
        if pair in users:
            users[pair].append(key)
    return {pair: sorted(keys) for pair, keys in users.items()}


def alternative_route_machine_domains(
    instance, solution, qin, qout, route_change, *, operations=None,
):
    """Return the exact lightweight new-route x domains used by B masks.

    The result deliberately mirrors only the B-mode route-activation rule:
    fastest currently qualified option, fastest retained-recovery option, and
    the proposed recoverable q_in machine.  It neither builds a full mask nor
    invokes a solver.
    """
    if operations is None:
        operations = _instance_operations(instance)
    job, new_route = route_change
    recovered = set(solution.recovered)
    retained = recovered - ({qout} if qout is not None else set())
    domains = {}
    for key in sorted(key for key in operations if key[:2] == (job, new_route)):
        row = operations[key]
        current_options, recovered_options, target_options = [], [], []
        for candidate in row["candidate_machines"]:
            machine = candidate["machine_id"]
            pair = (row["category_id"], machine)
            if candidate["a"]:
                current_options.append(candidate)
            if pair in retained:
                recovered_options.append(candidate)
            if pair == qin and candidate["h"]:
                target_options.append(candidate)
        selected = []
        for options in (current_options, recovered_options):
            if options:
                selected.append(min(
                    options, key=lambda c: (c["processing_time"], c["machine_id"])
                )["machine_id"])
        selected.extend(candidate["machine_id"] for candidate in target_options)
        domains[key] = tuple(sorted(set(selected)))
    return domains


def _validate_action_state(instance, solution, action, operations):
    """Reject a proposal whose dynamic evidence no longer describes ``solution``."""
    try:
        state = action["state_evidence"]
        related = [tuple(key) for key in action["related_operations"]]
        related_jobs = sorted(action["related_jobs"])
        recovered = set(solution.recovered)
        qout = tuple(action["q_out_key"]) if action.get("q_out_key") is not None else None
        users = _actual_users(solution, operations)
        expected_budget = {
            "B": instance.recovery_limit,
            "used": len(recovered),
            "remaining": instance.recovery_limit - len(recovered),
        }
        expected_routes = {str(job): solution.route_of_job[job] for job in related_jobs}
        expected_assignments = sorted(
            ({"operation_key": list(key), "machine_id": solution.assignment[key]} for key in related),
            key=lambda row: tuple(row["operation_key"]),
        )
        recorded_assignments = sorted(
            state["assignments"], key=lambda row: tuple(row["operation_key"])
        )
        associations = analyze_decision_associations(instance, solution).to_dict()
        current = (
            action["current_routes"] == expected_routes
            and {tuple(pair) for pair in state["current_recovered"]} == recovered
            and recorded_assignments == expected_assignments
            and sorted(tuple(key) for key in state["q_out_actual_users"])
            == users.get(qout, [])
            and action["budget_state"] == expected_budget
            and state["critical"] == associations["critical"]
            and state["machine_loads"] == associations["machines"]
        )
    except (KeyError, TypeError, ValueError, IndexError):
        current = False
    _require(current, "STALE_JOINT_ACTION")


def _release_plan(instance, solution, action, route_change, operations):
    """Apply only the supplied release rules, reused by the static validator."""
    _require(not validate_recovery_solution(instance, solution), "Invalid current solution")
    required = {"q_in_key", "q_out_key", "q_in", "q_out", "budget_state", "state_evidence",
                "target_operations", "related_operations", "related_jobs", "current_routes",
                "candidate_machines", "alternative_routes", "graph_evidence", "data_origin"}
    _require(isinstance(action, dict) and required <= action.keys(), "Missing required action fields")
    _require(isinstance(action["state_evidence"], dict) and {
        "current_recovered", "q_out_actual_users", "exchange_reassignments",
        "assignments", "critical", "machine_loads"
    } <= action["state_evidence"].keys(), "Missing q_out actual user/state evidence")
    _validate_action_state(instance, solution, action, operations)
    qin = tuple(action["q_in_key"])
    qout = tuple(action["q_out_key"]) if action.get("q_out_key") is not None else None
    recovered = set(solution.recovered)
    _require(qin in instance.recovery_pairs and qin not in recovered, "Invalid q_in qualification")
    _require(qout is None or qout in recovered, "Invalid q_out qualification")
    _require(action.get("q_in") == _pair_id(qin) and action.get("q_out") == _pair_id(qout), "Qualification ID/key mismatch")
    expected_budget = {"B": instance.recovery_limit, "used": len(recovered),
                       "remaining": instance.recovery_limit - len(recovered)}
    _require(action.get("budget_state") == expected_budget, "Stale action budget state")
    _require(qout is not None or expected_budget["remaining"] > 0, "Full budget requires q_out")
    state = action["state_evidence"]
    _require({tuple(p) for p in state["current_recovered"]} == recovered, "Stale action recovery state")
    users = _actual_users(solution, operations)
    out_users = users.get(qout, [])
    recorded_users = [tuple(key) for key in state["q_out_actual_users"]]
    _require(sorted(recorded_users) == out_users, "Missing/duplicate q_out actual users")
    target = [tuple(key) for key in action["target_operations"]]
    potential = [key for key, row in operations.items() if row["category_id"] == qin[0]
                 and qin[1] in {c["machine_id"] for c in row["candidate_machines"]}]
    _require(len({key[0] for key in potential}) >= 2, "q_in has no cross-job shared relationship")
    expected_target = sorted(key for key in potential if solution.route_of_job[key[0]] == key[1])
    _require(target and sorted(target) == expected_target, "Target operations differ from current routes")
    related = sorted(set(target) | set(out_users))
    _require(sorted(tuple(k) for k in action["related_operations"]) == related, "Action related operations mismatch")
    _require(sorted(action["related_jobs"]) == sorted({k[0] for k in related}), "Action related jobs mismatch")
    for job in action["related_jobs"]:
        _require(action["current_routes"].get(str(job)) == solution.route_of_job[job], "Stale action current route")

    free = {"y": {}, "x": {}, "q": {}}

    def release(kind, key, reason):
        free[kind].setdefault(key, set()).add(reason)

    release("q", qin, "TARGET_QUALIFICATION")
    if qout is not None:
        release("q", qout, "BUDGET_EXCHANGE")
    for key in target:
        for machine in (solution.assignment[key], qin[1]):
            release("x", (*key, machine), "TARGET_QUALIFICATION")
    reassignments = state["exchange_reassignments"]
    _require(sorted(tuple(r["operation_key"]) for r in reassignments) == out_users,
             "Missing/duplicate q_out exchange reassignments")
    for row in reassignments:
        key = tuple(row["operation_key"])
        current = solution.assignment[key]
        alternative = row.get("alternative_machine")
        options = {c["machine_id"]: c for c in operations[key]["candidate_machines"]}
        _require(row.get("current_machine") == current, "Stale q_out current assignment")
        _require(alternative in options and alternative != current, "Missing/invalid q_out alternative machine")
        option = options[alternative]
        pair = (operations[key]["category_id"], alternative)
        _require(option["a"] or pair in recovered - {qout}, "q_out alternative requires new recovery")
        for machine in (current, alternative):
            release("x", (*key, machine), "Q_OUT_ACTUAL_USER")

    expected_allowed = {}
    for key in related:
        expected_allowed[key] = {k[3] for k in free["x"] if k[:3] == key}
    candidates = action["candidate_machines"]
    _require(len(candidates) == len(related), "Missing/duplicate action candidate machines")
    _require({tuple(r["operation_key"]) for r in candidates} == set(related), "Action candidate operation mismatch")
    for row in candidates:
        key = tuple(row["operation_key"])
        _require(set(row["allowed_machines"]) == expected_allowed[key], "Action candidate machines mismatch")

    route_evidence = None
    if route_change is not None:
        _require(isinstance(route_change, (list, tuple)) and len(route_change) == 2, "Invalid route_change")
        job, new_route = route_change
        _require(job in solution.route_of_job, "Invalid route job")
        old_route = solution.route_of_job[job]
        alternatives = action["alternative_routes"].get(str(job), [])
        _require(new_route != old_route and any(r["route_id"] == new_route for r in alternatives),
                 "Invalid route: not an action alternative")
        _require(new_route in instance.job(job).route_ids, "Invalid instance route")
        new_keys = sorted(key for key in operations if key[:2] == (job, new_route))
        useful_target = any(key in potential for key in new_keys)
        releases_out_user = any(key[0] == job for key in out_users)
        _require(useful_target or releases_out_user, "NO_ROUTE_CANDIDATE: neither target use nor q_out user route")
        route_evidence = {"job_id": job, "old_route": old_route, "new_route": new_route,
                          "target_use_condition": useful_target, "q_out_user_condition": releases_out_user,
                          "new_operation_machines": []}
        release("y", (job, old_route), "ROUTE_CURRENT_ACTIVATION")
        release("y", (job, new_route), "ROUTE_ALTERNATIVE_ACTIVATION")
        for key, machine in solution.assignment.items():
            if key[:2] == (job, old_route):
                release("x", (*key, machine), "ROUTE_CURRENT_ACTIVATION")
        domains = alternative_route_machine_domains(
            instance, solution, qin, qout, route_change, operations=operations,
        )
        for key in new_keys:
            selected = list(domains[key])
            _require(selected, f"UNSUPPORTED_ROUTE: no usable machine for {key}")
            for machine in selected:
                release("x", (*key, machine), "ROUTE_ALTERNATIVE_ACTIVATION")
            route_evidence["new_operation_machines"].append({"operation_key": list(key), "allowed_machines": selected})

    closure_evidence = []
    for pair in sorted(recovered):
        guaranteed = []
        for key in users[pair]:
            current_machine = solution.assignment[key]
            candidate = next(c for c in operations[key]["candidate_machines"] if c["machine_id"] == current_machine)
            if key[:2] not in free["y"] and (*key, current_machine) not in free["x"] and (
                candidate["a"] or (candidate["h"] and pair in recovered)
            ):
                guaranteed.append(key)
        if not guaranteed:
            release("q", pair, "RECOVERED_QUALIFICATION_LOST_USER")
        closure_evidence.append({"qualification_key": list(pair), "actual_users": [list(k) for k in users[pair]],
                                 "guaranteed_retained_users": [list(k) for k in guaranteed],
                                 "released_due_to_lost_user": not bool(guaranteed)})
    return free, {"route_change": route_evidence, "recovered_qualification_users": closure_evidence,
                  "q_out_actual_users": [list(k) for k in out_users], "budget": expected_budget}


def build_joint_action_mask(graph, instance, current_solution, action, route_change=None):
    """Return a complete exact mask using the supplied action and release rules."""
    _require(graph.metadata.get("instance_id") == instance.instance_id, "Graph instance mismatch")
    try:
        routes, operations = _query_routes(graph, instance)
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Invalid graph/instance mapping: {error}") from error
    for job in instance.jobs:
        for route in job.routes:
            route_node = graph.route_node(job.job_id, route.route_id)
            queried = graph.neighbors(route_node, "ROUTE_CONTAINS_OPERATION")
            op_ids = {n.node_id for n in queried}
            _require(all(e.object_id in op_ids for oid in op_ids
                         for e in graph.edges_of(oid, "OPERATION_PRECEDES_OPERATION")),
                     "Graph route precedence crosses route boundary")
            actual_precedence = {
                (graph.node(e.subject_id).attributes["operation_index"], graph.node(e.object_id).attributes["operation_index"])
                for oid in op_ids for e in graph.edges_of(oid, "OPERATION_PRECEDES_OPERATION")
                if e.object_id in op_ids
            }
            _require(actual_precedence == set(route.precedence_pairs), "Graph/instance route precedence mismatch")
            for node in queried:
                key = (job.job_id, route.route_id, node.attributes["operation_index"])
                for candidate in graph.operation_candidate_machines(node.node_id):
                    status = graph.qualification_status(operations[key]["category_id"], candidate["machine_id"])
                    _require(candidate["a"] == status["a"] and candidate["h"] == status["h"],
                             "Graph candidate/qualification mismatch")
    free, evidence = _release_plan(instance, current_solution, action, route_change, operations)
    for job in action["related_jobs"]:
        expected = [r for r in routes[job] if r["route_id"] != current_solution.route_of_job[job]]
        _require(action["alternative_routes"].get(str(job)) == expected, "Action alternative routes differ from graph")
    for node_id in action["graph_evidence"]["node_ids"]:
        _require(node_id in graph.nodes, "Action graph node missing")
    for relation in action["graph_evidence"]["relation_keys"]:
        _require(graph.edges_of(relation["subject_id"], relation["relation_type"], relation["object_id"]),
                 "Action graph relation missing")
    mask = {group: [] for group in GROUPS}
    mask.update(instance_id=instance.instance_id, action=deepcopy(action),
                route_change=list(route_change) if route_change is not None else None,
                timing_mode="global_resequence", release_reasons=[], dependency_evidence=evidence,
                data_origin=deepcopy(action["data_origin"]))
    for kind, variables in _model_variables(instance).items():
        for key, symbol in sorted(variables.items()):
            current = _current_value(current_solution, kind, key)
            row = {"variable_type": kind, "model_key": list(key), "model_symbol": symbol, "current_value": current}
            if key in free[kind]:
                reasons = sorted(free[kind][key])
                row.update(allowed_values=[0, 1], release_reason=reasons[0], release_reasons=reasons)
                mask["release_reasons"].append({"variable_type": kind, "model_key": list(key), "reasons": reasons})
                if kind == "x":
                    row["allowed_machines"] = sorted(k[3] for k in free["x"] if k[:3] == key[:3])
                    row["operation_key"] = list(key[:3])
                    row["machine_id"] = key[3]
                group = {"y": "released_y", "x": "allowed_x", "q": "released_q"}[kind]
            else:
                row["fixed_value"] = current
                group = {"y": "fixed_y", "x": "fixed_other_x", "q": "fixed_other_q"}[kind]
            mask[group].append(row)
    mask["static_validation"] = validate_joint_action_mask(instance, current_solution, mask)
    return mask


def validate_joint_action_mask(instance, current_solution, mask):
    """Raise ValueError on invalid coverage, releases, values or dependencies."""
    _require(mask.get("instance_id") == instance.instance_id, "Mask instance mismatch")
    _require(mask.get("timing_mode") == "global_resequence", "Mask timing mismatch")
    expected, evidence = _release_plan(instance, current_solution, mask["action"], mask.get("route_change"),
                                       _instance_operations(instance))
    variables = _model_variables(instance)
    seen = {kind: set() for kind in variables}
    actual_free = {kind: set() for kind in variables}
    actual_reasons = []
    for group, (kind, fixed) in GROUPS.items():
        _require(isinstance(mask.get(group), list), f"Missing group {group}")
        for row in mask[group]:
            key = tuple(row["model_key"])
            _require(key in variables[kind] and key not in seen[kind], f"Missing/duplicate variable {kind} {key}")
            seen[kind].add(key)
            _require(row["variable_type"] == kind and row["model_symbol"] == variables[kind][key], "Variable ID mapping mismatch")
            current = _current_value(current_solution, kind, key)
            _require(type(row["current_value"]) is int and row["current_value"] == current, "Current value mismatch")
            if fixed:
                _require(type(row.get("fixed_value")) is int and row["fixed_value"] == current, "Fixed value conflict")
            else:
                _require(row.get("allowed_values") == [0, 1] and all(type(v) is int for v in row["allowed_values"]), "Invalid released Boolean domain")
                actual_free[kind].add(key)
                reasons = row.get("release_reasons", [])
                _require(reasons and set(reasons) <= REASONS and set(reasons) == expected[kind].get(key), "Invalid release reasons")
                _require(row.get("release_reason") in reasons, "Invalid primary release reason")
                actual_reasons.append({"variable_type": kind, "model_key": list(key), "reasons": reasons})
                if kind == "x":
                    allowed = sorted(k[3] for k in expected["x"] if k[:3] == key[:3])
                    _require(row.get("allowed_machines") == allowed, "Invalid allowed x machines")
    _require(all(seen[kind] == set(variables[kind]) for kind in variables), "Incomplete variable coverage")
    _require(all(actual_free[kind] == set(expected[kind]) for kind in variables), "Unauthorized/missing released variables")
    _require(mask.get("release_reasons") == actual_reasons, "Release reason ledger mismatch")
    _require(mask.get("dependency_evidence") == evidence, "Dependency evidence/budget mismatch")
    return {"valid": True, "current_solution_allowed": True, "budget_B": instance.recovery_limit,
            "counts": {group: len(mask[group]) for group in GROUPS}, "cp_sat_feasibility_proof": False}
