"""Build only one qualification dependency subgraph, without invoking a solver."""
import csv
import hashlib
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POOL = ROOT / 'work/phase5_m2_state_pool'
TARGET = 'ipps_shared_002@M9'
CATEGORY, MACHINE = 'ipps_shared_002', 9
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.recovery_validation import validate_recovery_solution


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def main():
    graph_path = OUT / 'dependency_subgraph.json'
    log_path = OUT / 'dependency_build_log.json'
    if graph_path.exists() or log_path.exists():
        raise FileExistsError('Output exists; refusing overwrite')
    log = {'target_qualification': TARGET, 'errors': [], 'mapping_validation_ok': False,
           'node_count': 0, 'relation_count': 0, 'relation_origin': 'instance_snapshot',
           'kg_snapshot_used': False,
           'module_reuse': 'ProcessKnowledgeGraph typed storage and node-ID helpers',
           'mapping_method': 'explicit instance tuple keys; solver source reviewed; no model instantiated'}
    try:
        protocol_path = POOL / 'build_protocol.json'
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        instance_path = Path(protocol['instance_path'])
        state_path = POOL / 'states/state_00.json'
        log['input_hashes'] = {str(p): sha(p) for p in (protocol_path, instance_path, state_path, POOL / 'state_pool_manifest.csv')}
        assert sha(instance_path) == protocol['instance_sha256'], 'Instance SHA-256 mismatch'
        wrapper = json.loads(instance_path.read_text(encoding='utf-8'))
        instance = instance_from_dict(wrapper.get('instance', wrapper))
        solution = solution_from_dict(json.loads(state_path.read_text(encoding='utf-8')))
        with (POOL / 'state_pool_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['state_id'] == 'state_00']
        assert len(rows) == 1 and sha(state_path) == rows[0]['file_sha256'], 'State file SHA-256 mismatch'
        assert canonical_hash(solution_to_dict(solution)) == rows[0]['solution_sha256'] == protocol['shared_solution_sha256'], 'State solution SHA-256 mismatch'
        assert not validate_recovery_solution(instance, solution), 'Independent state validation failed'
        assert instance.instance_id == 'KIM02_SHARED_B3_SHARED', 'Unexpected instance'
        instance.category(CATEGORY); instance.machine(MACHINE)
        assert TARGET == CATEGORY + '@M' + str(MACHINE), 'Target mapping mismatch'
        assert instance.has_basic_capability(MACHINE, CATEGORY), 'Target basic capability absent'
        assert instance.is_recoverable(CATEGORY, MACHINE), 'Target recoverable pair absent'
        log.update(instance_id=instance.instance_id, target_mapping={'category_id': CATEGORY, 'machine_id': MACHINE},
                   solution_sha256=canonical_hash(solution_to_dict(solution)))
        graph = ProcessKnowledgeGraph()
        bindings = {}
        model_ref = 'j_rqs/recovery_solver.py::solve_recovery_instance'

        def node(nid, kind, source, binding=None, **attrs):
            if nid not in graph.nodes:
                graph.add_node(nid, kind, source=source, origin='instance_snapshot' if source == 'instance' else source, **attrs)
                if binding is not None:
                    bindings[nid] = binding
            return nid

        def edge(left, relation, right, source, **attrs):
            graph.add_edge(left, relation, right, source=source,
                           origin='instance_snapshot' if source == 'instance' else source, **attrs)

        qid = node(ProcessKnowledgeGraph.qualification_node(CATEGORY, MACHINE), 'Qualification', 'instance',
                   ('qualification', CATEGORY, MACHINE), category_id=CATEGORY, machine_id=MACHINE,
                   a=instance.is_currently_qualified(CATEGORY, MACHINE), h=True,
                   current_recovered=(CATEGORY, MACHINE) in solution.recovered)
        cid = node(ProcessKnowledgeGraph.category_node(CATEGORY), 'ProcessCategory', 'instance', ('category', CATEGORY), category_id=CATEGORY)
        mid = node(ProcessKnowledgeGraph.machine_node(MACHINE), 'Machine', 'instance', ('machine', MACHINE), machine_id=MACHINE)
        edge(qid, 'QUALIFICATION_OF_MACHINE', mid, 'instance')
        edge(qid, 'QUALIFICATION_OF_CATEGORY', cid, 'instance')
        qvar = node('decision:q:' + TARGET, 'RecoveryVariable', 'model_constraint', ('q', CATEGORY, MACHINE),
                    model_key=[CATEGORY, MACHINE], model_symbol=f'q_{CATEGORY}_m{MACHINE}',
                    current_value=int((CATEGORY, MACHINE) in solution.recovered), model_reference=model_ref)
        edge(qvar, 'DECIDES_RECOVERY_OF', qid, 'model_constraint')
        budget = node('constraint:recovery_budget', 'Constraint', 'model_constraint',
                      constraint_type='recovery_budget', expression='sum(all recovery q) <= B',
                      B=instance.recovery_limit, current_used=len(solution.recovered),
                      current_remaining=instance.recovery_limit-len(solution.recovered),
                      coverage='partial: only target q attached; other budget variables intentionally omitted', model_reference=model_ref)
        edge(qvar, 'SUBJECT_TO_BUDGET', budget, 'model_constraint')
        user_x = []
        related = []
        # Scan instance records for exact target matches; materialize only matches.
        for job in instance.jobs:
            for route in job.routes:
                if not instance.route_has_a_usable_option(route):
                    continue
                for op in route.operations:
                    if op.category_id != CATEGORY or MACHINE not in op.machines:
                        continue
                    key = (job.job_id, route.route_id, op.index)
                    related.append(key)
                    jid = node(ProcessKnowledgeGraph.job_node(job.job_id), 'Job', 'instance', ('job', job.job_id),
                               job_id=job.job_id, current_route_id=solution.route_of_job[job.job_id])
                    rid = node(f'route:J{job.job_id}:{route.route_id}', 'Route', 'instance', ('route', job.job_id, route.route_id),
                               job_id=job.job_id, route_id=route.route_id, legality='per-operation usable machine option; no feasibility solve',
                               current_selected=solution.route_of_job[job.job_id] == route.route_id)
                    oid = node(f'operation:J{key[0]}:{key[1]}:O{key[2]}', 'Operation', 'instance', ('operation', *key),
                               operation_key=list(key), category_id=CATEGORY, candidate_machines=list(op.machines),
                               current_executed=key in solution.assignment, current_machine=solution.assignment.get(key), current_start=solution.starts.get(key))
                    if not graph.edges_of(jid, 'JOB_HAS_ROUTE', rid):
                        edge(jid, 'JOB_HAS_ROUTE', rid, 'instance')
                    edge(rid, 'ROUTE_CONTAINS_OPERATION', oid, 'instance')
                    y = node(f'decision:y:J{key[0]}:{key[1]}', 'RouteVariable', 'model_constraint', ('y', key[0], key[1]),
                             model_key=[key[0], key[1]], model_symbol=f'y_j{key[0]}_{key[1]}',
                             current_value=int(solution.route_of_job[key[0]] == key[1]), model_reference=model_ref)
                    if not graph.edges_of(y, 'SELECTS_ROUTE', rid):
                        edge(y, 'SELECTS_ROUTE', rid, 'model_constraint')
                    start = node('decision:start:' + oid, 'StartVariable', 'model_constraint', ('start', *key),
                                 model_key=list(key), model_symbol=f's_j{key[0]}_{key[1]}_{key[2]}', current_value=solution.starts.get(key), model_reference=model_ref)
                    edge(start, 'TIMES_OPERATION', oid, 'model_constraint')
                    activation = node('constraint:activation:' + oid, 'Constraint', 'model_constraint',
                                      constraint_type='route_assignment_activation', expression='sum(x for operation candidate machines) == y', model_reference=model_ref)
                    edge(y, 'CONTROLS_ASSIGNMENT_ACTIVATION', activation, 'model_constraint')
                    for machine, processing_time in op.times:
                        m = node(ProcessKnowledgeGraph.machine_node(machine), 'Machine', 'instance', ('machine', machine), machine_id=machine)
                        edge(oid, 'CAN_PROCESS_ON', m, 'instance', processing_time=processing_time,
                             currently_qualified=instance.is_currently_qualified(CATEGORY, machine), recoverable=instance.is_recoverable(CATEGORY, machine))
                        x = node(f'decision:x:{oid}:M{machine}', 'AssignmentVariable', 'model_constraint', ('x', *key, machine),
                                 model_key=[*key, machine], model_symbol=f'x_j{key[0]}_{key[1]}_o{key[2]}_m{machine}',
                                 current_value=int(solution.assignment.get(key) == machine), model_reference=model_ref)
                        edge(x, 'ASSIGNS_OPERATION', oid, 'model_constraint')
                        edge(x, 'ASSIGNS_MACHINE', m, 'model_constraint')
                        edge(x, 'IN_ROUTE_ACTIVATION', activation, 'model_constraint')
                        edge(x, 'ACTIVATES_TIMED_INTERVAL', start, 'model_constraint', processing_time=processing_time)
                        if machine == MACHINE:
                            user_x.append(x)
                            edge(x, 'REQUIRES_QUALIFICATION', qid, 'model_constraint')
                            gate = node('constraint:gate:' + x, 'Constraint', 'model_constraint', constraint_type='qualification_gate', expression='x <= q_target', model_reference=model_ref)
                            edge(x, 'GATED_BY', gate, 'model_constraint')
                            edge(qvar, 'ENABLES_GATE', gate, 'model_constraint')
                    if key in solution.assignment:
                        assigned = ProcessKnowledgeGraph.machine_node(solution.assignment[key])
                        edge(oid, 'CURRENTLY_ASSIGNED_TO', assigned, 'current_solution', start=solution.starts[key])
                        if solution.assignment[key] == MACHINE:
                            edge(oid, 'CURRENTLY_USES_QUALIFICATION', qid, 'current_solution')
        assert related, 'No matching legal candidate operations'
        used = node('constraint:target_recovery_usage', 'Constraint', 'model_constraint', constraint_type='recovery_must_be_used', expression='q_target <= sum(target user x)', model_reference=model_ref)
        edge(qvar, 'RECOVERY_REQUIRES_USAGE', used, 'model_constraint')
        for x in user_x:
            edge(x, 'COUNTS_AS_RECOVERY_USER', used, 'model_constraint')
        # Validate every explicit entity/variable mapping against instance records.
        for nid, binding in bindings.items():
            kind, *parts = binding
            if kind == 'category': instance.category(parts[0])
            elif kind == 'machine': instance.machine(parts[0])
            elif kind == 'job': instance.job(parts[0])
            elif kind in ('qualification', 'q'):
                assert tuple(parts) == (CATEGORY, MACHINE) and instance.is_recoverable(*parts), nid
            elif kind in ('route', 'y'): instance.job(parts[0]).route(parts[1])
            else:
                job, route, index = parts[:3]
                op = instance.job(job).route(route).operation(index)
                assert op.category_id == CATEGORY and MACHINE in op.machines, nid
                if kind == 'x': assert parts[3] in op.machines, nid
        assert all(e.subject_id in graph.nodes and e.object_id in graph.nodes for e in graph.edges)
        assert len([n for n in graph.nodes.values() if n.node_type == 'RecoveryVariable']) == 1
        log.update(mapping_validation_ok=True, node_count=len(graph.nodes), relation_count=len(graph.edges),
                   related_operation_keys=[list(k) for k in related], mapped_nodes_checked=len(bindings),
                   source_hashes={p: sha(ROOT / p) for p in ('j_rqs/process_knowledge_graph.py', 'j_rqs/decision_associations.py', 'j_rqs/recovery_solver.py')})
        save(graph_path, {'metadata': {'instance_id': instance.instance_id, 'target_qualification': TARGET,
              'origin': 'instance_snapshot', 'kg_query_result': False, 'variable_mapping': 'source-derived model keys, not runtime model observation',
              'scope': 'target operations, their routes/assignments/start variables, one target q and partial budget constraint',
              'explicit_bindings': {k: list(v) for k, v in bindings.items()}},
              'nodes': [asdict(n) for n in graph.nodes.values()], 'relations': [asdict(e) for e in graph.edges]})
        save(log_path, log)
        print(json.dumps({'success': True, 'nodes': len(graph.nodes), 'relations': len(graph.edges), 'mapping_validation_ok': True}))
    except Exception:
        log['errors'].append(traceback.format_exc())
        save(log_path, log)
        raise


if __name__ == '__main__':
    main()
