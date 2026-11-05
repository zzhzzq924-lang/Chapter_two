"""Generate target-qualified exchange neighborhoods from recorded relations.

No solver invocation, no route switches, and no hard-coded action entity IDs.
"""
import ast
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POOL = ROOT / 'work/phase5_m2_state_pool'
GRAPH = ROOT / 'work/phase5_kg_decision_dependency/dependency_subgraph.json'
BUDGET = ROOT / 'work/phase5_kg_budget_dependency/budget_dependency.json'
REFERENCE = ROOT / 'work/phase5_kg_joint_mask/swap_action_mask.json'
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.recovery_validation import validate_recovery_solution
from j_rqs.joint_actions import select_alternative_machine


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def pid(pair):
    return f'{pair[0]}@M{pair[1]}'


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def current_value(solution, kind, key):
    if kind == 'y': return int(solution.route_of_job.get(key[0]) == key[1])
    if kind == 'q': return int(key in solution.recovered)
    return int(solution.assignment.get(key[:3]) == key[3])


def make_mask(instance, solution, qin, qout, allowed, reasons, sources):
    groups = {g: [] for g in ('fixed_y', 'fixed_other_q', 'fixed_other_x', 'released_q', 'allowed_x')}
    def add(kind, key, symbol, group, **attrs):
        value = current_value(solution, kind, key)
        row = dict(variable_type=kind, model_key=list(key), model_symbol=symbol, current_value=value,
                   source_files=sources, **attrs)
        if group.startswith('fixed'):
            row['fixed_value'] = value
        else:
            row['allowed_values'] = [0, 1]
        groups[group].append(row)
    for pair in instance.recovery_pairs:
        fields = {'qualification_id': pid(pair)}
        if pair in (qin, qout):
            fields['release_reason'] = 'TARGET_QUALIFICATION' if pair == qin else 'BUDGET_EXCHANGE'
        add('q', pair, f'q_{pair[0]}_m{pair[1]}', 'released_q' if pair in (qin, qout) else 'fixed_other_q', **fields)
    for job in instance.jobs:
        for route in job.routes:
            add('y', (job.job_id, route.route_id), f'y_j{job.job_id}_{route.route_id}', 'fixed_y')
            for op in route.operations:
                key = (job.job_id, route.route_id, op.index)
                for machine in op.machines:
                    fields = {'operation_key': list(key), 'machine_id': machine}
                    released = key in allowed and machine in allowed[key]
                    if released:
                        fields.update(allowed_machines=allowed[key], release_reason=reasons[key])
                    add('x', (*key, machine), f'x_j{job.job_id}_{route.route_id}_o{op.index}_m{machine}',
                        'allowed_x' if released else 'fixed_other_x', **fields)
    return {'instance_id': instance.instance_id, 'action': {'q_in': pid(qin), 'q_out': pid(qout), 'forced_exchange': False},
            'related_jobs': sorted({k[0] for k in allowed}), 'related_operations': [list(k) for k in sorted(allowed)],
            **groups, 'timing_mode': 'global_resequence', 'timing_variable_mask': 'NOT_GENERATED_INTERFACE_NOT_VERIFIED',
            'constraint_dependencies': {'budget': {'B': instance.recovery_limit, 'unchanged': True},
                'route_activation': 'original model retained', 'qualification_gates': 'original model retained',
                'scheduling_constraints': 'original model retained; not evaluated'},
            'origin': 'instance_snapshot/current_solution', 'kg_runtime_query': False,
            'validation_scope': 'STATIC_ONLY; no feasibility or optimality claim'}


def check_mask(mask, instance, solution, qin, qout, allowed, users):
    expected = {'y': {(j.job_id, r.route_id) for j in instance.jobs for r in j.routes},
                'q': set(instance.recovery_pairs),
                'x': {(j.job_id, r.route_id, o.index, m) for j in instance.jobs for r in j.routes for o in r.operations for m in o.machines}}
    seen = {k: set() for k in expected}
    for group in ('fixed_y', 'fixed_other_q', 'fixed_other_x', 'released_q', 'allowed_x'):
        for row in mask[group]:
            kind, key = row['variable_type'], tuple(row['model_key'])
            assert key in expected[kind] and key not in seen[kind], 'Missing/duplicate model key'
            seen[kind].add(key)
            current = current_value(solution, kind, key)
            assert current == row['current_value']
            if group.startswith('fixed'): assert row['fixed_value'] == current
            else: assert row['allowed_values'] == [0, 1] and current in row['allowed_values']
    assert seen == expected, 'Incomplete mask coverage'
    assert {tuple(r['model_key']) for r in mask['released_q']} == {qin, qout}, 'Unauthorized qualification release'
    assert {tuple(r['model_key']) for r in mask['allowed_x']} == {(*k, m) for k, options in allowed.items() for m in options}
    assert users <= set(allowed), 'Missing q_out user'
    assert mask['constraint_dependencies']['budget']['B'] == instance.recovery_limit
    for key, options in allowed.items():
        assert solution.route_of_job[key[0]] == key[1]
        op = instance.job(key[0]).route(key[1]).operation(key[2])
        assert set(options) <= set(op.machines) and solution.assignment[key] in options
    return {'passed': True, 'current_solution_satisfies_mask': True, 'all_current_routes_fixed': True,
            'q_out_users_covered': True, 'legal_machines': True, 'budget_unchanged': True,
            'variable_partition_complete_unique': True, 'authorized_q_only': True,
            'counts': {g: len(mask[g]) for g in ('released_q', 'allowed_x', 'fixed_y', 'fixed_other_q', 'fixed_other_x')},
            'adjustable_operations': len(allowed), 'cp_sat_feasibility_proof': False}


def main():
    if any((OUT / n).exists() for n in ('joint_actions.json', 'generation_audit.json', 'masks')):
        raise FileExistsError('Prior outputs exist; refusing overwrite')
    audit = {'status': 'STARTED', 'errors': [], 'input_hashes': {}, 'data_origin': 'instance_snapshot/current_solution',
             'kg_runtime_query': False, 'actions': []}
    try:
        protocol_path = POOL / 'build_protocol.json'
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        instance_path, state_path = Path(protocol['instance_path']), POOL / 'states/state_00.json'
        budget_log_path = BUDGET.parent / 'budget_dependency_log.json'
        manifest_path = POOL / 'state_pool_manifest.csv'
        solver_path = ROOT / 'j_rqs/recovery_solver.py'
        paths = (protocol_path, instance_path, state_path, GRAPH, BUDGET, REFERENCE, budget_log_path, manifest_path, solver_path)
        audit['input_hashes'] = {str(p): sha(p) for p in paths}
        old_log = json.loads(budget_log_path.read_text(encoding='utf-8'))
        for path, expected_hash in old_log['input_hashes'].items():
            assert sha(Path(path)) == expected_hash, 'Dependency input hash mismatch: ' + path
        assert sha(instance_path) == protocol['instance_sha256']
        instance = instance_from_dict(json.loads(instance_path.read_text(encoding='utf-8'))['instance'])
        solution = solution_from_dict(json.loads(state_path.read_text(encoding='utf-8')))
        with manifest_path.open(encoding='utf-8-sig', newline='') as stream:
            entry = [r for r in csv.DictReader(stream) if r['state_id'] == 'state_00']
        assert len(entry) == 1 and sha(state_path) == entry[0]['file_sha256']
        assert canonical_hash(solution_to_dict(solution)) == entry[0]['solution_sha256'] == protocol['shared_solution_sha256']
        assert not validate_recovery_solution(instance, solution), 'Invalid current solution'
        graph = json.loads(GRAPH.read_text(encoding='utf-8'))
        budget = json.loads(BUDGET.read_text(encoding='utf-8'))
        reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
        target_id = graph['metadata']['target_qualification']
        # Resolve category/machine from a real qualification node, not ID parsing.
        target_nodes = [n for n in graph['nodes'] if n['node_type'] == 'Qualification'
            and pid((n['attributes']['category_id'], n['attributes']['machine_id'])) == target_id]
        assert len(target_nodes) == 1
        target_node = target_nodes[0]
        qin = (target_node['attributes']['category_id'], target_node['attributes']['machine_id'])
        assert budget['target_qualification']['id'] == target_id
        assert instance.instance_id == budget['instance_id'] == graph['metadata']['instance_id']
        assert qin not in solution.recovered and instance.is_recoverable(*qin)
        assert graph['metadata']['origin'] == 'instance_snapshot'
        # Follow recorded assignment -> qualification and assignment -> operation edges.
        gated = {e['subject_id'] for e in graph['relations'] if e['relation_type'] == 'REQUIRES_QUALIFICATION' and e['object_id'] == target_node['node_id']}
        operation_nodes = {e['object_id'] for e in graph['relations'] if e['relation_type'] == 'ASSIGNS_OPERATION' and e['subject_id'] in gated}
        associated_keys = {tuple(n['attributes']['operation_key']) for n in graph['nodes'] if n['node_id'] in operation_nodes}
        target_keys = {k for k in associated_keys if solution.route_of_job.get(k[0]) == k[1]}
        actual_target_keys = {k for k in solution.assignment if instance.job(k[0]).route(k[1]).operation(k[2]).category_id == qin[0]
                              and qin[1] in instance.job(k[0]).route(k[1]).operation(k[2]).machines}
        assert target_keys == actual_target_keys and target_keys, 'Graph/current target operation mismatch'
        for key in target_keys:
            op = instance.job(key[0]).route(key[1]).operation(key[2])
            assert op.category_id == qin[0] and {solution.assignment[key], qin[1]} <= set(op.machines)
        records = budget['budget_exchange_candidates']
        assert len({r['q_out'] for r in records}) == len(records)
        assert {r['q_out'] for r in records} == {pid(p) for p in solution.recovered}
        assert budget['budget']['B'] == instance.recovery_limit
        templates = [ast.unparse(n) for n in ast.walk(ast.parse(solver_path.read_text(encoding='utf-8'))) if isinstance(n, ast.JoinedStr)]
        for template in ('y_j{job.job_id}_{route.route_id}', 'q_{category_id}_m{machine_id}', 'x_j{job.job_id}_{route.route_id}_o{operation.index}_m{machine_id}'):
            assert any(template in t for t in templates), 'Model naming template mismatch'
        (OUT / 'masks').mkdir()
        actions = []
        for index, record in enumerate(records, 1):
            item = {'action_id': f'action_{index:02d}', 'q_in': target_id, 'q_out': record['q_out'],
                    'status': 'PENDING', 'source_record': record, 'errors': [], 'data_origin': 'instance_snapshot/current_solution'}
            try:
                matches = [p for p in solution.recovered if pid(p) == record['q_out']]
                assert len(matches) == 1
                qout = matches[0]
                users = {k for k, machine in solution.assignment.items()
                         if (instance.job(k[0]).route(k[1]).operation(k[2]).category_id, machine) == qout}
                recorded_users = {tuple(u['operation_key']) for u in record['actual_user_operations']}
                assert len(recorded_users) == len(record['actual_user_operations']) and users == recorded_users, 'Actual q_out user mapping mismatch'
                alternatives, unsupported = {}, []
                for user in record['actual_user_operations']:
                    key = tuple(user['operation_key'])
                    op = instance.job(key[0]).route(key[1]).operation(key[2])
                    valid_a = []
                    for candidate in user['other_candidate_machines']:
                        machine = candidate['machine_id']
                        assert machine in op.machines and machine != solution.assignment[key]
                        real_a = instance.has_basic_capability(machine, op.category_id) and (instance.is_currently_qualified(op.category_id, machine) or (op.category_id, machine) in solution.recovered)
                        assert (candidate['classification'] == 'A') == real_a, 'A class mismatch'
                        if real_a: valid_a.append(machine)
                    if not valid_a: unsupported.append(list(key))
                    else: alternatives[key] = select_alternative_machine({m: op.processing_time(m) for m in valid_a})
                item['actual_user_operations'] = [list(k) for k in sorted(users)]
                item['target_operations'] = [list(k) for k in sorted(target_keys)]
                if unsupported:
                    item.update(status='UNSUPPORTED_NO_A_ALTERNATIVE', unsupported_operations=unsupported)
                else:
                    allowed = {k: list(dict.fromkeys((solution.assignment[k], qin[1]))) for k in target_keys}
                    reasons = {k: 'TARGET_MACHINE_REASSIGNMENT' for k in target_keys}
                    for key, machine in alternatives.items():
                        options = list(dict.fromkeys((solution.assignment[key], machine)))
                        assert key not in allowed or set(allowed[key]) == set(options), 'Overlapping action requirements conflict'
                        allowed[key] = options
                        reasons[key] = 'EXCHANGE_USER_REASSIGNMENT'
                    sources = [str(GRAPH), str(BUDGET), str(instance_path), str(state_path)]
                    mask = make_mask(instance, solution, qin, qout, allowed, reasons, sources)
                    assert set(reference) - {'model_mapping_evidence', 'fixed_variable_source_files', 'validation_scope'} <= set(mask), 'Reference mask schema mismatch'
                    check = check_mask(mask, instance, solution, qin, qout, allowed, users)
                    item.update(status='VALID_STATIC', selected_A_alternatives=[{'operation_key': list(k), 'machine_id': m,
                        'processing_time': instance.job(k[0]).route(k[1]).operation(k[2]).processing_time(m),
                        'selection_basis': 'minimum processing time among A, then minimum machine ID; neighborhood construction only'} for k, m in sorted(alternatives.items())],
                        allowed_operation_machines=[{'operation_key': list(k), 'allowed_machines': v} for k, v in sorted(allowed.items())], static_validation=check)
                    path = OUT / 'masks' / (item['action_id'] + '.json')
                    save(path, mask)
                    item.update(mask_path=str(path), mask_sha256=sha(path))
            except Exception:
                item.update(status='ERROR')
                item['errors'].append(traceback.format_exc())
            actions.append(item)
        audit.update(status='COMPLETE', candidate_qualification_count=len(records),
            valid_action_count=sum(a['status'] == 'VALID_STATIC' for a in actions),
            target_qualification=target_id, target_operation_keys=[list(k) for k in sorted(target_keys)],
            actions=actions, input_validation_ok=True, model_naming_templates_verified=True)
        assert all(sha(p) == audit['input_hashes'][str(p)] for p in paths), 'Input changed during generation'
        save(OUT / 'joint_actions.json', {'instance_id': instance.instance_id, 'target_qualification': target_id,
             'origin': graph['metadata']['origin'], 'kg_runtime_query': False, 'actions': actions})
        save(OUT / 'generation_audit.json', audit)
        print(json.dumps({'candidate_count': len(records), 'valid_count': audit['valid_action_count'],
            'actions': [{'q_in': a['q_in'], 'q_out': a['q_out'], 'status': a['status'], 'counts': a.get('static_validation', {}).get('counts'), 'errors': a['errors']} for a in actions]}, ensure_ascii=False))
    except Exception:
        audit['status'] = 'ERROR'
        audit['errors'].append(traceback.format_exc())
        save(OUT / 'generation_audit.json', audit)
        raise


if __name__ == '__main__':
    main()
