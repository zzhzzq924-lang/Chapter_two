"""N-B1: extract current recovery users and alternatives; no optimization."""
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POOL = ROOT / 'work/phase5_m2_state_pool'
NA = ROOT / 'work/phase5_kg_decision_dependency'
TARGET = ('ipps_shared_002', 9)
EXPECTED = {('ipps_shared_017', 11), ('ipps_shared_026', 1), ('ipps_shared_036', 6)}
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.recovery_validation import validate_recovery_solution


def pair_id(pair):
    return f'{pair[0]}@M{pair[1]}'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def main():
    output = OUT / 'budget_dependency.json'
    log_path = OUT / 'budget_dependency_log.json'
    if output.exists() or log_path.exists():
        raise FileExistsError('Prior output exists; refusing overwrite')
    log = {'status': 'STARTED', 'errors': [], 'mapping_validation_ok': False,
           'target_qualification': pair_id(TARGET), 'input_hashes': {}}
    try:
        protocol_path = POOL / 'build_protocol.json'
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        instance_path = Path(protocol['instance_path'])
        state_path = POOL / 'states/state_00.json'
        graph_path = NA / 'dependency_subgraph.json'
        na_log_path = NA / 'dependency_build_log.json'
        manifest_path = POOL / 'state_pool_manifest.csv'
        paths = (protocol_path, instance_path, state_path, graph_path, na_log_path, manifest_path)
        log['input_hashes'] = {str(p): sha(p) for p in paths}
        na_log = json.loads(na_log_path.read_text(encoding='utf-8'))
        assert sha(instance_path) == protocol['instance_sha256'] == na_log['input_hashes'][str(instance_path)], 'Instance SHA-256 mismatch'
        assert sha(state_path) == na_log['input_hashes'][str(state_path)], 'State SHA-256 differs from N-A'
        wrapper = json.loads(instance_path.read_text(encoding='utf-8'))
        instance = instance_from_dict(wrapper.get('instance', wrapper))
        assert instance.instance_id == 'KIM02_SHARED_B3_SHARED', 'Unexpected instance ID'
        solution = solution_from_dict(json.loads(state_path.read_text(encoding='utf-8')))
        with manifest_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['state_id'] == 'state_00']
        assert len(rows) == 1 and sha(state_path) == rows[0]['file_sha256'], 'Manifest state file hash mismatch'
        solution_hash = canonical_hash(solution_to_dict(solution))
        assert solution_hash == rows[0]['solution_sha256'] == protocol['shared_solution_sha256'] == na_log['solution_sha256'], 'Canonical solution SHA-256 mismatch'
        violations = validate_recovery_solution(instance, solution)
        assert not violations, 'Independent validation failed: ' + repr(violations)
        graph = json.loads(graph_path.read_text(encoding='utf-8'))
        assert graph['metadata']['target_qualification'] == na_log['target_qualification'] == pair_id(TARGET), 'N-A target mismatch'
        assert graph['metadata']['instance_id'] == instance.instance_id, 'N-A instance mismatch'
        target_nodes = [n for n in graph['nodes'] if n['node_type'] == 'Qualification'
                        and n['attributes'].get('category_id') == TARGET[0]
                        and n['attributes'].get('machine_id') == TARGET[1]]
        assert len(target_nodes) == 1 and instance.is_recoverable(*TARGET), 'Target node/pair mapping invalid'
        actual = set(solution.recovered)
        log['actual_recovered'] = sorted(pair_id(p) for p in actual)
        assert actual == EXPECTED, 'Recovered qualifications mismatch: ' + repr(sorted(actual))
        records = []
        for category, machine in sorted(actual):
            instance.category(category); instance.machine(machine)
            assert instance.is_recoverable(category, machine), 'Recovered pair not recoverable'
            users = []
            for job in instance.jobs:
                route = job.route(solution.route_of_job[job.job_id])
                for op in route.operations:
                    key = (job.job_id, route.route_id, op.index)
                    if op.category_id != category or solution.assignment[key] != machine:
                        continue
                    alternatives = []
                    for other in op.machines:
                        if other == machine:
                            continue
                        pair = (op.category_id, other)
                        basic = instance.has_basic_capability(other, op.category_id)
                        current = instance.is_currently_qualified(*pair)
                        recoverable = instance.is_recoverable(*pair)
                        recovered = pair in actual
                        if basic and (current or recovered):
                            group = 'A'
                        elif basic and recoverable and pair == TARGET:
                            group = 'B'
                        elif basic and recoverable and not recovered:
                            group = 'C'
                        else:
                            group = 'UNRESOLVED'
                        alternatives.append({'machine_id': other, 'category_id': op.category_id,
                            'qualification_id': pair_id(pair), 'basic_capability': basic,
                            'currently_qualified': current, 'recoverable': recoverable,
                            'recovered_in_current_solution': recovered, 'classification': group,
                            'currently_available_by_qualification': group == 'A',
                            'source': 'instance/current_solution',
                            'unresolved_reason': 'NOT_AUTHORIZED_OR_MAPPING_UNCONFIRMED' if group == 'UNRESOLVED' else None})
                    users.append({'operation_id': f'J{key[0]}:{key[1]}:O{key[2]}',
                        'operation_key': list(key), 'job_id': job.job_id, 'current_route_id': route.route_id,
                        'operation_index': op.index, 'category_id': category, 'current_machine_id': machine,
                        'current_start': solution.starts[key], 'source': 'current_solution',
                        'other_candidate_machines': alternatives,
                        'operation_classification': 'D' if not alternatives else 'PER_MACHINE',
                        'machine_assignment_dependency': 'UNRESOLVED: actual user must leave q_out machine before cancellation',
                        'route_dependency': 'UNRESOLVED: alternative routes not assessed',
                        'timing_and_machine_conflict_dependency': 'UNRESOLVED: no scheduling check performed'})
            records.append({'q_in': pair_id(TARGET), 'q_out': pair_id((category, machine)),
                'q_out_category_id': category, 'q_out_machine_id': machine,
                'actual_user_operation_count': len(users), 'actual_user_jobs': sorted({u['job_id'] for u in users}),
                'actual_user_operations': users, 'has_unresolved_assignment_or_route_dependency': bool(users),
                'dependency_status': 'UNRESOLVED', 'whole_schedule_exchange_feasibility': 'NOT_EVALUATED',
                'candidate_type': 'structural_dependency_record',
                'budget_dependency': {'q_in_currently_recovered': TARGET in actual,
                    'q_out_currently_recovered': True,
                    'condition': 'cancelling q_out requires reassignment of every actual user; B/C alternatives are not currently enabled'}})
        data = {'instance_id': instance.instance_id, 'origin': 'instance_snapshot/current_solution',
            'target_qualification': {'id': pair_id(TARGET), 'category_id': TARGET[0], 'machine_id': TARGET[1],
                                     'currently_recovered': TARGET in actual},
            'budget': {'B': instance.recovery_limit, 'used': len(actual), 'remaining': instance.recovery_limit-len(actual)},
            'currently_recovered_qualifications': sorted(pair_id(p) for p in actual),
            'classification_definitions': {'A': 'valid qualification or recovered in current solution',
                'B': 'requires recovery of exact target qualification', 'C': 'requires another inactive recoverable qualification',
                'D': 'no other candidate machine (operation-level)', 'UNRESOLVED': 'not authorized or mapping unconfirmed'},
            'budget_exchange_candidates': records}
        log.update(status='SUCCESS', mapping_validation_ok=True, state_validation_ok=True,
                   instance_id=instance.instance_id, solution_sha256=solution_hash,
                   recovered_qualification_count=len(records),
                   actual_user_counts={r['q_out']: r['actual_user_operation_count'] for r in records})
        save(output, data)
        # Re-read both saved data and all inputs to verify persistence and immutability.
        assert json.loads(output.read_text(encoding='utf-8')) == data
        assert all(sha(p) == log['input_hashes'][str(p)] for p in paths), 'Input mutated during extraction'
        log['saved_data_readback_ok'] = True
        save(log_path, log)
        print(json.dumps({'status': 'SUCCESS', 'counts': log['actual_user_counts']}, ensure_ascii=False))
    except Exception:
        log['status'] = 'ERROR'
        log['errors'].append(traceback.format_exc())
        save(log_path, log)
        raise


if __name__ == '__main__':
    main()
