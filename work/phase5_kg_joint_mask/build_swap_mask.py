"""N-B2: source-mapped static mask for exactly one qualification exchange."""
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
NA = ROOT / 'work/phase5_kg_decision_dependency'
NB = ROOT / 'work/phase5_kg_budget_dependency'
QIN, QOUT = ('ipps_shared_002', 9), ('ipps_shared_017', 11)
ACTION = {(1, 'R01', 8): (5, 9), (5, 'R02', 5): (5, 9), (2, 'R03', 1): (11, 3)}
CURRENT = {(1, 'R01', 8): 5, (5, 'R02', 5): 5, (2, 'R03', 1): 11}
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.recovery_validation import validate_recovery_solution


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def pid(pair):
    return f'{pair[0]}@M{pair[1]}'


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def main():
    output, validation = OUT / 'swap_action_mask.json', OUT / 'mask_validation.json'
    if output.exists() or validation.exists():
        raise FileExistsError('Existing results found; refusing overwrite')
    log = {'status': 'STARTED', 'errors': [], 'checks': {}, 'input_hashes': {},
           'validation_type': 'STATIC_MASK_ONLY', 'cp_sat_feasibility_proof': False}
    try:
        protocol_path = POOL / 'build_protocol.json'
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        instance_path, state_path = Path(protocol['instance_path']), POOL / 'states/state_00.json'
        na_path, nb_path = NA / 'dependency_subgraph.json', NB / 'budget_dependency.json'
        na_log_path, nb_log_path = NA / 'dependency_build_log.json', NB / 'budget_dependency_log.json'
        manifest_path, solver_path = POOL / 'state_pool_manifest.csv', ROOT / 'j_rqs/recovery_solver.py'
        paths = (protocol_path, instance_path, state_path, na_path, nb_path, na_log_path, nb_log_path, manifest_path, solver_path)
        log['input_hashes'] = {str(p): sha(p) for p in paths}
        na_log = json.loads(na_log_path.read_text(encoding='utf-8'))
        nb_log = json.loads(nb_log_path.read_text(encoding='utf-8'))
        for old in (na_log, nb_log):
            for path, expected in old['input_hashes'].items():
                assert sha(Path(path)) == expected, 'Dependency input hash mismatch: ' + path
        assert sha(instance_path) == protocol['instance_sha256'], 'Instance SHA-256 mismatch'
        wrapper = json.loads(instance_path.read_text(encoding='utf-8'))
        instance = instance_from_dict(wrapper.get('instance', wrapper))
        solution = solution_from_dict(json.loads(state_path.read_text(encoding='utf-8')))
        with manifest_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['state_id'] == 'state_00']
        assert len(rows) == 1 and sha(state_path) == rows[0]['file_sha256'], 'State file hash mismatch'
        assert canonical_hash(solution_to_dict(solution)) == rows[0]['solution_sha256'] == protocol['shared_solution_sha256'], 'Solution hash mismatch'
        assert not validate_recovery_solution(instance, solution), 'Independent current solution validation failed'
        na = json.loads(na_path.read_text(encoding='utf-8'))
        nb = json.loads(nb_path.read_text(encoding='utf-8'))
        assert instance.instance_id == na['metadata']['instance_id'] == nb['instance_id'] == 'KIM02_SHARED_B3_SHARED'
        assert na['metadata']['target_qualification'] == nb['target_qualification']['id'] == pid(QIN)
        assert QIN not in solution.recovered and instance.is_recoverable(*QIN)
        assert QOUT in solution.recovered and instance.is_recoverable(*QOUT)
        assert instance.recovery_limit == nb['budget']['B'] == 3 and len(solution.recovered) == 3
        log['checks']['input_hashes_instance_id_and_current_feasibility'] = True
        for key, allowed in ACTION.items():
            job, route, index = key
            op = instance.job(job).route(route).operation(index)
            assert solution.route_of_job[job] == route and solution.assignment[key] == CURRENT[key], 'Current operation/assignment mismatch: ' + repr(key)
            assert set(allowed) <= set(op.machines) and CURRENT[key] in allowed, 'Illegal candidate machines'
            assert instance.has_basic_capability(allowed[1], op.category_id)
            if key[0] in (1, 5):
                assert (op.category_id, 9) == QIN
            else:
                assert (op.category_id, 11) == QOUT
                assert instance.is_currently_qualified(op.category_id, 3) or (op.category_id, 3) in solution.recovered, 'M3 requires new qualification recovery'
        actual_users = set()
        for key, machine in solution.assignment.items():
            op = instance.job(key[0]).route(key[1]).operation(key[2])
            if (op.category_id, machine) == QOUT:
                actual_users.add(key)
        record = [r for r in nb['budget_exchange_candidates'] if r['q_out'] == pid(QOUT) and r['q_in'] == pid(QIN)]
        assert len(record) == 1
        assert actual_users == {tuple(u['operation_key']) for u in record[0]['actual_user_operations']} == {(2, 'R03', 1)}, 'q_out user mismatch'
        assert actual_users <= set(ACTION), 'q_out user omitted'
        bindings = na['metadata']['explicit_bindings']
        for key in ((1, 'R01', 8), (5, 'R02', 5)):
            assert ['operation', *key] in bindings.values(), 'Target operation missing from N-A'
        # Verify exact naming templates against the existing source AST, without
        # creating a CpModel or discovering mappings by parsing variable names.
        tree = ast.parse(solver_path.read_text(encoding='utf-8'))
        templates = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr)]
        expected = ["y_j{job.job_id}_{route.route_id}",
                    "x_j{job.job_id}_{route.route_id}_o{operation.index}_m{machine_id}",
                    "q_{category_id}_m{machine_id}"]
        assert all(any(value in template for template in templates) for value in expected), 'Solver naming template mismatch'
        released_q, allowed_x, fixed_y, fixed_q, fixed_x = [], [], [], [], []
        def variable(kind, key, symbol, current, **extra):
            return {'variable_type': kind, 'model_key': list(key), 'model_symbol': symbol,
                    'current_value': current, **extra}
        for pair in instance.recovery_pairs:
            current = int(pair in solution.recovered)
            base = variable('q', pair, f'q_{pair[0]}_m{pair[1]}', current, qualification_id=pid(pair))
            if pair in (QIN, QOUT):
                base.update(allowed_values=[0, 1], release_reason='TARGET_QUALIFICATION' if pair == QIN else 'BUDGET_EXCHANGE',
                            source_files=[str(na_path if pair == QIN else nb_path), str(instance_path), str(state_path)])
                released_q.append(base)
            else:
                base['fixed_value'] = current
                fixed_q.append(base)
        for job in instance.jobs:
            for route in job.routes:
                yval = int(solution.route_of_job[job.job_id] == route.route_id)
                fixed_y.append(variable('y', (job.job_id, route.route_id), f'y_j{job.job_id}_{route.route_id}', yval, fixed_value=yval))
                for op in route.operations:
                    key = (job.job_id, route.route_id, op.index)
                    for machine in op.machines:
                        current = int(solution.assignment.get(key) == machine)
                        base = variable('x', (*key, machine), f'x_j{job.job_id}_{route.route_id}_o{op.index}_m{machine}', current,
                                        operation_key=list(key), machine_id=machine)
                        if key in ACTION and machine in ACTION[key]:
                            base.update(allowed_values=[0, 1], allowed_machines=list(ACTION[key]),
                                release_reason='EXCHANGE_USER_REASSIGNMENT' if key in actual_users else 'TARGET_MACHINE_REASSIGNMENT',
                                source_files=[str(nb_path if key in actual_users else na_path), str(instance_path), str(state_path)])
                            allowed_x.append(base)
                        else:
                            base['fixed_value'] = current
                            if key in ACTION: assert current == 0, 'Unauthorized current machine excluded'
                            fixed_x.append(base)
        assert len(released_q) == 2 and all(r['allowed_values'] == [0, 1] for r in released_q)
        assert all(r['current_value'] in r['allowed_values'] for r in released_q + allowed_x)
        assert all(r['current_value'] == r['fixed_value'] for r in fixed_y + fixed_q + fixed_x)
        assert len(fixed_q) + len(released_q) == len(instance.recovery_pairs)
        assert len(allowed_x) == 6 and {tuple(r['operation_key']) for r in allowed_x} == set(ACTION)
        log['checks'].update(q_in_q_out_not_forced=True, other_q_fixed=True, all_routes_fixed=True,
            current_machines_allowed=True, all_q_out_users_covered=True, original_budget_B_3=True,
            current_solution_satisfies_mask=True, id_and_model_naming_mapping=True,
            full_y_q_x_partition=True, no_timing_mask_generated=True)
        data = {'instance_id': instance.instance_id, 'action': {'q_in': pid(QIN), 'q_out': pid(QOUT), 'forced_exchange': False},
            'related_jobs': [1, 2, 5], 'related_operations': [list(k) for k in ACTION],
            'released_q': released_q, 'allowed_x': allowed_x, 'fixed_y': fixed_y,
            'fixed_other_q': fixed_q, 'fixed_other_x': fixed_x, 'timing_mode': 'global_resequence',
            'timing_variable_mask': 'NOT_GENERATED_INTERFACE_NOT_VERIFIED',
            'model_mapping_evidence': {'method': 'explicit instance keys plus source AST naming-template check', 'source_file': str(solver_path), 'sha256': sha(solver_path)},
            'fixed_variable_source_files': [str(instance_path), str(state_path)],
            'constraint_dependencies': {'budget': {'B': 3, 'unchanged': True},
                'route_activation': 'original sum(x for operation machines) == y retained',
                'qualification_gates': 'original x <= q and q <= sum(users) retained',
                'scheduling_constraints': 'original precedence and machine NoOverlap retained; not evaluated'},
            'validation_scope': 'static mask; not integrated into solver; no CP-SAT feasibility proof'}
        log.update(status='SUCCESS', instance_validation_ok=True, current_solution_validation_ok=True,
            current_solution_satisfies_mask=True, id_mapping_ok=True,
            counts={'released_q_variables': len(released_q), 'allowed_x_variables': len(allowed_x),
                    'adjustable_operations': len(ACTION), 'fixed_y_variables': len(fixed_y),
                    'fixed_other_q_variables': len(fixed_q), 'fixed_other_x_variables': len(fixed_x)})
        assert all(sha(p) == log['input_hashes'][str(p)] for p in paths), 'Input changed'
        save(output, data)
        assert json.loads(output.read_text(encoding='utf-8')) == data
        log['output_readback_ok'] = True
        save(validation, log)
        print(json.dumps({'status': 'SUCCESS', 'counts': log['counts'], 'current_solution_satisfies_mask': True}))
    except Exception:
        log['status'] = 'ERROR'
        log['errors'].append(traceback.format_exc())
        save(validation, log)
        raise


if __name__ == '__main__':
    main()
