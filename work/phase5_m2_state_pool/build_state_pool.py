"""M2-A: exactly three independent one-step repairs; no analysis or retries."""
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT = Path(r'D:\CODEX\2026-10-28\1-git-2-3-codex-4')
OUT = Path(__file__).resolve().parent
M1 = ROOT / 'work/phase5_single_step_mechanism_validation'
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.recovery_local_repair import generate_neighborhood_candidate
from j_rqs.recovery_solver import RecoverySolverConfig
from j_rqs.recovery_validation import validate_recovery_solution, recompute_recovery_metrics


def digest(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode('utf-8')).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')


def issues(instance, solution):
    return [asdict(item) for item in validate_recovery_solution(instance, solution)]


def fingerprints(solution):
    payload = solution_to_dict(solution)
    machines = {}
    for key, machine in solution.assignment.items():
        machines.setdefault(int(machine), []).append(key)
    orders = {str(machine): [list(key) for key in sorted(keys, key=lambda k: (solution.starts[k], k))]
              for machine, keys in sorted(machines.items())}
    components = {'routes': payload['route_of_job'], 'assignment': payload['assignment'],
                  'qualifications': payload['recovered'], 'machine_orders': orders}
    return digest(components), {name: digest(value) for name, value in components.items()}


def main():
    # Refuse to replace any previous data, including failed-build records.
    targets = ['states', 'state_pool_manifest.csv', 'replay_raw.csv', 'build_protocol.json', 'build_error.json']
    if any((OUT / name).exists() for name in targets):
        raise FileExistsError('Output already contains build artifacts; refusing overwrite')
    manifest_fields = ['state_id', 'source_experiment', 'selected_jobs', 'repair_seed', 'solver_status',
                       'Cmax', 'recovery_count', 'validation_ok', 'reload_validation_ok',
                       'solution_sha256', 'file_sha256', 'structure_fingerprint', 'component_fingerprints',
                       'file_path', 'error']
    raw_fields = ['state_id', 'source_experiment', 'selected_jobs', 'repair_seed', 'input_solution_sha256',
                  'solver_status', 'stage1_status', 'stage2_status', 'call_elapsed_s', 'solver_wall_time_s',
                  'num_branches', 'num_conflicts', 'candidate_returned', 'validation_ok',
                  'reload_validation_ok', 'Cmax', 'recovery_count', 'validation_issues', 'outcome', 'error']
    with (OUT / 'state_pool_manifest.csv').open('x', encoding='utf-8-sig', newline='') as mf, \
         (OUT / 'replay_raw.csv').open('x', encoding='utf-8-sig', newline='') as rf:
        mw = csv.DictWriter(mf, fieldnames=manifest_fields)
        rw = csv.DictWriter(rf, fieldnames=raw_fields)
        mw.writeheader(); rw.writeheader()
        try:
            protocol = json.loads((M1 / 'phase5m1_protocol.json').read_text(encoding='utf-8'))
            source = M1 / 'shared_initial_solution.json'
            saved = json.loads(source.read_text(encoding='utf-8'))
            instance_path = Path(protocol['instance_path'])
            assert file_hash(instance_path) == protocol['instance_sha256'], 'Instance SHA-256 mismatch'
            wrapper = json.loads(instance_path.read_text(encoding='utf-8'))
            instance = instance_from_dict(wrapper.get('instance', wrapper))
            initial = solution_from_dict(saved)
            initial_hash = digest(solution_to_dict(initial))
            assert initial_hash == protocol['shared_solution_sha256'], 'Initial solution SHA-256 mismatch'
            assert saved['solution_sha256'] == initial_hash, 'Embedded initial SHA-256 mismatch'
            initial_issues = issues(instance, initial)
            assert not initial_issues, json.dumps(initial_issues, ensure_ascii=False)
            assert protocol['repair_time_limit_s'] == 1.0 and protocol['workers'] == 1
            assert protocol['repair_scope_mode'] == 'knowledge_scoped_repair'
            assert protocol['local_timing_mode'] == 'global_resequence'
            save_json(OUT / 'build_protocol.json', {
                'instance_path': str(instance_path), 'instance_sha256': file_hash(instance_path),
                'm1_protocol_path': str(M1 / 'phase5m1_protocol.json'),
                'm1_protocol_file_sha256': file_hash(M1 / 'phase5m1_protocol.json'),
                'shared_solution_sha256': initial_hash, 'shared_file_sha256': file_hash(source),
                'python': sys.version, 'platform': platform.platform(),
                'config': {'time_limit_s': 1.0, 'workers': 1, 'repair_scope_mode': 'knowledge_scoped_repair',
                           'local_timing_mode': 'global_resequence'},
                'hash_definition': 'solution_sha256: canonical solution_to_dict, same as M1; file_sha256: actual file bytes',
                'structure_definition': 'routes, assignments, recovered qualifications and per-machine ordered operation IDs; start values excluded',
                'all_repairs_start_from': 'state_00', 'no_retries': True})
            (OUT / 'states').mkdir()

            def persist(state_id, solution, row, original=False):
                before_issues = issues(instance, solution)
                if before_issues:
                    raise ValueError('Pre-save validation failed: ' + json.dumps(before_issues))
                path = OUT / 'states' / (state_id + '.json')
                if original:
                    with path.open('xb') as stream:
                        stream.write(source.read_bytes())
                else:
                    save_json(path, solution_to_dict(solution))
                reread = solution_from_dict(json.loads(path.read_text(encoding='utf-8')))
                after_issues = issues(instance, reread)
                if after_issues:
                    raise ValueError('Reload validation failed: ' + json.dumps(after_issues))
                assert digest(solution_to_dict(reread)) == digest(solution_to_dict(solution)), 'Roundtrip hash mismatch'
                cmax, recovery, _ = recompute_recovery_metrics(instance, reread)
                structure, components = fingerprints(reread)
                row.update(Cmax=cmax, recovery_count=recovery, validation_ok=True, reload_validation_ok=True,
                           solution_sha256=digest(solution_to_dict(reread)), file_sha256=file_hash(path),
                           structure_fingerprint=structure, component_fingerprints=json.dumps(components, sort_keys=True),
                           file_path=str(path))
                return row

            zero = persist('state_00', initial, {'state_id': 'state_00', 'source_experiment': 'M1 shared_initial_solution.json',
                                               'selected_jobs': '[]', 'solver_status': 'REUSED_VALIDATED'})
            mw.writerow(zero); mf.flush()
            jobs = [('state_01', [2, 3, 5], 101, 'M1|KIM02|random|101'),
                    ('state_02', [1, 2, 5], 104, 'M1|KIM02|random|104'),
                    ('state_03', [2, 3, 4], 101, 'M1|KIM02|recovery_budget|101')]
            structures = {zero['structure_fingerprint']}
            for state_id, selected, seed, origin in jobs:
                row = {'state_id': state_id, 'source_experiment': origin, 'selected_jobs': json.dumps(selected),
                       'repair_seed': seed, 'validation_ok': False, 'reload_validation_ok': False}
                raw = {key: row[key] for key in ('state_id', 'source_experiment', 'selected_jobs', 'repair_seed')}
                raw['input_solution_sha256'] = initial_hash
                started = time.perf_counter()
                try:
                    # Reload the same original file before every independent repair.
                    current = solution_from_dict(json.loads(source.read_text(encoding='utf-8')))
                    assert digest(solution_to_dict(current)) == initial_hash
                    result = generate_neighborhood_candidate(instance, current, selected,
                        RecoverySolverConfig(time_limit_s=1.0, workers=1, random_seed=seed),
                        local_timing_mode='global_resequence', repair_scope_mode='knowledge_scoped_repair')
                    raw.update(call_elapsed_s=time.perf_counter() - started, solver_status=result.outcome.status,
                               stage1_status=result.outcome.stage1_status, stage2_status=result.outcome.stage2_status,
                               solver_wall_time_s=result.outcome.wall_time_s, num_branches=result.outcome.num_branches,
                               num_conflicts=result.outcome.num_conflicts, candidate_returned=result.candidate is not None,
                               validation_issues=json.dumps(list(result.validation_issues), ensure_ascii=False),
                               outcome=json.dumps({field: getattr(result.outcome, field) for field in
                                   ('status', 'makespan', 'recovery_count', 'wall_time_s', 'num_branches',
                                    'num_conflicts', 'solver_status_name', 'notes', 'makespan_optimal',
                                    'recovery_count_optimal', 'makespan_bound', 'recovery_count_bound',
                                    'stage1_status', 'stage2_status')}, ensure_ascii=False, default=str))
                    row['solver_status'] = result.outcome.status
                    if result.candidate is not None:
                        if not result.feasible:
                            raise ValueError('Candidate failed repair feasibility/pinned decisions check')
                        row = persist(state_id, result.candidate, row)
                        structures.add(row['structure_fingerprint'])
                        raw.update({key: row[key] for key in ('Cmax', 'recovery_count', 'validation_ok', 'reload_validation_ok')})
                    else:
                        row['error'] = 'No candidate returned: ' + '; '.join(result.notes)
                        raw['error'] = row['error']
                except Exception:
                    row['solver_status'] = row.get('solver_status', 'EXCEPTION')
                    row['error'] = traceback.format_exc()
                    raw.update(error=row['error'], call_elapsed_s=time.perf_counter() - started)
                mw.writerow(row); rw.writerow(raw); mf.flush(); rf.flush()
            print(json.dumps({'executed': True, 'unique_structures': len(structures), 'output': str(OUT)}))
        except Exception:
            error = traceback.format_exc()
            save_json(OUT / 'build_error.json', {'error': error})
            mw.writerow({'state_id': 'state_00', 'solver_status': 'INPUT_ERROR', 'validation_ok': False, 'error': error})
            raise


if __name__ == '__main__':
    main()
