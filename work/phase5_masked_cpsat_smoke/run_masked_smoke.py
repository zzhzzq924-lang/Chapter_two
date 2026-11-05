"""One masked repair plus existing minimal no-mask regression tests."""
import csv
import hashlib
import io
import json
import sys
import time
import traceback
import unittest
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.recovery_local_repair import generate_neighborhood_candidate
from j_rqs.recovery_solver import RecoverySolverConfig
from j_rqs.recovery_validation import validate_recovery_solution, recompute_recovery_metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, data):
    with (OUT / name).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')


def value(solution, kind, key):
    if kind == 'y': return int(solution.route_of_job.get(key[0]) == key[1])
    if kind == 'q': return int(tuple(key) in solution.recovered)
    return int(solution.assignment.get(tuple(key[:3])) == key[3])


def main():
    names = ('masked_solver_raw.json', 'applied_mask_audit.json', 'regression_raw.json', 'candidate_solution.json')
    if any((OUT / n).exists() for n in names):
        raise FileExistsError('Previous smoke outputs exist; refusing overwrite/retry')
    raw, audit = {'status': 'STARTED', 'errors': [], 'masked_repair_calls': 0}, {}
    try:
        protocol_path = ROOT / 'work/phase5_m2_state_pool/build_protocol.json'
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        instance_path = Path(protocol['instance_path'])
        state_path = ROOT / 'work/phase5_m2_state_pool/states/state_00.json'
        mask_path = ROOT / 'work/phase5_kg_joint_mask/swap_action_mask.json'
        validation_path = mask_path.parent / 'mask_validation.json'
        validation = json.loads(validation_path.read_text(encoding='utf-8'))
        for path, digest in validation['input_hashes'].items():
            if Path(path).resolve() == (ROOT / 'j_rqs/recovery_solver.py').resolve():
                continue  # This task explicitly changes this interface.
            assert sha(Path(path)) == digest, 'Input hash mismatch: ' + path
        assert sha(instance_path) == protocol['instance_sha256']
        payload = json.loads(instance_path.read_text(encoding='utf-8'))
        instance = instance_from_dict(payload['instance'])
        current = solution_from_dict(json.loads(state_path.read_text(encoding='utf-8')))
        canonical = json.dumps(solution_to_dict(current), ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
        assert hashlib.sha256(canonical).hexdigest() == protocol['shared_solution_sha256']
        assert not validate_recovery_solution(instance, current)
        mask = json.loads(mask_path.read_text(encoding='utf-8'))
        raw.update(input_hashes={str(p): sha(p) for p in (protocol_path, instance_path, state_path, mask_path, validation_path)},
                   configuration={'time_limit_s': 1.0, 'workers': 1, 'random_seed': 101, 'timing_mode': 'global_resequence'})
        started = time.perf_counter()
        raw['masked_repair_calls'] = 1
        result = generate_neighborhood_candidate(instance, current, [1, 2, 5],
            RecoverySolverConfig(time_limit_s=1.0, workers=1, random_seed=101),
            local_timing_mode='global_resequence', repair_scope_mode='knowledge_scoped_repair',
            mask=mask, mask_audit=audit)
        raw['call_elapsed_s'] = time.perf_counter() - started
        outcome = asdict(result.outcome)
        outcome.pop('solution')
        raw.update(outcome=outcome, status=result.outcome.status, candidate_returned=result.candidate is not None,
                   local_validation_issues=list(result.validation_issues), pinned_decisions_ok=result.pinned_decisions_ok,
                   scope_fallback=result.scope_fallback, candidate_validation_passed=False)
        assert audit['counts'] == {'fixed_y': 23, 'fixed_other_q': 173, 'fixed_other_x': 700, 'released_q': 2, 'allowed_x': 6}
        if result.candidate is not None:
            candidate = result.candidate
            violations = validate_recovery_solution(instance, candidate)
            mask_errors = []
            changed = []
            for group in ('fixed_y', 'fixed_other_q', 'fixed_other_x', 'released_q', 'allowed_x'):
                for record in mask[group]:
                    observed = value(candidate, record['variable_type'], record['model_key'])
                    allowed = [record['fixed_value']] if group.startswith('fixed') else record['allowed_values']
                    if observed not in allowed:
                        mask_errors.append({'group': group, 'model_key': record['model_key'], 'actual': observed})
                    if observed != record['current_value']:
                        changed.append({'group': group, 'model_key': record['model_key'], 'before': record['current_value'], 'after': observed})
            raw.update(independent_violations=[asdict(v) for v in violations], mask_violations=mask_errors,
                       changed_variables=changed, all_fixed_variables_unchanged=not any(c['group'].startswith('fixed') for c in changed))
            assert not violations and not mask_errors and result.feasible, 'Candidate failed independent/mask validation'
            cmax, recoveries, _ = recompute_recovery_metrics(instance, candidate)
            raw.update(candidate_validation_passed=True, Cmax=cmax, recovery_count=recoveries)
            save('candidate_solution.json', solution_to_dict(candidate))
        else:
            raw['candidate_note'] = 'No candidate returned; only solver status is reported.'
    except Exception:
        raw['errors'].append(traceback.format_exc())
        raw['execution_error'] = True
    finally:
        save('masked_solver_raw.json', raw)
        save('applied_mask_audit.json', audit)

    # Two existing tiny tests exercise the old solver and local repair entrypoints.
    tests = ['tests.test_recovery_model.RecoveryModelTests.test_t1_no_recovery_uses_only_currently_qualified_machine',
             'tests.test_knowledge_neighborhoods.AssociationAndNeighborhoodTests.test_full_budget_allows_legal_replacement']
    buffer = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromNames(tests)
    regression = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    save('regression_raw.json', {'tests': tests, 'mask_passed': False, 'tests_run': regression.testsRun,
        'passed': regression.wasSuccessful(), 'failures': regression.failures, 'errors': regression.errors,
        'output': buffer.getvalue()})
    print(json.dumps({'status': raw['status'], 'candidate_valid': raw.get('candidate_validation_passed'),
                      'audit_counts': audit.get('counts'), 'regression_passed': regression.wasSuccessful(),
                      'errors': raw['errors']}, ensure_ascii=False))
    if raw['errors'] or not regression.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    main()
