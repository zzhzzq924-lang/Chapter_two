"""M2-B1: validate four inputs and record exactly 24 selections, without repair."""
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
POOL = ROOT / 'work/phase5_m2_state_pool'
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.decision_associations import analyze_decision_associations
from j_rqs.knowledge_neighborhoods import select_neighborhood
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.recovery_validation import validate_recovery_solution

OPERATORS = ('random', 'critical_path', 'bottleneck_machine',
             'qualification_shared', 'recovery_budget', 'fusion')
FIELDS = ['state_id', 'operator', 'seed', 'selected_jobs', 'selection_reasons',
          'core_selected_jobs', 'fallback_selected_jobs', 'association_target_ids',
          'selection_elapsed_s', 'status', 'error']


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    csv_path = OUT / 'selection_raw.csv'
    log_path = OUT / 'execution_log.txt'
    if csv_path.exists() or log_path.exists():
        raise FileExistsError('Previous outputs exist; refusing to overwrite. Use a fresh script/output directory for a new execution.')
    with log_path.open('x', encoding='utf-8') as log:
        def note(message):
            log.write(datetime.now(timezone.utc).isoformat() + ' ' + message + '\n')
            log.flush()
        note('START M2-B1; size=3 seed=101 graph=None default fusion weights; no repair calls')
        try:
            protocol = json.loads((POOL / 'build_protocol.json').read_text(encoding='utf-8'))
            instance_path = Path(protocol['instance_path'])
            if file_hash(instance_path) != protocol['instance_sha256']:
                raise ValueError('Instance SHA-256 mismatch: ' + str(instance_path))
            wrapper = json.loads(instance_path.read_text(encoding='utf-8'))
            instance = instance_from_dict(wrapper.get('instance', wrapper))
            if instance.instance_id != 'KIM02_SHARED_B3_SHARED':
                raise ValueError('Unexpected instance_id: ' + instance.instance_id)
            note('PASS instance SHA-256=' + file_hash(instance_path))
            with (POOL / 'state_pool_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
                entries = list(csv.DictReader(stream))
            states = {}
            for state_id in ('state_00', 'state_01', 'state_02', 'state_03'):
                matches = [row for row in entries if row['state_id'] == state_id]
                if len(matches) != 1:
                    raise ValueError('Missing/duplicate manifest entry: ' + state_id)
                row = matches[0]
                path = POOL / 'states' / (state_id + '.json')
                if file_hash(path) != row['file_sha256']:
                    raise ValueError('State file SHA-256 mismatch: ' + state_id)
                solution = solution_from_dict(json.loads(path.read_text(encoding='utf-8')))
                solution_hash = hashlib.sha256(encode(solution_to_dict(solution)).encode('utf-8')).hexdigest()
                if solution_hash != row['solution_sha256']:
                    raise ValueError('Canonical solution SHA-256 mismatch: ' + state_id)
                violations = validate_recovery_solution(instance, solution)
                if violations:
                    raise ValueError(state_id + ' independent validation failed: ' + repr(violations))
                states[state_id] = solution
                note('PASS ' + state_id + ' file_sha256=' + file_hash(path) + ' solution_sha256=' + solution_hash + ' independent_validation=PASS')
            # Reuse only M1's observation helper; do not run its main or repair.
            helper_path = ROOT / 'work/phase5_single_step_mechanism_validation/run_phase5m1.py'
            spec = importlib.util.spec_from_file_location('m1_selection_observation', helper_path)
            helper = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(helper)
            note('Reusing M1 split_core_and_fill helper. Random sampling is the random operator core, not generic fill. Only explicitly named qualification target IDs are exposed; budget/fusion target IDs remain NOT_EXPOSED.')
            completed = errors = 0
            with csv_path.open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                for state_id, solution in states.items():
                    # Same graph=None analysis as M1; one association object per state.
                    associations = analyze_decision_associations(instance, solution, graph=None)
                    note('PASS association analysis ' + state_id)
                    for operator in OPERATORS:
                        row = {field: 'NOT_EXPOSED' for field in FIELDS}
                        row.update(state_id=state_id, operator=operator, seed=101, error='')
                        started = time.perf_counter()
                        try:
                            selection = select_neighborhood(operator, instance, solution, associations, size=3, seed=101)
                            row['selection_elapsed_s'] = time.perf_counter() - started
                            core, fallback, _ = helper.split_core_and_fill(selection)
                            if operator == 'random':
                                core, fallback = list(selection.selected_jobs), []
                            if sorted(core + fallback) != list(selection.selected_jobs):
                                core = fallback = 'NOT_EXPOSED'
                            targets = []
                            if operator == 'qualification_shared':
                                for reason in selection.reasons:
                                    match = re.search(r'qualification (.+)@M(\d+)$', reason)
                                    if match:
                                        targets.append(match.group(1) + '@M' + match.group(2))
                                targets = encode(sorted(set(targets)))
                            elif operator in ('recovery_budget', 'fusion', 'critical_path', 'bottleneck_machine'):
                                targets = 'NOT_EXPOSED'
                            else:
                                targets = encode([])
                            row.update(selected_jobs=encode(list(selection.selected_jobs)),
                                       selection_reasons=encode(list(selection.reasons)),
                                       core_selected_jobs=encode(core) if isinstance(core, list) else core,
                                       fallback_selected_jobs=encode(fallback) if isinstance(fallback, list) else fallback,
                                       association_target_ids=targets, status='OK')
                            completed += 1
                            note('OK ' + state_id + ' ' + operator)
                        except Exception:
                            errors += 1
                            row.update(status='ERROR', error=traceback.format_exc(), selection_elapsed_s=time.perf_counter() - started)
                            note('ERROR ' + state_id + ' ' + operator + '\n' + row['error'])
                        writer.writerow(row)
                        stream.flush()
            note(f'FINISH successful_selections={completed} selection_errors={errors} rows=24 inputs_validated=4')
            print(encode({'successful_selections': completed, 'errors': errors, 'inputs_validated': 4, 'output': str(OUT)}))
        except Exception:
            note('FATAL STOP\n' + traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
