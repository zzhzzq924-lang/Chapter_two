"""Three calls with one loaded complete graph, with runtime file access blocked."""
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.joint_actions import propose_joint_actions, select_alternative_machine
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.recovery_validation import validate_recovery_solution


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True)


def main():
    record_path = OUT / 'execution_validation.json'
    state_ids = ('state_00', 'state_02', 'state_03')
    if record_path.exists() or any((OUT / (state + '_actions.json')).exists() for state in state_ids):
        raise FileExistsError('Prior outputs exist; refusing overwrite')
    record = {'status': 'STARTED', 'errors': [], 'states': [], 'graph_load_calls': 0}
    try:
        graph_path = ROOT / 'work/phase5_full_process_kg/kim02_full_process_graph.json'
        graph_record = json.loads((graph_path.parent / 'graph_coverage_query_validation.json').read_text(encoding='utf-8'))
        assert sha(graph_path) == graph_record['graph_sha256']
        instance_path = Path(graph_record['instance_file'])
        assert sha(instance_path) == graph_record['instance_sha256']
        instance = instance_from_dict(json.loads(instance_path.read_text(encoding='utf-8'))['instance'])
        graph = ProcessKnowledgeGraph.load_json(graph_path)
        record['graph_load_calls'] = 1
        graph_hash = digest(graph.to_dict())
        graph_object_id = id(graph)
        record.update(graph_path=str(graph_path), graph_sha256=sha(graph_path), instance_sha256=sha(instance_path))
        pool = ROOT / 'work/phase5_m2_state_pool'
        with (pool / 'state_pool_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
            manifest = {r['state_id']: r for r in csv.DictReader(stream)}
        assert select_alternative_machine({8: 2, 3: 2, 1: 4}) == 3
        for state_id in state_ids:
            state_path = pool / 'states' / (state_id + '.json')
            assert sha(state_path) == manifest[state_id]['file_sha256']
            current = solution_from_dict(json.loads(state_path.read_text(encoding='utf-8')))
            solution_hash = digest(solution_to_dict(current))
            assert solution_hash == manifest[state_id]['solution_sha256']
            assert not validate_recovery_solution(instance, current)
            # Proposal normal entry point must work with zero runtime file reads.
            with patch('builtins.open', side_effect=AssertionError('Runtime file access forbidden')), \
                 patch.object(Path, 'open', side_effect=AssertionError('Runtime Path access forbidden')), \
                 patch.object(graph, 'neighbors', wraps=graph.neighbors) as neighbors, \
                 patch.object(graph, 'operation_candidate_machines', wraps=graph.operation_candidate_machines) as machines, \
                 patch.object(graph, 'qualification_status', wraps=graph.qualification_status) as qualifications, \
                 patch.object(graph, 'shared_qualification', wraps=graph.shared_qualification) as shared:
                actions = propose_joint_actions(graph, instance, current)
                query_counts = {'neighbors': neighbors.call_count, 'operation_candidate_machines': machines.call_count,
                                'qualification_status': qualifications.call_count, 'shared_qualification': shared.call_count}
            assert all(query_counts.values())
            assert digest(graph.to_dict()) == graph_hash and id(graph) == graph_object_id
            assert digest(solution_to_dict(current)) == solution_hash
            edge_keys = {(e.subject_id, e.relation_type, e.object_id) for e in graph.edges}
            summary = {}
            for action in actions:
                qin = tuple(action['q_in_key'])
                qout = tuple(action['q_out_key']) if action['q_out_key'] else None
                assert qin not in current.recovered and instance.is_recoverable(*qin)
                assert len(action['graph_evidence']['potential_shared_job_ids']) >= 2
                if len(current.recovered) < instance.recovery_limit:
                    assert qout is None
                else:
                    assert qout in current.recovered
                actual_users = []
                for key, machine in current.assignment.items():
                    op = instance.job(key[0]).route(key[1]).operation(key[2])
                    if (op.category_id, machine) == qout:
                        actual_users.append(list(key))
                assert sorted(actual_users) == sorted(action['state_evidence']['q_out_actual_users'])
                for relation in action['graph_evidence']['relation_keys']:
                    assert (relation['subject_id'], relation['relation_type'], relation['object_id']) in edge_keys
                assert all(n in graph.nodes for n in action['graph_evidence']['node_ids'])
                for item in action['candidate_machines']:
                    key = tuple(item['operation_key'])
                    op = instance.job(key[0]).route(key[1]).operation(key[2])
                    assert current.route_of_job[key[0]] == key[1]
                    assert current.assignment[key] in item['allowed_machines']
                    assert set(item['allowed_machines']) <= set(op.machines)
                for reassignment in action['state_evidence']['exchange_reassignments']:
                    key = tuple(reassignment['operation_key'])
                    op = instance.job(key[0]).route(key[1]).operation(key[2])
                    alternative = reassignment['alternative_machine']
                    assert instance.is_currently_qualified(op.category_id, alternative) or (op.category_id, alternative) in set(current.recovered) - {qout}
                for job, routes in action['alternative_routes'].items():
                    assert {r['route_id'] for r in routes} == set(instance.job(int(job)).route_ids) - {current.route_of_job[int(job)]}
                summary.setdefault(action['q_in'], []).append(action['q_out'])
            save(OUT / (state_id + '_actions.json'), {'state_id': state_id, 'input_state_path': str(state_path),
                'solution_sha256': solution_hash, 'graph_file_sha256': sha(graph_path), 'actions': actions})
            record['states'].append({'state_id': state_id, 'input_file_sha256': sha(state_path),
                'solution_sha256': solution_hash, 'graph_object_id': id(graph), 'action_count': len(actions),
                'targets_and_exchanges': summary, 'graph_query_counts': query_counts,
                'input_validation_passed': True, 'entity_and_relation_mapping_passed': True,
                'runtime_file_reads_blocked': True, 'graph_and_solution_unchanged': True})
        record.update(status='SUCCESS', same_graph_object_all_calls=True, proposal_calls=3,
                      unimplemented=['route switching and route release masks are outside this interface',
                                     'budget exchanges requiring newly recovered substitute qualifications are unsupported'])
        save(record_path, record)
        print(json.dumps(record['states'], ensure_ascii=False))
    except Exception:
        record.update(status='ERROR')
        record['errors'].append(traceback.format_exc())
        save(record_path, record)
        raise


if __name__ == '__main__':
    main()
