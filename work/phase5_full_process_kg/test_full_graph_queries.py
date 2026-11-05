"""Build/load and validate full KIM02 graph; relationship queries only."""
import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from j_rqs.phase5_generator import instance_from_dict
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_coverage(graph, instance):
    expected = {kind: set() for kind in ('Job', 'Route', 'Operation', 'Machine', 'ProcessCategory', 'Qualification')}
    expected_edges = set()
    def relationship(a, r, b): expected_edges.add((a, r, b))
    for category in instance.categories:
        expected['ProcessCategory'].add(graph.category_node(category.category_id))
    for machine in instance.machines:
        mid = graph.machine_node(machine.machine_id)
        expected['Machine'].add(mid)
        for cat in machine.basic_categories:
            qid = graph.qualification_node(cat, machine.machine_id)
            expected['Qualification'].add(qid)
            relationship(mid, 'MACHINE_HAS_BASIC_CATEGORY', graph.category_node(cat))
            relationship(qid, 'QUALIFICATION_OF_MACHINE', mid)
            relationship(qid, 'QUALIFICATION_OF_CATEGORY', graph.category_node(cat))
            status = graph.qualification_status(cat, machine.machine_id)
            assert status['a'] == instance.is_currently_qualified(cat, machine.machine_id)
            assert status['h'] == instance.is_recoverable(cat, machine.machine_id)
    for job in instance.jobs:
        jid = graph.job_node(job.job_id)
        expected['Job'].add(jid)
        queried_routes = graph.neighbors(jid, 'JOB_HAS_ROUTE')
        assert {n.attributes['route_id'] for n in queried_routes} == set(job.route_ids)
        for route in job.routes:
            rid = graph.route_node(job.job_id, route.route_id)
            expected['Route'].add(rid)
            relationship(jid, 'JOB_HAS_ROUTE', rid)
            assert {n.attributes['operation_index'] for n in graph.neighbors(rid, 'ROUTE_CONTAINS_OPERATION')} == {o.index for o in route.operations}
            for op in route.operations:
                oid = graph.recovery_operation_node(job.job_id, route.route_id, op.index)
                expected['Operation'].add(oid)
                relationship(rid, 'ROUTE_CONTAINS_OPERATION', oid)
                relationship(oid, 'OPERATION_OF_CATEGORY', graph.category_node(op.category_id))
                assert [n.attributes['category_id'] for n in graph.neighbors(oid, 'OPERATION_OF_CATEGORY')] == [op.category_id]
                candidates = graph.operation_candidate_machines(oid)
                assert {(r['machine_id'], r['processing_time'], r['a'], r['h']) for r in candidates} == {
                    (m, t, instance.is_currently_qualified(op.category_id, m), instance.is_recoverable(op.category_id, m)) for m, t in op.times}
                for m, _ in op.times:
                    relationship(oid, 'OPERATION_CANDIDATE_ON_MACHINE', graph.machine_node(m))
            for before, after in route.precedence_pairs:
                relationship(graph.recovery_operation_node(job.job_id, route.route_id, before),
                             'OPERATION_PRECEDES_OPERATION', graph.recovery_operation_node(job.job_id, route.route_id, after))
    for kind, ids in expected.items():
        assert {n.node_id for n in graph.nodes_of_type(kind)} == ids, kind
    actual_edges = {(e.subject_id, e.relation_type, e.object_id) for e in graph.edges if e.attributes.get('origin') == 'instance_snapshot'}
    assert actual_edges == expected_edges
    assert all(e.subject_id in graph.nodes and e.object_id in graph.nodes for e in graph.edges)
    assert all('q' not in n.attributes for n in graph.nodes.values())
    return {'all_required_coverage_passed': True, 'entities': {k: len(v) for k, v in expected.items()},
            'instance_relationships': len(expected_edges),
            'precedence_relations': sum(e.relation_type == 'OPERATION_PRECEDES_OPERATION' for e in graph.edges),
            'candidate_machine_time_relations': sum(e.relation_type == 'OPERATION_CANDIDATE_ON_MACHINE' for e in graph.edges),
            'currently_qualified_pairs': sum(bool(n.attributes['a']) for n in graph.nodes_of_type('Qualification')),
            'recoverable_pairs': sum(bool(n.attributes['h']) for n in graph.nodes_of_type('Qualification')),
            'missing_required_relations': []}


def main():
    snapshot = OUT / 'kim02_full_process_graph.json'
    record = OUT / 'graph_coverage_query_validation.json'
    if snapshot.exists() or record.exists():
        raise FileExistsError('Prior outputs exist; refusing overwrite')
    protocol_path = ROOT / 'work/phase5_m2_state_pool/build_protocol.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    instance_path = Path(protocol['instance_path'])
    assert sha(instance_path) == protocol['instance_sha256']
    instance = instance_from_dict(json.loads(instance_path.read_text(encoding='utf-8'))['instance'])
    # Construct once; repeated queries below reuse this exact graph object.
    graph = ProcessKnowledgeGraph.from_recovery_instance(instance)
    coverage = validate_coverage(graph, instance)
    rebuilt = ProcessKnowledgeGraph.from_recovery_instance(instance)
    assert rebuilt.to_dict() == graph.to_dict(), 'Non-repeatable construction'
    graph.write_json(snapshot)
    loaded = ProcessKnowledgeGraph.load_json(snapshot)
    assert loaded.to_dict() == graph.to_dict(), 'Snapshot roundtrip mismatch'
    assert validate_coverage(loaded, instance) == coverage

    # Real queries: start from graph job nodes, not prior dependency artifacts.
    job_node = sorted(graph.nodes_of_type('Job'), key=lambda n: n.attributes['job_id'])[0]
    routes = graph.neighbors(job_node.node_id, 'JOB_HAS_ROUTE')
    route = sorted(routes, key=lambda n: n.attributes['route_id'])[0]
    operations = graph.neighbors(route.node_id, 'ROUTE_CONTAINS_OPERATION')
    query_operations = []
    for operation in operations:
        category = graph.neighbors(operation.node_id, 'OPERATION_OF_CATEGORY')[0]
        candidates = graph.operation_candidate_machines(operation.node_id)
        query_operations.append({'operation_id': operation.node_id, 'category_id': category.attributes['category_id'],
            'candidate_machines': candidates, 'qualification_status': [
                {'machine_id': c['machine_id'], **graph.qualification_status(category.attributes['category_id'], c['machine_id'])} for c in candidates]})

    # Shared qualification queries cover all graph-derived cross-job pairs.
    shared = []
    for qnode in graph.nodes_of_type('Qualification'):
        qa = qnode.attributes
        if not (qa['a'] or qa['h']): continue
        candidates = []
        for operation in graph.nodes_of_type('Operation'):
            categories = graph.neighbors(operation.node_id, 'OPERATION_OF_CATEGORY')
            if categories[0].attributes['category_id'] == qa['category_id'] and any(
                    row['machine_id'] == qa['machine_id'] for row in graph.operation_candidate_machines(operation.node_id)):
                candidates.append(operation)
        jobs = {n.attributes['job_id'] for n in candidates}
        if len(jobs) < 2: continue
        rows = graph.shared_qualification(qa['category_id'], [n.node_id for n in candidates])
        match = [r for r in rows if r['machine_id'] == qa['machine_id']]
        assert len(match) == 1
        shared.append({**match[0], 'job_ids': sorted(jobs), 'origin': 'instance_snapshot'})
    assert sum(bool(r['h']) for r in shared) == 4
    stream = io.StringIO()
    # Locate existing class by method to avoid depending on its class name.
    import tests.test_process_kg_route_reasoning as existing_tests
    classes = [obj for obj in vars(existing_tests).values() if isinstance(obj, type) and issubclass(obj, unittest.TestCase)
               and hasattr(obj, 'test_schema_queries_and_export_import')]
    assert len(classes) == 1
    suite = unittest.TestSuite([classes[0]('test_schema_queries_and_export_import')])
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    assert result.wasSuccessful(), stream.getvalue()
    data = {'status': 'SUCCESS', 'previous_complete_kim02_snapshot_found': False,
        'discovery': 'project JSON snapshots searched for ProcessKnowledgeGraph/v1; no saved complete graph found before this build',
        'instance_id': instance.instance_id, 'instance_file': str(instance_path), 'instance_sha256': sha(instance_path),
        'graph_file': str(snapshot), 'graph_sha256': sha(snapshot), 'node_count': len(graph.nodes), 'edge_count': len(graph.edges),
        'source': graph.metadata, 'coverage': coverage, 'repeatable_build': True, 'load_roundtrip': True,
        'queries': {'job_id': job_node.attributes['job_id'], 'job_routes': [n.attributes['route_id'] for n in routes],
                    'queried_route': route.attributes['route_id'], 'route_operations': query_operations, 'cross_job_shared_qualifications': shared},
        'backward_compatibility_regression': {'passed': True, 'tests_run': result.testsRun, 'output': stream.getvalue()},
        'limitations': ['RecoveryInstance does not contain upstream Feature/Requirement/Method rule entities; these are not reconstructed or invented.',
                        'Qualification layer is explicitly synthetic in the supplied instance notes/tags; not industrial qualification evidence.',
                        'No RecoverySolution loaded: dynamic route/assignment/start/recovery decisions are excluded.',
                        'Supplied route/candidate facts are covered; no budget feasibility proof or fresh route reasoning performed.'],
        'source_inspection': {'process_knowledge_graph.py': 'existing build(rules,jobs), register_route, neighbors, qualification_status, shared_qualification, write_json/load_json reused',
            'route_reasoning.py': 'generate_candidate_routes requires ProcessRuleSet/JobDemand unavailable in KIM02 snapshot; not invoked',
            'decision_associations.py': 'optional graph supplies qualification facts; dynamic state remains in solution',
            'phase5_experiments.py': 'existing search call does not pass graph; unchanged in this task'},
        'errors': []}
    with record.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    print(json.dumps({'status': 'SUCCESS', 'coverage': coverage, 'shared_queries': len(shared), 'nodes': len(graph.nodes), 'edges': len(graph.edges)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
