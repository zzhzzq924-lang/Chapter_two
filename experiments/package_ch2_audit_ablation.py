"""Package completed adapter results for GitHub; no algorithms are run."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def package(source, target):
    if target.exists():
        raise FileExistsError(target)
    rows=[load(p) for p in sorted((source/'runs').glob('*.json'))]
    expected={(f'KG_MED_M{i:02d}',s) for i in range(1,9) for s in range(101,106)}
    if len(rows)!=40 or {(r['instance_id'],r['seed']) for r in rows}!=expected:
        raise ValueError('Incomplete or duplicate task coverage')
    mapping={str(source):'LOCAL_OUTPUT',str(source.parents[1]):'ARCHIVE_CODE_ROOT',
             r'D:\CODEX\2026-10-28\1-git-2-3-codex-4':'M_SOURCE_ROOT',
             r'D:\CODEX\2026-10-28\Chapter_two_job_nonoverlap_formal':'Z_SOURCE_ROOT'}
    manifest=load(source/'manifest.json')
    mapping[manifest['python_executable']]='PYTHON_EXECUTABLE'

    def clean(v):
        if isinstance(v,dict):return {clean(k):clean(x) for k,x in v.items()}
        if isinstance(v,list):return [clean(x) for x in v]
        if isinstance(v,str):
            for old,new in sorted(mapping.items(),key=lambda x:-len(x[0])):v=v.replace(old,new)
        return v

    def write_json(p,v):
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    target.mkdir(parents=True)
    copied=[]
    for name in ['audit_records.json','audit_report.json','manifest.json','preflight.json','status.json','summary.json']:
        write_json(target/name,clean(load(source/name)))
        copied.append(dict(source_name=name,source_sha256=digest(source/name),export_name=name,export_sha256=digest(target/name),transformation='local paths replaced by source-root labels'))
    for name in ['audit_inventory.csv','audit_statistics.csv','m_ablation_statistics.csv','paired_results.csv']:
        data=list(csv.DictReader(io.StringIO((source/name).read_text(encoding='utf-8-sig'))))
        with (target/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(clean(data))
        copied.append(dict(source_name=name,source_sha256=digest(source/name),export_name=name,export_sha256=digest(target/name),transformation='local paths replaced by source-root labels; numerical values preserved'))
    exported=[];traces=[]
    for row in rows:
        if not row['validation_ok'] or row['recovery_count']>3:raise ValueError(row['run_id'])
        for kind in ['solution','trace']:
            p=Path(row[kind+'_path'])
            if digest(p)!=row[kind+'_sha256']:raise ValueError(f'Corrupt {p.name}')
        rel='solutions/'+row['run_id']+'.json'
        dst=target/rel;dst.parent.mkdir(exist_ok=True)
        dst.write_bytes(Path(row['solution_path']).read_bytes())
        if digest(dst)!=row['solution_sha256']:raise ValueError('Copied solution hash mismatch')
        r=clean(row);r['solution_path']=rel;r['trace_path']='LOCAL_ONLY/artifacts/'+row['run_id']+'/attempt_1/trace.json'
        exported.append(r)
        traces.append(dict(run_id=row['run_id'],trace_sha256=row['trace_sha256'],solution_sha256=row['solution_sha256'],iterations=row['iterations'],trace_storage='local full trace; omitted from GitHub'))
    (target/'nojoint_runs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in exported),encoding='utf-8')
    write_json(target/'trace_manifest.json',traces)
    write_json(target/'validation_report.json',dict(record_count=40,unique_task_count=40,exact_expected_coverage=True,
        independent_validation_passed=40,budget_passed=40,solution_hash_passed=40,trace_hash_passed=40,
        solver_reruns_during_packaging=0,code_version_sha256=manifest['code_version_sha256'],
        source_file_transformations=copied,limitations='Existing historical validity fields are audited as recorded; new 40 NoJoint solutions independently validated by the selected old-model validator during solving.'))
    hashes={p.relative_to(target).as_posix():digest(p) for p in sorted(target.rglob('*')) if p.is_file()}
    write_json(target/'publication_hashes.json',hashes)
    print(f'Packaged {len(rows)} runs, 40 exact solution copies; source data unchanged')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--target',type=Path,required=True)
    a=ap.parse_args();package(a.source,a.target)
