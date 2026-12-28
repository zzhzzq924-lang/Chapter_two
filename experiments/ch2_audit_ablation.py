"""Read-only historical audit and resumable NoJoint adapter (no solver reimplementation)."""
from __future__ import annotations
import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OLD = Path(r'D:\CODEX\2026-10-28\1-git-2-3-codex-4')
ZEN = Path(r'D:\CODEX\2026-10-28\Chapter_two_job_nonoverlap_formal\work\zenodo_ipps_case\nine_cases')
MIDS = [f'KG_MED_M{i:02d}' for i in range(1, 9)]
SEEDS = [101, 102, 103, 104, 105]  # checked against the source protocol before solving
HISTORY = ['kg_alns_b2_random_cpsat_40cases_v1', 'kg_alns_diversity_b2_extension_v1',
           'kg_alns_diversity_b2_m03_m08_v1', 'kg_alns_diversity_cross_instance_v1',
           'kg_alns_diversity_formal_seeds104_105_v1']

def now():
    return datetime.now().astimezone().isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def json_write(path, data, exclusive=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, default=str)
    if exclusive:
        with path.open('x', encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
    else:
        tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            f.write(text); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)

def csv_write(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)

def records(path):
    if not Path(path).exists():
        return
    with Path(path).open(encoding='utf-8-sig') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                yield n, json.loads(line)

def normal(row, path, line, family='M'):
    iid = row.get('scenario') if family == 'Z' else row.get('instance_id')
    if family == 'M' and iid and iid.startswith('M'):
        iid = 'KG_MED_' + iid
    alg = row.get('algorithm') or ('KG-ALNS-B2' if row.get('mode') == 'b2' else row.get('mode'))
    alg = {'nojoint': 'NoJoint', 'ga': 'GA', 'cdr2': 'CDR2', 'cdr3': 'CDR3', 'cdr4': 'CDR4'}.get(alg, alg)
    obj = row.get('best_objective') or [None, None]
    c = row.get('cmax', row.get('final_cmax', obj[0]))
    r = row.get('recovery_count', row.get('final_recovery_count', obj[1]))
    return dict(family=family, instance_id=iid, algorithm=alg, seed=row.get('seed'),
                cmax=c, cmax_seconds=c / 1000 if family == 'Z' and c is not None else c,
                nrec=r, elapsed_s=row.get('elapsed_s', row.get('total_time_s', row.get('search_time_s'))),
                validation_ok=row.get('validation_ok'), solver_status=row.get('status'),
                source_file=str(path), source_line=line)

def historical():
    rows = []; rich = {}; raw_files = []
    for name in HISTORY:
        p = OLD / 'work' / name / 'runs.jsonl'; raw_files.append(p)
        for line, r in records(p):
            if name == HISTORY[0]:
                rows.append(normal(r, p, line))
            if r.get('algorithm') == 'KG-ALNS-B2' and r.get('algorithm_config'):
                key = (r['instance_id'], int(r['seed']))
                if key in rich and rich[key][0] != r:
                    # Duplicated rich records must agree in objective and provenance.
                    a = rich[key][0]
                    for field in ('algorithm_config', 'initial_solution_sha256', 'best_objective', 'cmax', 'recovery_count'):
                        if a.get(field) != r.get(field):
                            raise ValueError(f'Conflicting historical B2 {key}: {field}')
                rich[key] = (r, p, line)
    p = OLD / 'work/cdr_rule_baselines_8instances_v1/raw_results.jsonl'; raw_files.append(p)
    rows.extend(normal(r, p, line) for line, r in records(p) if r.get('record_type') != 'determinism_repeat')
    for p in sorted((OLD / 'work').glob('ga_vns_final_formal_40cases_w*/raw_runs.jsonl')):
        raw_files.append(p)
        rows.extend(normal(r, p, line) for line, r in records(p))
    for name in ('formal_b2_B1', 'nojoint_runs', 'ga_runs', 'cdr2_runs', 'cdr3_runs', 'cdr4_runs'):
        p = ZEN / f'{name}.jsonl'; raw_files.append(p)
        rows.extend(normal(r, p, line, 'Z') for line, r in records(p))
    unique = {}
    for row in rows:
        key = (row['family'], row['instance_id'], row['algorithm'], row['seed'])
        if key in unique:
            old = unique[key]
            if (old['cmax'], old['nrec']) != (row['cmax'], row['nrec']):
                raise ValueError(f'Conflicting historical result: {key}')
            continue
        unique[key] = row
    return list(unique.values()), rich, raw_files

def metric_summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row['family'], row['instance_id'], row['algorithm']), []).append(row)
    out = []
    for key, rs in sorted(groups.items()):
        valid = [r for r in rs if r['validation_ok'] is True and r['cmax_seconds'] is not None and r['nrec'] is not None]
        cs = [r['cmax_seconds'] for r in valid]; ns = [r['nrec'] for r in valid]
        out.append(dict(family=key[0], instance_id=key[1], algorithm=key[2], n_records=len(rs), n_valid=len(valid),
                        mean_cmax_s=statistics.mean(cs) if cs else None,
                        std_cmax_s=statistics.stdev(cs) if len(cs) > 1 else None,
                        mean_nrec=statistics.mean(ns) if ns else None, ddof=1))
    return out

def snapshot(out):
    import ortools
    from j_rqs.kg_medium_benchmark import canonical_hash
    files = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / 'j_rqs').glob('*.py'))}
    files[str(Path(__file__).relative_to(ROOT))] = sha(__file__)
    info = dict(created_at=now(), code_root=str(ROOT), code_files_sha256=files,
                code_version_sha256=canonical_hash(files), git_commit=None,
                git_note='Selected archive has no .git; content hashes identify the exact executed snapshot.',
                python=sys.version, python_executable=sys.executable, ortools=ortools.__version__,
                platform=platform.platform(), argv=sys.argv, raw_source_root=str(OLD), zenodo_source=str(ZEN),
                original_protocol_path=str(OLD/'work/phase6_medium_benchmark_v1/protocol.json'),
                original_protocol_sha256=sha(OLD/'work/phase6_medium_benchmark_v1/protocol.json'),
                ablation=dict(total_time_limit_s=180,repair_time_limit_s=2,workers=1,budget=3,
                              seeds_source='phase6 protocol.seeds, checked against per-run B2 algorithm_config',
                              compute_associations=True,only_config_difference='enabled_operators'))
    p = out / 'manifest.json'
    if p.exists():
        old = read(p)
        if old['code_version_sha256'] != info['code_version_sha256']:
            raise ValueError('Code changed since manifest: use a new output directory')
    else:
        json_write(p, info, exclusive=True)
    return info

def audit(out):
    rows, rich, files = historical()
    inventory = []
    lookup = {(r['family'], r['instance_id'], r['algorithm'], r['seed']): r for r in rows}
    for family, ids, algorithms in [('M', MIDS, ['CDR2','CDR3','CDR4','GA','VNS','CP-SAT','Random-ALNS','KG-ALNS-B2']),
                                   ('Z', [f'Z{i}' for i in range(1,10)], ['CDR2','CDR3','CDR4','GA','NoJoint','KG-ALNS-B2'])]:
        for iid in ids:
            for alg in algorithms:
                for seed in ([None] if alg.startswith('CDR') else SEEDS):
                    r = lookup.get((family, iid, alg, seed))
                    inventory.append(dict(family=family, instance_id=iid, algorithm=alg, seed=seed,
                        exists=r is not None, record_status='存在' if r else '缺失',
                        has_cmax=bool(r and r['cmax'] is not None), has_nrec=bool(r and r['nrec'] is not None),
                        has_elapsed=bool(r and r['elapsed_s'] is not None), has_validation=bool(r and r['validation_ok'] is not None),
                        source_file=r['source_file'] if r else None, source_line=r['source_line'] if r else None))
    json_write(out/'audit_records.json', rows)
    csv_write(out/'audit_inventory.csv', inventory)
    stats = metric_summary(rows); csv_write(out/'audit_statistics.csv', stats)
    z9 = [dict(r, claimed_std_s=47.12 if r['algorithm']=='NoJoint' else 0.27,
               agrees_at_2_decimals=round(r['std_cmax_s'],2)==(47.12 if r['algorithm']=='NoJoint' else 0.27))
          for r in stats if r['instance_id']=='Z9' and r['algorithm'] in ('NoJoint','KG-ALNS-B2')]
    report = dict(at=now(), ddof=1, raw_record_count=len(rows), rich_b2_count=len(rich), z9_check=z9,
                  input_files={str(p):sha(p) if p.exists() else None for p in files},
                  units='M uses original units (seconds); Z raw ms converted to seconds for statistics.',
                  missing=sum(not r['exists'] for r in inventory))
    json_write(out/'audit_report.json', report)
    print(f'AUDIT COMPLETE: raw={len(rows)}, rich_B2={len(rich)}, missing={report["missing"]}', flush=True)
    return rows, rich

def preflight(rich):
    from j_rqs.kg_alns_b2_random_cpsat_40cases import _config
    from j_rqs.kg_alns_comparison_pilot import _config_payload
    from j_rqs.kg_medium_benchmark import canonical_hash
    from j_rqs.phase5_generator import load_instance
    from j_rqs.phase5_experiments import load_shared_initial, solution_to_dict
    from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
    from j_rqs.recovery_validation import validate_recovery_solution
    src = OLD/'work/phase6_medium_benchmark_v1'; protocol = read(src/'protocol.json')
    if protocol['seeds'] != SEEDS:
        raise ValueError(f'Seed protocol mismatch: {protocol["seeds"]}')
    inputs = {r['instance_id']:r for r in protocol['inputs']}; states=[]
    for iid in MIDS:
        ip=src/'instances'/f'{iid}.json'; gp=src/'graphs'/f'{iid}.json'
        bundle=load_instance(ip); graph=ProcessKnowledgeGraph.load_json(gp)
        fact=inputs[iid]
        for field, actual in [('instance_file_sha256',sha(ip)),('graph_file_sha256',sha(gp)),('instance_hash',bundle.instance_hash)]:
            if actual != fact[field]: raise ValueError(f'{iid}: {field} mismatch')
        if bundle.instance.recovery_limit != 3: raise ValueError(f'{iid}: B != 3')
        for seed in SEEDS:
            if (iid,seed) not in rich: raise ValueError(f'Missing full B2 config/provenance: {iid}/{seed}')
            raw, source, line=rich[iid,seed]; full=_config('KG-ALNS-B2',seed)
            expected=_config_payload(full)
            if raw['algorithm_config'] != expected: raise ValueError(f'{iid}/{seed}: historical full config mismatch')
            for field in ('instance_file_sha256','graph_file_sha256','instance_hash'):
                if raw.get(field) != fact[field]: raise ValueError(f'{iid}/{seed}: B2 {field} mismatch')
            path=src/'initial_solutions'/f'{iid}_seed{seed}.json'; initial=load_shared_initial(path)
            if not initial.validation_ok or initial.solution is None: raise ValueError(f'{iid}/{seed}: invalid frozen initial')
            issues=validate_recovery_solution(bundle.instance,initial.solution)
            if issues: raise ValueError(f'{iid}/{seed}: initial violations {issues}')
            ih=canonical_hash(solution_to_dict(initial.solution))
            if ih != raw['initial_solution_sha256'] or initial.instance_hash != bundle.instance_hash:
                raise ValueError(f'{iid}/{seed}: initial hash mismatch')
            cfg=dataclasses.replace(full,enabled_operators=tuple(o for o in full.enabled_operators if o!='kg_joint'))
            actual=_config_payload(cfg)
            diff=[k for k in expected if expected[k]!=actual[k]]
            if diff != ['enabled_operators'] or not cfg.compute_associations: raise ValueError(f'Unexpected NoJoint config diff: {diff}')
            from j_rqs.alns_operator_selection import AdaptiveOperatorSelector
            probs=AdaptiveOperatorSelector(cfg.enabled_operators, cfg.initial_operator_weights,
                cfg.minimum_operator_weight, cfg.exploration_probability).probabilities()
            # probabilities() reports six-decimal values; allow their rounding error.
            if 'kg_joint' in probs or len(probs)!=6 or not math.isclose(sum(probs.values()),1,abs_tol=5e-6):
                raise ValueError(f'Probability normalization failed: {probs}')
            states.append(dict(instance_id=iid,seed=seed,instance=bundle.instance,graph=graph,initial=initial.solution,
                config=cfg,initial_path=str(path),initial_file_sha256=sha(path),initial_solution_sha256=ih,
                instance_file_sha256=sha(ip),graph_file_sha256=sha(gp),instance_hash=bundle.instance_hash,
                full_record_source=str(source),full_record_line=line,initial_probabilities=probs))
    return states

def completed(out):
    rows=[]
    for p in sorted((out/'runs').glob('*.json')):
        r=read(p)
        if r.get('validation_ok') is True:
            sol=Path(r['solution_path']); tr=Path(r['trace_path'])
            if not sol.exists() or sha(sol)!=r['solution_sha256'] or not tr.exists() or sha(tr)!=r['trace_sha256']:
                raise ValueError(f'Completed artifact missing or corrupted: {p}')
            rows.append(r)
    keys=[(r['instance_id'],r['seed']) for r in rows]
    if len(keys)!=len(set(keys)): raise ValueError('Duplicate successful task keys')
    return rows

def status(out, phase, **extra):
    done=completed(out)
    json_write(out/'status.json',dict(updated_at=now(),pid=os.getpid(),phase=phase,
        completed=len(done),planned=40,remaining=40-len(done),**extra))

def run(out):
    from j_rqs.kg_alns import run_kg_alns
    from j_rqs.phase5_experiments import solution_to_dict
    from j_rqs.recovery_validation import validate_recovery_solution,recompute_recovery_metrics
    from j_rqs.kg_alns_comparison_pilot import _config_payload
    _,rich,_=historical()
    try:
        states=preflight(rich)
    except Exception as exc:
        status(out,'BLOCKED',blocker=str(exc)); print(f'BLOCKED: {exc}',flush=True); return False
    json_write(out/'preflight.json',dict(ok=True,at=now(),tasks=[{k:v for k,v in s.items() if k not in ('instance','graph','initial','config')} | {'config':_config_payload(s['config'])} for s in states]))
    done={(r['instance_id'],r['seed']) for r in completed(out)}; failures=[]
    for s in states:
        iid,seed=s['instance_id'],s['seed']; key=f'{iid}_seed{seed}_NoJoint'
        if (iid,seed) in done: continue
        attempts=out/'attempts'; attempts.mkdir(exist_ok=True)
        attempt=1+len(list(attempts.glob(key+'_*.json')))
        status(out,'RUNNING',active_task=key,attempt=attempt,failed_tasks=failures)
        print(f'{now()} START {key} attempt={attempt}',flush=True)
        start=time.perf_counter()
        try:
            result=run_kg_alns(s['instance'],s['config'],initial_solution=s['initial'],graph=s['graph'])
            elapsed=time.perf_counter()-start; sol=result.best_solution
            issues=validate_recovery_solution(s['instance'],sol) if sol else ['NO_SOLUTION']
            c,n,_=recompute_recovery_metrics(s['instance'],sol) if sol else (None,None,None)
            if n is not None and n>3: issues=list(issues)+['BUDGET_EXCEEDED']
            for entry in result.trace:
                probs=entry.get('operator_selection_probability')
                if isinstance(probs,dict) and ('kg_joint' in probs or not math.isclose(sum(probs.values()),1,abs_tol=2e-5)):
                    raise ValueError(f'Trace probability normalization failed: {probs}')
            artifact=out/'artifacts'/key/f'attempt_{attempt}'; artifact.mkdir(parents=True,exist_ok=False)
            sp=artifact/'solution.json'; tp=artifact/'trace.json'
            json_write(sp,solution_to_dict(sol) if sol else None,True)
            json_write(tp,dict(trace=result.trace,weight_history=result.weight_history,operator_stats=result.operator_stats,final_weights=result.final_weights),True)
            row=dict(run_id=key,instance_id=iid,seed=seed,algorithm='NoJoint',budget=3,
                cmax=c,recovery_count=n,elapsed_s=elapsed,status=result.status,validation_ok=sol is not None and not issues,
                validation_issues=[str(x) for x in issues],algorithm_config=_config_payload(s['config']),
                initial_path=s['initial_path'],initial_solution_sha256=s['initial_solution_sha256'],
                instance_hash=s['instance_hash'],instance_file_sha256=s['instance_file_sha256'],graph_file_sha256=s['graph_file_sha256'],
                solution_path=str(sp),solution_sha256=sha(sp),trace_path=str(tp),trace_sha256=sha(tp),
                code_version_sha256=read(out/'manifest.json')['code_version_sha256'],iterations=result.iterations,finished_at=now())
            json_write(attempts/f'{key}_{attempt}.json',row,True)
            if row['validation_ok']:
                json_write(out/'runs'/f'{key}.json',row,True); done.add((iid,seed))
            else: failures.append(dict(task=key,error=row['validation_issues']))
            print(f'{now()} FINISH {key}: valid={row["validation_ok"]} objective=({c},{n})',flush=True)
        except Exception:
            error=traceback.format_exc(); failures.append(dict(task=key,error=error))
            p=attempts/f'{key}_{attempt}.json'
            if not p.exists(): json_write(p,dict(run_id=key,status='ERROR',error=error,elapsed_s=time.perf_counter()-start),True)
            print(error,flush=True)
        status(out,'RUNNING',failed_tasks=failures)
    status(out,'COMPLETED' if len(done)==40 else 'FINISHED_WITH_FAILURES',failed_tasks=failures)
    return True

def summarize(out):
    rows=read(out/'audit_records.json') if (out/'audit_records.json').exists() else []
    new=completed(out)
    converted=[dict(family='M',instance_id=r['instance_id'],algorithm='NoJoint',seed=r['seed'],cmax=r['cmax'],
        cmax_seconds=r['cmax'],nrec=r['recovery_count'],elapsed_s=r['elapsed_s'],validation_ok=r['validation_ok']) for r in new]
    stats=metric_summary([r for r in rows if r['family']=='M' and r['algorithm']=='KG-ALNS-B2']+converted)
    csv_write(out/'m_ablation_statistics.csv',stats)
    lookup={(r['instance_id'],r['seed']):r for r in rows if r['family']=='M' and r['algorithm']=='KG-ALNS-B2'}
    nj={(r['instance_id'],r['seed']):r for r in new}; pairs=[]
    for iid in MIDS:
        for seed in SEEDS:
            a=lookup.get((iid,seed));b=nj.get((iid,seed))
            valid=a and b and a['validation_ok'] is True and b['validation_ok'] is True and a['cmax'] is not None and a['nrec'] is not None
            outcome='无法配对'
            if valid:
                x=(a['cmax'],a['nrec']); y=(b['cmax'],b['recovery_count'])
                outcome='完整算法胜' if x<y else '平' if x==y else '完整算法负'
            pairs.append(dict(instance_id=iid,seed=seed,outcome=outcome,full_cmax=a['cmax'] if a else None,
                full_nrec=a['nrec'] if a else None,nojoint_cmax=b['cmax'] if b else None,nojoint_nrec=b['recovery_count'] if b else None))
    csv_write(out/'paired_results.csv',pairs)
    json_write(out/'summary.json',dict(at=now(),completed_nojoint=len(new),planned=40,
        paired=sum(r['outcome']!='无法配对' for r in pairs),counts={k:sum(r['outcome']==k for r in pairs) for k in ['完整算法胜','平','完整算法负','无法配对']},ddof=1))
    print(f'SUMMARY saved: NoJoint={len(new)}/40',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    for name in ['audit','run-no-joint','summarize']:
        p=sub.add_parser(name);p.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=out/'driver.lock'
    owns_lock = args.command != 'summarize'
    if owns_lock and lock.exists():
        raise RuntimeError(f'Concurrent driver lock exists: {lock}; verify recorded PID before removing a stale lock.')
    if owns_lock:
        with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        snapshot(out)
        if args.command=='audit': audit(out)
        elif args.command=='run-no-joint':
            if not run(out): return 2
        else:summarize(out)
        return 0
    except Exception as exc:
        status(out,'ERROR',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        if owns_lock: lock.unlink(missing_ok=True)

if __name__=='__main__':
    raise SystemExit(main())
