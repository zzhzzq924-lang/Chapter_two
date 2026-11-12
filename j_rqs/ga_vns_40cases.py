"""Pilot/formal experiment driver for the GA and VNS baselines."""
from __future__ import annotations
import argparse,csv,json,platform,sys,time
from pathlib import Path
from .ga_scheduler import GAConfig,run_ga
from .vns_scheduler import run_vns
from .kg_alns_b2_random_cpsat_40cases import ALL_CASES,INPUT_ROOT,_load_state
from .kg_medium_benchmark import file_hash,canonical_hash
from .phase5_experiments import solution_to_dict
from .recovery_validation import validate_recovery_solution,recompute_recovery_metrics

def _run(state,alg,limit):
    out=run_ga(state['instance'],state['initial'],GAConfig(time_limit_s=limit,seed=state['seed'])) if alg=='GA' else run_vns(state['instance'],state['initial'],time_limit_s=limit,seed=state['seed'])
    sol=out['solution']; issues=validate_recovery_solution(state['instance'],sol); valid=not issues
    cmax=rec=None
    if valid: cmax,rec,_=recompute_recovery_metrics(state['instance'],sol)
    out.update({'instance_id':state['instance_id'],'seed':state['seed'],'algorithm':alg,'run_id':f"{state['instance_id']}|{state['seed']}|{alg}",'cmax':cmax,'recovery_count':rec,'initial_cmax':state['initial_cmax'],'initial_recovery_count':state['initial_recovery_count'],'validation_ok':valid,'budget_ok':bool(valid and rec<=state['instance'].recovery_limit),'violations':[str(x) for x in issues],'instance_hash':state['instance_hash'],'instance_file_sha256':state['instance_file_sha256'],'initial_solution_sha256':state['initial_solution_sha256'],'best_solution':solution_to_dict(sol) if valid else None,'trace':out.get('trace',[])})
    out['solution']=None
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--pilot',action='store_true'); ap.add_argument('--diagnostic',action='store_true'); ap.add_argument('--formal',action='store_true'); ap.add_argument('--worker-index',type=int,default=0); ap.add_argument('--worker-count',type=int,default=1); args=ap.parse_args(); root=Path(args.output); root.mkdir(parents=True,exist_ok=False)
    cases=[('KG_MED_M02',101),('KG_MED_M06',103),('KG_MED_M08',105)] if args.pilot else ([('KG_MED_M02',101),('KG_MED_M04',102),('KG_MED_M06',103),('KG_MED_M08',105)] if args.diagnostic else list(ALL_CASES))
    limit=20.0 if args.pilot else 180.0; rows=[]
    if args.formal and args.worker_count>1:
        cases=[case for idx,case in enumerate(cases) if idx % args.worker_count == args.worker_index]
    protocol={'schema':'GAVNS40/v1','git_baseline':__import__('subprocess').run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),'python':sys.version,'platform':platform.platform(),'cases':cases,'time_limit_s':limit,'algorithms':['GA','VNS'],'input_hashes':{}}
    for i,s in cases:
        st=_load_state(i,s); protocol['input_hashes'][f'{i}/{s}']={k:st[k] for k in ('instance_hash','instance_file_sha256','graph_file_sha256','initial_file_sha256','initial_solution_sha256')}
        for alg in ('GA','VNS'):
            row=_run(st,alg,limit); rows.append(row); (root/'raw_runs.jsonl').open('a',encoding='utf-8').write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    (root/'experiment_protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False,sort_keys=True),encoding='utf-8')
    fields=['run_id','instance_id','seed','algorithm','cmax','recovery_count','initial_cmax','initial_recovery_count','elapsed_s','iterations','status','validation_ok','budget_ok','instance_hash','initial_solution_sha256']
    with (root/'results.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields); w.writeheader(); [w.writerow({f:r.get(f) for f in fields}) for r in rows]

if __name__=='__main__': main()
