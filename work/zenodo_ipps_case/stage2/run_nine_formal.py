"""Resumable nine-case KG-ALNS runner; every record is flushed immediately."""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).parents[1]; PROJECT=ROOT.parents[1]
sys.path.insert(0,str(PROJECT))
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_validation import validate_recovery_solution,recompute_recovery_metrics
from construct_initial import construct_initial

SCENARIOS=[f"Z{i}" for i in range(1,10)]; SEEDS=[101,102,103,104,105]
OPS=("random","critical_path","bottleneck_machine","qualification_shared","recovery_budget","fusion","kg_joint")
def cfg(seed, seconds, enabled=True):
    operators = OPS if enabled else OPS[:-1]
    return KGALNSConfig(total_time_limit_s=seconds,repair_time_limit_s=2.0,max_iterations=10000,initial_time_limit_s=1.0,seed=seed,adaptive_weights=True,weight_update_period=5,reaction_factor=.3,exploration_probability=.05,cooling_rate=.97,initial_temperature_cmax=10.0,initial_temperature_recovery=1.0,adaptive_reward_mode='informative_reward',kg_joint_route_policy='alternate',kg_joint_selection_mode='value_ranked',diversity_control_enabled=True,enabled_operators=operators,compute_associations=enabled,local_timing_mode='global_resequence',repair_scope_mode='global_resequence')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default=str(ROOT/'nine_cases'/'formal_runs.jsonl')); ap.add_argument('--seconds',type=float,default=180); ap.add_argument('--mode',choices=('b2','no_kg_joint'),default='b2'); ap.add_argument('--budget',type=int,default=1); args=ap.parse_args()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row=json.loads(line); done.add(row['run_id'])
    with out.open('a',encoding='utf-8') as f:
      for name in SCENARIOS:
        inst=load_instance(ROOT/'nine_cases'/f'{name}.json').instance
        graph=ProcessKnowledgeGraph.load_json(ROOT/'nine_cases'/f'{name}_graph.json')
        initial=solution_from_dict(json.loads((ROOT/'nine_cases'/f'{name}_initial_solution.json').read_text(encoding='utf-8'))['solution'])
        inst=replace(inst,recovery_limit=args.budget)
        for seed in SEEDS:
          run_id=f'{name}|{seed}|{args.mode}|B{args.budget}|{int(args.seconds)}s'
          if run_id in done: continue
          t=time.perf_counter(); result=None; final=None; error=None
          try:
            result=run_kg_alns(inst,cfg(seed,args.seconds,args.mode=='b2'),initial_solution=initial,graph=graph)
            final=result.best_solution
          except Exception as exc:
            error=repr(exc)
          elapsed=time.perf_counter()-t; issues=validate_recovery_solution(inst,final) if final else ['NO_SOLUTION']; metrics=recompute_recovery_metrics(inst,final) if final else (None,None,None)
          row={'run_id':run_id,'scenario':name,'seed':seed,'mode':args.mode,'budget':args.budget,'seconds':args.seconds,'instance_id':inst.instance_id,'instance_hash':instance_hash(inst),'initial_solution':solution_to_dict(initial),'initial_metrics':recompute_recovery_metrics(inst,initial),'status':getattr(result,'status',None),'elapsed_s':elapsed,'final_solution':solution_to_dict(final) if final else None,'final_cmax':metrics[0],'final_recovery_count':metrics[1],'validation_ok':not issues,'validation_issues':[getattr(x,'code',str(x)) for x in issues],'error':error,'trace':list(getattr(result,'trace',[])),'weight_history':getattr(result,'weight_history',[]),'operator_stats':getattr(result,'operator_stats',{})}
          f.write(json.dumps(row,ensure_ascii=False,default=lambda o: sorted(o) if isinstance(o,set) else str(o))+'\n'); f.flush(); print(json.dumps({'run_id':run_id,'status':row['status'],'validation_ok':row['validation_ok']}),flush=True)
if __name__=='__main__': main()
