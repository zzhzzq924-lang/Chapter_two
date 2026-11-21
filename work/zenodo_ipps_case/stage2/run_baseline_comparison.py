"""Resumable CDR/GA/NoJoint comparison runner; no plotting is performed."""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).parents[1]; PROJECT=ROOT.parents[1]; sys.path.insert(0,str(PROJECT))
from j_rqs.cdr_scheduler import construct_cdr
from j_rqs.ga_scheduler import GAConfig, run_ga
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution
SCENARIOS=[f"Z{i}" for i in range(1,10)]; SEEDS=[101,102,103,104,105]
OPS=("random","critical_path","bottleneck_machine","qualification_shared","recovery_budget","fusion","kg_joint")
def kgcfg(seed, seconds):
    return KGALNSConfig(total_time_limit_s=seconds,repair_time_limit_s=2.0,max_iterations=10000,initial_time_limit_s=1.0,seed=seed,adaptive_weights=True,weight_update_period=5,reaction_factor=.3,exploration_probability=.05,cooling_rate=.97,initial_temperature_cmax=10.0,initial_temperature_recovery=1.0,adaptive_reward_mode='informative_reward',kg_joint_route_policy='alternate',kg_joint_selection_mode='value_ranked',diversity_control_enabled=True,enabled_operators=OPS[:-1],compute_associations=True,local_timing_mode='global_resequence',repair_scope_mode='global_resequence')
def load_case(name):
    inst=load_instance(ROOT/'nine_cases'/f'{name}.json').instance
    graph=ProcessKnowledgeGraph.load_json(ROOT/'nine_cases'/f'{name}_graph.json')
    initial=solution_from_dict(json.loads((ROOT/'nine_cases'/f'{name}_initial_solution.json').read_text(encoding='utf-8'))['solution'])
    return inst,graph,initial
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--algorithm',choices=('cdr2','cdr3','cdr4','ga','nojoint'),required=True); ap.add_argument('--seconds',type=float,default=180); ap.add_argument('--output',required=True); ap.add_argument('--short',action='store_true'); args=ap.parse_args()
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); done=set()
    if out.exists():
        for line in out.read_text(encoding='utf-8').splitlines():
            if line.strip(): done.add(json.loads(line)['run_id'])
    with out.open('a',encoding='utf-8') as f:
      for name in (SCENARIOS[:2] if args.short else SCENARIOS):
        inst,graph,initial=load_case(name); ih=instance_hash(inst); init_metrics=recompute_recovery_metrics(inst,initial)
        seeds=[0] if args.algorithm.startswith('cdr') else ([101] if args.short else SEEDS)
        for seed in seeds:
          run_id=f'{name}|{args.algorithm}|{seed if seed else "deterministic"}|B1|{int(args.seconds)}s'
          if run_id in done: continue
          t=time.perf_counter(); result=None; final=None; extra={}; error=None
          try:
            if args.algorithm.startswith('cdr'):
                r=construct_cdr(inst,args.algorithm.upper()); final=r.solution; status=r.status; elapsed=r.elapsed_s; extra={'backtracks':r.backtracks,'rule_statistics':r.rule_statistics,'failure_reason':r.failure_reason}
            elif args.algorithm=='ga':
                r=run_ga(inst,initial,GAConfig(time_limit_s=args.seconds,population_size=40,elite_count=2,tournament_size=3,crossover_probability=.80,route_mutation_probability=.12,machine_mutation_probability=.12,priority_mutation_probability=.15,qualification_mutation_probability=.10,seed=seed)); final=r['solution']; status=r['status']; elapsed=r['elapsed_s']; extra={k:v for k,v in r.items() if k not in ('solution','config')}
            else:
                r=run_kg_alns(inst,kgcfg(seed,args.seconds),initial_solution=initial,graph=graph); final=r.best_solution; status=r.status; elapsed=time.perf_counter()-t; extra={'iterations':r.iterations,'trace':list(r.trace),'weight_history':r.weight_history,'operator_stats':r.operator_stats,'final_weights':r.final_weights}
          except Exception as exc:
            status='ERROR'; elapsed=time.perf_counter()-t; error=repr(exc)
          issues=validate_recovery_solution(inst,final) if final else ['NO_SOLUTION']; metrics=recompute_recovery_metrics(inst,final) if final else (None,None,None)
          row={'run_id':run_id,'scenario':name,'algorithm':args.algorithm,'seed':seed if seed else None,'seed_label':'deterministic' if seed==0 else str(seed),'budget':1,'time_limit_s':args.seconds,'instance_hash':ih,'initial_cmax':init_metrics[0],'initial_recovery_count':init_metrics[1],'final_cmax':metrics[0],'final_recovery_count':metrics[1],'recovered':[list(x) for x in final.recovered] if final else None,'status':status,'elapsed_s':elapsed,'validation_ok':not issues,'validation_issues':[getattr(x,'code',str(x)) for x in issues],'error':error,'solution':solution_to_dict(final) if final else None,'config_hash':hashlib.sha256(repr(extra.get('config',{})).encode()).hexdigest()}
          row.update(extra); f.write(json.dumps(row,ensure_ascii=False,default=lambda o: sorted(o) if isinstance(o,set) else str(o))+'\n'); f.flush(); print(json.dumps({'run_id':run_id,'status':status,'validation_ok':row['validation_ok']}),flush=True)
if __name__=='__main__': main()
