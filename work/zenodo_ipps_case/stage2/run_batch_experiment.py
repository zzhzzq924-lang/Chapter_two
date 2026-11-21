"""Batch-instance trials and reference solves using existing algorithms."""
from __future__ import annotations
import argparse,json,time
from dataclasses import replace
from pathlib import Path
from j_rqs.kg_alns import KGALNSConfig, run_kg_alns
from j_rqs.phase5_experiments import solution_to_dict
from j_rqs.phase5_generator import load_instance, instance_hash
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_solver import RecoverySolverConfig, solve_recovery_instance
from j_rqs.recovery_validation import validate_recovery_solution,recompute_recovery_metrics
import sys
sys.path.insert(0,str(Path(__file__).parent)); from construct_initial import construct_initial

ROOT=Path(__file__).parents[1]; OUT=ROOT/'batch_experiments'
OPS=("random","critical_path","bottleneck_machine","qualification_shared","recovery_budget","fusion","kg_joint")

def kgcfg(seed,total):
    return KGALNSConfig(total_time_limit_s=total,repair_time_limit_s=2.0,max_iterations=10000,initial_time_limit_s=1.0,seed=seed,adaptive_weights=True,weight_update_period=5,reaction_factor=.3,exploration_probability=.05,cooling_rate=.97,initial_temperature_cmax=10.0,initial_temperature_recovery=1.0,adaptive_reward_mode='informative_reward',kg_joint_route_policy='alternate',kg_joint_selection_mode='value_ranked',diversity_control_enabled=True,enabled_operators=OPS,compute_associations=True,local_timing_mode='global_resequence',repair_scope_mode='global_resequence')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--time-limit',type=float,default=60); ap.add_argument('--seeds',default='101,102'); ap.add_argument('--algorithm',choices=('kg','cpsat','initial'),default='kg'); ap.add_argument('--budgets',default='1'); ap.add_argument('--label',default='runs'); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); rows=[]
    for n in (10,15):
        bundle=load_instance(OUT/f'zenodo_batch_{n}.json'); base=bundle.instance; graph=ProcessKnowledgeGraph.load_json(OUT/f'knowledge_graph_{n}.json')
        for budget in [int(x) for x in args.budgets.split(',')]:
            inst=replace(base,recovery_limit=budget); init=construct_initial(inst); init_ok=not validate_recovery_solution(inst,init)
            for seed in [int(x) for x in args.seeds.split(',')]:
                started=time.perf_counter()
                if args.algorithm=='initial':
                    out=None; final=init; status='INITIAL_ONLY'
                elif args.algorithm=='cpsat':
                    out=solve_recovery_instance(inst,RecoverySolverConfig(time_limit_s=args.time_limit,workers=1,random_seed=seed)); final=out.solution; status=out.status
                else:
                    out=run_kg_alns(inst,kgcfg(seed,args.time_limit),initial_solution=init,graph=graph); final=out.best_solution; status=out.status
                ok=final is not None and not validate_recovery_solution(inst,final); met=recompute_recovery_metrics(inst,final) if final else (None,None,None)
                row={'instance_id':inst.instance_id,'instance_hash':instance_hash(inst),'num_jobs':n,'budget':budget,'seed':seed,'algorithm':args.algorithm,'status':status,'initial_cmax':recompute_recovery_metrics(inst,init)[0],'initial_recovery_count':len(init.recovered),'initial_validation_ok':init_ok,'final_cmax':met[0],'final_recovery_count':met[1],'final_validation_ok':ok,'elapsed_s':time.perf_counter()-started,'solution':solution_to_dict(final) if final else None}
                if out is not None and args.algorithm=='kg': row.update({'iterations':out.iterations,'trace':list(out.trace),'operator_stats':out.operator_stats,'kg_joint_calls':sum(t.get('operator')=='kg_joint' for t in out.trace),'kg_joint_structure_changes':sum(bool(t.get('structure_changed')) for t in out.trace)})
                if out is not None and args.algorithm=='cpsat': row.update({'makespan_bound':out.makespan_bound,'stage1_status':out.stage1_status,'stage2_status':out.stage2_status,'makespan_optimal':out.makespan_optimal,'recovery_count_optimal':out.recovery_count_optimal,'wall_time_s':out.wall_time_s})
                rows.append(row); (OUT/f'batch_{args.algorithm}_{args.label}_runs.jsonl').open('a',encoding='utf-8').write(json.dumps(row,ensure_ascii=False)+'\n')
    (OUT/f'batch_{args.algorithm}_{args.label}_summary.json').write_text(json.dumps({'rows':rows},indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps({'algorithm':args.algorithm,'runs':len(rows),'valid':sum(bool(r['final_validation_ok']) for r in rows)}))
if __name__=='__main__': main()
