"""Two-case pilot after enabling workpiece-level operation non-overlap."""
from __future__ import annotations
import csv, hashlib, json, time
from pathlib import Path
from .cdr_scheduler import construct_cdr
from .ga_scheduler import GAConfig, run_ga
from .kg_alns import KGALNSConfig, run_kg_alns
from .phase5_experiments import solution_to_dict
from .phase5_generator import instance_hash, load_instance
from .process_knowledge_graph import ProcessKnowledgeGraph
from .recovery_solver import RecoveryScenario, RecoverySolverConfig, solve_recovery_instance
from .recovery_validation import recompute_recovery_metrics, validate_recovery_solution
from .vns_scheduler import run_vns

ROOT=Path('work/job_nooverlap_v2_pilot_v1')
INPUT=Path('work/phase6_medium_benchmark_v1')
CASES=(('KG_MED_M01',101),('KG_MED_M02',104))

def sha256(p):
    h=hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()

def check(instance, solution):
    if solution is None: return False, ('missing solution',), None
    issues=validate_recovery_solution(instance,solution); metrics=recompute_recovery_metrics(instance,solution)
    return not issues, tuple(f'{x.code}: {x.detail}' for x in issues), metrics

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    rows=[]; solutions={}; protocol_cases=[]
    for instance_id,seed in CASES:
        ip=INPUT/'instances'/f'{instance_id}.json'; gp=INPUT/'graphs'/f'{instance_id}.json'; bundle=load_instance(ip); inst=bundle.instance; graph=ProcessKnowledgeGraph.load_json(gp)
        initial_started=time.perf_counter(); initial_out=solve_recovery_instance(inst,RecoverySolverConfig(time_limit_s=20.0,workers=1,random_seed=seed)); initial_time=time.perf_counter()-initial_started
        initial_ok,initial_issues,initial_metrics=check(inst,initial_out.solution)
        if not initial_ok or initial_metrics[1]>inst.recovery_limit: raise RuntimeError(f'NO_INITIAL {instance_id}/{seed}: {initial_issues}')
        initial=initial_out.solution; initial_hash=hashlib.sha256(json.dumps(solution_to_dict(initial),sort_keys=True,separators=(',',':')).encode()).hexdigest()
        solutions[f'{instance_id}|{seed}|initial']=solution_to_dict(initial)
        protocol_cases.append({'instance_id':instance_id,'seed':seed,'instance_semantic_hash':instance_hash(inst),'instance_file_sha256':sha256(ip),'graph_file_sha256':sha256(gp),'initial_solution_sha256':initial_hash,'initial_generation_time_s':initial_time,'initial_cmax':initial_metrics[0],'initial_recovery_count':initial_metrics[1]})
        def add(algorithm,out,elapsed,extra=None):
            sol=out.get('solution') if isinstance(out,dict) else getattr(out,'solution',getattr(out,'best_solution',None)); ok,issues,metrics=check(inst,sol); errs=[x.split(':',1)[0] for x in issues]
            row={'instance_id':instance_id,'seed':seed,'algorithm':algorithm,'status':out.get('status') if isinstance(out,dict) else getattr(out,'status',''),'initial_generation_time_s':initial_time,'search_time_s':elapsed,'cmax':metrics[0] if ok else None,'recovery_count':metrics[1] if ok else None,'job_operation_overlap_count':errs.count('JOB_OPERATION_OVERLAP'),'precedence_violation_count':errs.count('PRECEDENCE_VIOLATED'),'machine_overlap_count':errs.count('MACHINE_OVERLAP'),'budget_ok':bool(ok and metrics[1]<=inst.recovery_limit if metrics else False),'validation_ok':ok,'violations':json.dumps(issues,ensure_ascii=False),'instance_hash':instance_hash(inst),'instance_file_sha256':sha256(ip),'graph_file_sha256':sha256(gp),'initial_solution_sha256':initial_hash}
            if extra: row.update(extra)
            rows.append(row); solutions[f'{instance_id}|{seed}|{algorithm}']=solution_to_dict(sol) if sol and ok else None
        for alg in ('CDR2','CDR3','CDR4'):
            t=time.perf_counter(); add(alg,construct_cdr(inst,alg),time.perf_counter()-t)
        t=time.perf_counter(); cp=solve_recovery_instance(inst,RecoverySolverConfig(time_limit_s=20.0,workers=1,random_seed=seed),RecoveryScenario(hint_solution=initial)); add('CP-SAT',cp,time.perf_counter()-t,{'solver_status':cp.status,'makespan_optimal':cp.makespan_optimal,'recovery_count_optimal':cp.recovery_count_optimal})
        common=dict(seed=seed,total_time_limit_s=20.0,max_iterations=10000,initial_time_limit_s=1.0,repair_time_limit_s=2.0,adaptive_weights=True,weight_update_period=5,reaction_factor=0.3,exploration_probability=0.05,initial_temperature_cmax=10.0,initial_temperature_recovery=1.0,cooling_rate=0.97,stagnation_threshold=10,accept_equal=True,local_timing_mode='global_resequence',repair_scope_mode='global_resequence',adaptive_reward_mode='informative_reward')
        kgcfg=KGALNSConfig(**common,enabled_operators=('random','critical_path','bottleneck_machine','qualification_shared','recovery_budget','fusion','kg_joint'),compute_associations=True,kg_joint_route_policy='alternate',kg_joint_selection_mode='value_ranked',diversity_control_enabled=True)
        t=time.perf_counter(); kg=run_kg_alns(inst,kgcfg,initial_solution=initial,graph=graph); add('KG-ALNS-B2',kg,time.perf_counter()-t,{'iterations':kg.iterations,'best_updates':sum(bool(e.get('best_updated')) for e in kg.trace)})
        t=time.perf_counter(); ga=run_ga(inst,initial,GAConfig(time_limit_s=10.0,seed=seed)); add('GA',ga,time.perf_counter()-t,{'iterations':ga['iterations'],'candidate_total':ga['candidate_total'],'feasible_candidates':ga['feasible_offspring'],'best_updates':ga['best_updates'],'unique_decoded_solutions':ga['unique_decoded_solutions']})
        t=time.perf_counter(); vns=run_vns(inst,initial,time_limit_s=10.0,seed=seed,max_candidates=20); add('VNS',vns,time.perf_counter()-t,{'iterations':vns['iterations'],'candidate_total':vns['candidate_total'],'feasible_candidates':vns['feasible_candidates'],'best_updates':vns['best_updates'],'unique_decoded_solutions':vns['unique_decoded_solutions']})
    with (ROOT/'pilot_results.csv').open('w',encoding='utf-8',newline='') as f:
        fields=sorted({key for row in rows for key in row})
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (ROOT/'solutions.json').write_text(json.dumps(solutions,indent=2,ensure_ascii=False,sort_keys=True),encoding='utf-8')
    (ROOT/'experiment_protocol.json').write_text(json.dumps({'schema':'JOB_NONOVERLAP_V2_PILOT/1','cases':protocol_cases,'algorithms':['CDR2','CDR3','CDR4','CP-SAT','KG-ALNS-B2','GA','VNS'],'cp_sat_time_limit_s':20.0,'alns_time_limit_s':20.0,'ga_vns_time_limit_s':10.0,'repair_time_limit_s':2.0,'workers':1},indent=2,ensure_ascii=False),encoding='utf-8')
    (ROOT/'validation_report.json').write_text(json.dumps({'rows':rows,'all_valid':all(r['validation_ok'] and r['budget_ok'] and r['job_operation_overlap_count']==0 for r in rows)},indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({'rows':rows},ensure_ascii=False))

if __name__=='__main__': main()
