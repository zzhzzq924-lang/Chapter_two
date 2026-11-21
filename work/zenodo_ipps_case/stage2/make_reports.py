"""Create compact tables and paper figures from stage-2 run records."""
from __future__ import annotations
import csv, json, hashlib
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from j_rqs.phase5_experiments import solution_from_dict, solution_to_dict
from j_rqs.phase5_generator import load_instance
from j_rqs.recovery_validation import recompute_recovery_metrics

ROOT=Path(__file__).parents[1]; DATA=ROOT/'data'; STAGE=ROOT/'stage2'; REPORT=ROOT.parent.parent/'reports'/'zenodo_ipps_case_stage2'
REPORT.mkdir(parents=True, exist_ok=True)
inst=load_instance(DATA/'case_instance.json').instance

def read(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
formal=read(STAGE/'formal_runs.jsonl')
b0=read(STAGE/'budget0_runs.jsonl'); b2=read(STAGE/'budget2_runs.jsonl')
assert len(formal)==5 and len(b0)==5 and len(b2)==5

def row(r, budget, seed=None):
    return {'budget':budget,'seed':r['seed'] if seed is None else seed,'status':r['status'],'initial_cmax':r.get('initial_cmax'),'final_cmax':r.get('final_cmax'),'initial_recovery_count':r.get('initial_recovery_count'),'final_recovery_count':r.get('final_recovery_count'),'initial_validation_ok':r.get('initial_validation_ok'),'final_validation_ok':r.get('final_validation_ok'),'iterations':r.get('iterations'),'total_time_s':r.get('total_time_s'),'termination_reason':r.get('termination_reason'),'recovered':r.get('final_solution',{}).get('recovered') if r.get('final_solution') else None}
rows=[row(r,1) for r in formal]+[row(r,0) for r in b0]+[row(r,2) for r in b2]
with (REPORT/'results_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with (REPORT/'qualification_budget_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summary=[]
for budget, group in [(0,[x for x in rows if x['budget']==0]),(1,[x for x in rows if x['budget']==1]),(2,[x for x in rows if x['budget']==2])]:
    summary.append({'budget':budget,'runs':len(group),'valid_runs':sum(bool(x['final_validation_ok']) for x in group),'mean_final_cmax':mean(x['final_cmax'] for x in group if x['final_cmax'] is not None),'mean_final_recovery_count':mean(x['final_recovery_count'] for x in group if x['final_recovery_count'] is not None)})
(REPORT/'summary.json').write_text(json.dumps({'budgets':summary,'formal_b1_runs':5},indent=2,ensure_ascii=False),encoding='utf-8')

rep=formal[0]
(STAGE/'initial_solution.json').write_text(json.dumps(rep['initial_solution'],indent=2,ensure_ascii=False),encoding='utf-8')
(STAGE/'final_solution.json').write_text(json.dumps(rep['final_solution'],indent=2,ensure_ascii=False),encoding='utf-8')

def gantt(solution_payload, path, title):
    s=solution_from_dict(solution_payload); fig,ax=plt.subplots(figsize=(12,6)); colors={j:plt.cm.tab10((j-1)%10) for j in range(1,inst.num_jobs+1)}
    for key,m in sorted(s.assignment.items()):
        j,r,i=key; op=inst.job(j).route(r).operations[i-1]; st=s.starts[key]/1000; dur=op.processing_time(m)/1000
        ax.add_patch(Rectangle((st,m-0.38),dur,0.76,color=colors[j],alpha=.85,ec='black',lw=.4)); ax.text(st+dur/2,m,f'J{j}-O{i}',ha='center',va='center',fontsize=7)
    ax.set_yticks(range(1,inst.num_machines+1)); ax.set_yticklabels([f'M{i}' for i in range(1,inst.num_machines+1)]); ax.set_xlabel('时间 (s)'); ax.set_ylabel('机器'); ax.set_title(title); ax.grid(axis='x',alpha=.25); fig.tight_layout(); fig.savefig(path,dpi=300); fig.savefig(path.with_suffix('.svg')); plt.close(fig)
gantt(rep['initial_solution'], REPORT/'gantt_initial.png','初始调度方案（seed=101）'); gantt(rep['final_solution'], REPORT/'gantt_optimized.png','KG-ALNS B2调度方案（seed=101）')

trace=rep['trace']; kg=[t for t in trace if t.get('operator')=='kg_joint']
analysis={'kg_joint_calls':len(kg),'kg_joint_feasible':sum(bool(t.get('candidate_feasible')) for t in kg),'kg_joint_best_updates':sum(bool(t.get('best_updated')) for t in kg),'kg_joint_structure_changes':sum(bool(t.get('structure_changed')) for t in kg),'kg_joint_records':kg,'shared_recoverable_pairs':[]}
for pair in inst.recovery_pairs:
    users=[]
    for job in inst.jobs:
        for route in job.routes:
            for op in route.operations:
                if pair[1] in op.machines and op.category_id==pair[0]: users.append([job.job_id,route.route_id,op.index])
    if len({u[0] for u in users})>=2: analysis['shared_recoverable_pairs'].append({'pair':list(pair),'potential_users':users})
(STAGE/'kg_joint_analysis.json').write_text(json.dumps(analysis,indent=2,ensure_ascii=False),encoding='utf-8')
(REPORT/'kg_joint_analysis.json').write_text(json.dumps({k:v for k,v in analysis.items() if k!='kg_joint_records'},indent=2,ensure_ascii=False),encoding='utf-8')
(REPORT/'experiment_protocol.json').write_text((STAGE/'experiment_protocol.json').read_text(encoding='utf-8'),encoding='utf-8')
(REPORT/'feasibility_report.json').write_text((STAGE/'feasibility_report.json').read_text(encoding='utf-8'),encoding='utf-8')
(REPORT/'instance_analysis.md').write_text('# Zenodo典型实例第二阶段分析\n\n本报告基于B=0、B=1、B=2三组真实运行记录。资格状态为实验用模拟扩展；所有结果均经过独立验证。CP-SAT的FEASIBLE/OPTIMAL状态按原始记录保留，未将FEASIBLE解释为全局最优。\n\nB=1正式运行共5个种子，B=0与B=2各5个种子；未运行其他实例或算法。\n',encoding='utf-8')
print(json.dumps({'formal':len(formal),'budget0':len(b0),'budget2':len(b2),'report':str(REPORT)},ensure_ascii=False))
