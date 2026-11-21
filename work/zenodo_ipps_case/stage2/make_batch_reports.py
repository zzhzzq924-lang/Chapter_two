from __future__ import annotations
import csv,json
from pathlib import Path
from collections import defaultdict
from statistics import mean
from j_rqs.phase5_generator import load_instance,instance_hash
from j_rqs.phase5_experiments import solution_to_dict
from j_rqs.recovery_validation import recompute_recovery_metrics,validate_recovery_solution
import sys
sys.path.insert(0,str(Path(__file__).parent)); from construct_initial import construct_initial

ROOT=Path(__file__).parents[1]; BATCH=ROOT/'batch_experiments'; REPORT=ROOT.parent.parent/'reports'/'zenodo_ipps_batch'; REPORT.mkdir(parents=True,exist_ok=True)
def read(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
rows=[]
for n in (10,15):
    i=load_instance(BATCH/f'zenodo_batch_{n}.json').instance; s=construct_initial(i); met=recompute_recovery_metrics(i,s); (BATCH/f'initial_solution_{n}.json').write_text(json.dumps(solution_to_dict(s),indent=2,ensure_ascii=False),encoding='utf-8')
    loads=defaultdict(int)
    for key,m in s.assignment.items():
        j,r,k=key; loads[m]+=i.job(j).route(r).operation(k).processing_time(m)
    meta=json.loads((BATCH/f'zenodo_batch_{n}_metadata.json').read_text(encoding='utf-8')); meta.update({'initial_cmax':met[0],'initial_recovery_count':met[1],'initial_validation_ok':not validate_recovery_solution(i,s),'machine_load_ms':dict(loads),'bottleneck_machine':max(loads,key=loads.get)})
    (REPORT/f'batch_{n}_initial_analysis.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    for label in ('formal180','budget0_60','budget2_60'):
        p=BATCH/f'batch_kg_{label}_runs.jsonl'
        if p.exists(): rows.extend(read(p))
# A rerun must not silently duplicate a previously completed key.
unique={}
for r in rows:
    k=(r.get('instance_id'),r.get('budget'),r.get('seed'),r.get('algorithm'))
    unique[k]=r
rows=list(unique.values())
with (REPORT/'batch_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
    fields=['instance_id','num_jobs','budget','seed','algorithm','status','initial_cmax','final_cmax','initial_recovery_count','final_recovery_count','final_validation_ok','elapsed_s','kg_joint_calls','kg_joint_structure_changes']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow({k:r.get(k) for k in fields}) for r in rows]
summary=[]
for n in (10,15):
    for b in (0,1,2):
        g=[r for r in rows if r.get('num_jobs')==n and r.get('budget')==b and r.get('algorithm')=='kg']
        if g: summary.append({'num_jobs':n,'budget':b,'runs':len(g),'valid':sum(bool(r.get('final_validation_ok')) for r in g),'mean_initial_cmax':mean(r['initial_cmax'] for r in g),'mean_final_cmax':mean(r['final_cmax'] for r in g),'mean_final_recovery_count':mean(r['final_recovery_count'] for r in g),'kg_joint_calls':sum(r.get('kg_joint_calls',0) or 0 for r in g),'kg_joint_structure_changes':sum(r.get('kg_joint_structure_changes',0) or 0 for r in g)})
(REPORT/'summary.json').write_text(json.dumps({'rows':summary,'note':'B=1 formal180; B=0/B=2 quota diagnostics use 60-second budget'},indent=2,ensure_ascii=False),encoding='utf-8')
(REPORT/'experiment_protocol.json').write_text(json.dumps({'source_instance_hash':instance_hash(load_instance(ROOT/'data'/'case_instance.json').instance),'batch_instances':[str(BATCH/f'zenodo_batch_{n}.json') for n in (10,15)],'formal_budget_s':180,'quota_diagnostic_budget_s':60,'seeds':[101,102,103,104,105],'initial_method':'Deterministic-ECT-Initial','solver_workers':1},indent=2,ensure_ascii=False),encoding='utf-8')
(REPORT/'validation_report.json').write_text(json.dumps({'formal_and_quota_rows':len(rows),'all_recorded_final_validation_ok':all(r.get('final_validation_ok') for r in rows),'runs_by_file':{x:len(read(BATCH/x)) for x in ('batch_kg_formal180_runs.jsonl','batch_kg_budget0_60_runs.jsonl','batch_kg_budget2_60_runs.jsonl')}},indent=2,ensure_ascii=False),encoding='utf-8')
(REPORT/'README.md').write_text('# Zenodo多订单批次联合调度实验\n\n本目录包含由5种Zenodo零件类型复制构造的10工件和15工件批次。初始方案由不调用求解器的Deterministic-ECT-Initial构造。B=1使用180秒KG-ALNS正式运行；B=0、B=2为60秒额度诊断。资格状态是实验模拟扩展，不代表原始企业订单。所有记录均执行独立可行性验证。\n',encoding='utf-8')
print(json.dumps({'records':len(rows),'report':str(REPORT)},ensure_ascii=False))
