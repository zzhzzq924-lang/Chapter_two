"""Construct the fixed Z1-Z9 multi-order matrix without changing source data."""
from __future__ import annotations
import csv,json,hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from j_rqs.phase5_generator import load_instance,instance_hash,write_instance,GeneratedPhase5Instance,Phase5GeneratorSpec
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_model import RecoveryInstance,RecoveryJob
from j_rqs.recovery_validation import validate_recovery_solution,recompute_recovery_metrics
sys.path.insert(0,str(Path(__file__).parent)); from construct_initial import construct_initial
from j_rqs.phase5_experiments import solution_to_dict

ROOT=Path(__file__).parents[1]; SRC=load_instance(ROOT/'data'/'case_instance.json').instance; OUT=ROOT/'nine_cases'; CONFIG={'Z1':[1,1,1,1,1],'Z2':[2,2,2,2,2],'Z3':[3,3,3,3,3],'Z4':[3,3,2,1,1],'Z5':[1,1,2,3,3],'Z6':[5,5,2,2,1],'Z7':[1,2,2,5,5],'Z8':[4,4,4,4,4],'Z9':[6,6,4,2,2]}
def build(name,counts):
    jobs=[]; mapping=[]; jid=0
    for source_id,count in enumerate(counts,1):
        for copy_no in range(1,count+1):
            jid+=1; source_job=SRC.job(source_id); jobs.append(RecoveryJob(jid,source_job.routes)); mapping.append({'scenario':name,'new_job_id':jid,'source_job_id':source_id,'order_copy':copy_no})
    return RecoveryInstance(f'ZENODO_{name}_{jid}JOB_B1',tuple(jobs),SRC.machines,SRC.categories,SRC.capability,1,notes=f'{name} multi-order batch simulation copied from five Zenodo part types; counts={counts}; not original order quantities.',tags=tuple(SRC.tags)+('NINE_CASE_MATRIX','MULTI_ORDER_BATCH_SIMULATION')),mapping
def main():
    OUT.mkdir(parents=True,exist_ok=True); allmap=[]; records=[]
    for name,counts in CONFIG.items():
        inst,mapping=build(name,counts); p=OUT/f'{name}.json'; spec=Phase5GeneratorSpec(instance_id=inst.instance_id,seed=0,num_jobs=len(inst.jobs),num_machines=8,routes_per_job=4,recovery_limit=1,source='ZENODO_NINE_CASE_SIMULATION',tags=('ZENODO','NINE_CASE_MATRIX')); write_instance(p,GeneratedPhase5Instance(inst,spec,{'order_counts':counts},instance_hash(inst))); ProcessKnowledgeGraph.from_recovery_instance(inst).write_json(OUT/f'{name}_graph.json'); s=construct_initial(inst); m=recompute_recovery_metrics(inst,s); (OUT/f'{name}_initial_solution.json').write_text(json.dumps({'solution':solution_to_dict(s)},indent=2,ensure_ascii=False),encoding='utf-8'); [allmap.append(x) for x in mapping]; records.append({'scenario':name,'jobs':len(inst.jobs),'instance_hash':instance_hash(inst),'graph_sha256':hashlib.sha256((OUT/f'{name}_graph.json').read_bytes()).hexdigest(),'initial_cmax':m[0],'initial_recovery_count':m[1],'initial_validation_ok':not validate_recovery_solution(inst,s)})
    with (OUT/'batch_mapping.csv').open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,fieldnames=list(allmap[0])); w.writeheader(); w.writerows(allmap)
    (OUT/'nine_case_validation.json').write_text(json.dumps({'scenarios':records,'all_valid':all(x['initial_validation_ok'] for x in records)},indent=2,ensure_ascii=False),encoding='utf-8'); print(json.dumps(records,ensure_ascii=False))
if __name__=='__main__': main()
