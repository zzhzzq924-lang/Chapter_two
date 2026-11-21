"""Build deterministic 10/15-order copies from the five-job source instance."""
from __future__ import annotations
import csv,json
from dataclasses import replace
from pathlib import Path
from j_rqs.phase5_generator import load_instance, instance_hash, write_instance, GeneratedPhase5Instance, Phase5GeneratorSpec
from j_rqs.process_knowledge_graph import ProcessKnowledgeGraph
from j_rqs.recovery_model import RecoveryInstance, RecoveryJob

ROOT=Path(__file__).parents[1]; DATA=ROOT/'data'; OUT=ROOT/'batch_experiments'; SRC=load_instance(DATA/'case_instance.json').instance

def build(mult):
    jobs=[]; mapping=[]
    for copy_no in range(1,mult+1):
        for source_job in SRC.jobs:
            new_id=(copy_no-1)*len(SRC.jobs)+source_job.job_id
            jobs.append(RecoveryJob(new_id, source_job.routes)); mapping.append({'new_job_id':new_id,'source_job_id':source_job.job_id,'order_copy':copy_no,'source_instance':SRC.instance_id})
    return RecoveryInstance(f'ZENODO_IPPS_{len(jobs)}JOB_BATCH_B1',tuple(jobs),SRC.machines,SRC.categories,SRC.capability,SRC.recovery_limit,notes=f'Batch simulation: {mult} copies of each of five Zenodo part types; not original order quantities.',tags=tuple(SRC.tags)+('MULTI_ORDER_BATCH_SIMULATION',)) , mapping

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for mult in (2,3):
        inst,mapping=build(mult); name=f'zenodo_batch_{len(inst.jobs)}'
        spec=Phase5GeneratorSpec(instance_id=inst.instance_id,seed=0,num_jobs=len(inst.jobs),num_machines=len(inst.machines),routes_per_job=len(inst.jobs[0].routes),recovery_limit=inst.recovery_limit,source='ZENODO_BATCH_SIMULATION',tags=('ZENODO','MULTI_ORDER_BATCH_SIMULATION'))
        write_instance(OUT/f'{name}.json',GeneratedPhase5Instance(inst,spec,{'construction':'copy_source_jobs'},instance_hash(inst))); ProcessKnowledgeGraph.from_recovery_instance(inst).write_json(OUT/f'knowledge_graph_{len(inst.jobs)}.json')
        with (OUT/'batch_mapping.csv').open('a',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(mapping[0]));
            if f.tell()==0:w.writeheader()
            w.writerows(mapping)
        (OUT/f'{name}_metadata.json').write_text(json.dumps({'instance_id':inst.instance_id,'instance_hash':instance_hash(inst),'jobs':len(inst.jobs),'machines':len(inst.machines),'source_instance_hash':instance_hash(SRC),'simulation_note':inst.notes},indent=2,ensure_ascii=False),encoding='utf-8')
        print(inst.instance_id,instance_hash(inst))
if __name__=='__main__': main()
