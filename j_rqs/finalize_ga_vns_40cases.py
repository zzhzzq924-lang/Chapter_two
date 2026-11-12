from __future__ import annotations
import csv,json,statistics,subprocess
from pathlib import Path
from .kg_alns_b2_random_cpsat_40cases import ALL_CASES,INPUT_ROOT
from .recovery_validation import validate_recovery_solution

def main():
    root=Path('work/ga_vns_40cases_v1'); root.mkdir(exist_ok=True)
    rows=[]
    raw_by_key={}
    for p in sorted(Path('work').glob('ga_vns_40cases_v1_w*/results.csv')):
        rows.extend(csv.DictReader(p.open(encoding='utf-8')))
        rawp=p.parent/'raw_runs.jsonl'
        if rawp.exists():
            for line in rawp.read_text(encoding='utf-8').splitlines():
                if line.strip():
                    rr=json.loads(line); raw_by_key[(rr['instance_id'],int(rr['seed']),rr['algorithm'])]=rr
    if len(rows)!=80: raise RuntimeError(f'expected 80, got {len(rows)}')
    keys=[(r['instance_id'],int(r['seed']),r['algorithm']) for r in rows]
    if len(set(keys))!=80: raise RuntimeError('duplicate run keys')
    (root/'comparison_results.csv').write_text(''.join([]),encoding='utf-8')
    baseline=[]
    bpath=Path('work/kg_alns_b2_random_cpsat_40cases_v1/comparison_results.csv')
    if bpath.exists():
        baseline=[r for r in csv.DictReader(bpath.open(encoding='utf-8')) if r.get('algorithm') in ('KG-ALNS-B2','Random-ALNS','CP-SAT')]
    all_rows=rows+baseline
    fields=sorted({k for r in all_rows for k in r})
    with (root/'comparison_results.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(all_rows)
    protocol={'schema':'GAVNS40/v1','git_baseline':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),'algorithms':['GA','VNS'],'run_count':80,'time_limit_s':180.0,'workers':1,'source_initials':'work/phase6_medium_benchmark_v1'}
    (root/'experiment_protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    pair=[]
    for i,s in ALL_CASES:
        d={(r['instance_id'],int(r['seed']),r['algorithm']):r for r in rows}; g=d[(i,s,'GA')]; v=d[(i,s,'VNS')]
        def cmp(a,b):
            x=(int(a['cmax']),int(a['recovery_count'])); y=(int(b['cmax']),int(b['recovery_count'])); return 'A_WIN' if x<y else 'B_WIN' if x>y else 'TIE'
        pair.append({'instance_id':i,'seed':s,'GA_cmax':g['cmax'],'GA_recovery':g['recovery_count'],'VNS_cmax':v['cmax'],'VNS_recovery':v['recovery_count'],'GA_vs_VNS':cmp(g,v)})
    with (root/'paired_statistics.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(pair[0])); w.writeheader(); w.writerows(pair)
    ist=[]
    for i in sorted({x[0] for x in ALL_CASES}):
        item={'instance_id':i}
        for a in ('GA','VNS'):
            vals=[int(r['cmax']) for r in rows if r['instance_id']==i and r['algorithm']==a]; rec=[int(r['recovery_count']) for r in rows if r['instance_id']==i and r['algorithm']==a]
            item[f'{a}_mean_cmax']=statistics.mean(vals); item[f'{a}_best_cmax']=min(vals); item[f'{a}_worst_cmax']=max(vals); item[f'{a}_stdev_cmax']=statistics.pstdev(vals); item[f'{a}_mean_recovery']=statistics.mean(rec); item[f'{a}_valid']=sum(r['validation_ok']=='True' for r in rows if r['instance_id']==i and r['algorithm']==a)
        ist.append(item)
    with (root/'instance_statistics.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(ist[0])); w.writeheader(); w.writerows(ist)
    cps=[]
    for r in rows:
        rr=raw_by_key.get((r['instance_id'],int(r['seed']),r['algorithm']),{})
        trace=rr.get('trace') or []
        for p in (60,120,180):
            cmax=rec=None; source='N/A_TRACE_NOT_EXPORTED'; last_t=0.0
            for entry in trace:
                if float(entry.get('time_s',0.0))>p: break
                cmax=entry.get('cmax',cmax); rec=entry.get('recovery_count',rec); last_t=float(entry.get('time_s',last_t)); source='trace_best_so_far'
            if cmax is None and r.get('initial_cmax') not in (None, ''):
                cmax=r.get('initial_cmax'); rec=r.get('initial_recovery_count'); source='initial_solution_best_so_far'
            cps.append({'instance_id':r['instance_id'],'seed':r['seed'],'algorithm':r['algorithm'],'checkpoint_s':p,'cmax':cmax,'recovery_count':rec,'source':source})
    with (root/'convergence_checkpoints.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(cps[0])); w.writeheader(); w.writerows(cps)
    stats={}
    for a in ('GA','VNS'):
        rs=[r for r in rows if r['algorithm']==a]; vals=[int(r['cmax']) for r in rs]; rec=[int(r['recovery_count']) for r in rs]
        stats[a]={'runs':len(rs),'valid':sum(r['validation_ok']=='True' for r in rs),'mean_cmax':statistics.mean(vals),'mean_recovery_count':statistics.mean(rec),'mean_elapsed_s':statistics.mean(float(r['elapsed_s']) for r in rs)}
    summary={'run_count':80,'by_algorithm':stats,'GA_vs_VNS':{'A_WIN':sum(x['GA_vs_VNS']=='A_WIN' for x in pair),'B_WIN':sum(x['GA_vs_VNS']=='B_WIN' for x in pair),'TIE':sum(x['GA_vs_VNS']=='TIE' for x in pair)}}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    validation={'rows':80,'all_valid':all(r['validation_ok']=='True' and r['budget_ok']=='True' for r in rows),'duplicate_keys':len(set(keys))!=80,'formal_time_limit_s':180.0}
    (root/'validation_report.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False),encoding='utf-8')
    report=Path('reports/ga_vns_40cases_v1'); report.mkdir(parents=True,exist_ok=True)
    (report/'README.md').write_text('# GA与VNS 40组正式实验\n\n本实验使用与B2相同的8实例×5种子冻结初始解和180秒预算。GA与VNS均采用无CP-SAT、无知识图谱评分的独立启发式解码。结果仅作描述性比较，不能将差异单独归因于知识图谱。\n\n详见CSV、JSON和算法定义。\n',encoding='utf-8')
    (report/'algorithm_definitions.md').write_text('# 算法定义\n\nGA采用路线、机器偏好、工序优先级三层染色体，交叉、变异、精英保留和字典序适应度。VNS使用路线、机器、优先级、资格相关和联合五类邻域；两者共享最早可行插入式无求解器解码器。\n',encoding='utf-8')
    for name in ('comparison_results.csv','instance_statistics.csv','paired_statistics.csv','convergence_checkpoints.csv','summary.json','validation_report.json','experiment_protocol.json'):(report/name).write_bytes((root/name).read_bytes())
    (report/'pilot_results.csv').write_bytes(Path('work/ga_vns_pilot_v1/results.csv').read_bytes())

if __name__=='__main__': main()
