import csv, json, statistics, hashlib
from pathlib import Path

root = Path('work/zenodo_ipps_case/nine_cases')
out = Path('reports/zenodo_nine_baselines')
out.mkdir(parents=True, exist_ok=True)

def load(name):
    return [json.loads(x) for x in (root / name).read_text(encoding='utf-8').splitlines() if x.strip()]

rows = []
for name in ('cdr2_runs.jsonl','cdr3_runs.jsonl','cdr4_runs.jsonl','ga_runs.jsonl','nojoint_runs.jsonl'):
    rows.extend(load(name))
for r in load('formal_b2_B1.jsonl'):
    rows.append({'scenario':r['scenario'],'algorithm':'kg_alns_b2','seed':r['seed'],
                 'final_cmax':r['final_cmax'],'final_recovery_count':r['final_recovery_count'],
                 'elapsed_s':r['elapsed_s'],'validation_ok':r['validation_ok'],
                 'status':r['status'],'initial_cmax':r['initial_metrics'][0],
                 'initial_recovery_count':r['initial_metrics'][1]})

fields=['scenario','algorithm','seed','status','initial_cmax','initial_recovery_count','final_cmax','final_recovery_count','elapsed_s','validation_ok']
with (out/'raw_records.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:r.get(k) for k in fields} for r in rows)

algos=['cdr2','cdr3','cdr4','ga','nojoint','kg_alns_b2']
instances=[f'Z{i}' for i in range(1,10)]
table=[]
for s in instances:
    row={'instance':s}
    for a in algos:
        rr=[r for r in rows if r['scenario']==s and r['algorithm']==a]
        cs=[r['final_cmax'] for r in rr]; qs=[r['final_recovery_count'] for r in rr]
        row[a+'_Cmax']=cs[0] if a.startswith('cdr') else statistics.mean(cs)
        row[a+'_Recovery']=qs[0] if a.startswith('cdr') else statistics.mean(qs)
    table.append(row)
with (out/'table_cmax_recovery.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)

stats=[]
for s in instances:
    for a in algos:
        rr=[r for r in rows if r['scenario']==s and r['algorithm']==a]
        cs=[r['final_cmax'] for r in rr]; qs=[r['final_recovery_count'] for r in rr]; ts=[r['elapsed_s'] for r in rr]
        stats.append({'instance':s,'algorithm':a,'n':len(rr),'mean_cmax':statistics.mean(cs),'best_cmax':min(cs),'worst_cmax':max(cs),'std_cmax':statistics.stdev(cs) if len(cs)>1 else 0,'mean_recovery':statistics.mean(qs),'valid_rate':sum(bool(r['validation_ok']) for r in rr)/len(rr),'mean_time_s':statistics.mean(ts)})
with (out/'table_stability_time.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)

diff=[]
for s in instances:
    base=next(x for x in stats if x['instance']==s and x['algorithm']=='kg_alns_b2')
    for a in algos[:-1]:
        x=next(y for y in stats if y['instance']==s and y['algorithm']==a)
        diff.append({'instance':s,'algorithm':a,'cmax_difference_vs_b2':x['mean_cmax']-base['mean_cmax'],'relative_pct_vs_b2':(x['mean_cmax']-base['mean_cmax'])/base['mean_cmax']*100})
with (out/'table_difference_vs_b2.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(diff[0])); w.writeheader(); w.writerows(diff)

gd=[]
for s in instances:
    rr=[r for r in rows if r['scenario']==s and r['algorithm']=='ga']
    gd.append({'instance':s,'mean_generations':statistics.mean(r.get('generations',0) for r in rr),'mean_candidates':statistics.mean(r.get('candidate_total',0) for r in rr),'mean_feasible_rate':statistics.mean(r.get('feasible_offspring_rate',0) for r in rr),'mean_unique_decoded':statistics.mean(r.get('unique_decoded_solutions',0) for r in rr),'mean_best_updates':statistics.mean(r.get('best_updates',0) for r in rr)})
with (out/'table_ga_diagnostics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(gd[0])); w.writeheader(); w.writerows(gd)

meta={'records':len(rows),'by_algorithm':{a:sum(r['algorithm']==a for r in rows) for a in algos},'valid_records':sum(bool(r['validation_ok']) for r in rows),'source_b2_sha256':hashlib.sha256((root/'formal_b2_B1.jsonl').read_bytes()).hexdigest()}
(out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'README.md').write_text('# Zenodo九组实例算法对比\n\n本报告仅包含CSV和Markdown数据表，不生成图片。全部新增结果由原始JSONL自动汇总。\n',encoding='utf-8')
print(json.dumps(meta,ensure_ascii=False))
