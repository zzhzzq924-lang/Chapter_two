import csv, hashlib, json, shutil, statistics
from pathlib import Path
src=Path('work/zenodo_ipps_case/nine_cases/formal_b2_B1.jsonl')
rows=[json.loads(x) for x in src.read_text(encoding='utf-8').splitlines() if x.strip()]
out=Path('reports/zenodo_nine_cases'); out.mkdir(parents=True,exist_ok=True)
fields=['scenario','seed','budget','status','elapsed_s','initial_metrics','final_cmax','final_recovery_count','validation_ok','run_id']
with (out/'formal_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for r in rows: w.writerow({k:r.get(k) for k in fields})
summary={}
for s in sorted({r['scenario'] for r in rows}):
    rr=[r for r in rows if r['scenario']==s]; c=[r['final_cmax'] for r in rr]; q=[r['final_recovery_count'] for r in rr]
    summary[s]={'runs':len(rr),'valid':sum(bool(r['validation_ok']) for r in rr),'mean_final_cmax':statistics.mean(c),'std_final_cmax':statistics.stdev(c) if len(c)>1 else 0,'mean_recovery_count':statistics.mean(q),'min_final_cmax':min(c),'max_final_cmax':max(c)}
(out/'formal_summary.json').write_text(json.dumps({'total_runs':len(rows),'valid_runs':sum(bool(r['validation_ok']) for r in rows),'error_runs':sum(bool(r.get('error')) for r in rows),'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'by_scenario':summary},ensure_ascii=False,indent=2),encoding='utf-8')
archive=Path(r'D:\河海研究生\大论文\第二章\实例\06_九组实例实验\正式B2结果'); archive.mkdir(parents=True,exist_ok=True)
for p in (src,out/'formal_results.csv',out/'formal_summary.json'): shutil.copy2(p,archive/p.name)
print(json.dumps({'rows':len(rows),'valid':sum(bool(r['validation_ok']) for r in rows),'sha256':hashlib.sha256(src.read_bytes()).hexdigest()},ensure_ascii=False))
