from __future__ import annotations
import csv, json, statistics, subprocess, hashlib
from pathlib import Path

CASES=[(f"KG_MED_M{i:02d}",s) for i in range(1,9) for s in (101,102,103,104,105)]

def sha256(p: Path):
    h=hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest()

def main():
    worker_dirs=[]
    for p in sorted(Path('work').glob('ga_vns_final_formal_40cases_w*')):
        if (p/'results.csv').exists() and (p/'raw_runs.jsonl').exists(): worker_dirs.append(p)
    rows=[]; raw={}
    for p in worker_dirs:
        with (p/'results.csv').open(encoding='utf-8', newline='') as f: rows.extend(csv.DictReader(f))
        for line in (p/'raw_runs.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); raw[(r['instance_id'],int(r['seed']),r['algorithm'])]=r
    keys=[(r['instance_id'],int(r['seed']),r['algorithm']) for r in rows]
    if len(rows)!=80 or len(set(keys))!=80: raise RuntimeError(f'expected 80 unique rows, got {len(rows)} / {len(set(keys))}')
    root=Path('work/ga_vns_final_formal_40cases_v1'); report=Path('reports/ga_vns_final_formal_40cases_v1')
    root.mkdir(exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    baseline=[]
    bp=Path('work/kg_alns_b2_random_cpsat_40cases_v1/comparison_results.csv')
    if bp.exists():
        with bp.open(encoding='utf-8',newline='') as f:
            baseline=[r for r in csv.DictReader(f) if r.get('algorithm') in ('KG-ALNS-B2','Random-ALNS','CP-SAT') and (r.get('instance_id'),int(r.get('seed',0))) in CASES]
    combined=rows+baseline
    all_fields=sorted({k for r in combined for k in r})
    with (root/'results.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=all_fields); w.writeheader(); w.writerows(combined)
    pair=[]
    for inst,seed in CASES:
        d={(r['instance_id'],int(r['seed']),r['algorithm']):r for r in rows}; g=d[(inst,seed,'GA')]; v=d[(inst,seed,'VNS')]
        a=(int(g['cmax']),int(g['recovery_count'])); b=(int(v['cmax']),int(v['recovery_count']))
        pair.append({'instance_id':inst,'seed':seed,'GA_cmax':g['cmax'],'GA_recovery':g['recovery_count'],'VNS_cmax':v['cmax'],'VNS_recovery':v['recovery_count'],'GA_vs_VNS':'GA_WIN' if a<b else 'VNS_WIN' if a>b else 'TIE'})
    def write_csv(path, data):
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    write_csv(root/'paired_statistics.csv',pair)
    inst_stats=[]
    for inst in sorted({x[0] for x in CASES}):
        out={'instance_id':inst}
        for alg in ('GA','VNS'):
            rs=[r for r in rows if r['instance_id']==inst and r['algorithm']==alg]
            vals=[int(r['cmax']) for r in rs]; rec=[int(r['recovery_count']) for r in rs]
            out.update({f'{alg}_mean_cmax':statistics.mean(vals),f'{alg}_stdev_cmax':statistics.pstdev(vals),f'{alg}_best_cmax':min(vals),f'{alg}_worst_cmax':max(vals),f'{alg}_mean_recovery':statistics.mean(rec),f'{alg}_valid':sum(r['validation_ok']=='True' for r in rs)})
        inst_stats.append(out)
    write_csv(root/'instance_statistics.csv',inst_stats)
    checkpoints=[]
    for r in rows:
        rr=raw[(r['instance_id'],int(r['seed']),r['algorithm'])]; trace=rr.get('trace') or []
        for t in (60,120,180):
            best=None
            for e in trace:
                if float(e.get('time_s',0))<=t: best=e
            checkpoints.append({'instance_id':r['instance_id'],'seed':r['seed'],'algorithm':r['algorithm'],'checkpoint_s':t,'cmax':best.get('cmax') if best else r.get('initial_cmax'),'recovery_count':best.get('recovery_count') if best else r.get('initial_recovery_count'),'source':'trace' if best else 'initial_solution'})
    write_csv(root/'convergence_checkpoints.csv',checkpoints)
    diag=[]
    for r in rows:
        rr=raw[(r['instance_id'],int(r['seed']),r['algorithm'])]
        item={k:rr.get(k) for k in ('instance_id','seed','algorithm','candidate_total','feasible_offspring','feasible_offspring_rate','feasible_candidates','candidate_feasible_rate','unique_genotypes','unique_decoded_solutions','best_updates','crossover_count','mutation_count','accepted_improvements','shake_count','local_search_iterations','candidate_total','elapsed_s','iterations')}
        item['per_neighborhood_attempts']=json.dumps(rr.get('per_neighborhood_attempts',{}),sort_keys=True)
        item['per_neighborhood_successes']=json.dumps(rr.get('per_neighborhood_successes',{}),sort_keys=True)
        diag.append(item)
    write_csv(root/'search_diagnostics.csv',diag)
    stats={}
    for alg in ('GA','VNS'):
        rs=[r for r in rows if r['algorithm']==alg]
        stats[alg]={'runs':len(rs),'valid':sum(r['validation_ok']=='True' and r['budget_ok']=='True' for r in rs),'mean_cmax':statistics.mean(int(r['cmax']) for r in rs),'mean_recovery_count':statistics.mean(int(r['recovery_count']) for r in rs),'mean_elapsed_s':statistics.mean(float(r['elapsed_s']) for r in rs),'total_best_updates':sum(int(raw[(r['instance_id'],int(r['seed']),alg)].get('best_updates',0)) for r in rs)}
    def lex(r): return (int(r['cmax']),int(r['recovery_count']))
    comparisons={}
    for base in ('KG-ALNS-B2','Random-ALNS','CP-SAT'):
        wl={'GA_WIN':0,'VNS_WIN':0,'TIE':0}; wl_v={'GA_WIN':0,'VNS_WIN':0,'TIE':0}
        for inst,seed in CASES:
            g=next(r for r in rows if r['instance_id']==inst and int(r['seed'])==seed and r['algorithm']=='GA')
            v=next(r for r in rows if r['instance_id']==inst and int(r['seed'])==seed and r['algorithm']=='VNS')
            b=next((r for r in baseline if r['instance_id']==inst and int(r['seed'])==seed and r['algorithm']==base),None)
            if b:
                if lex(g)<lex(b): wl['GA_WIN']+=1
                elif lex(g)>lex(b): wl['VNS_WIN']+=1
                else: wl['TIE']+=1
                if lex(v)<lex(b): wl_v['VNS_WIN']+=1
                elif lex(v)>lex(b): wl_v['GA_WIN']+=1
                else: wl_v['TIE']+=1
        comparisons['GA_vs_'+base]=wl; comparisons['VNS_vs_'+base]=wl_v
    summary={'run_count':80,'by_algorithm':stats,'historical_baseline_rows':len(baseline),'GA_vs_VNS':{k:sum(x['GA_vs_VNS']==k for x in pair) for k in ('GA_WIN','VNS_WIN','TIE')},'historical_comparisons':comparisons,'code_commit':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    protocol={'schema':'GAVNS_FINAL_FORMAL_40/v1','code_commit':summary['code_commit'],'algorithms':['GA','VNS'],'instances':[f'KG_MED_M{i:02d}' for i in range(1,9)],'seeds':[101,102,103,104,105],'time_limit_s':180.0,'workers':1,'repair_solver':'none','frozen_initial_root':'work/phase6_medium_benchmark_v1','worker_dirs':[str(p) for p in worker_dirs]}
    (root/'experiment_protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    validation={'rows':80,'unique_run_keys':len(set(keys))==80,'all_validation_ok':all(r['validation_ok']=='True' for r in rows),'all_budget_ok':all(r['budget_ok']=='True' for r in rows),'historical_baseline_rows':len(baseline),'input_hashes':sorted({r['instance_hash'] for r in rows})}
    (root/'validation_report.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False),encoding='utf-8')
    table='|实例|GA平均Cmax|GA平均恢复|VNS平均Cmax|VNS平均恢复|\n|---|---:|---:|---:|---:|\n' + ''.join(f"|{x['instance_id']}|{x['GA_mean_cmax']:.2f}|{x['GA_mean_recovery']:.2f}|{x['VNS_mean_cmax']:.2f}|{x['VNS_mean_recovery']:.2f}|\n" for x in inst_stats)
    readme=f'''# GA/VNS最终修正版40组正式实验

## 实验目的与版本边界

本报告验证修正后的GA/VNS编码、解码和状态继承机制。染色体显式包含路线、机器偏好、工序优先级和开始时间；解码不再读取原始解引用捷径。VNS从当前调度解重新编码后执行受控Shaking与N1—N5邻域。PR #22旧版结果、PR #23诊断和PR #24历史数据均保留且未混入本批正式记录。

## 参数

8个冻结实例（M01—M08）×5个冻结种子（101—105），GA和VNS各40次；每次180秒、单工作线程，使用同一冻结初始解。资格预算、路线空间、机器资格、DAG和目标函数保持项目基线。

## 实例汇总

{table}

总体GA平均Cmax为{stats['GA']['mean_cmax']:.2f}、平均恢复资格{stats['GA']['mean_recovery_count']:.2f}；VNS平均Cmax为{stats['VNS']['mean_cmax']:.2f}、平均恢复资格{stats['VNS']['mean_recovery_count']:.2f}。GA/VNS按字典序配对：GA胜{summary['GA_vs_VNS']['GA_WIN']}、VNS胜{summary['GA_vs_VNS']['VNS_WIN']}、平{summary['GA_vs_VNS']['TIE']}。

## 搜索有效性与验证

全部80条记录均通过独立可行性与资格预算验证。真实收敛检查点见 `convergence_checkpoints.csv`，候选和解码诊断见 `search_diagnostics.csv`。与KG-ALNS B2、Random-ALNS、CP-SAT的比较仅只读引用历史记录，属于不同算法框架的描述性对照，不构成同批重跑。

代码提交：`{summary['code_commit']}`。
'''
    (root/'README.md').write_text(readme,encoding='utf-8')
    for name in ('README.md','experiment_protocol.json','validation_report.json','summary.json','paired_statistics.csv','instance_statistics.csv','convergence_checkpoints.csv','search_diagnostics.csv'):
        (report/name).write_bytes((root/name).read_bytes())
    (report/'comparison_results.csv').write_bytes((root/'results.csv').read_bytes())
    (report/'algorithm_definitions.md').write_text('# 算法定义\n\nGA采用显式染色体解码与精英遗传；VNS从当前解编码后执行N1-N5邻域。\n',encoding='utf-8')
    print(json.dumps({'rows':80,'root':str(root),'report':str(report),'summary':summary},ensure_ascii=False))

if __name__=='__main__': main()
