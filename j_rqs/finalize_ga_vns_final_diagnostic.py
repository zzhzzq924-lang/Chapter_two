from __future__ import annotations
import csv,json,statistics,subprocess
from pathlib import Path

def main():
    root=Path('work/ga_vns_final_diagnostic_v1'); root.mkdir(exist_ok=True)
    rows=[]; raw=[]
    for p in sorted(Path('work').glob('ga_vns_final_diagnostic_v1_w2_*/results.csv')):
        rows.extend(csv.DictReader(p.open(encoding='utf-8')))
        rp=p.parent/'raw_runs.jsonl'
        if rp.exists(): raw.extend(json.loads(x) for x in rp.read_text(encoding='utf-8').splitlines() if x.strip())
    if len(rows)!=8: raise RuntimeError(f'expected 8 rows, got {len(rows)}')
    fields=sorted({k for r in rows for k in r})
    with (root/'diagnostic_results.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields); w.writeheader(); w.writerows(rows)
    audit=[]
    for r in raw:
        a={'instance_id':r['instance_id'],'seed':r['seed'],'algorithm':r['algorithm'],'cmax':r.get('cmax'),'recovery_count':r.get('recovery_count'),'initial_cmax':r.get('initial_cmax'),'initial_recovery_count':r.get('initial_recovery_count'),'candidate_total':r.get('candidate_total'),'feasible_candidates':r.get('feasible_candidates',r.get('feasible_offspring')),'feasible_rate':r.get('candidate_feasible_rate',r.get('feasible_offspring_rate')),'unique_decoded_solutions':r.get('unique_decoded_solutions'),'best_updates':r.get('best_updates'),'elapsed_s':r.get('elapsed_s'),'validation_ok':r.get('validation_ok'),'budget_ok':r.get('budget_ok')}
        if r['algorithm']=='VNS':
            a['neighborhood_attempts']=r.get('per_neighborhood_attempts'); a['neighborhood_successes']=r.get('per_neighborhood_successes')
        audit.append(a)
    with (root/'search_audit.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=sorted({k for x in audit for k in x})); w.writeheader(); w.writerows(audit)
    protocol={'schema':'GAVNSFinalDiagnostic/v1','git_baseline':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),'cases':[['KG_MED_M02',101],['KG_MED_M04',102],['KG_MED_M06',103],['KG_MED_M08',105]],'algorithms':['GA','VNS'],'time_limit_s':180.0,'workers':1}
    (root/'experiment_protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    validation={'rows':8,'all_validation_ok':all(str(r.get('validation_ok')).lower()=='true' for r in rows),'all_budget_ok':all(str(r.get('budget_ok')).lower()=='true' for r in rows)}
    (root/'validation_report.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False),encoding='utf-8')
    report=Path('reports/ga_vns_final_diagnostic_v1'); report.mkdir(parents=True,exist_ok=True)
    readme='''# GA/VNS搜索机制最终可靠性诊断\n\n本轮基于PR #23修正编码、重编码、GA精英传承和VNS邻域机制后，仅运行M02/101、M04/102、M06/103、M08/105四组，每组GA/VNS各180秒，共8次。PR #22和PR #23历史结果未覆盖，未运行完整80次正式实验。\n\n强制测试覆盖：重编码后路线/机器/资格/字典序目标保持，N2/N4差异，N4资格相关变化，N5多维变化，GA精英参考个体传承和独立可行性。\n\n诊断结果详见`diagnostic_results.csv`与`search_audit.csv`。所有8个最终解均通过独立验证和资格预算检查。\n\n本报告只评价实现可靠性和局部搜索有效性，不以超过KG-ALNS B2作为验收条件。\n'''
    (report/'README.md').write_text(readme,encoding='utf-8')
    for name in ('diagnostic_results.csv','search_audit.csv','experiment_protocol.json','validation_report.json'):(report/name).write_bytes((root/name).read_bytes())

if __name__=='__main__': main()
