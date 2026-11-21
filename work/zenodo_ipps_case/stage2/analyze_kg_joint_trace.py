"""Extract auditable kg_joint evidence from frozen formal traces only."""
from __future__ import annotations
import csv,json
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).parents[1]; TRACE=ROOT/'batch_experiments'/'batch_kg_formal180_runs.jsonl'; REPORT=ROOT.parent.parent/'reports'/'zenodo_ipps_batch'; REPORT.mkdir(parents=True,exist_ok=True)
rows=[json.loads(x) for x in TRACE.read_text(encoding='utf-8').splitlines() if x.strip()]
key=lambda r:(r.get('instance_id'),r.get('budget'),r.get('seed'),r.get('algorithm'),'formal180')
unique={key(r):r for r in rows}; assert len(unique)==len(rows)==10

def event_record(r,t):
    d=t.get('actual_decision_changes') or {}; valid=bool(t.get('candidate_feasible')) and t.get('kg_mask_valid') is not False
    return {'instance_id':r['instance_id'],'num_jobs':r['num_jobs'],'seed':r['seed'],'iteration':t.get('iteration'),'current_cmax':t.get('current_cmax_before'),'current_recovery_count':t.get('current_recovery_before'),'kg_action_q_in':t.get('kg_action_q_in'),'kg_action_q_out':t.get('kg_action_q_out'),'kg_related_jobs':t.get('kg_related_jobs'),'kg_requested_mode':t.get('kg_requested_mode'),'kg_actual_mode':t.get('kg_actual_mode'),'kg_route_change':t.get('kg_route_change'),'kg_released_y':t.get('kg_released_y'),'kg_released_x':t.get('kg_released_x'),'kg_released_q':t.get('kg_released_q'),'kg_mask_valid':t.get('kg_mask_valid'),'kg_mask_audit_status':t.get('kg_mask_audit_status'),'repair_status':t.get('repair_status'),'candidate_feasible':t.get('candidate_feasible'),'route_changes':d.get('route_changes',0),'assignment_changes':d.get('assignment_changes',0),'recovery_changes':d.get('recovery_changes',0),'start_changes':d.get('start_changes',0),'accepted':t.get('accepted'),'best_updated':t.get('best_updated'),'candidate_same_as_current':t.get('candidate_same_as_current'),'candidate_cmax':t.get('candidate_cmax'),'candidate_recovery_count':t.get('candidate_recovery_count'),'best_cmax_before':t.get('best_cmax_before'),'best_recovery_before':t.get('best_recovery_before'),'best_cmax_after':t.get('best_cmax_after'),'best_recovery_after':t.get('best_recovery_after'),'kg_action_status':t.get('kg_action_status'),'kg_action_count':t.get('kg_action_count'),'selected_action_rank':t.get('selected_action_rank'),'selection_strategy':t.get('selection_strategy'),'source_trace_file':str(TRACE),'source_trace_key':{'instance_id':r['instance_id'],'seed':r['seed'],'iteration':t.get('iteration')}}

events=[]; summary=[]
for r in rows:
    ev=[event_record(r,t) for t in r.get('trace',[]) if t.get('operator')=='kg_joint']; events.extend(ev); c=Counter(); c['kg_joint_calls']=len(ev)
    for e in ev:
        v=e['candidate_feasible'] and e['kg_mask_valid'] is not False; c['valid_candidates']+=int(v); c['mask_valid']=c['valid_candidates']; c['accepted']+=int(v and e['accepted']); c['best_updates']+=int(v and e['best_updated']); c['route_changes']+=int(v and bool(e['route_changes'])); c['assignment_changes']+=int(v and bool(e['assignment_changes'])); c['recovery_changes']+=int(v and bool(e['recovery_changes'])); c['start_only_changes']+=int(v and not any(e[x] for x in ('route_changes','assignment_changes','recovery_changes')) and bool(e['start_changes'])); c['structure_changes']+=int(v and any(e[x] for x in ('route_changes','assignment_changes','recovery_changes','start_changes')))
    summary.append({'instance_id':r['instance_id'],'num_jobs':r['num_jobs'],'seed':r['seed'],**dict(c)})
fields=list(events[0].keys())
with (REPORT/'kg_joint_events.csv').open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow({k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v) for k,v in e.items()}) for e in events]
with (REPORT/'kg_joint_trace_summary.csv').open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
priority=lambda e:(int(bool(e['best_updated'])),int(bool(e['accepted'])),int(bool(e['recovery_changes'])),int(bool(e['route_changes'])),int(bool(e['assignment_changes'])),int(bool(e['start_changes'])),-int(e['iteration'] or 0))
rep=max(events,key=priority); (REPORT/'kg_joint_representative_event.json').write_text(json.dumps(rep,indent=2,ensure_ascii=False),encoding='utf-8')
(REPORT/'kg_joint_mechanism_analysis.md').write_text(f'''# kg_joint真实联合调整证据\n\n本报告仅分析10条B=1正式运行记录（10工件5条、15工件5条），未重新运行算法。\n\n- 总调用：{len(events)}；有效候选：{sum(e["candidate_feasible"] and e["kg_mask_valid"] is not False for e in events)}\n- 实际路线变化：{sum(bool(e["route_changes"]) for e in events)}\n- 实际机器分配变化：{sum(bool(e["assignment_changes"]) for e in events)}\n- 实际资格集合变化：{sum(bool(e["recovery_changes"]) for e in events)}\n- 仅开始时间/排序变化：{sum(not any(e[x] for x in ("route_changes","assignment_changes","recovery_changes")) and bool(e["start_changes"]) for e in events)}\n- 被接受：{sum(bool(e["accepted"]) and e["candidate_feasible"] for e in events)}\n- 历史最优更新：{sum(bool(e["best_updated"]) for e in events)}\n\n代表事件见 `kg_joint_representative_event.json`。其动作请求、释放变量、掩码审计、修复状态和接受/Best字段均来自同一条Trace记录。\n\nTrace没有保存逐变量的修复前后值，因此本报告不把变化数量反推为具体工序或机器ID；总体初始/最终解差异也未归因给单次kg_joint调用。\n''',encoding='utf-8')
(REPORT/'kg_joint_evidence_limits.md').write_text('''# Trace证据边界\n\n现有Trace可直接证明：kg_joint调用次数、候选可行性、请求的资格动作、相关工件、释放变量数量、掩码状态、修复状态、接受状态、路线/机器/资格/开始时间变化数量以及Best更新。\n\n现有Trace不能直接证明：某次调用具体将哪道工序从哪台机器改到哪台机器、某资格变化对应的完整工序集合、逐变量修复前后值。`actual_decision_changes`只保存计数，不能据此猜测具体ID。\n\n因此，当前证据足以支持“kg_joint确实提出并执行了带精确掩码的联合修复，部分事件产生了机器/资格/路线计数变化”，但不足以把某一次事件完整还原为工序级决策链。\n''',encoding='utf-8')
print(json.dumps({'runs':len(rows),'events':len(events),'summary':str(REPORT/'kg_joint_trace_summary.csv')},ensure_ascii=False))
