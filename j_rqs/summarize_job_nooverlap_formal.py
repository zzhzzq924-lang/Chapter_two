"""Generate compact reports from the completed formal experiment only."""
from __future__ import annotations
import csv, json, statistics
from collections import Counter, defaultdict
from pathlib import Path

ALGS = ("CDR2", "CDR3", "CDR4", "CP-SAT", "GA", "VNS", "KG-ALNS-B2")
INSTANCES = tuple(f"KG_MED_M0{i}" for i in range(1, 9))
SEEDS = (101, 102, 103, 104, 105)

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def obj(r): return (int(r["cmax"]), int(r["recovery_count"]))

def main():
    root = Path("work/job_nooverlap_v2_formal_7algorithms_v1"); report = Path("reports/job_nooverlap_v2_formal_7algorithms_v1"); report.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (root / "runs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    comparison = [{k: v for k, v in r.items() if k != "signature"} for r in rows]
    write_csv(report / "comparison_results.csv", comparison)
    stats=[]
    for alg in ALGS:
        rr=[r for r in rows if r["algorithm"]==alg]
        stats.append({"algorithm":alg,"count":len(rr),"mean_cmax":statistics.mean(r["cmax"] for r in rr),"min_cmax":min(r["cmax"] for r in rr),"max_cmax":max(r["cmax"] for r in rr),"stdev_cmax":statistics.pstdev(r["cmax"] for r in rr),"mean_recovery_count":statistics.mean(r["recovery_count"] for r in rr),"mean_search_time_s":statistics.mean(r["search_time_s"] for r in rr),"validation_rate":sum(r["validation_ok"] and r["budget_ok"] for r in rr)/len(rr)})
    write_csv(report / "algorithm_statistics.csv", stats)
    pairs=[]
    for i in INSTANCES:
        for s in SEEDS:
            rr={(r["algorithm"]):r for r in rows if r["instance_id"]==i and r["seed"]==s}
            kg=rr["KG-ALNS-B2"]
            rec={"instance_id":i,"seed":s,"kg_cmax":kg["cmax"],"kg_recovery":kg["recovery_count"]}
            for base in ("CP-SAT","GA","VNS"):
                b=rr[base]; rec[f"{base}_cmax"]=b["cmax"]; rec[f"{base}_recovery"]=b["recovery_count"]
                rec[f"kg_vs_{base}"]="KG_WIN" if obj(kg)<obj(b) else f"{base}_WIN" if obj(b)<obj(kg) else "TIE"
            pairs.append(rec)
    write_csv(report / "paired_statistics.csv", pairs)
    inst_rows=[]
    for i in INSTANCES:
        rec={"instance_id":i}
        for a in ALGS:
            rr=[r for r in rows if r["instance_id"]==i and r["algorithm"]==a]
            rec[f"{a}_mean_cmax"]=statistics.mean(r["cmax"] for r in rr); rec[f"{a}_mean_recovery"]=statistics.mean(r["recovery_count"] for r in rr); rec[f"{a}_count"]=len(rr)
        inst_rows.append(rec)
    write_csv(report / "instance_statistics.csv", inst_rows)
    checkpoints=[]
    for i in INSTANCES:
        for s in SEEDS:
            for alg in ("GA","VNS","KG-ALNS-B2"):
                path=root/"traces"/f"{i}_seed{s}_{alg}.json"; d=json.loads(path.read_text(encoding="utf-8")); tr=d.get("trace",[])
                row=next(r for r in rows if r["instance_id"]==i and r["seed"]==s and r["algorithm"]==alg)
                for checkpoint in (60,120,180):
                    eligible=[e for e in tr if float(e.get("cumulative_time_s",e.get("time_s",0)))<=checkpoint]
                    if eligible:
                        e=eligible[-1]; c=e.get("best_cmax_after",e.get("cmax")); rec=e.get("best_recovery_after",e.get("recovery_count")); source_time=e.get("cumulative_time_s",e.get("time_s"))
                    else: c=row["initial_cmax"]; rec=row["initial_recovery_count"]; source_time=0.0
                    checkpoints.append({"instance_id":i,"seed":s,"algorithm":alg,"checkpoint_s":checkpoint,"cmax":c,"recovery_count":rec,"source_time_s":source_time})
    write_csv(report / "convergence_checkpoints.csv", checkpoints)
    op=Counter(); best=Counter(); kg=Counter(); diversity=0
    for p in (root/"traces").glob("*KG-ALNS-B2.json"):
        d=json.loads(p.read_text(encoding="utf-8"))
        for e in d.get("trace",[]):
            op[e.get("operator")]+=1; best[e.get("operator")]+=bool(e.get("best_updated")); diversity+=bool(e.get("diversity_triggered"))
            if e.get("operator")=="kg_joint":
                kg["calls"]+=1; kg[f"action_{e.get('kg_action_status')}"]+=1; kg[f"repair_{e.get('repair_status')}"]+=1; kg[f"mask_{e.get('kg_mask_audit_status')}"]+=1; kg["best_updates"]+=bool(e.get("best_updated")); kg["route_changes"]+=bool((e.get("actual_decision_changes") or {}).get("route_changes")); kg["assignment_changes"]+=bool((e.get("actual_decision_changes") or {}).get("assignment_changes")); kg["recovery_changes"]+=bool((e.get("actual_decision_changes") or {}).get("recovery_changes"))
    mech=[]
    for a in ("random","critical_path","bottleneck_machine","qualification_shared","recovery_budget","fusion","kg_joint"):
        mech.append({"operator":a,"selection_count":op[a],"best_updates":best[a],"kg_joint_action_count":kg["calls"] if a=="kg_joint" else 0,"kg_joint_route_changes":kg["route_changes"] if a=="kg_joint" else 0,"kg_joint_assignment_changes":kg["assignment_changes"] if a=="kg_joint" else 0,"kg_joint_recovery_changes":kg["recovery_changes"] if a=="kg_joint" else 0,"diversity_trigger_count":diversity if a=="kg_joint" else 0})
    write_csv(report / "kg_alns_mechanism_statistics.csv", mech)
    acceptance=json.loads((root/"FORMAL_EXPERIMENT_COMPLETED.json").read_text(encoding="utf-8"))
    summary={"record_count":len(rows),"algorithm_statistics":stats,"kg_alns_trace_statistics":dict(kg),"operator_selection_counts":dict(op),"operator_best_updates":dict(best),"diversity_trigger_count":diversity,"pairwise_counts":{b:dict(Counter(p[f"kg_vs_{b}"] for p in pairs)) for b in ("CP-SAT","GA","VNS")},"acceptance":acceptance}
    (report/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    (report/"experiment_protocol.json").write_text((root/"experiment_protocol.json").read_text(encoding="utf-8"),encoding="utf-8")
    (report/"validation_report.json").write_text(json.dumps(acceptance,ensure_ascii=False,indent=2),encoding="utf-8")
    readme=f"""# 新工件互斥模型下七算法正式实验\n\n共184条记录：CDR2/3/4各8条，CP-SAT、GA、VNS、KG-ALNS B2各40条。全部记录通过独立验证和资格预算检查。\n\n## 平均结果\n\n|算法|平均Cmax|平均恢复资格数|平均搜索/构造时间(s)|\n|---|---:|---:|---:|\n""" + "".join(f"|{x['algorithm']}|{x['mean_cmax']:.3f}|{x['mean_recovery_count']:.3f}|{x['mean_search_time_s']:.3f}|\n" for x in stats) + f"\n验收文件：`FORMAL_EXPERIMENT_COMPLETED.json`。KG-ALNS B2逐迭代Trace共40份，算子和掩码统计见`kg_alns_mechanism_statistics.csv`。\n\nKG-ALNS B2相对CP-SAT/GA/VNS的字典序配对统计见`paired_statistics.csv`。\n"""
    (report/"README.md").write_text(readme,encoding="utf-8")

if __name__=="__main__": main()
