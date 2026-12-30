"""Validated KG-V2 tables, exact paired statistics and Chinese report."""
import itertools
import json
import statistics as st
from collections import Counter
from .kg_v2_ablation import (ROOT,RAW,OUT,SCENARIOS,SEEDS,OPS,audit,readrows,
    verify,load_case,sha,dump,csvwrite,behavior,solution_from_dict)

LABELS=("ALNS-Base","NoJoint","Full")


def wilcoxon(x,y):
    ds=[a-b for a,b in zip(x,y) if a!=b]
    if not ds:
        return 0,1.0
    ordered=sorted(enumerate(ds),key=lambda t:abs(t[1]))
    ranks=[0.0]*len(ds)
    i=0
    while i<len(ds):
        j=i+1
        while j<len(ds) and abs(ordered[j][1])==abs(ordered[i][1]):
            j+=1
        for k in range(i,j):
            ranks[ordered[k][0]]=(i+1+j)/2
        i=j
    obs=abs(sum(r*(1 if d>0 else -1) for r,d in zip(ranks,ds)))
    extreme=sum(abs(sum(r*s for r,s in zip(ranks,ss)))>=obs-1e-10
                for ss in itertools.product((-1,1),repeat=len(ds)))
    return len(ds),extreme/2**len(ds)


def summarize():
    history=audit()
    base=readrows(OUT/"03_alns_base_runs.jsonl")
    assert len(base)==45 and {(r["scenario"],r["seed"]) for r in base}=={(n,s) for n in SCENARIOS for s in SEEDS}
    records,operators,validations=[],[],[]
    for r in history+base:
        inst,_,initial=load_case(r["scenario"])
        sol=solution_from_dict(r.get("final_solution") or r["solution"])
        verify(inst,sol,r["final_cmax"],r["final_recovery_count"])
        if r["algorithm"]=="ALNS-Base":
            tf=RAW/r["trace_file"]
            assert sha(tf)==r["trace_sha256"]
            trace=json.loads(tf.read_text(encoding="utf-8"))["trace"]
        else:
            trace=r["trace"]
        b=behavior(dict(r,trace=trace))
        for op in OPS:
            ts=[t for t in trace if t["operator"]==op]
            operators.append(dict(instance_id=r["scenario"],seed=r["seed"],algorithm=r["algorithm"],
                operator=op,calls=len(ts),feasible=sum(t.get("candidate_feasible",False) for t in ts),
                best_updates=sum(t.get("best_updated",False) for t in ts),
                repair_time_s=sum(t.get("repair_time_s",0) for t in ts)))
        row=dict(instance_id=r["scenario"],seed=r["seed"],algorithm=r["algorithm"],
                 initial_cmax_s=verify(inst,initial)[0]/1000,initial_nrec=len(initial.recovered),
                 cmax_ms=r["final_cmax"],cmax_s=r["final_cmax"]/1000,
                 nrec=r["final_recovery_count"],elapsed_s=r["elapsed_s"],
                 status=r["status"],validation_ok=True,
                 source=r.get("source_file","03_alns_base_runs.jsonl"),instance_hash=r["instance_hash"])
        row.update({k:v for k,v in b.items() if k!="operator_calls"})
        records.append(row)
        validations.append(dict(instance_id=r["scenario"],seed=r["seed"],algorithm=r["algorithm"],validation_ok=True))
    csvwrite(OUT/"04_all_135_records.csv",records)
    csvwrite(OUT/"08_operator_statistics.csv",operators)
    groups={}
    for n in SCENARIOS:
        for a in LABELS:
            rs=[r for r in records if r["instance_id"]==n and r["algorithm"]==a]
            if rs:
                groups[n,a]=dict(instance_id=n,algorithm=a,n=len(rs),
                    mean_cmax_s=st.mean(r["cmax_s"] for r in rs),
                    std_cmax_s=st.stdev(r["cmax_s"] for r in rs),
                    mean_nrec=st.mean(r["nrec"] for r in rs),
                    mean_elapsed_s=st.mean(r["elapsed_s"] for r in rs))
    csvwrite(OUT/"05_ablation_summary.csv",groups.values())
    improvements,thesis=[],[]
    for n in SCENARIOS:
        if not all((n,a) in groups for a in LABELS):
            continue
        b,j,f=[groups[n,a]["mean_cmax_s"] for a in LABELS]
        assoc,joint,kg=(b-j)/b*100,(j-f)/j*100,(b-f)/b*100
        improvements.append(dict(instance_id=n,eta_association_pct=assoc,eta_joint_pct=joint,eta_kg_pct=kg))
        thesis.append({"实例编号":n,"ALNS-Base平均Cmax":round(b,2),"KG-ALNS-No Joint平均Cmax":round(j,2),
                       "KG-ALNS平均Cmax":round(f,2),"常规知识关联改善率":round(assoc,2),
                       "联合邻域算子改善率":round(joint,2),"整体知识引导改善率":round(kg,2)})
    csvwrite(OUT/"06_improvement_rates.csv",improvements)
    csvwrite(OUT/"11_thesis_table.csv",thesis)
    pairs=[]
    for n in SCENARIOS:
        for seed in SEEDS:
            rs={r["algorithm"]:r for r in records if r["instance_id"]==n and r["seed"]==seed}
            for ref,can in (("ALNS-Base","Full"),("ALNS-Base","NoJoint"),("NoJoint","Full")):
                if ref not in rs or can not in rs:
                    continue
                x,y=rs[ref],rs[can]
                u,v=(x["cmax_ms"],x["nrec"]),(y["cmax_ms"],y["nrec"])
                pairs.append(dict(instance_id=n,seed=seed,reference=ref,candidate=can,
                    reference_cmax_s=x["cmax_s"],candidate_cmax_s=y["cmax_s"],
                    reference_nrec=x["nrec"],candidate_nrec=y["nrec"],
                    lex_result="W" if v<u else "L" if v>u else "T",
                    cmax_result="W" if v[0]<u[0] else "L" if v[0]>u[0] else "T"))
    csvwrite(OUT/"07_paired_comparison.csv",pairs)
    tests=[]
    for ref,can in (("ALNS-Base","Full"),("ALNS-Base","NoJoint"),("NoJoint","Full")):
        ns=[n for n in SCENARIOS if (n,ref) in groups and (n,can) in groups]
        x=[groups[n,ref]["mean_cmax_s"] for n in ns]
        y=[groups[n,can]["mean_cmax_s"] for n in ns]
        count,p=wilcoxon(x,y)
        subset=[r for r in pairs if r["reference"]==ref and r["candidate"]==can]
        wc=Counter(r["lex_result"] for r in subset)
        cc=Counter(r["cmax_result"] for r in subset)
        tests.append(dict(reference=ref,candidate=can,paired_tasks=len(subset),
            lex_wins=wc["W"],lex_ties=wc["T"],lex_losses=wc["L"],
            cmax_wins=cc["W"],cmax_ties=cc["T"],cmax_losses=cc["L"],
            n_instances=len(ns),nonzero_instances=count,p_two_sided=p,
            macro_improvement_pct=st.mean((a-b)/a*100 for a,b in zip(x,y)),
            aggregate_improvement_pct=(st.mean(x)-st.mean(y))/st.mean(x)*100,
            method="exact Wilcoxon sign permutation; zeros excluded; average ties"))
    csvwrite(OUT/"10_statistical_analysis.csv",tests)
    ag={a:{"mean_cmax_s":st.mean(r["cmax_s"] for r in records if r["algorithm"]==a),
           "mean_nrec":st.mean(r["nrec"] for r in records if r["algorithm"]==a),
           "mean_elapsed_s":st.mean(r["elapsed_s"] for r in records if r["algorithm"]==a),
           "best_or_tied_instances":sum(groups[n,a]["mean_cmax_s"]==min(groups[n,b]["mean_cmax_s"] for b in LABELS)
               for n in SCENARIOS if all((n,b) in groups for b in LABELS))} for a in LABELS}
    report={"records":len(records),"new_tasks":len(base),"reused_tasks":len(history),
        "validations":validations,"aggregate":ag,"paired_statistics":tests,
        "source_manifest":json.loads((RAW/"manifest.json").read_text(encoding="utf-8")),
        "test_caveat":"45 tests: 43 passed; 2 legacy fixtures have same-job overlap, rejected by baseline model. See baseline verification log.",
        "historical_environment":"historical concurrency and CPU load were not recorded"}
    dump(OUT/"09_validation_report.json",report)
    formatted=[{"实例编号":n,**{a:f'{groups[n,a]["mean_cmax_s"]:.2f} ± {groups[n,a]["std_cmax_s"]:.2f}' for a in LABELS}}
        for n in SCENARIOS if all((n,a) in groups for a in LABELS)]
    csvwrite(OUT/"13_mean_std_table.csv",formatted)
    lines=["# KG-V2 整体知识引导机制三级消融实验报告","",
        "新增45次ALNS-Base，复用90次冻结历史结果。原始时间毫秒，表格单位秒。",
        "","## 配置、模型与归因范围","",
        "Base只启用random、critical_path、bottleneck_machine并关闭知识关联。调度评分仅利用DAG、时序与机器负荷。NoJoint为保留知识关联的六算子，Full为七算子。",
        "三者相同ECT初始解、B=1、180秒、修复2秒、workers=1、informative_reward、自适应权重、模拟退火接受和B2多样性控制。参数逐字段核对，仅知识开关和算子集合有差异。",
        "普通邻域仍可调所选工件全部路线和机器分配、全部资格恢复变量与所有时序。资格额度满时也可由CP-SAT实现替换。Full的联合算子采用精确掩码，故算子数量与邻域构造方式同时不同，不能把框架差异全部归因于知识图谱存储形式。",
        "历史PR #31与#32的j_rqs源码一致。原始记录未逐条保存完整配置，采用冻结驱动源码与Trace交叉核查。历史硬件负荷及并发未记录，新增任务串行，不能排除跨批次环境影响。",
        "","## 各实例均值与样本标准差","",
        "|实例|ALNS-Base|NoJoint|Full|","|---|---|---|---|"]
    for r in formatted:
        lines.append("|"+"|".join(str(v) for v in r.values())+"|")
    lines+=["","## 总体及配对结果",""]
    for a,v in ag.items():
        lines.append(f'- {a} 平均Cmax {v["mean_cmax_s"]:.6f}秒，平均恢复数 {v["mean_nrec"]:.6f}，平均耗时 {v["mean_elapsed_s"]:.3f}秒，平均Cmax最优或并列实例{v["best_or_tied_instances"]}个。')
    for t in tests:
        lines.append(f'- {t["reference"]}→{t["candidate"]}，逐实例改善率平均 {t["macro_improvement_pct"]:.6f}%，总体均值改善率 {t["aggregate_improvement_pct"]:.6f}%。字典序胜/平/负{t["lex_wins"]}/{t["lex_ties"]}/{t["lex_losses"]}，仅Cmax{t["cmax_wins"]}/{t["cmax_ties"]}/{t["cmax_losses"]}。双侧精确Wilcoxon p={t["p_two_sided"]}，非零实例数{t["nonzero_instances"]}，零值剔除，绝对差同秩取平均。')
    lines+=["","## 效果差异与波动",""]
    for n in SCENARIOS:
        if not all((n,a) in groups for a in LABELS):
            continue
        b,j,f=[groups[n,a] for a in LABELS]
        effect="改善" if f["mean_cmax_s"]<b["mean_cmax_s"] else "退化" if f["mean_cmax_s"]>b["mean_cmax_s"] else "无变化"
        lines.append(f'- {n} Full相对Base{effect}；样本标准差Base/NoJoint/Full为{b["std_cmax_s"]:.4f}/{j["std_cmax_s"]:.4f}/{f["std_cmax_s"]:.4f}。')
    lines+=["",
        "三种百分比采用不同分母，禁止相加。统计检验以9个实例均值为单位，没有将同实例5个种子视为5个独立实例。未作多重检验校正，应结合样本量和全部退化记录解释p值。",
        "本结果仅支持冻结实例和本预算下搜索框架的描述性比较，不能证明所有实例全局最优或工业泛化性能。内部搜索机理的证据仅限08表中实际调用、可行候选与释放范围，不能根据最终Cmax推测机制。",
        "","## 验证及复现","",
        "最终解均经validate_recovery_solution和recompute_recovery_metrics重新验证，包含DAG、工件互斥、机器互斥、资格与B=1。",
        "新增45份完整方案在solutions；完整Trace在本地work/kg_v2_knowledge_ablation/traces。历史文件只读，原始哈希保持一致。",
        "新增6项测试通过；相关45项回归43项通过，2项旧夹具在既有工件互斥模型下非法，保留错误记录及基线核查证据。",
        "复现命令：python -B -m j_rqs.kg_v2_ablation audit；python -B -m j_rqs.kg_v2_ablation run；python -B -m j_rqs.kg_v2_ablation summarize。",
        "断点续跑检查输入、配置和源码一致后跳过已验证任务。代码SHA、依赖版本及输入哈希见09文件source_manifest，所有输出哈希见file_hashes.json。",
        "本次未产生图片或Word，未重跑其他算法。"]
    (OUT/"12_KG_V2_整体知识引导机制消融实验报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    dump(OUT/"file_hashes.json",{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob("*") if p.is_file() and p.name!="file_hashes.json"})
    print(json.dumps({"records":len(records),"aggregate":ag,"paired":tests},ensure_ascii=False),flush=True)
