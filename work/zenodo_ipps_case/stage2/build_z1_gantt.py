"""Build editable Z1 initial/optimized Gantt figures from saved solutions only."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
ROOT=Path(__file__).parents[1]; PROJECT=ROOT.parents[1]; sys.path.insert(0,str(PROJECT))
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','Arial']
plt.rcParams['axes.unicode_minus']=False
from matplotlib.patches import Patch
from j_rqs.phase5_experiments import solution_from_dict
from j_rqs.phase5_generator import instance_hash, load_instance
from j_rqs.recovery_validation import recompute_recovery_metrics, validate_recovery_solution

OUT=Path(r'D:\河海研究生\大论文\第二章\实例\05_论文图表\调度甘特图\Z1')
CASE=ROOT/'nine_cases'/'Z1.json'; INIT=ROOT/'nine_cases'/'Z1_initial_solution.json'; RUNS=ROOT/'nine_cases'/'formal_b2_B1.jsonl'
COLORS={'J1':'#4C78A8','J2':'#F58518','J3':'#54A24B','J4':'#E45756','J5':'#B279A2'}
SUB='₀₁₂₃₄₅₆₇₈₉'

def operations(inst, sol, label):
    out=[]
    for job_id, route_id in sorted(sol.route_of_job.items()):
        route=inst.job(job_id).route(route_id)
        for idx in sorted(o.index for o in route.operations):
            key=(job_id,route_id,idx); op=route.operation(idx); machine=sol.assignment[key]; start=sol.starts[key]; dur=op.processing_time(machine)
            out.append({'solution_type':label,'job_id':f'J{job_id}','job_num':job_id,'route_id':route_id,'operation_id':idx,'machine_id':machine,'start_ms':start,'duration_ms':dur,'end_ms':start+dur,'category':op.category_id,'label':f'J{job_id}-O{idx}'})
    return out

def draw(rows, cmax, recovery, title, png, svg):
    fig,ax=plt.subplots(figsize=(12,7),dpi=150); fig.patch.set_facecolor('white'); ax.set_facecolor('white')
    for r in rows:
        y=9-r['machine_id']; x=r['start_ms']/1000; w=r['duration_ms']/1000
        ax.barh(y,w,left=x,height=.62,color=COLORS[r['job_id']],edgecolor='#333333',linewidth=.6)
        txt=r['label'];
        if w>=18: ax.text(x+w/2,y,txt,ha='center',va='center',fontsize=10,color='white',fontname='Times New Roman')
    csec=cmax/1000; ax.axvline(csec,color='#555555',linestyle='--',linewidth=1)
    ax.text(min(csec+5,690),7.72,f'Cmax = {csec:.1f} s',fontsize=10,va='bottom')
    ax.set_xlim(0,700); ax.set_xticks(range(0,701,100)); ax.set_xlabel('加工时间/s',fontsize=11); ax.set_ylabel('机器编号',fontsize=11)
    ax.set_yticks(range(8,0,-1)); ax.set_yticklabels([f'M{i}' for i in range(1,9)]); ax.set_ylim(.3,8.7); ax.grid(axis='x',color='#D9D9D9',linewidth=.6); ax.set_axisbelow(True)
    ax.set_title(title,fontsize=14,pad=12); ax.text(.99,.01,f'恢复资格数：{recovery}',transform=ax.transAxes,ha='right',va='bottom',fontsize=10)
    handles=[Patch(facecolor=COLORS[f'J{i}'],edgecolor='#333333',label=f'J{i}') for i in range(1,6)]; ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.10),ncol=5,frameon=False,prop={'family':'Times New Roman'})
    fig.tight_layout(); fig.savefig(png,dpi=300,bbox_inches='tight'); fig.savefig(svg,format='svg',bbox_inches='tight'); plt.close(fig)

def draw_combined(initial_rows, optimized_rows, m0, m1, png, svg):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True, sharey=True)
    fig.patch.set_facecolor('white')
    for ax, rows, cmax, recovery, title in ((axes[0],initial_rows,m0[0],m0[1],'(a) 初始调度：Deterministic-ECT-Initial'),(axes[1],optimized_rows,m1[0],m1[1],'(b) 优化调度：KG-ALNS B2')):
        ax.set_facecolor('white')
        for r in rows:
            y=9-r['machine_id']; x=r['start_ms']/1000; w=r['duration_ms']/1000
            ax.barh(y,w,left=x,height=.60,color=COLORS[r['job_id']],edgecolor='#404040',linewidth=.55)
            if w >= 18:
                ax.text(x+w/2,y,r['label'],ha='center',va='center',fontsize=10,color='white',fontname='Times New Roman')
        csec=cmax/1000; ax.axvline(csec,color='#666666',linestyle=(0,(4,3)),linewidth=.9)
        ax.text(min(csec+4,650),8.42,f'$C_{{max}}$ = {csec:.1f} s',fontsize=10,va='top')
        ax.text(.99,.04,f'恢复资格数：{recovery}',transform=ax.transAxes,ha='right',va='bottom',fontsize=9)
        ax.set_title(title,fontsize=13,pad=8,loc='left'); ax.set_yticks(range(8,0,-1)); ax.set_yticklabels([f'M{i}' for i in range(1,9)],fontsize=10); ax.set_ylim(.3,8.7); ax.grid(axis='x',color='#E2E2E2',linewidth=.55); ax.set_axisbelow(True)
    axes[1].set_xlabel('加工时间 / s',fontsize=11); axes[0].set_ylabel('机器编号',fontsize=11); axes[1].set_ylabel('机器编号',fontsize=11)
    axes[1].set_xlim(0,700); axes[1].set_xticks(range(0,701,100)); axes[1].tick_params(axis='x',labelsize=10)
    handles=[Patch(facecolor=COLORS[f'J{i}'],edgecolor='#404040',label=f'J{i}') for i in range(1,6)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=5,frameon=False,fontsize=11,prop={'family':'Times New Roman'})
    fig.suptitle('Z1调度方案前后对比',fontsize=16,y=.985); fig.tight_layout(rect=(0,.06,1,.96)); fig.savefig(png,dpi=300,bbox_inches='tight'); fig.savefig(svg,format='svg',bbox_inches='tight'); plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True); inst=load_instance(CASE).instance
    init=solution_from_dict(json.loads(INIT.read_text(encoding='utf-8'))['solution'])
    rows0=[json.loads(x) for x in RUNS.read_text(encoding='utf-8').splitlines()]; rec=next(r for r in rows0 if r['scenario']=='Z1' and r['seed']==101 and r['mode']=='b2' and r['budget']==1 and r['seconds']==180)
    opt=solution_from_dict(rec['final_solution']); issues0=validate_recovery_solution(inst,init); issues1=validate_recovery_solution(inst,opt); m0=recompute_recovery_metrics(inst,init); m1=recompute_recovery_metrics(inst,opt)
    if issues0 or issues1: raise RuntimeError(f'validation failed initial={issues0} optimized={issues1}')
    allrows=operations(inst,init,'Initial')+operations(inst,opt,'KG-ALNS')
    with (OUT/'Z1_gantt_operation_data.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['solution_type','job_id','route_id','operation_id','machine_id','start_ms','duration_ms','end_ms','category']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:r[k] for k in fields} for r in allrows)
    draw([r for r in allrows if r['solution_type']=='Initial'],m0[0],m0[1],'Z1 初始调度（Deterministic-ECT-Initial）',OUT/'Z1_Initial_Gantt.png',OUT/'Z1_Initial_Gantt.svg')
    draw([r for r in allrows if r['solution_type']=='KG-ALNS'],m1[0],m1[1],'Z1 KG-ALNS B2 优化调度',OUT/'Z1_KGALNS_Gantt.png',OUT/'Z1_KGALNS_Gantt.svg')
    draw_combined([r for r in allrows if r['solution_type']=='Initial'],[r for r in allrows if r['solution_type']=='KG-ALNS'],m0,m1,OUT/'Z1_Initial_vs_KGALNS_Gantt.png',OUT/'Z1_Initial_vs_KGALNS_Gantt.svg')
    txt=f'''# Z1甘特图验证\n\n- 实例文件：`{CASE}`\n- 实例哈希：`{instance_hash(inst)}`\n- 初始解：Z1_initial_solution.json；独立验证通过；工序数：{len([r for r in allrows if r['solution_type']=='Initial'])}；Cmax：{m0[0]/1000:.1f}s；恢复资格数：{m0[1]}。\n- 优化解：formal_b2_B1.jsonl 中 scenario=Z1、seed=101、mode=b2、budget=1、seconds=180；独立验证通过；工序数：{len([r for r in allrows if r['solution_type']=='KG-ALNS'])}；Cmax：{m1[0]/1000:.1f}s；恢复资格数：{m1[1]}。\n- 优化记录原始状态：`{rec['status']}`，记录字段 `validation_ok={rec['validation_ok']}`。\n- 两图统一横轴0—700s、机器M1—M8、工件配色和矢量绘图规则；CSV与图片使用同一展开数据。\n'''
    (OUT/'Z1_gantt_validation.md').write_text(txt,encoding='utf-8')
    print(json.dumps({'instance_hash':instance_hash(inst),'initial':m0,'optimized':m1,'initial_ops':len([r for r in allrows if r['solution_type']=='Initial']),'optimized_ops':len([r for r in allrows if r['solution_type']=='KG-ALNS'])},ensure_ascii=False,default=str))
if __name__=='__main__': main()
