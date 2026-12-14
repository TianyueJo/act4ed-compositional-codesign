"""Companion figures from final stored WP10 results; no new statistical analysis."""
from pathlib import Path
import csv
import hashlib
import json

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
BASE=ROOT/'outputs/wp10_speed_dial_20261207_v1'
OUT=BASE/'figures_complete_20261207_v1'
RESULT_SHA='2f08d5f02ce9e445fac3e6b6a20cbeb08efbbb7bde2b551bfc8c5f060647d763'
J0='open_original__scale1.0|pick_original__scale1.0'
J1='open_original__scale1.0|pick_original__scale0.8'
ALIASES={J0:'J0',J1:'J1'}
COLORS={'J0':'#3566A3','J1':'#C47A29'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())

def csv_new(name,rows):
    with(OUT/name).open('x',newline='')as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v)if isinstance(v,(dict,list))else v for k,v in row.items()})

def save(fig,name,plt):
    for ext in('png','pdf'):fig.savefig(OUT/f'{name}.{ext}',dpi=190,facecolor='white')
    plt.close(fig)

def main():
    assert sha(BASE/'RESULTS.json')==RESULT_SHA
    r,f,graph=read(BASE/'RESULTS.json'),read(BASE/'FROZEN_CHOICES.json'),read(BASE/'P3_GRAPH.json')
    assert read(BASE/'STATE.json')['phase']=='COMPLETE_SCORED'
    assert not r['VAL_rerouting'] and not r['old_scores_merged']
    inputs=[BASE/x for x in('RESULTS.json','FROZEN_CHOICES.json','P3_GRAPH.json','PLAN_P4.json','ACTUAL_COSTS.json')]
    old_manifest_paths=[BASE/'reports/REPORT_MANIFEST.json',BASE/'P2_reports/REPORT_MANIFEST.json']
    old_pins={str(p):sha(p)for p in inputs+old_manifest_paths}
    for path in old_manifest_paths:
        for name,digest in read(path)['files'].items():assert sha(path.parent/name)==digest
    assert not OUT.exists(),'Exclusive companion output already exists'
    OUT.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import StrMethodFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,'axes.labelsize':11,
        'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})

    # F2: use only the stored, already computed front coordinates and witnesses.
    fig,axes=plt.subplots(1,3,figsize=(14,5.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.73,bottom=.24,wspace=.17)
    fig.suptitle('Fresh VAL: empirical minimal budgets',x=.08,ha='left',y=.98,fontsize=19,fontweight='bold')
    fig.text(.08,.91,'Measured P5 subset only (2 frozen combinations × 64 new configurations); TRAIN-defined plotting grid',fontsize=11,color='#555')
    fig.legend([Line2D([],[],marker='o',color=COLORS[x],ls='',ms=8)for x in('J0','J1')],
        ['J0: Open ×1.0 → Pick ×1.0','J1: Open ×1.0 → Pick ×0.8'],loc='upper left',bbox_to_anchor=(.075,.87),ncol=2,frameon=False)
    point_rows=[]
    for axis,p in zip(axes,('0.5','0.75','0.9')):
        front=r['VAL_measured_subset_fronts'][p]
        assert all(pt['D']in f['grid']['D']and pt['C']in f['grid']['C']for pt in front)
        axis.plot([pt['D']for pt in front],[pt['C']for pt in front],color='#9AA4AF',ls=':',lw=1.1,zorder=1)
        for pt in front:
            assert len(pt['witnesses'])==1
            alias=ALIASES[pt['witnesses'][0]]
            axis.scatter(pt['D'],pt['C'],s=80,color=COLORS[alias],zorder=3)
            axis.annotate(alias,(pt['D'],pt['C']),xytext=(7,8),textcoords='offset points',color=COLORS[alias],fontsize=11,fontweight='bold')
            point_rows.append(dict(p=p,D=pt['D'],C=pt['C'],witness=pt['witnesses'][0],alias=alias))
        axis.set(title=f'Required empirical success p ≥ {p}',xlabel='Time budget D [control steps]',xlim=(95,171),ylim=(5600,10100))
        axis.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'));axis.grid(alpha=.20)
    axes[0].set_ylabel('Contact budget C [native force-sum]')
    fig.text(.08,.13,'Colors identify the actual stored threshold witness. Dotted segments guide the eye; only stored grid-front points are shown.',fontsize=10,color='#555')
    fig.text(.08,.075,'A different empirical witness does not establish the bidirectional switch hypothesis or a population reliability certificate.',fontsize=10,color='#555')
    fig.text(.08,.025,'All failures remain in the denominator. This is not the front of all 8 retained combinations; only the 2 measured P5 subjects are included.',fontsize=9.6,color='#555')
    save(fig,'F2_VAL_fronts_by_choice',plt);csv_new('F2_STORED_FRONT_POINTS.csv',point_rows)

    # F3: all stored tests. A one-sided lower bound is not a two-sided CI.
    primary=r['primary'];assert len(primary)==16
    reject=sum(x['Holm_reject']for x in primary);supported=r['supported_switch_pairs']
    fig=plt.figure(figsize=(14,10));gs=fig.add_gridspec(1,2,width_ratios=[3.6,1.5],wspace=.10)
    ax=fig.add_subplot(gs[0,0]);pt=fig.add_subplot(gs[0,1],sharey=ax)
    fig.subplots_adjust(left=.235,right=.98,top=.80,bottom=.15)
    fig.suptitle(f'Switch test: {len(supported)}/8 bidirectional pairs supported',x=.065,ha='left',y=.98,fontsize=19,fontweight='bold')
    fig.text(.065,.925,f'All 16 stored directions; {reject}/16 reject after Holm. A switch requires both directions positive and rejected.',fontsize=11,color='#555')
    legend=[Line2D([],[],color='#3566A3',marker='o',lw=2,label='Scene one-sided95% basic lower → estimate'),
        Line2D([],[],color='#9AA4AF',lw=4,label='Four-batch95% sensitivity interval (separate)')]
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.06,.90),ncol=1,frameon=False,fontsize=10)
    labels=[]
    for i,row in enumerate(primary):
        y=len(primary)-1-i;effect=100*row['difference'];lower=100*row['one_sided_basic_lower95'];lo,hi=[100*x for x in row['four_batch_sensitivity95']]
        col='#167D6A'if row['Holm_reject']else'#657386'
        ax.plot([lo,hi],[y-.17,y-.17],color='#B9C1C9',lw=5,alpha=.9,zorder=1)
        ax.plot([lower,effect],[y,y],color=col,lw=2.2,zorder=2)
        ax.scatter([lower],[y],color=col,marker='|',s=65,zorder=3);ax.scatter([effect],[y],color=col,s=40,zorder=3)
        q=row['query'];c='∞'if q['C']is None else f"{q['C']:,.0f}"
        labels.append(f"{row['pair_id'].replace('SWITCH','SW')}/{row['direction']}  {ALIASES[row['selected']]} − {ALIASES[row['comparison']]}\nD={q['D']:.0f}, C={c}")
        ptext=f"{row['Holm_adjusted_p']:.4f}"if row['Holm_adjusted_p']<.1 else f"{row['Holm_adjusted_p']:.3f}"
        pt.text(.04,y,ptext,va='center',fontsize=10,color=col,fontweight='bold'if row['Holm_reject']else'normal')
        pt.text(.56,y,'REJECT'if row['Holm_reject']else'not rejected',va='center',fontsize=9,color=col)
        if i%2==1:ax.axhline(y-.5,color='#DDE2E7',lw=.7);pt.axhline(y-.5,color='#DDE2E7',lw=.7)
    ax.set_yticks(range(len(primary)),list(reversed(labels)),fontsize=9)
    ax.set(xlim=(-12,37),ylim=(-.6,len(primary)-.3),xlabel='Selected − comparison joint success [percentage points]')
    ax.axvline(0,color='#333',ls='--',lw=1);ax.grid(axis='x',alpha=.2)
    pt.set(xlim=(0,1),title='Holm-adjusted p / decision');pt.axis('off')
    fig.text(.065,.085,'J0 = Open ×1.0 → Pick ×1.0; J1 = Open ×1.0 → Pick ×0.8. Directions sharing the same reverse test remain shown.',fontsize=10,color='#555')
    fig.text(.065,.045,'Pointwise one-sided lower bounds are not simultaneous Holm confidence intervals. Finite-scene bootstrap is approximate; no power guarantee.',fontsize=9.7,color='#555')
    save(fig,'F3_all_switch_directions',plt);csv_new('F3_STORED_SWITCH_DIRECTIONS.csv',primary)

    # F4: saved secondary route contrasts, not new estimates or intervals.
    contrast=r['adaptive_dual_vs_fixed_secondary'];assert len(contrast)==8
    assert set(f['baselines'].values())=={J0}, 'Baseline-alias explanatory text must match stored choices'
    fig,ax=plt.subplots(figsize=(12.5,7.0));fig.subplots_adjust(left=.26,right=.97,top=.75,bottom=.25)
    fig.suptitle('Adaptive versus fixed: secondary route contrasts',x=.065,ha='left',y=.97,fontsize=18,fontweight='bold')
    fig.text(.065,.90,'Equal weight over all 9 resource queries under the dual-max objective; stored scene95% intervals',fontsize=11,color='#555')
    ys=[]
    for i,row in enumerate(contrast):
        y=len(contrast)-1-i;d=100*row['difference'];lo,hi=[100*x for x in row['scene_difference95']]
        blo,bhi=[100*x for x in row['four_batch_sensitivity95']];col='#167D6A'if row['model']=='K1'else'#C47A29'
        ax.plot([lo,hi],[y,y],color=col,lw=2.2);ax.scatter(d,y,s=55,color=col,zorder=3)
        ax.plot([blo,bhi],[y-.18,y-.18],color='#B9C1C9',lw=5)
        ys.append(row['model']+' − '+row['baseline'].replace('_',' '))
        ax.text(1.50,y,f"{d:+.2f} pp",va='center',ha='right',fontsize=10,color=col)
    ax.set_yticks(range(8),list(reversed(ys)),fontsize=11);ax.set(xlim=(-.95,1.65),ylim=(-.6,7.6),xlabel='Adaptive route − fixed baseline joint success [percentage points]')
    ax.axvline(0,color='#333',ls='--',lw=1);ax.axhline(3.5,color='#DDE2E7',lw=1);ax.grid(axis='x',alpha=.2)
    fig.text(.065,.16,'All four fixed baseline rules selected J0. Repeated contrast rows are not independent baseline experiments.',fontsize=10,color='#555')
    fig.text(.065,.11,'Gray segments: separate four-batch sensitivity intervals. M0 and J0 route identically, giving exact stored zero contrasts.',fontsize=10,color='#555')
    fig.text(.065,.06,'No positive scene interval excludes zero. No noninferiority/equivalence test was established; this is a secondary descriptive comparison.',fontsize=9.8,color='#555')
    save(fig,'F4_adaptive_vs_fixed',plt);csv_new('F4_STORED_ADAPTIVE_CONTRASTS.csv',contrast)

    # F5: coverage diagram and explicit not-applicable status; no fake MAE point.
    pred=r['unmeasured_component_prediction'];assert pred['status']=='NO_TRAIN_UNMEASURED_P5_SUBJECTS'and pred['MAE']is None
    opens=f['original_components']['modules']['open']['candidate_ids'];picks=f['original_components']['modules']['pick']['candidate_ids']
    measured=set(f['measured_combinations']);val=set(f['validation_combinations'])
    assert len(opens)==2 and len(picks)==4 and len(measured)==8 and len(val)==2 and val<=measured
    assert {e['combination_id']for e in graph['edges']}==measured
    matrix=np.array([[2 if a+'|'+b in val else 1 if a+'|'+b in measured else 0 for a in opens]for b in picks])
    from matplotlib.colors import ListedColormap,BoundaryNorm
    fig=plt.figure(figsize=(13,6.3));gs=fig.add_gridspec(1,2,width_ratios=[1.2,1.5],wspace=.25)
    ax=fig.add_subplot(gs[0,0]);txt=fig.add_subplot(gs[0,1]);txt.axis('off')
    fig.subplots_adjust(left=.15,right=.97,top=.77,bottom=.18)
    fig.suptitle('Component prediction: unmeasured-pair test not applicable',x=.065,ha='left',y=.97,fontsize=18,fontweight='bold')
    fig.text(.065,.90,'The retained 2 × 4 catalogue was fully covered by P3; no P5 combination was absent from TRAIN.',fontsize=11,color='#555')
    cmap=ListedColormap(['#FFFFFF','#E2E7EB','#79B7AF']);ax.imshow(matrix,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),aspect='auto')
    ax.set_xticks(range(2),['Open ×1.0','Open ×0.6']);ax.set_yticks(range(4),['Pick ×1.0','Pick ×0.6','Pick ×0.8','Pick smooth0.5'])
    for i in range(4):
        for j in range(2):ax.text(j,i,'TRAIN\n+ fresh VAL'if matrix[i,j]==2 else'TRAIN',ha='center',va='center',fontsize=11,color='#224C49'if matrix[i,j]==2 else'#555')
    ax.set_title('Physical exposure by combination',pad=15);ax.set_xticks(np.arange(-.5,2,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True);ax.grid(which='minor',color='white',lw=3);ax.tick_params(which='both',length=0)
    txt.text(0,.86,'NOT APPLICABLE',fontsize=22,fontweight='bold',color='#687482')
    txt.text(0,.69,'TRAIN combinations: 8 / 8\nFresh VAL combinations: 2\nTRAIN-unmeasured VAL subjects: 0\nUnmeasured-pair MAE: null (not zero)',fontsize=13,linespacing=1.7,va='top')
    txt.text(0,.22,'Fresh configurations still test the frozen routes.\nThey do not test generalization to an\nunmeasured component pairing.',fontsize=11,color='#555',va='top',linespacing=1.5)
    fig.text(.065,.075,'The predeclared degree-two rectangular graph covered every pair in this 2 × 4 library; do not fabricate an MAE or generalization benefit.',fontsize=9.8,color='#555')
    save(fig,'F5_component_prediction_coverage',plt)

    guide='''# Speed-dial 完整结果图指南

本目录只把已存结果重新画图，没有新仿真、推理、拟合、选择、查询或bootstrap。原报告、结果与manifest不覆盖。

- **F1 组件取舍**：使用已有 `../P2_readable_figures_20261207_v2/P2_open_readable.*` 与 `P2_pick_readable.*`。A–E与表格对应，失败包含在全部64回合分母；保留、Original与三维原生前沿均直接复制既有结果。
- **F2_VAL_fronts_by_choice**：p=0.5/0.75/0.9下，实际已测P5两组合子库的经验最小预算点。J0为Open×1/Pick×1，J1为Open×1/Pick×0.8；颜色是实际保存的达标witness。只展示TRAIN预先固定网格上的存储点，不是所有8组合的前沿，不是总体可靠性认证。
- **F3_all_switch_directions**：完整16个方向、逐点单侧95%基本下界到点估计、独立标识的4批次敏感性区间与Holm调整p。3个方向拒绝，但0/8预算切换对同时满足两方向检验；不能只挑正向显著结果。单侧下界不是双侧或同时Holm置信区间。
- **F4_adaptive_vs_fixed**：存储的8行次级对照。K1平均增益约0.35个百分点，但场景区间跨零；四种固定规则实际均选J0，不是四个独立基线实验。M0逐查询与J0一致，因此保存的差值和区间为零；这不构成不劣/等价证明。
- **F5_component_prediction_coverage**：明确不适用。2个Open×4个Pick共8组合均在P3测过；P5选中的两组合也都已见过。新64初态仍可测试冻结路由，但不能检验未测组合预测。原结果MAE=null，不能画成零误差或宣称组合外推收益。

所有时间轴单位为控制步，接触轴为native force-sum（不是能耗）。64初态来自约21场景与4过程批次，有限场景bootstrap为近似，不提供固定检测能力保证。所有区间/检验均直接复制RESULTS，不重新计算。
'''
    (OUT/'README_ZH.md').write_text(guide)
    for path,digest in old_pins.items():assert sha(path)==digest
    for path in old_manifest_paths:
        for name,digest in read(path)['files'].items():assert sha(path.parent/name)==digest
    record=dict(protocol='wp10-stored-results-companion-figures-v1',source_sha256=sha(__file__),inputs=old_pins,
        aliases=ALIASES,files={p.name:sha(p)for p in OUT.iterdir()},old_reports_and_results_unchanged=True,
        new_Env=0,new_inference=0,new_bootstrap=0,new_selection=0,new_queries=0,
        F5_status=pred['status'],F5_MAE=None)
    (OUT/'PROVENANCE.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status='COMPLETE',output=str(OUT),provenance_sha256=sha(OUT/'PROVENANCE.json'))))

if __name__=='__main__':main()
