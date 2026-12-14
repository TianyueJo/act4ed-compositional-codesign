"""Plot the two completed, frozen NEWVAL score reports; no fitting or selection."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT=ROOT/'outputs/wp5_newval_prediction_scores_20261207_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
data={s:json.loads((OUT/f'seed{s}/RESULTS.json').read_text()) for s in (7000,7001)}
models=['M0','M1','M2','M3'];colors=['#60758b','#008f83','#dc9713','#8b65ad']
fig=plt.figure(figsize=(12,8));grid=fig.add_gridspec(2,2,height_ratios=[1.2,1])
fig.suptitle('Frozen component forecasts on new validation tasks',fontsize=17,fontweight='bold',y=.98)
for col,seed in enumerate((7000,7001)):
    ax=fig.add_subplot(grid[0,col]);r=data[seed]
    point=np.array([r['metrics'][m]['mae'] for m in models])*100
    interval=np.array([r['bootstrap']['scene']['model_metric_percentile95'][m]['mae'] for m in models])*100
    ax.bar(models,point,color=colors,width=.65)
    ax.errorbar(range(4),point,yerr=np.array([point-interval[:,0],interval[:,1]-point]),fmt='none',color='#172b48',capsize=4,lw=1.3)
    for x,y in enumerate(point):ax.text(x,y+.45,f'{y:.2f}',ha='center',fontsize=10,fontweight='bold')
    ax.set_ylim(0,20);ax.set_ylabel('Probability MAE (percentage points)')
    ax.set_title(f'Seed {seed}: {len(r["coverage"]["common_candidates"])} common candidates',fontsize=13)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
ax=fig.add_subplot(grid[1,:]);labels=[];positions=[]
for row,(seed,left,right) in enumerate(((7000,'M0','M1'),(7001,'M0','M1'),(7000,'M1','M3'),(7001,'M1','M3'))):
    d=next(v for v in data[seed]['bootstrap']['scene']['paired_deltas'] if (v['left'],v['right'],v['metric'])==(left,right,'mae'))
    point=d['observed_delta']*100;lo,hi=np.array(d['percentile95'])*100
    ax.plot([lo,hi],[row,row],color=colors[1 if seed==7000 else 3],lw=2)
    ax.plot(point,row,'o' if seed==7000 else 's',color=colors[1 if seed==7000 else 3],ms=6)
    labels.append(f'{seed}: {left} minus {right}');positions.append(row)
ax.axvline(0,color='#60758b',ls='--',lw=1);ax.set_yticks(positions,labels);ax.invert_yaxis();ax.set_xlim(-13,13)
ax.set_xlabel('Paired MAE difference (percentage points); positive favors the model on the right')
ax.set_title('All four paired contrast intervals include zero',fontsize=13);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.18)
fig.text(.5,.058,'M0 native independent joint law | M1 chain pooled | M2 prefix resources | M3 resources + handoff features',ha='center',fontsize=10)
fig.text(.5,.028,'9 distinct budgets; 64 new initializations / candidate across 21 scenes. Intervals: fixed-forecast scene-cluster bootstrap; TRAIN fit uncertainty excluded.',ha='center',fontsize=9)
fig.subplots_adjust(top=.88,bottom=.15,hspace=.55,wspace=.22,left=.13,right=.98)
for ext in ('png','pdf'):fig.savefig(OUT/f'NEWVAL_COMPARISON.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
lines=['# 新预算独立验证：组件预测没有稳定的模型排序','',
 '两个seed的新64初态验证均已完成。选择、预算和四模型预测均在新验证任务创建前冻结；未根据结果重新拟合、挑模型或改路由。','',
 '|Seed|实际共测候选|M0 MAE|M1 MAE|M2 MAE|M3 MAE|','|---|---:|---:|---:|---:|---:|']
for seed,r in data.items():lines.append(f'|{seed}|{len(r["coverage"]["common_candidates"])}|'+ '|'.join(f'{r["metrics"][m]["mae"]:.5f}'for m in models)+'|')
lines += ['', 'seed7000的点估计以链内混合M1更准，seed7001则以原生独立M0更准。两seed的M0−M1、M1−M3配对MAE差异区间均跨零，不能宣称任何一个模型稳定更好，也不能据不显著声称等价。八维接口没有稳定的额外收益。','',
 '这不推翻“平均组件摘要一般不足以确定真实组合”的精确反例；反例讨论一般可识别性，当前实测讨论特定预算、候选和估计器的预测表现。它同样不支持为了这个任务直接采用更复杂接口模型。','',
 '每seed只验证冻结选择与固定基线的并集（6或5组合），不代表全16组合的新验证。主指标是9个不同预算下的概率MAE，不将两个概率门槛的重复标签双重计权。64初态跨21布局，区间只含固定预测时的VAL抽样不确定性，不含TRAIN拟合、定义查询和选择候选的不确定性。','',
 '实际新增控制步：7000为57,040，7001为51,168，合计108,208；初始化物理lane-step另计1,536和1,280。两种计数不相加。全部失败保留分母，逐原始回合重算的所有MAE/MSE与冻结评分精确一致。','',
 f'![新独立验证的模型误差与配对差值]({OUT}/NEWVAL_COMPARISON.png)','',
 f'详细报告：[seed7000]({OUT}/seed7000/REPORT_ZH.md)、[seed7001]({OUT}/seed7001/REPORT_ZH.md)。']
(OUT/'TWO_SEED_RESULTS_ZH.md').write_text('\n'.join(lines)+'\n')
summary={'source_sha256':sha(Path(__file__)),'input_sha256':{f'seed{s}/RESULTS.json':sha(OUT/f'seed{s}/RESULTS.json')for s in data},
         'outputs_sha256':{n:sha(OUT/n)for n in ('NEWVAL_COMPARISON.png','NEWVAL_COMPARISON.pdf','TWO_SEED_RESULTS_ZH.md')},'new_Env':0,'fits_or_selections_changed':False}
with (OUT/'SUMMARY_MANIFEST.json').open('x') as f:json.dump(summary,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({'manifest_sha256':sha(OUT/'SUMMARY_MANIFEST.json'),'new_Env':0}))
