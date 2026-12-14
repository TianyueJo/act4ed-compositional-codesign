"""Descriptive interpretation of already closed WP10A results. Zero Env/CI."""
from pathlib import Path
import json,hashlib
import numpy as np

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
BASE=ROOT/'outputs/wp10a_pooled_catalogue_20261207_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(name):return json.loads((BASE/name).read_text())
def exclusive(p,text):
 with Path(p).open('x')as handle:handle.write(text)

state=read('STATE.json');status=read('REPORT_STATUS.json');result=read('RESULTS.json');frozen=read('FROZEN_CHOICES.json');observed=read('OBSERVED_ARRAY.json');cost=read('ACTUAL_COSTS.json')
assert state['phase']=='COMPLETE_SCORED'and status['phase']=='COMPLETE_WITH_REPORTS'
assert status['results_sha256']==sha(BASE/'RESULTS.json')=='144ccf42fd5b2cc08458aac6f1b93a0087acfa8bba1a3b3faea23c0a82bb4c6d'
assert sha(BASE/'FROZEN_CHOICES.json')=='1321bb1b4bc696b8aa7be52c1c287edf56bd2eeb570390d6d9694ff7c6dd3b4e'
assert sha(BASE/'OBSERVED_ARRAY.json')=='27831077c0275c7618b5a1e8819c06a1b1b8592b5c77f408707bbb2b56776b68'
assert frozen['mapping']['open']['O6']=='open_fast_s7001'and frozen['mapping']['pick']['P3']=='pick_fast_s7000'
assert frozen['mapping']['open']['O4']=='open_gentle_s7000'and frozen['mapping']['pick']['P7']=='pick_gentle_s7001'
array=np.asarray(observed['array'],float);cids=observed['cids'];queries=frozen['queries']
assert array.shape==(7,64,3)and cids==result['candidate_ids']and set(cids)==set(frozen['validation_candidates'])
counts=np.asarray([[int(((a[:,0]==1)&(a[:,1]<=q['D'])&(a[:,2]<=q['C'])).sum())for q in queries]for a in array])
assert {c:int(array[i,:,0].sum())for i,c in enumerate(cids)}==result['native_success_counts']
for row in result['query_scores']:
 if row['status']=='SCORED':
  qi=next(j for j,q in enumerate(queries)if q['resource_id']==row['query']['resource_id'])
  assert row['hits']==counts[cids.index(row['candidate']),qi]
metrics={c:dict(successes=int(array[i,:,0].sum()),mean_T=float(array[i,:,1].mean()),mean_C=float(array[i,:,2].mean()),median_T=float(np.median(array[i,:,1])),median_C=float(np.median(array[i,:,2])))for i,c in enumerate(cids)}
winners=[dict(resource_id=q['resource_id'],D=q['D'],C=q['C'],max_hits=int(counts[:,j].max()),candidates=[cids[i]for i in np.flatnonzero(counts[:,j]==counts[:,j].max())])for j,q in enumerate(queries)]
assert not set.intersection(*(set(w['candidates'])for w in winners))
human={'O1/P1':'Original → Original','O2/P6':'Continue(7000) → Fast(7001)','O4/P7':'Gentle(7000) → Gentle(7001)',
       'O6/P1':'Fast(7001) → Original','O6/P3':'Fast(7001) → Fast(7000)','O6/P5':'Fast(7001) → Continue(7001)','O6/P7':'Fast(7001) → Gentle(7001)'}

# Same frozen20×20 grid. This computes empirical counts/fronts only, no new
# query selection, no re-fitting and no uncertainty or alpha calculations.
D=np.asarray(frozen['grid']['D']);C=np.asarray(frozen['grid']['C']);grid_events=(array[:,:,0,None,None]==1)&(array[:,:,1,None,None]<=D[None,None,:,None])&(array[:,:,2,None,None]<=C[None,None,None,:])
surface=grid_events.mean(axis=1)
def front_mask(feasible):
 n=feasible.shape[-1];first=np.where(feasible.any(axis=-1),feasible.argmax(axis=-1),n)
 prior=np.minimum.accumulate(np.r_[n,first[:-1]])
 return(np.arange(n)==first[:,None])&(first<prior)[:,None]
fronts={};original=cids.index('O1/P1');palette={c:__import__('matplotlib').colormaps['tab10'](i)for i,c in enumerate(cids)}
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(14.5,4.8));seen={}
for ax,p in zip(axes,(.5,.75,.9)):
 mask=front_mask(surface.max(axis=0)>=p);pts=[]
 for i,j in zip(*np.where(mask)):
  top=surface[:,i,j].max();ties=[cids[k]for k in np.flatnonzero(np.isclose(surface[:,i,j],top,rtol=0,atol=1e-12))]
  cid=min(ties);pts.append(dict(D=float(D[i]),C=float(C[j]),max_hits=int(round(top*64)),argmax_ties=ties,canonical_witness=cid))
  seen[cid]=ax.scatter(D[i],C[j],s=28,color=palette[cid],zorder=5)
 fronts[str(p)]=pts
 ax.plot([r['D']for r in pts],[r['C']for r in pts],color='#222',lw=1.7,label='Observed7 (post hoc)'if pts else'Observed7 empty')
 m=front_mask(surface[original]>=p);ix,jx=np.where(m)
 ax.plot(D[ix],C[jx],':',marker='d',markersize=4,color='#a12a77',lw=2,label='Observed Original'if len(ix)else'Original empty')
 for model,color in(('K1','#007f75'),('M0','#c17a00')):
  pf=frozen['predicted_fronts'][model][str(p)]
  ax.plot([r['D']for r in pf],[r['C']for r in pf],'--',color=color,lw=1.3,label=model+' forecast49')
 if not pts:ax.text(.5,.14,'Observed7 front empty on frozen grid',ha='center',transform=ax.transAxes,fontsize=8)
 ax.set(title=f'Empirical threshold p={p}',xlabel='Total execution T (control steps)',ylabel='Robot contact force-sum',xlim=(D[0]-3,D[-1]+3));ax.grid(alpha=.2);ax.legend(fontsize=7)
if seen:fig.legend([seen[c]for c in sorted(seen)],sorted(seen),loc='lower center',ncol=len(seen),fontsize=8)
fig.suptitle('Same frozen grid; observed7 tested subset vs pre-frozen49-candidate model envelopes',fontsize=11)
fig.tight_layout(rect=(0,.08,1,.95))
for ext in('png','pdf'):
 path=BASE/('INTERPRETATION_FROZEN_GRID.'+ext);assert not path.exists();fig.savefig(path,dpi=180,bbox_inches='tight')
plt.close(fig)

lines=['# WP10A独立验证：观察到预算取舍，但K1预测优势未获支持','',
 '这批结果出现了清楚的**描述性预算依赖**：在7个实测组合中，紧时间预算偏向 `O6/P3`，较宽时间、较紧接触预算偏向 `O4/P7`。然而，这个事后现象**没有证明K1模型比M0更准确，也没有证明冻结求解器找到49组合的全局最优**。主预测比较中，K1的点估计反而更差；不确定区间跨0。','',
 '## 实际做了什么','',
 '先用原TRAIN数据合并每模块7个固定实现，形成49个可组合项；再冻结模型、预算与验证组合，最后测量7个组合×64条新初始化，共448回合。两模块策略来自Original及两个微调随机种子的Continue/Fast/Gentle；标签只表示训练分支，不保证实际更快或更温和。',
 '共同64初态来自熟悉的21个场景家族，不是新场景OOD，也不是64个独立场景；配对指初始化/场景元数据对应，不是逐位相同物理轨迹。结果只涉及Open→Pick局部任务，不是完整SetTable。','',
 '## 未加本页预算筛选的任务成功与资源','',
 '以下成功是固定原生物理目标成功；T/C统计包含全部64回合及失败。C是累计机器人接触force-sum，不是能耗。','',
 '| 组合 | Open → Pick | 成功数/64 | 全回合mean T | 全回合mean C |','|---|---|---:|---:|---:|']
for c in cids:
 m=metrics[c];lines.append(f"| {c} | {human[c]} | {m['successes']}/64 | {m['mean_T']:.2f} | {m['mean_C']:.2f} |")
lines+=['',
 '例如，`O4/P7`（Open Gentle7000→Pick Gentle7001）比 `O6/P3`（Open Fast7001→Pick Fast7000）的全回合均值更慢，但接触更少、原生目标成功数更高。这是实测分布的描述，不是训练标签的因果解释；均值本身也不能代替联合预算约束。','',
 '## 九个预先固定预算的完整成功计数','',
 '每格为同一条轨迹同时满足 **native success ∧ T≤D ∧ C≤Cmax** 的次数，分母恒为64；失败不删去。预算C保留实际冻结浮点值，表头为简写。','',
 '| 预算 | D | Cmax（显示到小数点后2位） | 7组合中最高计数 | 所有并列winner |','|---|---:|---:|---:|---|']
for w in winners:lines.append(f"| {w['resource_id']} | {w['D']:.0f} | {w['C']:.2f} | {w['max_hits']}/64 | {', '.join(w['candidates'])} |")
lines+=['','| 组合 | '+' | '.join(q['resource_id']for q in queries)+' |','|---|'+'---:|'*9]
for i,c in enumerate(cids):lines.append('| '+c+' | '+' | '.join(f'{int(v)}/64'for v in counts[i])+' |')
lines+=['',
 '没有一个实测组合覆盖全部九格的事后argmax。`O6/P3`在九格的计数都高于Original；但它是预先保留的未测跨seed探测项，**冻结K1路由没有在这些预算选择它**。不能把看到验证结果后的winner回填成求解器已成功选配。','',
 '一个直观交叉例子是在固定Cmax=6040.713852596283时：','',
 '| 时间预算D | O6/P3：Fast7001 → Fast7000 | O4/P7：Gentle7000 → Gentle7001 | Original |','|---|---:|---:|---:|',
 '| 93 | 18/64 | 11/64 | 12/64 |',
 '| 106 | 29/64 | 37/64 | 23/64 |','',
 '这说明在**这7个实测实现、这64初态**上，同一个固定组合不能同时取得所有预算的经验最高值。交叉组合及例子是在新VAL揭示后描述的，没有新增显著性检验、多重性修正或“已确认预算切换”主张；也没有测试其余42个组合。','',
 '## 事先固定的主要问题：K1是否比M0更能预测未测组合？','',
 'K1将实际Open成功交接后的Pick经验核池化；M0使用原生独立组件核。三项跨seed组合都具有共同预测覆盖，按九个不同资源预算计算MAE。下列区间直接引用既有B2000场景簇bootstrap，没有重算或换统计方案。','',
 '| 未测跨seed组合 | K1 MAE | M0 MAE | K1−M0 | 条件场景簇95%区间 |','|---|---:|---:|---:|---|']
for r in result['crossseed_prediction']:
 lo,hi=r['conditional_scene95'];lines.append(f"| {r['cid']} | {r['MAE']['K1']:.4f} | {r['MAE']['M0']:.4f} | {r['K1_minus_M0_MAE']:+.4f} | [{lo:.4f}, {hi:.4f}] |")
contrast=result['primary_pooled_MAE_contrast'];lo,hi=contrast['conditional_scene95']
lines+=[
 '',f"三实现的描述性平均差为 **{contrast['difference']:+.4f}**，95%区间 **[{lo:.4f}, {hi:.4f}]**。三项点估计均是M0误差更低，主结果不支持K1预测优于M0；区间跨0，也不能称M0显著胜出。较低相对MAE不等于绝对准确，区间仅条件于固定TRAIN核，未包含核重新估计或新RL训练种子的不确定性。",'',
 '## 冻结路由的结果边界','',
 '54个固定标签中，21个有实测、29个弃权、4个未实测。K1和M0各有2条dual资源查询路由未测，完整九预算的自适应均值都保持未定义；没有用剩余可用查询平均来宣称总体优越。弃权保持null，不是失败0；未测保持unscorable，也不是0。',
 'K1预估可行的6个非弃权功能标签中，只有B6(p=.5)和B9(p=.5)的实测点频率达到原门槛；B9(p=.75)只有43/64，未达到.75。M0仅B9(p=.5)非弃权，实测40/64；这些不同弃权覆盖不能直接做available-only胜率比较。经验频率达到p也不等于带95%置信的可靠性认证。','',
 '## 同一冻结网格上的经验前沿','',
 '![冻结网格：7实测子库与49候选模型前沿](INTERPRETATION_FROZEN_GRID.png)','',
 '实线与有色点：7个实测组合的**事后经验子库**前沿；粉色点线：Original实测前沿；两条虚线：原先冻结的K1/M0 **49候选模型**前沿。网格完全沿用冻结的20×20 D/C，不重新挑查询；p=.5/.75/.9沿用旧定义。不同覆盖范围的线仅作诊断，不能将虚线/实线距离当作同一候选库的预测误差或全49最优差；每个点都只是经验频率阈值，没有可靠性置信认证。','',
 '## 实付成本与可复核来源','',
 f"本次新增 **{cost['new_control_confirmed']:,}个确认控制交互**（reserved同值）、**{cost['raw_lane_ticks_confirmed']:,}个raw初始化lane ticks**，两账分开；新增训练/更新均为0。任务资源T不是整台向量化采样器的实付Env控制计数。历史TRAIN/微调采集成本没有变成免费，见原DATA_AUDIT。",'',
 '- [固定选择与完整模型预测](FROZEN_CHOICES.json)',
 '- [完整原始64回合数组和配对布局](OBSERVED_ARRAY.json)',
 '- [正式既有统计结果](RESULTS.json)',
 '- [全部54标签及既有区间](reports/ALL_QUERY_SCORES.csv)',
 '- [成本原账](ACTUAL_COSTS.json)',
 '- [历史输入与采集成本](DATA_AUDIT.json)',
 '- [本解释的来源与计数复核](INTERPRETATION_PROVENANCE.json)','',
 '本解释没有重拟合、重选、重跑bootstrap、增加物理交互或修改原选择/结果/报告；观察到的子库交叉与不支持K1优势这两件事同时保留。']
path=BASE/'INTERPRETATION_ZH.md';exclusive(path,'\n'.join(lines)+'\n')
inputs={str(BASE/n):sha(BASE/n)for n in('STATE.json','REPORT_STATUS.json','RESULTS.json','FROZEN_CHOICES.json','OBSERVED_ARRAY.json','ACTUAL_COSTS.json')}
outputs={n:sha(BASE/n)for n in('INTERPRETATION_ZH.md','INTERPRETATION_FROZEN_GRID.png','INTERPRETATION_FROZEN_GRID.pdf')}
provenance=dict(protocol='wp10a-closed-descriptive-interpretation-v1',source_sha256=sha(__file__),inputs=inputs,outputs=outputs,
 all_query_count_rechecks_matched=True,raw_success_counts_matched=True,counts={c:counts[i].tolist()for i,c in enumerate(cids)},metrics=metrics,
 winners=winners,no_single_tested_winner_covers_all9=True,observed_frozen_grid_fronts=fronts,
 posthoc_descriptive_crossings=True,not_confirmatory_switch_test=True,model_front_candidate_scope=49,actual_front_candidate_scope=7,
 new_queries=0,new_bootstrap=0,refit=False,reroute=False,new_Env=0,old_files_modified=False)
exclusive(BASE/'INTERPRETATION_PROVENANCE.json',json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
for n,h in outputs.items():print(n,h)
print('INTERPRETATION_PROVENANCE.json',sha(BASE/'INTERPRETATION_PROVENANCE.json'))
