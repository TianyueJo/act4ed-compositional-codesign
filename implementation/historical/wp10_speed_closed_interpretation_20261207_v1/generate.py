"""Closed speed experiment descriptive counts/formatting only. Zero new tests/Env."""
from pathlib import Path
from collections import defaultdict
import json,hashlib
import numpy as np

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206');BASE=ROOT/'outputs/wp10_speed_dial_20261207_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(n):return json.loads((BASE/n).read_text())
def write_new(p,value):
 with Path(p).open('x')as f:f.write(value)
names=('STATE.json','RESULTS.json','FROZEN_CHOICES.json','ACTUAL_COSTS.json','P1_RESULTS.json','P1_NATIVE_ROWS.json','P2_NATIVE_ROWS.json','P2_LIBRARY.json','P3_GRAPH.json','P3_CHAIN_ROWS.json','P5_VAL_ROWS.json','reports/REPORT_MANIFEST.json')
inputs={str(BASE/n):sha(BASE/n)for n in names}
state=read('STATE.json');result=read('RESULTS.json');frozen=read('FROZEN_CHOICES.json');cost=read('ACTUAL_COSTS.json');val=read('P5_VAL_ROWS.json');library=read('P2_LIBRARY.json')
assert state['phase']=='COMPLETE_SCORED'and state['results_sha256']==sha(BASE/'RESULTS.json')=='2f08d5f02ce9e445fac3e6b6a20cbeb08efbbb7bde2b551bfc8c5f060647d763'
assert state['frozen_choices_sha256']==sha(BASE/'FROZEN_CHOICES.json')=='ce6a7f7c6e75d310307f3f1aac160cd8081c26fee2262b88ca32bab2f77cb891'
for n,h in read('reports/REPORT_MANIFEST.json')['files'].items():assert sha(BASE/'reports'/n)==h
assert len(result['primary'])==16 and result['Holm']['family_size']==16 and len(frozen['switch_pairs'])==8 and result['supported_switch_pairs']==[]
assert result['unmeasured_component_prediction']['status']=='NO_TRAIN_UNMEASURED_P5_SUBJECTS'and result['unmeasured_component_prediction']['MAE']is None
original='open_original__scale1.0|pick_original__scale1.0';slow='open_original__scale1.0|pick_original__scale0.8'
assert set(val)==set(frozen['validation_combinations'])=={original,slow};queries=frozen['queries']['resources']
metrics={};counts={};index={}
for cid,rows in val.items():
 assert len(rows)==64 and len({(r['batch'],r['lane'])for r in rows})==64
 a=np.array([[r['success'],r['T'],r['C']]for r in rows],float)
 counts[cid]=[sum(bool(r['success'])and r['T']<=q['D']and(q['C']is None or r['C']<=q['C'])for r in rows)for q in queries]
 metrics[cid]=dict(n=64,successes=int(a[:,0].sum()),mean_T=float(a[:,1].mean()),mean_C=float(a[:,2].mean()),median_T=float(np.median(a[:,1])),median_C=float(np.median(a[:,2])),reach_Pick=sum(r['pick_present']for r in rows))
 index[cid]={q['resource_id']:counts[cid][i]for i,q in enumerate(queries)}
for r in result['all_query_scores']:
 if r['status']=='SCORED':assert r['n']==64 and r['hits']==index[r['candidate']][r['query']['resource_id']]
delta=(np.asarray(counts[slow])-np.asarray(counts[original])).tolist();assert delta==[-13,-17,-20,0,-8,-9,2,0,-2]
k1=next(r for r in result['adaptive_dual_vs_fixed_secondary']if r['model']=='K1'and r['baseline']=='original')
m0=next(r for r in result['adaptive_dual_vs_fixed_secondary']if r['model']=='M0'and r['baseline']=='original')
assert np.isclose(k1['difference'],2/(64*9))and m0['difference']==0
assert len(set(frozen['baselines'].values()))==1 and set(frozen['baselines'].values())=={original}
assert all(r['candidate']==original for r in frozen['choices']if r['model']=='M0'and r['query']['p']is None)
assert cost['totals']==dict(confirmed=178432,reserved=178432,raw_confirmed=6080,raw_reserved=6080)and cost['new_training']==cost['new_updates']==0

# Counts are cohort accounting, not new performance inference.
p1=read('P1_NATIVE_ROWS.json');p2=read('P2_NATIVE_ROWS.json');p3=read('P3_CHAIN_ROWS.json')
np1=sum(len(rs)for banks in p1.values()for rs in banks.values());np2=sum(len(rs)for banks in p2.values()for rs in banks.values());np3=sum(map(len,p3.values()));np5=sum(map(len,val.values()))
assert (np1,np2,np3,np5)==(384,640,512,128)
for mid,banks in p2.items():
 for cid,rs in banks.items():
  byid={r['episode_id']:r for r in rs}
  assert len(rs)==64
  for r in p1[mid][cid]:assert byid[r['episode_id']]==r
np2new=np2-sum(len(rs)for banks in p1.values()for cid,rs in banks.items()if not cid.endswith('_raw_control'))
assert np2new==320 and np1+np2new+np3+np5==1344
assert sum(r['success']for rs in p3.values()for r in rs)==447 and sum(r['pick_present']for rs in p3.values()for r in rs)==448
assert sum(r['success']for rs in val.values()for r in rs)==122 and sum(r['pick_present']for rs in val.values()for r in rs)==123
phases=defaultdict(lambda:dict(controls=0,raw=0,tasks=0))
for r in cost['sources']:
 phases[r['phase']]['controls']+=r['confirmed'];phases[r['phase']]['raw']+=r['raw_confirmed'];phases[r['phase']]['tasks']+=1

# The two studies share scene families, not the same held-out configurations.
pooled_path=ROOT/'outputs/wp10a_pooled_catalogue_20261207_v1/OBSERVED_ARRAY.json';pooled=json.loads(pooled_path.read_text());inputs[str(pooled_path)]=sha(pooled_path)
pooled_init={(r['scene'],r.get('initial',r.get('init')))for r in pooled['layout']}
speed_init={(r['scene'],r['init'])for r in val[original]}
assert len(pooled_init)==len(speed_init)==64 and not pooled_init&speed_init

def label(cid):return'Original × Original'if cid==original else'Open scale1.0 × Pick scale0.8'
def resource(q):return f"D={q['D']:.0f}, C="+('无限制'if q['C']is None else f"{q['C']:.2f}")
def native_dominates(a,b):return a['success_rate']>=b['success_rate']and a['mean_t']<=b['mean_t']and a['mean_c']<=b['mean_c']and(a['success_rate']>b['success_rate']or a['mean_t']<b['mean_t']or a['mean_c']<b['mean_c'])
retained=[]
for mid,item in library.items():
 baseline=item['all_summaries'][item['baseline_candidate_id']]
 for cid in item['selected_candidate_ids']:
  row=item['all_summaries'][cid];retained.append(dict(module=mid,candidate=cid,successes=row['successes'],mean_T=row['mean_t'],mean_C=row['mean_c'],descriptively_mean_dominated_by_Original=cid!=item['baseline_candidate_id']and native_dominates(baseline,row)))
assert all(r['descriptively_mean_dominated_by_Original']for r in retained if not r['candidate'].endswith('scale1.0'))

lines=['# Speed-dial：有局部经验取舍，但未确认预算切换或自适应优势','',
 '固定流程已经完成：P1通过预设效果幅度门，P2选出Open 2项×Pick 4项，P3测量了全部8个保留组合，之后冻结预测与选择，最后对2个组合做新64初态验证。**主检验未确认任何双向预算切换；K1相对Original的九预算平均收益只有0.00347，场景簇区间跨0。**这不是不劣、等价或“co-design普遍无效”的结论。','',
 '## 两个独立VAL组合实际表现','',
 'Original在此指两模块均为公开父策略加scale1.0包装。scale0.8只改变动作输出增益，不表示实测任务必然更慢/更快；动作尺度不是执行速度的名称。以下全回合资源包含失败，不按成功删样本；C为机器人接触force-sum，不是能耗。','',
 '| 组合 | 原生全任务成功/64 | 到达Pick/64 | 全回合mean T | 全回合mean C |','|---|---:|---:|---:|---:|']
for c in(original,slow):
 m=metrics[c];lines.append(f"| {label(c)} | {m['successes']}/64 | {m['reach_Pick']}/64 | {m['mean_T']:.3f} | {m['mean_C']:.3f} |")
lines+=['',
 '动作scale0.8组合在本次实测中成功数略高、接触均值更低，但执行均值更慢。这只是有限样本的分布描述。两组合虽然Open策略相同，到达Pick的实际计数仍为61与62，说明同场景/初态元数据不等于同一条物理轨迹；不能把+2次成功全部因果归于Pick增益。','',
 '**跨研究比较限制：本次Speed的64个VAL初始化与WP10A的64个VAL初始化互不重叠。**二者都涉及熟悉的21场景家族，也不能直接将WP10A Original54/64与Speed Original60/64相减来声称方法增益。有效的配对比较限同一次研究的共同初始化面板。','',
 '## 全部九个固定资源预算','',
 '每格计数是同一条轨迹上 `native success ∧ T≤D ∧ C≤Cmax`，失败分母保留64；C无限制表示不筛接触资源。p不同不改变同一预算的q。','',
 '| 固定资源查询 | Original × Original | Open1.0 × Pick0.8 | 后者−Original（成功数） |','|---|---:|---:|---:|']
for j,q in enumerate(queries):lines.append(f"| {q['resource_id']}：{resource(q)} | {counts[original][j]}/64 | {counts[slow][j]}/64 | {delta[j]:+d} |")
lines+=['',
 'Original在紧时间预算明显更好；慢增益组合唯一正的固定预算格是D113、C5858.627258300781时27/64对25/64。冻结网格上的两组合经验前沿也会切换支撑者，但那只是**实测2组合子库的描述**，不是完整8组合的VAL oracle，更不是带95%置信的可靠性认证。','',
 '## 事先冻结的主检验：8对、16方向、同一Holm家族','',
 '每对要求两个不同资源预算上，A胜B且另一预算B胜A，并且两个观测差都为正、两个单侧场景簇检验都通过Holm。共冻结8对/16方向；不是事后从赢的预算里挑出来。共享场景和重复反向事件也意味着这些方向不是16次独立实验。','',
 '| 冻结假设 | 第一方向资源 | Original优势/64 | 第一方向Holm校正p | 第一方向拒绝 | 整对支持 |','|---|---|---:|---:|---|---|']
for pair in frozen['switch_pairs']:
 r=next(r for r in result['primary']if r['pair_id']==pair['pair_id']and r['direction']==1)
 lines.append(f"| {r['pair_id']} | {resource(r['query'])} | {int(round(r['difference']*64)):+d}/64 | {r['Holm_adjusted_p']:.6f} | {'是'if r['Holm_reject']else'否'} | 否 |")
lines+=['',
 '所有第二方向都考察同一格：慢增益组合在D113、C5858.63的+2/64。其单侧基本95%下界为−0.0327381、未校正p=0.268866、Holm校正p=1；没有一对通过双方向标准。第一方向确有3项拒绝且都支持Original在紧预算下更好，不能将其改称co-design预算切换阳性。单侧95%基本下界是逐点量，不是Holm同时置信界。','',
 '## 冻结自适应策略对固定Original','',
 'K1在九格中八格选Original，只在上面那一格选Pick0.8，因此点增益恰为 `2/(64×9)`。原正式结果为：','',
 f"- K1−Original：**{k1['difference']:+.8f}**（约+0.347个百分点）；场景簇95%区间 **[{k1['scene_difference95'][0]:.8f}, {k1['scene_difference95'][1]:.8f}]**。这不支持平均优势，也不能从不显著推出不劣或等价。",
 '- M0在九格都选择同一个Original，差恰为0、区间[0,0]是**相同路由的代数恒等**，不是额外一次性能确认。',
 '- all_fast、all_reliable、best_single_fixed三个基线名称也全部指向同一个Original组合；对它们重复出现相同差值不构成4个独立基线证据。',
 '- 固定72标签：30个有实测、42个弃权；本次无未测路由。弃权保持null，不补成失败0。','',
 '## 为什么P2原生“支配”不能直接剪掉下游方案','',
 '在P2的64回合原生表中，Original在成功率、全回合mean T、全回合mean C三指标上，描述性支配所有最终保留的替代项：','',
 '| 模块 | 保留动作方案 | 成功数/64 | mean T | mean C |','|---|---|---:|---:|---:|']
for r in retained:lines.append(f"| {r['module']} | {r['candidate'].split('__')[-1]} | {r['successes']}/64 | {r['mean_T']:.3f} | {r['mean_C']:.3f} |")
lines+=['',
 '但三个标量均值/成功率的支配，**不是整个随机联合资源分布的支配，更不是对实际交接状态条件核的全称保证**。原生Pick从预生成初态开始，链内Pick从实际Open交接开始；不能将两者混成同一输入分布。链内结果与原生表不同，也不能据此建立未经测试的因果机制。',
 'scale1.25尤其不代表真的更快：P2 Open为73.047步、Original68.578；Pick为39.359步、Original36.297。P1的两项witness比较的是Pick1.25或smooth0.5与Pick0.6，随后P2中它们都被Original的上述三个描述指标支配。通过P1只表示有限候选对满足预设幅度门，不表示已建立稳健优越的组件库。',
 '因此当前数据既不能宣传动作增益产生了稳健更好的候选库，也不能推翻一般co-design。原生可读图及所有10项64回合数字见[P2图表伴随材料](P2_readable_figures_20261207_v2/METRIC_TABLE_WITH_IDS.csv)。','',
 '## 未测组合预测终点为何是NA','',
 'P2只保留2×4个候选；预设degree-two图因此覆盖全部8组合，P3测量8×64=512回合。P5的2组合都已在P3中测过，只是换了新初始化。于是“从未测组合”的K1/M0误差比较没有数据，正式状态为 **NO_TRAIN_UNMEASURED_P5_SUBJECTS / MAE=null**，不能填0、不能声称外推准确或已证明测量节省。','',
 'P3共有447/512次全任务成功、448次Pick交接；P5为122/128次全任务成功、123次交接。两者属于TRAIN与独立VAL不同面板，不能混合分母或直接当配对改善。','',
 '## 实付成本与完整性','',
 '| 阶段 | 新实际回合 | 确认控制交互 | raw初始化lane ticks |','|---|---:|---:|---:|',
 '| P1（含raw别名对照） | 384 | 43,440 | 1,920 |',
 '| P2新增补测 | 320 | 38,608 | 1,600 |',
 '| P3组合TRAIN | 512 | 76,816 | 2,048 |',
 '| P5独立VAL | 128 | 19,568 | 512 |',
 '| 总计 | **1,344** | **178,432** | **6,080** |','',
 'P2最终10×64原生银行包含P1已经采集的10×32；不能再把整640当成额外采集加一遍。控制confirmed=reserved，raw confirmed=reserved，新训练/梯度更新均0；计划上限、已预约额度与实付次数保持不同口径。传输入口恢复保留原P3预约，没有重新采集P2或改变冻结科学规则。','',
 '本解释只核对已有计数/均值和引用已冻结区间，无新bootstrap、假设检验、拟合、查询或路由修改。有限21场景簇的统计能力不能保证固定大小效应可检出；阴性主检验不是普遍无效证明。','',
 '- [正式结果与原区间](RESULTS.json) · [冻结查询/选择](FROZEN_CHOICES.json)',
 '- [全部72标签](reports/ALL_QUERY_SCORES.csv) · [16方向主检验](reports/PRIMARY_SWITCH_DIRECTIONS.csv)',
 '- [P5全部轨迹与资源](P5_VAL_ROWS.json) · [实付原账](ACTUAL_COSTS.json)',
 '- [原正式中文报告](reports/REPORT_ZH.md) · [最终审查说明](FINAL_REVIEW_ZH.md)',
 '- [本解释的计数/来源证明](INTERPRETATION_PROVENANCE.json) · [轻量计数复核脚本](../../work/wp10_speed_closed_interpretation_20261207_v1/generate.py)']
output=BASE/'INTERPRETATION_ZH.md';write_new(output,'\n'.join(lines)+'\n')
provenance=dict(protocol='wp10-closed-result-interpretation-v1',source_sha256=sha(__file__),input_sha256=inputs,output_sha256={str(output):sha(output)},
 all_scored_query_counts_rechecked=True,all_failures_denominator64=True,metrics=metrics,resources=queries,counts=counts,slow_minus_Original_hits=delta,
 stages=dict(P1_episodes=384,P2_final_bank_rows=640,P2_additional_episodes=320,P3_episodes=512,P5_episodes=128,total_new_episodes=1344,P3_success=447,P3_handoff=448,P5_success=122,P5_handoff=123),
 phase_costs=phases,unique_init=dict(WP10A=64,Speed=64,intersection=0,same_scene_family_is_not_same_trajectory=True),
 primary_pairs=8,Holm_directions=16,bidirectional_supported=[],native_retained_summaries=retained,unmeasured_prediction_NA=True,
 new_bootstrap=0,new_hypothesis_tests=0,new_queries=0,new_fitted_models=0,new_Env=0,reroute=False,old_files_changed=False)
for path,h in inputs.items():assert sha(path)==h
write_new(BASE/'INTERPRETATION_PROVENANCE.json',json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
print('INTERPRETATION_ZH.md',sha(output));print('INTERPRETATION_PROVENANCE.json',sha(BASE/'INTERPRETATION_PROVENANCE.json'))
