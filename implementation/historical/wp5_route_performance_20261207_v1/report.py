"""Report every frozen WP5 route on the already-closed independent NEWVAL bank."""
from pathlib import Path
import argparse,csv,datetime as dt,hashlib,importlib.util,json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PLAN_SHA='e33bc17f18b33854c1255fb7853c2aab4a9e8068208d46b6ae7fa87816b4c199'
OUT='outputs/wp5_route_performance_20261207_v1'
SCORE='work/wp5_newval_prediction_scores_20261207_v1/score.py'
STATS='work/localquick_original_val_report_20261207_v1/analyze.py'

def require(x,msg):
 if not x:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def module(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def write(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def baseline_ids(selection):
 ids={}
 for cid in selection['baselines']:
  a,b=cid.split('|');label=lambda z:'original' if z.endswith('_original') else z.split('_')[1]
  require(a.startswith('open_') and b.startswith('pick_') and label(a)==label(b),'Not a homogeneous baseline')
  kind=label(a);require(kind not in ids,'Duplicate baseline');ids[kind]=cid
 require(set(ids)=={'original','control','fast','gentle'},'Four fixed homogeneous baselines required')
 return ids
def route_id(row,method):
 v=row['selected' if method=='primary' else 'shortlist64_sensitivity']
 return None if v is None else v['combination_id']
def label(cid):
 if cid is None:return '弃权'
 names={'original':'Original','control':'Continue','fast':'Fast','gentle':'Gentle'}
 return '→'.join(names['original' if x.endswith('_original') else x.split('_')[1]] for x in cid.split('|'))

def route_statistics(seed,arr,budgets,layout,cids,selection,stats,B):
 require(arr.shape==(len(cids),64,3) and len(cids)==len(set(cids)),'Incomplete joint arrays')
 require(len(selection['queries'])==18 and len(budgets)==9,'18labels /9budget contract')
 fixed=baseline_ids(selection);require(set(fixed.values())<=set(cids),'Baseline not measured')
 d=np.array([q['D'] for q in budgets]);c=np.array([q['C'] for q in budgets])
 events=(arr[...,0,None]==1)&(arr[...,1,None]<=d)&(arr[...,2,None]<=c)
 rng=np.random.default_rng(82817+seed)
 scenes,sw=stats.cluster_samples([x['scene'] for x in layout],B,rng)
 blocks,bw=stats.cluster_samples([str(x['block']) for x in layout],B,rng)
 require(len(scenes)==21 and len(blocks)==4,'Actual cluster structure differs')
 keys={(q['D'],q['C']):i for i,q in enumerate(budgets)};rows=[];contrasts=[];nominal=[]
 for item in selection['queries']:
  q=item['query'];qid=q['query_id'];key=(q['duration_budget'],q['contact_budget']);require(key in keys,'Foreign query budget');qi=keys[key]
  methods={'primary':route_id(item,'primary'),'sensitivity64':route_id(item,'sensitivity64'),**fixed};vectors={}
  for method,cid in methods.items():
   if cid is None:
    rows.append(dict(seed=seed,query_id=qid,D=key[0],C=key[1],p_min=q['pmin'],method=method,status='ABSTAIN_FROZEN_TRAIN_CHOICE',combination_id=None,route_label='弃权',n=None,successes=None,q=None));continue
   require(cid in cids,'Frozen selected candidate missing; no fallback/reselection')
   v=events[cids.index(cid),:,qi];vectors[method]=v;k=int(v.sum())
   rows.append(dict(seed=seed,query_id=qid,D=key[0],C=key[1],p_min=q['pmin'],method=method,status='OBSERVED',combination_id=cid,route_label=label(cid),n=64,successes=k,q=k/64,empirical_meets_p_min=k/64>=q['pmin'],scene_cluster_interval95=stats.interval(v,sw),four_batch_sensitivity95=stats.interval(v,bw)))
   nominal.append(dict(seed=seed,query_id=qid,method=method,kind='single_proportion',wilson95=stats.wilson(k,64),qualification='Nominal IID proportion interval only; not cluster-valid certification'))
  for method in ['primary','sensitivity64']:
   if method not in vectors:continue
   for baseline in fixed:
    delta=vectors[method].astype(float)-vectors[baseline].astype(float)
    contrasts.append(dict(seed=seed,query_id=qid,route=method,route_label=label(methods[method]),baseline=baseline,baseline_label=label(fixed[baseline]),n=64,delta_q=float(delta.mean()),scene_cluster_difference95=stats.interval(delta,sw),four_batch_sensitivity95=stats.interval(delta,bw)))
    nominal.append(dict(seed=seed,query_id=qid,method=method,baseline=baseline,kind='paired_discordance',**stats.mcnemar(vectors[method],vectors[baseline]),qualification='Nominal exact McNemar; IID/exchangeable-pair assumptions, not cluster-valid certification'))
  if 'primary'in vectors and 'sensitivity64'in vectors:
   delta=vectors['primary'].astype(float)-vectors['sensitivity64'].astype(float)
   contrasts.append(dict(seed=seed,query_id=qid,route='primary',route_label=label(methods['primary']),baseline='sensitivity64',baseline_label=label(methods['sensitivity64']),n=64,delta_q=float(delta.mean()),scene_cluster_difference95=stats.interval(delta,sw),four_batch_sensitivity95=stats.interval(delta,bw)))
 require(len(rows)==18*6,'Incomplete fullquery report')
 return dict(rows=rows,paired_differences=contrasts,nominal_appendix=nominal,cluster_count=dict(scene=21,process_block=4),bootstrap_replicates=B,per_candidate_episodes=64,tested_subset=len(cids),all18_labels_reported=True,no_available_query_average=True)

def render(out,seed,result):
 rows=result['rows'];contrasts=result['paired_differences'];lines=[f'# 新局部独立验证：seed{seed}的全部18查询与固定路线','',
 '首筛选配来自均衡16回合TRAIN库；补测选配来自选后64回合TRAIN子库，仅作敏感性。两者、查询和M0–M3预测均在这批独立验证前冻结。本报告不进行测试重选。','',
 '| 查询 | D | C | p | 首筛选配：命中/64 | 补测选配：命中/64 | Original | Continue | Fast | Gentle |','|---|---:|---:|---:|---|---|---:|---:|---:|---:|']
 for qid in dict.fromkeys(r['query_id'] for r in rows):
  by={r['method']:r for r in rows if r['query_id']==qid};q=by['primary']
  def text(r):return '弃权' if r['q'] is None else f"{r['successes']}/64 ({r['route_label']})"
  lines.append(f"| {qid} | {q['D']:g} | {q['C']:.2f} | {q['p_min']:g} | {text(by['primary'])} | {text(by['sensitivity64'])} | "+' | '.join(f"{by[m]['successes']}/64" for m in ['original','control','fast','gentle'])+' |')
 lines+=['','命中事件是同一次轨迹的原生成功且T≤D、累计机器人接触C≤预算；失败保留在64的分母中。C不是能耗。弃权表示冻结TRAIN规则未选择实现，不是测试失败或缺失。四个同类型基线包含Original，因此不重复列第五份Original。','',
 '## 首筛与补测路线：相对Original的配对差异','',
 '| 查询 | 首筛差值及场景聚类95%区间（百分点） | 补测差值及场景聚类95%区间（百分点） |','|---|---|---|']
 for qid in dict.fromkeys(r['query_id']for r in rows):
  by={r['route']:r for r in contrasts if r['query_id']==qid and r['baseline']=='original'}
  def delta(method):
   if method not in by:return '弃权；不计算差异'
   v=by[method];lo,hi=v['scene_cluster_difference95'];return f"{100*v['delta_q']:.2f} [{100*lo:.2f}, {100*hi:.2f}]"
  lines.append('| '+qid+' | '+delta('primary')+' | '+delta('sensitivity64')+' |')
 lines+=['','COUNTS.csv与RESULTS.json另列每一方法的q和场景聚类区间；PAIRED_DIFFERENCES.csv完整列出每条非弃权路线相对四个同类型基线的差值与区间，以及两路线的直接差异，没有挑选获胜查询。相同数值预算在p=0.5和0.75下具有相同的固定候选q，但可能选择不同路线；18标签完整保留。预测误差仍使用原评分器的9个不同数值预算，不把重复概率门槛加权两次。','',
 '区间沿用配置配对的21场景布局聚类bootstrap（B=2000），保留布局中全部初态，按实际抽中的回合权重归一化。另单列4批进程聚类敏感性，只有4批且与初态构成混杂，不能当作双重相关性已充分处理。名义Wilson/McNemar仅放NOMINAL_APPENDIX.csv，依赖IID或可交换配对假设，不代替主要聚类分析、不提供可靠性认证或固定15–20百分点MDE结论。','',
 '配对是冻结场景/任务初态/spawn/seed的配置对应，不是GPU轨迹逐位相等。此处只测了固定选配与基线的共测子集，不是全16组合；模型、路线、查询和候选均不得据本报告重选。两个seed分开报告，属于对应父策略上的配对微调延续，不合并为独立128回合或新增从头训练seed。','',
 '本次报告计算是在验证评分完成后新增的统计报告，不能称为事前显著性预注册。实际查询、路线和模型预测的冻结早于NEWVAL；本报告沿用既定配对统计方式，不改变实验。','',
 '## 实际费用与输入闭合','',
 f"四批控制步确认{result['actual_costs']['confirmed']:,}，预约{result['actual_costs']['reserved']:,}；其中未确认{result['actual_costs']['uncertain']}。初始化物理tick单列{result['actual_costs']['raw_reserved']:,}，不与控制步相加。共测{result['tested_subset']}个候选，每个64回合。只复用已审评分器load_newval的实际输入闭合，不新增环境交互。这里只列这批NEWVAL的费用，训练、原生银行和TRAIN测量另有成本。",
 '',f"冻结M0–M3的9预算MAE分别为："+', '.join(f"{m}={v['mae']:.4f}"for m,v in result['existing_prediction_metrics'].items())+'。这是原评分结果引用，不重新拟合或重复计分。']
 (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')

def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int,choices=[7000,7001]);p.add_argument('--analyze',action='store_true');a=p.parse_args()
 try:
  require(sha(HERE/'PLAN.json')==PLAN_SHA,'Changed report plan');plan=read(HERE/'PLAN.json')
  for rel,digest in plan['sources'].items():require(sha(ROOT/rel)==digest,'Changed frozen adapter')
  score=module('routeC_reviewed_score',ROOT/SCORE);stats=module('routeC_reviewed_stats',ROOT/STATS)
  cfg,reader,fmain,compose=score.dependencies(ROOT);status=score.inspect(ROOT,a.seed)
  if status['missing']:print(json.dumps(status));return 75
  if not a.analyze:print(json.dumps(dict(status='READY_REPORT_C_NOT_COMPUTED',seed=a.seed)));return 0
  out=ROOT/OUT/f'seed{a.seed}';require(not out.exists(),'Exclusive report output exists')
  with score.bounded(300):
   arr,forecast,budgets,layout,cids,proof=score.load_newval(ROOT,a.seed,cfg,reader,fmain,compose)
   own,_=score.paths(ROOT,a.seed);selection=read(own/'FROZEN_SELECTION.json')
   result=route_statistics(a.seed,arr,budgets,layout,cids,selection,stats,plan['statistics']['bootstrap_replicates'])
   previous_path=ROOT/f'outputs/wp5_newval_prediction_scores_20261207_v1/seed{a.seed}/RESULTS.json';previous=read(previous_path)
   require(previous['status']=='COMPLETE_FIXED_FORECAST_NEWVAL_SCORES' and previous['source_sha256']==plan['sources'][SCORE],'Existing scoring result differs')
   for row in result['rows']:
    if row['q'] is None:continue
    cell=next(c for c in previous['cells'] if c['combination_id']==row['combination_id'] and c['D']==row['D'] and c['C']==row['C'])
    require(row['successes']==cell['qualifying'],'Route counts differ from alreadyclosed joint scoring')
   cost=dict(confirmed=sum(b['costs']['physical_transitions_confirmed']for b in proof['batches']),reserved=sum(b['costs']['physical_transitions_reserved']for b in proof['batches']),uncertain=sum(b['costs']['unconfirmed_reserved']for b in proof['batches']),raw_reserved=sum(b['raw']['raw_physics_lane_steps_reserved']for b in proof['batches']))
  result.update(protocol=plan['protocol'],study_seed=a.seed,created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),actual_costs=cost,existing_prediction_metrics=previous['metrics'],existing_prediction_result_sha256=sha(previous_path),selection_sha256=proof['selection_sha256'],forecast_sha256=proof['forecast_sha256'],new_environment_interactions=0,new_updates=0,test_reselection=False,new_analysis_is_not_significance_preregistration=True,source_sha256=sha(__file__),plan_sha256=PLAN_SHA)
  out.mkdir(parents=True);write(out/'RESULTS.json',result);write(out/'PROVENANCE.json',proof)
  for filename,key in [('COUNTS.csv','rows'),('PAIRED_DIFFERENCES.csv','paired_differences'),('NOMINAL_APPENDIX.csv','nominal_appendix')]:
   rows=result[key];fields=list(dict.fromkeys(k for r in rows for k in r))
   with (out/filename).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
  render(out,a.seed,result);write(out/'MANIFEST.json',dict(source_sha256=sha(__file__),plan_sha256=PLAN_SHA,files={f.name:sha(f)for f in out.iterdir()if f.is_file()}))
  print(json.dumps(dict(status='ALL18_FROZEN_ROUTES_REPORTED',seed=a.seed,output=str(out),actual_costs=cost)));return 0
 except Exception as e:
  if 'score'in locals() and isinstance(e,score.Waiting):print(str(e));return 75
  print(json.dumps(dict(status='BLOCKED_REPORT_C',error=repr(e))));return 2
if __name__=='__main__':raise SystemExit(main())
