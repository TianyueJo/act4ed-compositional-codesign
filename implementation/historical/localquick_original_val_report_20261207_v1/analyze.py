"""Read-only report of the ORIGINAL four frozen localquick validation queries."""
from pathlib import Path
import argparse, csv, datetime as dt, hashlib, importlib.util, json, math, signal, sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PLAN_SHA='3525acf414176a5b2788952300093c3a8db2263a49ed4d6eca5f7e7133818426'
CONTROL='outputs/evaluation_ev6/localquick_v1'
OUT='outputs/localquick_original_val_report_20261207_v1'
PROVENANCE={}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 p=Path(p);assert p.resolve()==p,'Symlinked report input';b=p.read_bytes();PROVENANCE[str(p)]=hashlib.sha256(b).hexdigest();return json.loads(b)
def mod(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def require(x,msg):
 if not x:raise ValueError(msg)
def event(ep,d,c):return bool(ep.success and ep.duration<=d and ep.contact<=c)
def wilson(k,n,z=1.959963984540054):
 require(n>0 and 0<=k<=n,'Invalid binomial count');q=k/n;den=1+z*z/n
 center=(q+z*z/(2*n))/den;half=z*math.sqrt(q*(1-q)/n+z*z/(4*n*n))/den
 return [max(0,center-half),min(1,center+half)]
def mcnemar(a,b):
 a,b=np.asarray(a,bool),np.asarray(b,bool);require(a.shape==b.shape,'Pair shape differs')
 win=int(np.sum(a&~b));loss=int(np.sum(~a&b));n=win+loss
 p=1. if n==0 else min(1.,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/(2**n))
 return dict(selected_only=win,baseline_only=loss,discordant=n,nominal_exact_two_sided_p=p)
def cluster_samples(labels,replicates,rng):
 labels=list(labels);names=sorted(set(labels));indices=[np.flatnonzero(np.asarray(labels)==name) for name in names]
 # Each sampled cluster contributes ALL of its observations, including duplicates.
 draws=rng.integers(0,len(names),size=(replicates,len(names)))
 weights=np.zeros((replicates,len(labels)),int)
 for b,row in enumerate(draws):
  counts=np.bincount(row,minlength=len(names))
  for j,idx in enumerate(indices):weights[b,idx]=counts[j]
 return names,weights
def interval(a,weights):
 a=np.asarray(a,float);require(weights.shape[1]==len(a),'Bootstrap shape differs')
 vals=weights@a/weights.sum(axis=1)
 return [float(x) for x in np.percentile(vals,[2.5,97.5])]
def physical_local(root,physical,physicalroot,phase):
 p=root/Path(physical).relative_to(physicalroot);require((root/'outputs/pipeline'/phase) in p.parents,'Evidence outside old final namespace');return p

def verify_seed(root,seed,quick,main,compose):
 control=root/CONTROL;state=read(control/'STATE.json');study=state['studies'][str(seed)]
 require(study['phase']=='REPORTED_QUICK_ONLY_OLD_LOCAL_HELD','Final report not complete')
 selectionpath=root/study['selection']['relative_selection'];selection=read(selectionpath);selsha=sha(selectionpath)
 barrierpath=control/f'selection/local_s{seed}/SELECTION_BARRIER.json';barrier=read(barrierpath)
 require(selsha==study['selection']['selection_sha256']==barrier['selection_sha256'] and not barrier['final_outcomes_used'],'Selection pin changed')
 finalbarrier=read(control/f'studies/{seed}/FINAL_BARRIER.json')
 completed={r['task_id']:r for h in ('w1','w2') for r in finalbarrier[h].get('tasks',[])}
 reportdir=control/f'reports/local_s{seed}';report=read(reportdir/'RESULTS.json')
 require(report['selection_sha256']==selsha and report['heldout_reselection'] is False,'Report selection changed')
 groups,audit=compose.load_episodes(reportdir/'episodes.csv','test');PROVENANCE[str(reportdir/'episodes.csv')]=sha(reportdir/'episodes.csv')
 require(not audit['invalid_groups_excluded'] and set(map(len,groups.values()))=={64},'Incomplete merged final denominator')
 recalc=compose.evaluate_frozen(selection,groups);require(recalc['rows']==report['rows'],'Existing report metrics differ from frozen replay')
 metadata={};checks=[];paid=rawtotal=0;expected_groups=set(groups)
 for item in study['final']['inventory']:
  require(item['host']=='w2' and item['phase']==f'ev6_localquick_s{seed}_final','Foreign phase')
  require(item['task_id'] in completed and completed[item['task_id']]['state']=='completed','Final barrier not complete')
  by,a=quick.validate_calibration(root,item,main,split='test');require(set(by)==expected_groups,'Final batch candidate set differs')
  PROVENANCE.update({str(root/k):v for k,v in a['input_sha256'].items()})
  base=root/item['relative_result_dir'];done=read(base/'DRIVER_DONE.json');driver=read(base/'DRIVER_STATE.json')
  require(done['status']=='completed' and not any(v.get('error') for v in driver['parent_attempts']),'Actual final driver incomplete')
  starts=[dt.datetime.fromisoformat(v['started_utc']).timestamp() for v in driver['parent_attempts']]
  # Timestamp corroboration plus source make_final() verifies selection SHA BEFORE writing tasks.
  require(barrierpath.stat().st_mtime<min(starts),'Selection barrier was not before actual evaluation')
  batch=int(item['task_id'].rsplit('b',1)[1]);phase=root/'outputs/pipeline'/item['phase']
  plans=[]
  for prefix in ['specs','remote_specs']:
   p=phase/prefix/(item['task_id']+'.raw_plan.json')
   if p.is_file() and sha(p)==done['plan_sha256']:plans.append(read(p))
  require(len(plans)==1,'Ambiguous host-native plan');plan=plans[0]
  for attempt in driver['attempts']:
   directory=physical_local(root,attempt['directory'],plan['root'],item['phase'])
   childspec=read(directory/'spec.json');cid=childspec['combinations'][0]['combination_id']
   lanes=read(directory/'evaluation/lane_scenarios.json');require(len(lanes)==16,'Missing actual lane metadata')
   lane_map={row['lane']:row for row in lanes};require(set(lane_map)==set(range(16)),'Bad lane IDs')
   require(len(by[cid])==16,'Batch denominator differs')
   for ep in by[cid]:
    fields=ep.episode_id.split(':');require(len(fields)==4,'Bad episode identity')
    e_seed,lane,build,repeat=map(int,fields);m=lane_map[lane]
    require((e_seed,repeat)==(99000+1000*batch,0) and build==m['build_index'],'Scenario identity differs')
    key=(batch,lane);value={k:m[k] for k in ['build_config_name','init_config_name','build_index','task_plan_index']}
    if key in metadata:require(metadata[key]==value,'Candidate scenario pairing differs')
    metadata[key]=value
  paid+=a['actual_costs']['physical_transitions_reserved'];rawtotal+=a['actual_raw']['raw_physics_lane_steps_reserved']
  require(a['actual_costs']['physical_transitions_confirmed']==a['actual_costs']['physical_transitions_reserved'],'Uncertain final controls')
  checks.append(dict(task_id=item['task_id'],status='completed',done_sha256=sha(base/'DRIVER_DONE.json'),selection_barrier_mtime_utc=dt.datetime.fromtimestamp(barrierpath.stat().st_mtime,dt.timezone.utc).isoformat(),first_driver_start_utc=min(v['started_utc'] for v in driver['parent_attempts']),paid_controls=a['actual_costs']['physical_transitions_reserved'],raw_initialization_ticks=a['actual_raw']['raw_physics_lane_steps_reserved'],integrity_complete=a['integrity']['complete'],stage_matched=a['accounting']['matched'],stage_missing=a['accounting']['missing'],stage_mismatches=a['accounting']['mismatches']))
 require(len(checks)==4 and len(metadata)==64,'Four complete independent batches required')
 # Match exact task/start/seed IDs across candidates, preserving all failures.
 ordered={cid:{e.episode_id:e for e in eps} for cid,eps in groups.items()}
 keys=sorted(next(iter(ordered.values())))
 require(all(set(v)==set(keys) and len(v)==64 for v in ordered.values()),'Unpaired/duplicate final identities')
 layouts=[];batches=[]
 for key in keys:
  es,lane,_,_=map(int,key.split(':'));batch=(es-99000)//1000
  layouts.append(metadata[batch,lane]['build_config_name']);batches.append(str(batch))
 return selection,report,{cid:[v[k] for k in keys] for cid,v in ordered.items()},layouts,batches,dict(selection_sha256=selsha,selection_barrier_sha256=sha(barrierpath),final_barrier_sha256=sha(control/f'studies/{seed}/FINAL_BARRIER.json'),closure=checks,paid_controls=paid,raw_initialization_ticks=rawtotal,layout_clusters=len(set(layouts)),scenario_start_count=64,process_batches=4,actual_scenario_metadata=[dict(batch=k[0],lane=k[1],**v) for k,v in sorted(metadata.items())])

def analyze_seed(seed,selection,groups,layouts,batches,cfg):
 rng=np.random.default_rng(cfg['rng_seed']+seed);_,sw=cluster_samples(layouts,cfg['replicates'],rng);_,bw=cluster_samples(batches,cfg['replicates'],rng)
 fixed={name:v['combination_id'] for name,v in selection['baselines'].items()};require(set(fixed)=={'original','all_continue','all_fast','all_gentle'},'Unexpected original baselines')
 rows=[];comparisons=[]
 for query in selection['queries']:
  q=query['query'];qid=q['query_id'];d=q['duration_budget'];c=q['contact_budget'];chosen=query['selected'];cid=chosen['combination_id'] if chosen else None
  methods={'codesign':cid,**fixed};vectors={}
  for method,identifier in methods.items():
   if identifier is None:
    rows.append(dict(seed=seed,query_id=qid,method=method,status='ABSTAIN_FROM_FROZEN_TRAIN_SELECTION',combination_id=None,n=None,joint_successes=None,q=None));continue
   require(identifier in groups,'Selected candidate missing; cannot impute')
   ep=groups[identifier];a=np.array([event(e,d,c) for e in ep]);vectors[method]=a;k=int(a.sum())
   rows.append(dict(seed=seed,query_id=qid,method=method,status='OBSERVED',combination_id=identifier,n=len(ep),joint_successes=k,q=k/len(ep),native_successes=sum(bool(e.success) for e in ep),all_mean_T=sum(e.duration for e in ep)/len(ep),all_mean_C=sum(e.contact for e in ep)/len(ep),scene_cluster_interval95=interval(a,sw),nominal_IID_Wilson95=wilson(k,len(ep))))
  if cid:
   for baseline in fixed:
    delta=vectors['codesign'].astype(float)-vectors[baseline].astype(float)
    comparisons.append(dict(seed=seed,query_id=qid,baseline=baseline,selected_combination=cid,baseline_combination=fixed[baseline],n=64,delta_probability=float(delta.mean()),scene_cluster_difference95=interval(delta,sw),four_batch_sensitivity95=interval(delta,bw),**mcnemar(vectors['codesign'],vectors[baseline])))
 return dict(rows=rows,comparisons=comparisons)

def write(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--analyze',action='store_true');a=ap.parse_args()
 try:
  require(sha(HERE/'PLAN.json')==PLAN_SHA,'Changed report plan');plan=read(HERE/'PLAN.json')
  for rel,digest in plan['sources'].items():require(sha(ROOT/rel)==digest,'Changed frozen source '+rel)
  if not a.analyze:print(json.dumps(dict(status='DECLARATION_ONLY',plan_sha256=PLAN_SHA)));return 0
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300s CPU bound')));signal.alarm(300)
  out=ROOT/OUT;require(not out.exists(),'Exclusive output exists')
  quick=mod('report_oldquick',ROOT/'work/localquick_20261206_v1/coordinator.py');fmain=mod('report_frozenmain',ROOT/'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py');compose=mod('report_compose',ROOT/'work/source_v1/codesign_hab/compose.py')
  class FileOnlyMain:
   numeric_stage_audit=staticmethod(fmain.numeric_stage_audit)
   @staticmethod
   def imports(root):return compose,None
  results={}
  for seed in [7000,7001]:
   selection,old,groups,layouts,batches,closure=verify_seed(ROOT,seed,quick,FileOnlyMain,compose)
   results[str(seed)]=dict(**analyze_seed(seed,selection,groups,layouts,batches,plan['uncertainty']),closure=closure)
  out.mkdir(parents=True)
  result=dict(protocol=plan['protocol'],created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),seeds=results,plan_sha256=PLAN_SHA,source_sha256=sha(__file__),experiment_selection_modified=False,new_environment_interactions=0,new_updates=0,old_VAL_read_for_reporting=True,new_WP5_VAL_read=False)
  write(out/'RESULTS.json',result);write(out/'PROVENANCE.json',PROVENANCE)
  for filename,key in [('COUNTS.csv','rows'),('PAIRED_COMPARISONS.csv','comparisons')]:
   rows=[row for s in results.values() for row in s[key]];names=list(dict.fromkeys(k for row in rows for k in row))
   with (out/filename).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
  lines=['# 原局部四查询：两seed独立验证报告','',
   '只报告原先冻结的Open→Pick四个查询。每seed四种固定同类型组合各测64次；选择与候选在独立验证前冻结。新WP2/WP5预算及其验证不在本报告中。','',
   '| Seed | 查询（控制步／累计接触） | 冻结选配 | 原策略 | Continue | Fast | Gentle |','|---|---|---|---:|---:|---:|---:|']
  labels={'original':'Original','all_continue':'Continue','all_fast':'Fast','all_gentle':'Gentle'}
  for seed,s in results.items():
   for qid in [q['id'] for q in plan['queries']]:
    by={r['method']:r for r in s['rows'] if r['query_id']==qid};r=by['codesign'];chosen='弃权' if r['q'] is None else f"{r['joint_successes']}/64（"+('Original' if 'original|pick_original' in r['combination_id'] else 'Fast')+'）'
    lines.append('| '+str(seed)+' | '+qid+' | '+chosen+' | '+' | '.join(str(by[m]['joint_successes'])+'/64' for m in labels)+' |')
  lines+=['','数字是同一条轨迹满足“原生成功，T≤D且C≤预算”的次数；所有失败保留在64的分母中。C是机器人接触指标累计和，不是能耗。两条严格接触查询在TRAIN阶段已无可用选配，故记为弃权，不能写成0/64或缺失。','',
   '宽接触预算下，7000选原策略，7001选Fast；同一seed在D200与D400间没有更换组合。7001的固定Gentle在独立验证中达到61/64，高于选中Fast的57/64。这里没有建立选配稳定优于固定基线的证据，不能根据这次验证改选Gentle。','',
   '## 选中组合相对固定基线的配对差异','',
   '| Seed | 查询 | 比较基线 | 成功概率差（百分点） | 场景布局聚类95%区间（百分点） |','|---|---|---|---:|---|']
  for seed,s in results.items():
   for r in s['comparisons']:
    lo,hi=r['scene_cluster_difference95'];lines.append(f"| {seed} | {r['query_id']} | {labels[r['baseline']]} | {100*r['delta_probability']:.2f} | [{100*lo:.2f}, {100*hi:.2f}] |")
  lines+=['','区间用实际build_config_name作为布局聚类单位，在同一配置匹配的各方法间共同重抽样；每次保留被抽中布局的全部初态与失败。另保留四进程批次聚类敏感性结果，四个批次不足以精确估计进程变异。场景聚类与批次聚类都只是有限样本下的近似，不能当作双重相关性已完全处理。','',
   '配对指同一冻结场景／任务初态配置、显式spawn编号和seed，不宣称GPU物理状态逐位相同；跨进程allclose是保留的诊断，进程内加载不变仍严格核验。JSON与CSV另列Wilson区间和McNemar精确名义p值；它们依赖独立／可交换配对等假设，不能用来替代聚类区间或认证可靠性。没有固定15–20个百分点检测门槛，也不将多个探索性比较当作统一显著性检验。','',
   '## 完整性与成本','', '| Seed | 完成批次 | 每候选回合 | 实付控制步 | 单列初始化物理tick | 布局聚类数 |','|---|---:|---:|---:|---:|---:|']
  for seed,s in results.items():
   c=s['closure'];lines.append(f"| {seed} | 4 | 64 | {c['paid_controls']:,} | {c['raw_initialization_ticks']:,} | {c['layout_clusters']} |")
  lines+=['','全部八批均通过原reader的实际提交、哈希、控制／初始化计数和逐阶段资源闭合；选择屏障时间先于各批真实开始时间。控制步包含已终止lane的向量填充，与单条任务的T并非同一口径。这里只列原四查询最终验证费用，不将训练、原生辅助库和TRAIN筛选／补测视为免费。','',
   '两seed是从对应父策略继续微调的配对实验，不能当作每个方法从头独立训练的多次重复；两个seed也不合并成128个独立任务。场景布局属于同一公寓／资产族，且可能与训练共享布局；这是保留任务／初态配置的验证，不是跨公寓泛化。','',
   '分析方式在首次读取已有报告数字后固定，属于只读正式报告补充，不是新预注册显著性试验。所有原查询、选择、候选和后续已冻结的新协议保持不变。完整计数、失败、名义统计及来源见同目录RESULTS.json、COUNTS.csv、PAIRED_COMPARISONS.csv与PROVENANCE.json。']
  (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
  write(out/'MANIFEST.json',dict(plan_sha256=PLAN_SHA,source_sha256=sha(__file__),files={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
  signal.alarm(0);print(json.dumps(dict(status='ORIGINAL_FROZEN_VAL_REPORTED',output=str(out))));return 0
 except FileNotFoundError as e:print(json.dumps(dict(status='WAIT_COMPLETE_OLD_VAL',error=str(e))));return 75
 except Exception as e:print(json.dumps(dict(status='BLOCKED_INVALID_REPORT_INPUT',error=repr(e))));return 2

if __name__=='__main__':raise SystemExit(main())
