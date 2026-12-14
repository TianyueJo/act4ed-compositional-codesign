"""WP10A pooled empirical component solver. CPU only; no simulator or policy load.

Actual TRAIN loading requires the root-frozen PLAN. VAL loading/gating belongs
to the parent coordinator; score_validation consumes only its closed arrays.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT=Path('outputs/wp10a_pooled_catalogue_20261207_v1')
PLAN_SHA='e45cb82545a09d66c864d960de9e11b78e0a4acc95d4fd1d50332b8c05ff1dd0'
WP9_PLAN='2e6e0129eaa1bc6033317fc8da5341658d5e98962283bfafbea605a95d6c7d39'
PINS={
 'data':('work/wp9_component_solver_20261207_v1/data_adapter.py','3216d19e613537c37a3d61db6241fbd46dd90053f58b9224cf643bb176fe43a3'),
 'core':('work/wp9_component_solver_20261207_v1/solver_core.py','aec3e22e53055ce218b8e728e54298763fc3407316a2d7fe16a9b7d8d9a15963'),
 'num':('work/wp9_component_solver_20261207_v1/numeric_experiments.py','26b434db78f9622037d7211be05389503494b9cdb907bf30a7135d4c54f2aa88'),
 'grid':('work/wp2_feasibility_surface_20261207_v1/analyze.py','ebe4741f427ec8d0ba3c68b0d4b5300704cd697f409789e1f5070638157252c8'),
 'stats':('work/localquick_original_val_report_20261207_v1/analyze.py','9ed92b0581db67a05038677ec7f14b7c5c6a88bfa1666aa7ed41ef4e0fd17494'),
}
_MODS={};_BOUND=set()


def require(ok,text):
 if not ok:raise ValueError(text)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
 p=Path(p);require(p.resolve()==p,'Redirected analysis input');return json.loads(p.read_text())
def module(name,root=ROOT):
 rel,h=PINS[name];p=Path(root)/rel;require(sha(p)==h,'Changed reviewed dependency:'+rel)
 key=(str(root),name)
 if key not in _MODS:
  if name=='num':sys.modules['solver_core']=module('core',root)
  spec=importlib.util.spec_from_file_location('wp10a_'+name,p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);_MODS[key]=m
 return _MODS[key]
def bind_plan(plan_sha256=PLAN_SHA,root=ROOT):
 root=Path(root).resolve();require(plan_sha256==PLAN_SHA and sha(root/OUT/'PLAN.json')==plan_sha256,'WP10A root PLAN mismatch')
 value=read(root/OUT/'PLAN.json');require(value['protocol']=='wp10a-pooled-catalogue-v1','Wrong study PLAN');_BOUND.add(str(root));return value
def _bound(root):require(str(Path(root).resolve())in _BOUND,'Bind root PLAN before actual TRAIN loading/output')
def global_index(seed,local):return 0 if int(local)==0 else int(local)+(0 if int(seed)==7000 else 3)
def pair_id(i,j):return f'O{i+1}/P{j+1}'
def is_cross(cid):
 a,b=[int(t[1:])for t in cid.split('/')];return a>1 and b>1 and ((a<=4)!=(b<=4))
def episode_id(row):
 """Anonymous pair IDs contain '/', so never split their sample ID first."""
 value=row.get('episode_id')or row['sample_id'].rsplit('/',1)[-1]
 require(isinstance(value,str)and len(value.split(':'))==4,'Invalid source episode identity')
 return value


def _add_source(record,seed,phase):
 r=copy.deepcopy(record);i,j=map(int,r['pair']);r['pair']=[global_index(seed,i),global_index(seed,j)]
 r['cid']=pair_id(*r['pair']);r['source_seed']=seed;r['source_phase']=phase
 r['source_episode_id']=episode_id(r)
 r['sample_id']=f"source{seed}/{phase}/{r['cid']}/{r['source_episode_id']}"
 r['process_batch']=int(r['source_episode_id'].split(':')[0])-88000
 require(r['process_batch']in(0,1,2,3),'Not the frozen TRAIN88000..3 bank')
 require(bool(r['open_ok'])==(r['downstream']is not None),'Failure/handoff law differs')
 require(r['total_t']==r['ta']+(r['downstream'][1]if r['downstream']else 0),'Stage time mismatch')
 require(math.isclose(r['total_c'],r['ca']+(r['downstream'][2]if r['downstream']else 0),rel_tol=1e-6,abs_tol=1e-5),'Stage contact mismatch')
 return r


def pool_inputs(bundles,extras,mapping):
 """Pure normalized pooling. extras contain ONLY48new rows per refined pair."""
 require(set(bundles)==set(extras)=={7000,7001},'Two immutable source banks required')
 records=[];native={mid:{f'{mid[0].upper()}{i+1}':[]for i in range(7)}for mid in('open','pick')};panelsets={}
 for seed,b in bundles.items():
  require(len(b['records'])==256,'Balanced original screen required')
  sources=[(r,'screen')for r in b['records']]+[(r,'refine')for r in extras[seed]]
  local_seen=set()
  for r,phase in sources:
   key=(tuple(r['pair']),episode_id(r));require(key not in local_seen,'Same-seed screen/refine duplicated an episode');local_seen.add(key)
   records.append(_add_source(r,seed,phase))
  panelsets[seed]={(r['block']['build'],r['block']['init'],r['lane'])for r in b['records']}
  for mid in('open','pick'):
   for old,rs in b['native'][mid].items():
    require(len(rs)==64,'Native source candidate must retain64 including failures')
    label=mid[0].upper()+str(global_index(seed,int(old[1:])-1)+1)
    for oldrow in rs:
     r=copy.deepcopy(oldrow);r['cid']=label;r['source_seed']=seed;r['sample_id']=f"source{seed}/native/{label}/"+episode_id(oldrow);native[mid][label].append(r)
 require(len({r['sample_id']for r in records})==len(records),'Duplicate physical source UID')
 require(all(len(v)==16 for v in panelsets.values())and panelsets[7000]==panelsets[7001],'TRAIN configuration/lane panels differ')
 for mid in native:
  require(len(native[mid][mid[0].upper()+'1'])==128,'Original native evidence was lost/deduplicated')
  require(all(len(rs)==64 for c,rs in native[mid].items()if not c.endswith('1')),'Nonoriginal native64 mismatch')
 counts=Counter(r['cid']for r in records);require(len(counts)==31 and counts['O1/P1']==128,'Expected31measured pairs and twoOriginal64 sources')
 require(not any(is_cross(c)for c in counts),'Claimed unseen crossseed pair already in fitted TRAIN sources')
 coverage=[dict(cid=pair_id(i,j),chain_TRAIN_n=counts.get(pair_id(i,j),0),measured=pair_id(i,j)in counts,cross_seed=is_cross(pair_id(i,j)))for i,j in product(range(7),repeat=2)]
 return dict(records=records,native=native,mapping=copy.deepcopy(mapping),coverage=coverage,
  panel_check=dict(same16configuration_lane_metadata=panelsets[7000]==panelsets[7001],
      source_configuration_counts={str(s):len(v)for s,v in panelsets.items()},
      qualification='Matching declared TRAIN scene/init/lane/spawn metadata, not bitwise GPU trajectories or independent128starts'),
  audit=dict(chain_episodes=len(records),source_rows={str(s):sum(r['source_seed']==s for r in records)for s in(7000,7001)},
      measured_combinations=31,unmeasured_cross_combinations=18,Original_chain_n=counts['O1/P1'],
      Original_native_n={mid:len(v[mid[0].upper()+'1'])for mid,v in native.items()},
      screen_not_double_counted_in_refine=True,VAL_read=False,new_Env=0))


def load_pooled_train(root=ROOT):
 root=Path(root).resolve();_bound(root);data=module('data',root);data.bind_plan(WP9_PLAN,root)
 old=root/'outputs/wp9_component_solver_20261207_v1';audit=read(old/'DATA_AUDIT.json')
 require(sha(old/'DATA_AUDIT.json')=='06b13e67e7359fd6ccd9243fc87a84c083e4266c91e1f8db5996fee61a743467','Changed WP9 TRAIN audit')
 bundles={};extras={};input_pins={str(old/'DATA_AUDIT.json'):sha(old/'DATA_AUDIT.json')};quick=data._module(root,'quick');wp2=data._module(root,'wp2')
 mappingpath=old/'CANDIDATE_MAPPING.json';require(sha(mappingpath)=='82a5738d1039c47f252a4dce26264d5a3c52c9cebaa7bf48cf9a7805ff72389c','Changed original identity map')
 raw_mapping=read(mappingpath)['local'];input_pins[str(mappingpath)]=sha(mappingpath);mapping={mid:{}for mid in('open','pick')}
 for seed in(7000,7001):
  item=next(x for x in audit['caches']if x['kind']=='local_train'and x['seed']==seed)
  b=data.read_train_cache(item['path'],item['sha256'],root);bundles[seed]=b;input_pins[item['path']]=item['sha256'];extras[seed]=[]
  for mid in mapping:
   for label,raw in raw_mapping[str(seed)][mid].items():
    pooled=mid[0].upper()+str(global_index(seed,int(label[1:])-1)+1)
    require(pooled not in mapping[mid]or mapping[mid][pooled]==raw,'Shared Original ID differs');mapping[mid][pooled]=raw
  # WP9 already validated this complete phase's physical/accounting closure.
  # Recheck every metadata/commit/lanes byte read now against its sealed proof.
  p=wp2.phase_paths(root,seed,'refine');pins=b['provenance']['train_panels']['input_sha256']
  def pinned(path):
   path=Path(path);require(path.resolve()==path and str(path)in pins and sha(path)==pins[str(path)],'Changed/unsealed TRAIN metadata:'+str(path));input_pins[str(path)]=pins[str(path)];return read(path)
  done=pinned(p['result']/'DRIVER_DONE.json');raw,spec,rp,sp=wp2.actual_plan(root,p,done);pinned(rp);pinned(sp)
  require((spec['split'],spec['env_id'],spec['seed'],spec['repeats'])==('calibration','LocalDrawerRetrieval-v0',88001,3),'Wrong refinement scope')
  physical=Path(raw['root']);_,_,reverse,_=data._local_mapping(root,seed)
  def local(value):
   x=root/Path(value).relative_to(physical);require(p['result']in x.parents and x.resolve()==x,'TRAIN scope escape');return x
  for src in done['merged']['sources']:
   cp=local(src['commit_path']);commit=pinned(cp);require(sha(cp)==src['commit_sha256'],'Commit identity differs')
   success=pinned(cp.parents[2]/'SUCCESS.json');lp=local(success['lane_scenarios_path']);lanes=pinned(lp)
   require(sha(lp)==success['lane_scenarios_sha256']and commit['repeat']==src['original_repeat'],'Actual scenario/repeat differs')
   pair=reverse[src['cid']];rows=quick.records_from_commit(commit,lanes,spec['seed']+src['original_repeat'],pair,'calibration')
   extras[seed].extend(rows)
  require(len(extras[seed])==48*len(b['refinement_n64']),'Supplement must be48new, not64plus duplicatedscreen')
  for anon,reference in b['refinement_n64'].items():
   pair=tuple(int(z[1:])-1 for z in anon.split('/'));full=[r for r in b['records']if tuple(r['pair'])==pair]+[r for r in extras[seed]if tuple(r['pair'])==pair]
   index={episode_id(r):(r['success'],r['total_t'],r['total_c'])for r in full}
   require(len(index)==64 and index=={r['episode_id']:(r['success'],r['total_t'],r['total_c'])for r in reference},'Refined stage/joint64 bank differs')
 result=pool_inputs(bundles,extras,mapping)
 source=root/'outputs/wp9_component_solver_20261207_v1/seed7000/FULL_TRAIN_PREDICTIONS.json'
 require(sha(source)=='0f2394fe49ab0c3920281bc005b427b04a9c2551a4482b6abcc530fcc65c166f','Frozen primary budget source changed')
 f=read(source);resources=[dict(resource_id=f'B{i+1}',D=float(q[0]),C=float(q[1]))for i,q in enumerate(f['queries'][-9:])]
 require(len({(q['D'],q['C'])for q in resources})==9,'Nine distinct primary budgets required')
 result['resources']=resources;result['source_budgets']=dict(source_seed=7000,sha256=sha(source),seed7001_D_differences_not_mixed=True)
 result['provenance']=dict(input_sha256=input_pins,source_cache_scope='TRAIN-only WP9 validated snapshots, atomic metadata/commits/scenarios rehashed',VAL_read=False)
 result['historical_costs']=data.unique_costs(list(bundles.values()))
 old_choices=old/'FROZEN_CHOICES.json';require(sha(old_choices)=='a63f435c1e221b83edb58f387011145e35c543241973d5ce8a97ba0a06c7ca28','Old TRAIN choices changed')
 prior=read(old_choices);result['prior_choice_diversity']={}
 for seed in(7000,7001):
  source=prior[f'seed{seed}'];counts={}
  for model in('K1','M0'):
   rows=[r for r in source['E2']if r['model']==model]
   functional={r['candidate']for r in rows if r['candidate']is not None}
   dual={r['dual_candidate']for r in rows if r['dual_candidate']is not None}
   counts[model]=dict(functional_distinct=len(functional),dual_distinct=len(dual),functional_and_dual_distinct=len(functional|dual))
  result['prior_choice_diversity'][str(seed)]=dict(counts=counts,source_best_K=source['best_K'],numeric_budgets_seed=seed)
 input_pins[str(old_choices)]=sha(old_choices)
 return result


def _kernels(bundle):
 A={f'O{i+1}':[]for i in range(7)};B={f'P{i+1}':[]for i in range(7)}
 for r in bundle['records']:
  i,j=r['pair'];A[f'O{i+1}'].append((bool(r['open_ok']),r['ta'],r['ca'],0 if r['open_ok']else None))
  if r['downstream']is not None:B[f'P{j+1}'].append(tuple(r['downstream']))
 nativeA={c:[(bool(r['success']),r['total_t'],r['total_c'],0 if r['success']else None)for r in rs]for c,rs in bundle['native']['open'].items()}
 nativeB={c:[(bool(r['success']),r['total_t'],r['total_c'])for r in rs]for c,rs in bundle['native']['pick'].items()}
 require(all(A.values())and all(nativeA.values())and all(nativeB.values()),'Missing required component bank')
 return {'K1':(A,B),'M0':(nativeA,nativeB)}


def _predict(kernels,resources):
 convolve=module('num').exact_cdf_convolution;query=[(q['D'],q['C'])for q in resources];out={}
 for model,(A,B)in kernels.items():
  out[model]={}
  for i,j in product(range(7),repeat=2):
   values=convolve(A[f'O{i+1}'],{0:B[f'P{j+1}']},query)
   out[model][pair_id(i,j)]=values.tolist()if np.isfinite(values).all()else None
 return out


def _choose(values,p=None):
 good={c:float(v)for c,v in values.items()if v is not None and math.isfinite(v)}
 if not good:return None,[],None
 top=max(good.values());ties=sorted(c for c,v in good.items()if abs(v-top)<=1e-12)
 return (ties[0]if p is None or top>=p else None),ties,top


def cap_validation(choices,predictions,measured,best_fixed,max_candidates=8):
 require(max_candidates==8,'Changed frozen cap')
 counts={m:Counter(c['candidate']for c in choices if c['model']==m and c['candidate'])for m in('K1','M0')}
 rank=lambda m:sorted(counts[m],key=lambda c:(-counts[m][c],c))
 tier1=rank('K1')[:4];cross=[c for c,v in predictions['K1'].items()if is_cross(c)and c not in measured and v is not None]
 cross.sort(key=lambda c:(-float(np.mean(predictions['K1'][c])),c))
 keep_cross=[c for c in tier1 if c in cross][:2]
 keep_cross+= [c for c in cross if c not in keep_cross][:max(0,2-len(keep_cross))]
 require(len(keep_cross)==2,'Cannot supply two supported genuinely unseen crossseed tests')
 provisional=set(tier1)|set(keep_cross)
 tier3=next((c for c in rank('M0')if c not in provisional),None)
 fixed={'O1/P1',best_fixed};require(None not in fixed,'Missing fixed control')
 reserved=fixed|set(keep_cross)|({tier3}if tier3 else set());selected=provisional|reserved
 removed=[]
 while len(selected)>max_candidates:
  optional=[c for c in tier1 if c in selected and c not in reserved]
  require(optional,'Eight-slot reserve rule cannot be fulfilled')
  smallest=min(counts['K1'][c]for c in optional);drop=max(c for c in optional if counts['K1'][c]==smallest)
  selected.remove(drop);removed.append(drop)
 return dict(candidates=sorted(selected),tier1_recommendations=tier1,reserved_unseen_cross=keep_cross,
             reserved_M0=tier3,reserved_fixed=sorted(fixed),removed_optional_K1=removed,
             frequency={m:dict(v)for m,v in counts.items()},unmeasured_choices_remain_unscorable=True)


def solve_train(bundle):
 resources=bundle['resources'];require(len(resources)==9,'Primary9resource grid changed')
 kernels=_kernels(bundle);predictions=_predict(kernels,resources);choices=[]
 for model,surface in predictions.items():
  for qi,q in enumerate(resources):
   for p in(.5,.75,None):
    cid,ties,value=_choose({c:None if v is None else v[qi]for c,v in surface.items()},p)
    choices.append(dict(model=model,query=dict(q,query_id=q['resource_id']+('_dual'if p is None else f'_p{p}'),p=p),candidate=cid,ties=ties,predicted_q=value,
                        chain_measured=cid in {r['cid']for r in bundle['records']}if cid else None,cross_seed=is_cross(cid)if cid else None))
 groups=defaultdict(list)
 for r in bundle['records']:groups[r['cid']].append(r)
 measured={cid:[sum(r['success']and r['total_t']<=q['D']and r['total_c']<=q['C']for r in rs)/len(rs)for q in resources]for cid,rs in groups.items()}
 best=sorted(measured,key=lambda c:(-float(np.mean(measured[c])),c))[0]
 selection=cap_validation(choices,predictions,set(groups),best)
 arr=np.asarray([[r['success'],r['total_t'],r['total_c']]for r in bundle['records']],float)[None,:,:]
 D,C=module('grid').grid_for(arr);gridresources=[dict(D=float(d),C=float(c))for d in D for c in C];gridpred=_predict(kernels,gridresources);fronts={}
 for model,surfaces in gridpred.items():
  good={c:v for c,v in surfaces.items()if v is not None};require(good,'Entire component model unsupported')
  env=np.max(np.asarray(list(good.values())),axis=0).reshape(len(D),len(C));fronts[model]={}
  for p in(.5,.75,.9):
   mask=module('grid').front_mask(env>=p)
   points=[]
   for i,j in zip(*np.where(mask)):
    qi=i*len(C)+j;top=max(v[qi]for v in good.values());ties=sorted(c for c,v in good.items()if abs(v[qi]-top)<=1e-12)
    points.append(dict(D=float(D[i]),C=float(C[j]),witnesses=[c for c,v in good.items()if v[qi]>=p],max_q=top,argmax_witnesses=ties,canonical_argmax_witness=ties[0]))
   fronts[model][str(p)]=points
 support={m:{c:'MISSING_DOWNSTREAM_ENTRY_BANK'if v is None else'SUPPORTED'for c,v in surfaces.items()}for m,surfaces in predictions.items()}
 frozen=dict(protocol='wp10a-frozen-component-choices-v1',plan_sha256=PLAN_SHA,queries=resources,choices=choices,
   predictions=predictions,prediction_support=support,fixed_controls=dict(original='O1/P1',best_measured_fixed=best),
   validation_candidates=selection['candidates'],validation_selection=selection,measured_combinations=sorted(groups),
   cross_unmeasured_validation=selection['reserved_unseen_cross'],crossseed_unmeasured_candidates=selection['reserved_unseen_cross'],
   mapping=copy.deepcopy(bundle['mapping']),grid=dict(D=D.tolist(),C=C.tolist()),predicted_fronts=fronts,
   parent_pre_VAL_exposure_audit_required=True,TRAIN_only=True,VAL_read=False)
 return dict(validation_candidates=selection['candidates'],mapping=bundle['mapping'],freeze_payload=frozen,
   predictions=predictions,choices=choices,predicted_fronts=fronts,coverage=bundle['coverage'],panel_check=bundle['panel_check'],
   diversity=dict(K1_distinct=len({r['candidate']for r in choices if r['model']=='K1'and r['candidate']}),
      M0_distinct=len({r['candidate']for r in choices if r['model']=='M0'and r['candidate']}),
      prior_separate_WP9_TRAIN_choices=bundle.get('prior_choice_diversity',{}),
      comparison_qualification='Each source has nine resources and p.5/.75 plus dual; seed7001 numerical D differs. This is descriptive, not identical-query matched improvement.',
      pooled_implementations_are_not_independent_training_replicates=True),
   model_support=dict(upstream_K1={c:len(rs)for c,rs in kernels['K1'][0].items()},downstream_K1={c:len(rs)for c,rs in kernels['K1'][1].items()}),
   best_measured_fixed_q=measured[best],original_duplicated_source_evidence_retained=True)


def score_validation(arr,layout,cids,frozen,*,B=2000,rng_seed=91071000):
 require(B==2000 and rng_seed==91071000,'Frozen statistics changed')
 require(frozen.get('plan_sha256')==PLAN_SHA and frozen.get('frozen_utc'),'Missing prospective fixed-choice freeze receipt')
 require(len(cids)==len(set(cids))and set(cids)==set(frozen['validation_candidates'])and len(cids)<=8,'Incomplete P5 subject set')
 x=np.asarray(arr,float);require(x.shape==(len(cids),64,3)and np.isfinite(x).all()and np.isin(x[:,:,0],[0,1]).all()and(x[:,:,1:]>=0).all(),'Invalid full64 joint bank')
 require(len(layout)==64 and len({(r['block'],r['lane'])for r in layout})==64,'Incomplete common paired layout')
 require({(r['block'],r['lane'])for r in layout}=={(b,l)for b in range(4)for l in range(16)},'Four16lane blocks required')
 require(all(r.get('scene')and r.get('initial',r.get('init'))for r in layout),'Missing scene/initial metadata')
 require(len({(r['scene'],r.get('initial',r.get('init')))for r in layout})==64,'Fresh panel must contain64unique initial configurations')
 require((x[:,:,1]<=400).all()and np.equal(x[:,:,1],np.floor(x[:,:,1])).all(),'Native execution control horizon differs')
 require(len(frozen['queries'])==9 and len({(q['D'],q['C'])for q in frozen['queries']})==9,'Distinct primary budget coverage differs')
 require(len(frozen['choices'])==54 and Counter(r['model']for r in frozen['choices'])=={'K1':27,'M0':27},'All frozen27labels per model required')
 stats=module('stats');rng=np.random.default_rng(rng_seed);scenes,w=stats.cluster_samples([r['scene']for r in layout],B,rng);blocks,bw=stats.cluster_samples([str(r['block'])for r in layout],B,rng)
 resources=frozen['queries'];D=np.array([q['D']for q in resources]);C=np.array([q['C']for q in resources]);events=(x[:,:,0,None]==1)&(x[:,:,1,None]<=D)&(x[:,:,2,None]<=C)
 observed=events.mean(axis=1);positions={q['resource_id']:i for i,q in enumerate(resources)};rows=[];regrets=[]
 for choice in frozen['choices']:
  cid=choice['candidate'];q=choice['query'];i=positions[q['resource_id']]
  if cid is None:rows.append(dict(choice,status='ABSTAIN',n=None,q_observed=None));continue
  if cid not in cids:rows.append(dict(choice,status='UNSCORABLE',n=None,q_observed=None));continue
  v=events[cids.index(cid),:,i];base=events[cids.index('O1/P1'),:,i];delta=v.astype(float)-base.astype(float)
  rows.append(dict(choice,status='SCORED',n=64,hits=int(v.sum()),q_observed=float(v.mean()),Original_hits=int(base.sum()),
     difference=float(delta.mean()),paired_scene95=stats.interval(delta,w),four_batch_sensitivity95=stats.interval(delta,bw)))
  regrets.append(dict(model=choice['model'],query_id=q['query_id'],regret_measured_subset=float(observed[:,i].max()-v.mean())))
 cross=[c for c in cids if is_cross(c)and c not in frozen['measured_combinations']];require(len(cross)>=2,'Fewer than two unseen crossseed subjects')
 primary=[];allboot=[];common=[]
 for cid in cross:
  ci=cids.index(cid);pred={m:frozen['predictions'][m][cid]for m in('K1','M0')}
  if any(v is None for v in pred.values()):primary.append(dict(cid=cid,status='MISSING_COMMON_PREDICTION',MAE=None));continue
  v=observed[ci];boot=w@events[ci].astype(float)/w.sum(axis=1)[:,None]
  errors={m:np.abs(np.asarray(p)-v)for m,p in pred.items()};diff=np.abs(np.asarray(pred['K1'])-boot).mean(axis=1)-np.abs(np.asarray(pred['M0'])-boot).mean(axis=1)
  primary.append(dict(cid=cid,status='COMMON_COVERAGE',MAE={m:float(e.mean())for m,e in errors.items()},
     K1_minus_M0_MAE=float(errors['K1'].mean()-errors['M0'].mean()),conditional_scene95=np.quantile(diff,[.025,.975]).tolist(),
     absolute_errors={m:e.tolist()for m,e in errors.items()},observed_q=v.tolist()))
  allboot.append(diff);common.append(cid)
 pooled=dict(status='UNDEFINED_NO_COMMON_COVERAGE',difference=None)
 if allboot:
  draws=np.mean(allboot,axis=0);point=np.mean([r['K1_minus_M0_MAE']for r in primary if r['status']=='COMMON_COVERAGE'])
  pooled=dict(status='DESCRIPTIVE_IMPLEMENTATION_AVERAGE',difference=float(point),conditional_scene95=np.quantile(draws,[.025,.975]).tolist(),common_candidates=common,denominator=len(common))
 secondary=[];best=frozen['fixed_controls']['best_measured_fixed'];bc=cids.index(best)
 for model in('K1','M0'):
  dual=[r for r in frozen['choices']if r['model']==model and r['query']['p']is None]
  if any(r['candidate']is None or r['candidate']not in cids for r in dual):secondary.append(dict(model=model,status='UNDEFINED_FULL_QUERY_COVERAGE_NOT_MEASURED',difference=None));continue
  adaptive=np.mean([events[cids.index(r['candidate']),:,positions[r['query']['resource_id']]]for r in dual],axis=0)
  fixed=events[bc].mean(axis=1);delta=adaptive-fixed
  secondary.append(dict(model=model,status='COMMON9_DUAL_RESOURCE_QUERIES',difference=float(delta.mean()),scene95=stats.interval(delta,w),four_batch_sensitivity95=stats.interval(delta,bw),baseline=best))
 return dict(protocol='wp10a-prospective-score-v1',query_scores=rows,crossseed_prediction=primary,
   primary_pooled_MAE_contrast=pooled,adaptive_vs_fixed_secondary=secondary,regret=regrets,
   native_success_counts={c:int(x[i,:,0].sum())for i,c in enumerate(cids)},candidate_ids=cids,n_per_candidate=64,
   cluster_count=dict(scene=len(scenes),process_block=len(blocks)),bootstrap_B=B,bootstrap_seed=rng_seed,
   fixed_before_VAL=True,conditional_on_frozen_TRAIN_fit=True,refit=False,reroute=False,old_scores_merged=False,
   limitations=['Lower relativeMAE does not establish absolute accuracy.','Pooled implementations are not independent training replicates.',
     'Pointwise scenecluster intervals, not simultaneous or universal guarantees.','No available-only adaptive mean; incomplete route families are undefined.',
     'New initializations in familiar21scene family, not sceneOOD.','Regret oracle is tested atmost8 subjects, not49catalogue.'])


def _write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x')as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def _csv(path,rows):
 with Path(path).open('x',newline='')as f:
  fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list,tuple))else v for k,v in r.items()})


def write_train_outputs(root,bundle,solved):
 root=Path(root).resolve();_bound(root);base=root/OUT;base.mkdir(parents=True,exist_ok=True)
 _write(base/'PANEL_CHECK.json',bundle['panel_check']);_write(base/'DATA_AUDIT.json',dict(bundle['audit'],provenance=bundle['provenance'],historical_costs=bundle['historical_costs']))
 _write(base/'CANDIDATE_MAPPING.json',solved['mapping']);_csv(base/'COVERAGE.csv',solved['coverage']);_csv(base/'POOLED_CHOICES.csv',solved['choices']);_write(base/'CHOICE_DIVERSITY.json',solved['diversity'])
 _write(base/'TRAIN_RESULTS.json',solved)
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,3,figsize=(14,8),squeeze=False);palette=plt.get_cmap('turbo')
 allcids=[pair_id(i,j)for i,j in product(range(7),repeat=2)];colors={c:palette(i/48)for i,c in enumerate(allcids)};seen={}
 for row,(model,fronts)in enumerate(solved['predicted_fronts'].items()):
  for col,p in enumerate((.5,.75,.9)):
   ax=axes[row,col]
   pts=fronts[str(p)]
   if pts:ax.plot([r['D']for r in pts],[r['C']for r in pts],'-',lw=1,color='#888')
   else:ax.text(.5,.5,'Empty empirical-model front',transform=ax.transAxes,ha='center',fontsize=9)
   for r in pts:
    cid=r['canonical_argmax_witness'];point=ax.scatter(r['D'],r['C'],marker='s'if is_cross(cid)else'o',s=32,color=colors[cid]);seen[cid]=point
   ax.set(xlabel='Total T (control steps)',ylabel='Robot contact (force-sum)',title=model+f'   p={p}');ax.grid(alpha=.2)
 if seen:fig.legend([seen[c]for c in sorted(seen)],sorted(seen),loc='lower center',ncol=min(8,len(seen)),fontsize=8)
 fig.suptitle('Pooled TRAIN model fronts; color: canonical argmax witness; square: cross-seed',fontsize=12);fig.tight_layout(rect=(0,.08,1,.95))
 for ext in('png','pdf'):
  target=base/('F1_pooled_fronts.'+ext);require(not target.exists(),'Exclusive figure exists');fig.savefig(target,dpi=180,bbox_inches='tight')
 plt.close(fig)
 return dict(status='TRAIN_OUTPUTS_WRITTEN_CHOICES_NOT_FROZEN',validation_candidates=solved['validation_candidates'],FROZEN_CHOICES_written=False)


def render(root=ROOT):
 """Render existing closed RESULTS only; no fitting, selection or bootstrap."""
 root=Path(root).resolve();base=root/OUT;state=read(base/'STATE.json')
 require(state.get('phase')=='COMPLETE_SCORED','WAIT: parent complete-scored gate absent')
 bind_plan(root=root);frozen=read(base/'FROZEN_CHOICES.json');result=read(base/'RESULTS.json')
 require(frozen['plan_sha256']==PLAN_SHA and frozen.get('frozen_utc'),'Missing prospective freeze')
 require(result['protocol']=='wp10a-prospective-score-v1'and result['fixed_before_VAL']and not result['refit']and not result['reroute'],'Wrong score protocol')
 require(set(result['candidate_ids'])==set(frozen['validation_candidates'])and result['n_per_candidate']==64,'Result subject coverage mismatch')
 expected={(r['model'],r['query']['query_id']):r for r in frozen['choices']}
 actual={(r['model'],r['query']['query_id']):r for r in result['query_scores']}
 require(len(expected)==len(actual)==54 and set(expected)==set(actual),'Not all27labels per model retained')
 for key,row in actual.items():
  chosen=expected[key];require(row['candidate']==chosen['candidate']and row['query']==chosen['query'],'Frozen choice changed in score')
  require(row['status']==('ABSTAIN'if row['candidate']is None else'SCORED'if row['candidate']in result['candidate_ids']else'UNSCORABLE'),'Missing/abstention status changed')
  if row['status']=='SCORED':require(row['n']==64 and row['q_observed']==row['hits']/64,'Failure denominator differs')
 target=base/'reports';require(not target.exists(),'Exclusive report directory already exists');target.mkdir()
 inputs={str(p):sha(p)for p in(base/'PLAN.json',base/'FROZEN_CHOICES.json',base/'RESULTS.json',base/'STATE.json')}
 for name in('ACTUAL_COSTS.json','EXECUTION_PLAN.json','OBSERVED_ARRAY.json'):
  if(base/name).exists():inputs[str(base/name)]=sha(base/name)
 _csv(target/'ALL_QUERY_SCORES.csv',result['query_scores']);_csv(target/'CROSSSEED_PREDICTION.csv',result['crossseed_prediction'])
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 colors={'K1':'#007f75','M0':'#c17a00'}
 fig,axes=plt.subplots(1,2,figsize=(11,4.8))
 for row in result['crossseed_prediction']:
  if row['status']!='COMMON_COVERAGE':continue
  for model in('K1','M0'):
   forecast=frozen['predictions'][model][row['cid']]
   axes[0].scatter(forecast,row['observed_q'],s=24,alpha=.7,color=colors[model],label=model)
  j=sum(1 for x in result['crossseed_prediction'][:result['crossseed_prediction'].index(row)]if x['status']=='COMMON_COVERAGE')
  lo,hi=row['conditional_scene95'];axes[1].plot([lo,hi],[j,j],color='#555');axes[1].scatter(row['K1_minus_M0_MAE'],j,color='#007f75')
 axes[0].plot([0,1],[0,1],'--',color='#777',lw=1);handles,labels=axes[0].get_legend_handles_labels();unique=dict(zip(labels,handles));axes[0].legend(unique.values(),unique.keys())
 axes[0].set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Frozen component forecast q',ylabel='Fresh64 empirical joint q',title='Unmeasured cross-seed pairs; all nine budgets')
 ids=[r['cid']for r in result['crossseed_prediction']if r['status']=='COMMON_COVERAGE'];axes[1].set_yticks(range(len(ids)),ids);axes[1].axvline(0,color='#777',lw=1)
 axes[1].set(xlabel='MAE(K1) − MAE(M0)',title='Conditional pointwise scene-cluster95% intervals')
 for ax in axes:ax.grid(alpha=.2)
 fig.tight_layout()
 for ext in('png','pdf'):fig.savefig(target/('F2_crossseed_prediction.'+ext),dpi=180,bbox_inches='tight')
 plt.close(fig)
 fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
 order=[r['query']['query_id']for r in frozen['choices']if r['model']=='K1']
 for ax,model in zip(axes,('K1','M0')):
  for i,qid in enumerate(order):
   r=actual[(model,qid)]
   if r['status']=='SCORED':
    lo,hi=r['paired_scene95'];ax.plot([i,i],[lo,hi],color=colors[model],lw=1);ax.scatter(i,r['difference'],s=22,color=colors[model])
   else:ax.text(i,0,'A'if r['status']=='ABSTAIN'else'U',ha='center',va='center',fontsize=8,color='#888')
  ax.axhline(0,color='#777',lw=.8);ax.set(ylabel='Joint q − Original',title=model+'; A=abstain, U=unmeasured (both null)');ax.grid(alpha=.2)
 axes[-1].set_xticks(range(len(order)),order,rotation=75,ha='right',fontsize=8);fig.tight_layout()
 for ext in('png','pdf'):fig.savefig(target/('F3_frozen_query_differences.'+ext),dpi=180,bbox_inches='tight')
 plt.close(fig)
 counts=Counter(r['status']for r in result['query_scores']);primary=result['primary_pooled_MAE_contrast']
 lines=['# 合并组件库：独立初始化验证','',f"实测 {len(result['candidate_ids'])} 个固定组合，每组合64回合。54个固定查询标签：{counts['SCORED']}个有实测、{counts['ABSTAIN']}个弃权、{counts['UNSCORABLE']}个未实测。",'',
 'K1使用实际Open交接条件下的经验Pick核；M0使用原生独立组件经验核。均先固定预测与组合，再收集这批验证；没有从验证重新拟合或改选。','',
 '| 未测过的跨训练种子组合 | K1 MAE | M0 MAE | K1−M0 | 场景簇95%区间 |','|---|---:|---:|---:|---|']
 for r in result['crossseed_prediction']:
  if r['status']=='COMMON_COVERAGE':lines.append(f"| {r['cid']} | {r['MAE']['K1']:.4f} | {r['MAE']['M0']:.4f} | {r['K1_minus_M0_MAE']:.4f} | {r['conditional_scene95']} |")
  else:lines.append(f"| {r['cid']} | 缺失 | 缺失 | 不可评分 | 无 |")
 lines+=['',f"共同覆盖组合的描述性MAE差：{primary.get('difference')}，区间 {primary.get('conditional_scene95')}。这只是这批固定实现的平均，并非独立训练种子重复。",'',
 '所有成功、失败与其资源消耗均保留。q为同一条轨迹上成功、T不超预算、C不超预算的联合事件；C为机器人接触force-sum，不能称能耗。',
 '较低相对MAE不等于绝对预测准确；区间只反映固定TRAIN拟合后的验证场景抽样不确定性。共享64初态来自熟悉的21场景家族，不是新场景OOD，也不是64独立场景。',
 '9个预算和同一预算不同p标签强相关，不是54次独立检验。缺失不补零；未覆盖全部路由时不报告可用查询均值。回溯regret仅比较实测至多8个组合，不是49组合oracle。','',
 '完整固定查询见 [ALL_QUERY_SCORES.csv](ALL_QUERY_SCORES.csv)，跨种子预测见 [CROSSSEED_PREDICTION.csv](CROSSSEED_PREDICTION.csv)。',
 '实付控制步与独立raw初始化计数见上级ACTUAL_COSTS.json；历史TRAIN采集成本见上级DATA_AUDIT.json。报告生成不增加物理交互。']
 (target/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
 (target/'SUMMARY_ZH.md').write_text('\n'.join(lines[:5])+f"\n\n共同覆盖MAE差(K1−M0)：{primary.get('difference')}。区间与限制见REPORT_ZH.md；不能仅据相对MAE宣称绝对准确。\n")
 (target/'REPORT_EN.md').write_text('# Pooled component catalogue: prospective validation\n\n'+f"Fixed subjects: {len(result['candidate_ids'])};64 episodes each. All54 pre-frozen query labels: {dict(counts)}.\n\n"+
 'K1 uses empirical Pick outcomes at actual successful Open handoffs; M0 uses native component outcomes. Joint q retains failures and same-trajectory T/contact costs. Forecasts and routes are frozen; no refit or rerouting.\n\n'+
 f"Descriptive common-cross-pair MAE contrast K1−M0: {primary.get('difference')}; conditional scene95% interval: {primary.get('conditional_scene95')}.\n\n"+
 'Lower relative MAE does not establish absolute accuracy. Implementations are not independent training replicates. Shared64 initializations belong to the familiar21-scene family; this is not scene OOD. Intervals are conditional on fixed training estimates, pointwise and approximate. Nine budget events and27 labels per model are correlated. Missing or abstained routes remain null; no available-only adaptive average. Retrospective regret is limited to at most8 tested subjects. Contact force-sum is not energy.\n\n'+
 'All query scores and cross-pair errors are in the CSV files; actual control/raw costs remain separately recorded in parent ACTUAL_COSTS.json. Reporting adds zero environment interactions.\n')
 files={str(p.relative_to(target)):sha(p)for p in sorted(target.iterdir())if p.is_file()}
 _write(target/'REPORT_MANIFEST.json',dict(protocol='wp10a-report-v1',inputs=inputs,files=files,source_sha256=sha(__file__),new_Env=0,bootstrap_recomputed=False))
 return dict(status='REPORTS_WRITTEN',files=len(files),manifest_sha256=sha(target/'REPORT_MANIFEST.json'))


def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--train',action='store_true');p.add_argument('--render',action='store_true');a=p.parse_args();bind_plan(root=a.root)
 if a.render:print(json.dumps(render(a.root)));return
 if not a.train:print(json.dumps(dict(status='PLAN_BOUND_NO_DATA_READ',PLAN_sha256=PLAN_SHA)));return
 bundle=load_pooled_train(a.root);solved=solve_train(bundle);print(json.dumps(write_train_outputs(a.root,bundle,solved)))


if __name__=='__main__':main()
