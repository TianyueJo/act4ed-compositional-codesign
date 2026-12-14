"""WP10 phasewise CPU analysis. All physical loading/freeze/launch belongs to parent.

Normalized native row: cid, scene, init, batch, lane, success, T, C,
timeout, contact_failure. Chain rows add open_cid, pick_cid, open_ok,
open_T/open_C, pick_present, pick_success, pick_T/pick_C. Failed prefixes
retain costs and must have pick_present=False and zero downstream cost.
No simulator/policy/checkpoint imports or old outcome loaders are called.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import copy
import csv
import hashlib
import importlib.util
import json
import math
import sys

import numpy as np

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT = Path('outputs/wp10_speed_dial_20261207_v1')
PINS = {
    'core': ('work/wp9_component_solver_20261207_v1/solver_core.py', 'aec3e22e53055ce218b8e728e54298763fc3407316a2d7fe16a9b7d8d9a15963'),
    'numeric': ('work/wp9_component_solver_20261207_v1/numeric_experiments.py', '26b434db78f9622037d7211be05389503494b9cdb907bf30a7135d4c54f2aa88'),
    'grid': ('work/wp2_feasibility_surface_20261207_v1/analyze.py', 'ebe4741f427ec8d0ba3c68b0d4b5300704cd697f409789e1f5070638157252c8'),
    'stats': ('work/localquick_original_val_report_20261207_v1/analyze.py', '9ed92b0581db67a05038677ec7f14b7c5c6a88bfa1666aa7ed41ef4e0fd17494'),
}
_MODULES = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dependency(name):
    rel, digest = PINS[name]; path = ROOT / rel
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Reviewed dependency changed: '+rel)
    if name not in _MODULES:
        if name == 'numeric':
            # Its pure numerical import expects this already reviewed module.
            sys.modules['solver_core'] = dependency('core')
        spec = importlib.util.spec_from_file_location('wp10_reviewed_'+name, path)
        m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
        spec.loader.exec_module(m); _MODULES[name] = m
    return _MODULES[name]


def context(row):
    return (str(row['scene']), str(row['init']), int(row['batch']), int(row['lane']))


def validate_bank(rows, n, *, chain=False):
    require(len(rows) == n and len({context(r) for r in rows}) == n, 'Missing/duplicate episode configuration')
    require(n in (32,64) and Counter(int(r['batch']) for r in rows) == {b:16 for b in range(n//16)}, 'Expected16lanes per process batch')
    require(all({int(r['lane']) for r in rows if int(r['batch'])==b} == set(range(16)) for b in range(n//16)), 'Lane coverage differs')
    for r in rows:
        require(r['success'] in (0,1,False,True), 'Native success must be binary')
        require(all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('T','C')), 'Invalid task resources')
        require(float(r['T']).is_integer() and r['T'] <= (400 if chain else 200), 'Changed native control-step horizon')
        require(r['timeout'] in (None,0,1,False,True) and r['contact_failure'] in (None,0,1,False,True), 'Invalid native failure reason flags')
        require(not r['success'] or not (r['timeout'] or r['contact_failure']), 'Success with terminal failure flag')
        if chain:
            require(r['open_ok'] in (0,1,False,True) and bool(r['open_ok']) == bool(r['pick_present']), 'Actual Open handoff/Pick presence differs')
            require(all(math.isfinite(float(r[k])) and float(r[k])>=0 for k in ('open_T','open_C','pick_T','pick_C')), 'Invalid stage resources')
            require(r['open_T'] <= 200 and r['pick_T'] <= 200, 'Changed200-step stage timeout')
            require(r['T'] == r['open_T'] + r['pick_T'], 'T_total differs from stage sum')
            require(math.isclose(r['C'], r['open_C']+r['pick_C'], rel_tol=1e-6, abs_tol=1e-5), 'C_total differs from stage sum')
            require(r['pick_present'] or (r['pick_T']==0 and r['pick_C']==0 and not r['pick_success']), 'Failed prefix fabricated downstream')
            require(not r['success'] or (r['open_ok'] and r['pick_success']), 'System success without native stages')
    return dict(n=n, failures=sum(not r['success'] for r in rows),
                timeouts=(sum(bool(r['timeout'])for r in rows)if all(r['timeout']is not None for r in rows)else None), contact_failures=(sum(bool(r['contact_failure'])for r in rows)if all(r['contact_failure']is not None for r in rows)else None),
                distinct_configurations=len({(r['scene'],r['init']) for r in rows}), process_blocks=n//16,
                failure_resources_retained=True)


def _library(library):
    """Accept the frozen author-owned P2 return schema without reselection."""
    incoming=library.get('modules',library)
    result={}
    for mid in ('open','pick'):
        v=incoming[mid]
        ids=list(v.get('selected_candidate_ids',v.get('candidate_ids',[])))
        baseline=v.get('baseline_candidate_id',v.get('original'))
        require(2<=len(ids)<=4 and len(ids)==len(set(ids)) and baseline==ids[0], 'P2 retained library needs Original first and degree-two support')
        original_metrics=v.get('all_summaries',v.get('metrics',{}));metrics={}
        for cid in ids:
            x=original_metrics[cid]
            metrics[cid]=dict(success_rate=float(x['success_rate']),mean_T=float(x.get('mean_t',x.get('mean_T'))),mean_C=float(x.get('mean_c',x.get('mean_C'))))
        result[mid]=dict(candidate_ids=ids,original=baseline,metrics=metrics)
    return dict(modules=result)


def _native(row):
    r=copy.deepcopy(row)
    aliases={'cid':('candidate_id','combination_id'),'scene':('build_config_name',),'init':('init_config_name',),'batch':('repeat','block'),
             'T':('total_t','duration_steps'),'C':('total_c','contact_cost'),'timeout':('timeout_failure',)}
    for dst,sources in aliases.items():
        if dst not in r:
            for source in sources:
                if source in r:r[dst]=r[source];break
    r.setdefault('timeout',None);r.setdefault('contact_failure',None)
    if isinstance(r.get('cid'),str)and '|'in r['cid']:
        a,b=r['cid'].split('|');r.setdefault('open_cid',a);r.setdefault('pick_cid',b)
    return r


def _banks(banks):
    return {cid:[_native(r)for r in rows]for cid,rows in banks.items()}


def pair_id(a,b):
    require('|'not in a and '|'not in b,'Module ID contains combination separator')
    return a+'|'+b


def fit_components(chain_banks,native_banks,library):
    """Actual pooled K1 prefix/downstream banks; no full-combination outcome table as model."""
    library=_library(library);chain_banks=_banks(chain_banks);native_banks={mid:_banks(bs)for mid,bs in native_banks.items()}
    opens=library['modules']['open']['candidate_ids'];picks=library['modules']['pick']['candidate_ids']
    A={c:[] for c in opens};B={c:[] for c in picks};measured=[]
    common=None
    for cid,rows in chain_banks.items():
        validate_bank(rows,64,chain=True);a,b=rows[0]['open_cid'],rows[0]['pick_cid']
        require(a in opens and b in picks and cid==pair_id(a,b),'Chain outside frozen retained library')
        require(all((r['open_cid'],r['pick_cid'],r['cid'])==(a,b,cid)for r in rows),'Mixed physical combination')
        panel={context(r)for r in rows}
        require(common is None or panel==common,'P3 calibration configurations differ');common=panel
        measured.append([a,b])
        for r in rows:
            A[a].append((bool(r['open_ok']),float(r['open_T']),float(r['open_C']),0 if r['open_ok'] else None))
            if r['pick_present']:B[b].append((bool(r['pick_success']),float(r['pick_T']),float(r['pick_C'])))
    require(all(sum(a==c for a,b in measured)>=2 for c in opens) and all(sum(b==c for a,b in measured)>=2 for c in picks),'Chain calibration violates sparse degree')
    native_A={};native_B={}
    for c in opens:
        rs=native_banks['open'][c];validate_bank(rs,64);require(all(r['cid']==c for r in rs),'Native Open identity differs');native_A[c]=[(bool(r['success']),float(r['T']),float(r['C']),0 if r['success'] else None)for r in rs]
    for c in picks:
        rs=native_banks['pick'][c];validate_bank(rs,64);require(all(r['cid']==c for r in rs),'Native Pick identity differs');native_B[c]=[(bool(r['success']),float(r['T']),float(r['C']))for r in rs]
    # Both sources share a finite proxy for model C=unlimited. VAL uses no bound.
    cap=max(r[2]for banks in(A,native_A)for rs in banks.values()for r in rs)+max(r[2]for banks in(B,native_B)for rs in banks.values()for r in rs)
    return dict(open_ids=opens,pick_ids=picks,measured_pairs=measured,
        kernels={'K1':dict(A=A,B=B),'M0':dict(A=native_A,B=native_B)},unlimited_model_C=float(cap),
        support={'upstream':{c:len(v)for c,v in A.items()},'downstream':{c:len(v)for c,v in B.items()}},
        assumption='Pooled empirical chain K1 models exchangeable predecessor effects; this is tested, not guaranteed sufficient',
        full_trajectory_failure_costs_retained=True)


def queries_from_train(chain_banks):
    chain_banks=_banks(chain_banks)
    good=[r for rows in chain_banks.values()for r in rows if r['success']]
    require(good,'No successful TRAIN chain: cannot invent resource quantiles')
    ds=np.quantile([r['T']for r in good],[.2,.5,.8]).tolist();cs=np.quantile([r['C']for r in good],[.5,.9]).tolist()+[None]
    resources=[dict(resource_id=f'D{i}_C{j}',D=float(d),C=c)for i,d in enumerate(ds)for j,c in enumerate(cs)]
    return dict(resources=resources,functionality=[dict(r,query_id=f"{r['resource_id']}_p{p}",p=p)for r in resources for p in(.5,.75,.9)],
                dual=[dict(r,query_id=r['resource_id']+'_dual',p=None)for r in resources],TRAIN_only=True,
                numerical_resource_count=len({(r['D'],r['C'])for r in resources}),
                unlimited_contact='C=null means no contact budget; finite empirical support proxy is used only within model convolution')


def predict_components(model,resources):
    convolve=dependency('numeric').exact_cdf_convolution
    qs=[(r['D'],model['unlimited_model_C']if r['C']is None else r['C'])for r in resources];output={};support={}
    for label,k in model['kernels'].items():
        output[label]={};support[label]={}
        for a in model['open_ids']:
            for b in model['pick_ids']:
                cid=pair_id(a,b);q=convolve(k['A'][a],{0:k['B'][b]},qs)
                output[label][cid]=q.tolist()if np.isfinite(q).all()else None
                support[label][cid]='SUPPORTED'if np.isfinite(q).all()else'MISSING_DOWNSTREAM_ENTRY_BANK'
    return dict(probabilities=output,support=support,exact_empirical=True,resources=copy.deepcopy(resources),no_joint_mean_product=True)


def _choose(values,p=None):
    good={c:q for c,q in values.items()if q is not None and math.isfinite(q)}
    if not good:return None,[],None
    best=max(good.values());ties=sorted(c for c,v in good.items()if abs(v-best)<=1e-12)
    return (ties[0]if p is None or best>=p else None),ties,best


def choose_queries(predictions,queries):
    positions={r['resource_id']:i for i,r in enumerate(queries['resources'])};choices=[]
    for model,surface in predictions['probabilities'].items():
        for q in queries['functionality']+queries['dual']:
            i=positions[q['resource_id']];values={c:None if v is None else v[i]for c,v in surface.items()};cid,ties,best=_choose(values,q['p'])
            choices.append(dict(model=model,query=copy.deepcopy(q),candidate=cid,tied_maxima=ties,predicted_q=best,
                                status='UNSUPPORTED'if best is None else'ABSTAIN'if cid is None else'SELECTED'))
    return choices


def select_switch_pairs(choices,predictions,max_pairs=10):
    require(max_pairs==10,'Switch-pair cap changed')
    rows=[r for r in choices if r['model']=='K1'and r['candidate']is not None];byresource={r['resource_id']:i for i,r in enumerate(predictions['resources'])};seen=set();pairs=[]
    for a,b in combinations(rows,2):
        q1,q2=a['query'],b['query'];r1=(q1['D'],q1['C']);r2=(q2['D'],q2['C'])
        if r1==r2 or a['candidate']==b['candidate']:continue
        key=tuple(sorted([(str(r1),a['candidate']),(str(r2),b['candidate'])]))
        if key in seen:continue
        seen.add(key);i=byresource[q1['resource_id']];j=byresource[q2['resource_id']];s=predictions['probabilities']['K1'];ca,cb=a['candidate'],b['candidate']
        margin1=s[ca][i]-s[cb][i];margin2=s[cb][j]-s[ca][j]
        c1=math.inf if q1['C']is None else q1['C'];c2=math.inf if q2['C']is None else q2['C']
        opposed=(q1['D']<q2['D']and c1>c2)or(q2['D']<q1['D']and c2>c1)
        pairs.append(dict(query1=copy.deepcopy(q1),query2=copy.deepcopy(q2),candidate1=ca,candidate2=cb,
                          TRAIN_margins=[margin1,margin2],opposed_resource_order=opposed,
                          both_TRAIN_margins_positive=margin1>1e-12 and margin2>1e-12))
    pairs.sort(key=lambda r:(not r['both_TRAIN_margins_positive'],not r['opposed_resource_order'],-min(r['TRAIN_margins']),r['query1']['query_id'],r['query2']['query_id']))
    return [dict(pair_id=f'SWITCH{i+1}',**r)for i,r in enumerate(pairs[:max_pairs])]


def train_freeze_payload(chain_banks,native_banks,library,*,graph=None,random_seed=91010500):
    """Return TRAIN-only content. Parent writes and seals it before creating VAL."""
    library=_library(library);chain_banks=_banks(chain_banks);native_banks={mid:_banks(bs)for mid,bs in native_banks.items()}
    models=fit_components(chain_banks,native_banks,library);queries=queries_from_train(chain_banks)
    if graph is not None:
        require(graph['status']=='FIXED_METADATA_DESIGN','P3 fixed degree-two graph unavailable')
        expected={e['combination_id']for e in graph['edges']};require(set(chain_banks)==expected,'P3 bank differs from frozen graph')
    predictions=predict_components(models,queries['resources']);choices=choose_queries(predictions,queries)
    A=library['modules']['open'];B=library['modules']['pick']
    fast=lambda m:min(m['candidate_ids'],key=lambda c:(m['metrics'][c]['mean_T'],c))
    stable=lambda m:min(m['candidate_ids'],key=lambda c:(-m['metrics'][c]['success_rate'],m['metrics'][c]['mean_C'],c))
    fixed_scores={c:None if p is None else float(np.mean(p))for c,p in predictions['probabilities']['K1'].items()}
    best,_,_=_choose(fixed_scores)
    baselines=dict(original=pair_id(A['original'],B['original']),all_fast=pair_id(fast(A),fast(B)),
                   all_reliable=pair_id(stable(A),stable(B)),best_single_fixed=best)
    selected={r['candidate']for r in choices if r['candidate']is not None}|{c for c in baselines.values()if c is not None}
    measured={pair_id(a,b)for a,b in models['measured_pairs']};allids=set(predictions['probabilities']['K1'])
    random_pool=sorted(allids-measured-selected);rng=np.random.default_rng(random_seed)
    random_ids=sorted(rng.choice(random_pool,size=min(2,len(random_pool)),replace=False).tolist())if random_pool else[]
    validation=sorted(selected|set(random_ids));require(len(validation)<=16,'P5 full-catalogue bound exceeded')
    arr=np.array([[[r['success'],r['T'],r['C']]for r in rs]for rs in chain_banks.values()],float)
    grid=dependency('grid').grid_for(arr);require(grid is not None,'No finite TRAIN grid')
    D,C=grid;resources=[dict(D=float(d),C=float(c))for d in D for c in C]
    gp=predict_components(models,resources);fronts={}
    for label,surface in gp['probabilities'].items():
        supported={c:v for c,v in surface.items()if v is not None}
        if not supported:fronts[label]=None;continue
        env=np.max(np.asarray(list(supported.values())),axis=0).reshape(len(D),len(C));fronts[label]={}
        for p in(.5,.75,.9):
            mask=dependency('grid').front_mask(env>=p);fronts[label][str(p)]=[
                dict(D=float(D[i]),C=float(C[j]),witnesses=sorted(c for c,v in supported.items()if v[i*len(C)+j]>=p))for i,j in zip(*np.where(mask))]
    return dict(protocol='wp10-TRAIN-component-freeze-v1',queries=queries,predictions=predictions,choices=choices,
        baselines=baselines,switch_pairs=select_switch_pairs(choices,predictions),validation_combinations=validation,
        random_unselected_unmeasured=random_ids,random_sampling_seed=random_seed,measured_combinations=sorted(measured),
        model_support=models['support'],grid=dict(D=D.tolist(),C=C.tolist()),model_fronts=fronts,
        original_components=copy.deepcopy(library),TRAIN_only=True,VAL_read=False,
        worst_P5_combinations=16,worst_P5_episodes=1024,
        primary_statistics=dict(B=2000,rng_seed=91010600,max_switch_pairs=10,max_directional_hypotheses=20,Holm_alpha=.05,
            primary='Both directions at different resource budgets must be positive and Holm rejected; different p alone cannot create crossing',
            pointwise_lower95_not_simultaneous_Holm_interval=True),
        parent_exposure_ledger_required=True,
        note='No actual savings before auditing physical exposure; K1 pooling is a finite model assumption, not interface sufficiency')


freeze_analysis=train_freeze_payload


def holm(pvalues,alpha=.05):
    require(all(math.isfinite(p)and 0<=p<=1 for p in pvalues),'Invalid pvalue')
    order=np.argsort(pvalues,kind='stable');adjusted=[None]*len(pvalues);running=0.
    for rank,index in enumerate(order):running=max(running,(len(order)-rank)*pvalues[index]);adjusted[index]=min(1.,running)
    return dict(adjusted=adjusted,reject=[p<=alpha for p in adjusted],family_size=len(pvalues),alpha=alpha)


def one_sided_cluster_test(delta,weights):
    """Centered cluster bootstrap under a zero-mean null; approximate, not exact.

    The uncentered alternative-law fraction P(delta_b<=0) is NOT used as a
    p-value. Basic lower bound and centered p use the same null-centered draws.
    """
    d=np.asarray(delta,float);w=np.asarray(weights,float);estimate=float(d.mean())
    require(w.ndim==2 and len(w)>0 and w.shape[1]==len(d)and np.isfinite(d).all()and np.isfinite(w).all()and(w>=0).all()and(w.sum(axis=1)>0).all(),'Paired bootstrap shape')
    draws=w@d/w.sum(axis=1);centered=draws-estimate
    p=(1+int(np.sum(centered>=estimate-1e-15)))/(len(draws)+1)
    return dict(difference=estimate,one_sided_basic_lower95=estimate-float(np.quantile(centered,.95)),
                p_one_sided_centered_bootstrap=p,positive_effect=estimate>0,
                approximate_cluster_test=True,finite_cluster_power_not_established=True)


def score_validation(val_banks,frozen,*,B=2000,rng_seed=91010600):
    require(B==2000 and rng_seed==91010600,'Frozen P6 resample budget changed')
    val_banks=_banks(val_banks)
    require(frozen.get('frozen_utc')and frozen.get('plan_sha256'),'Prospective freeze receipt required')
    require(len(frozen['switch_pairs'])<=10 and set(val_banks)==set(frozen['validation_combinations']),'Missing/extra P5 combination or primary pair cap')
    for rs in val_banks.values():validate_bank(rs,64,chain=True)
    ids=sorted(val_banks);keys=sorted(context(r)for r in val_banks[ids[0]])
    require(all(sorted(context(r)for r in rs)==keys for rs in val_banks.values()),'Unpaired prospective configurations')
    rows={c:[{context(r):r for r in rs}[k]for k in keys]for c,rs in val_banks.items()}
    stats=dependency('stats');rng=np.random.default_rng(rng_seed)
    scenes,weights=stats.cluster_samples([k[0]for k in keys],B,rng)
    blocks,bw=stats.cluster_samples([str(k[2])for k in keys],B,rng)
    events={}
    def event(cid,q):
        key=(cid,q['D'],q['C'])
        if key not in events:
            events[key]=np.array([bool(r['success'])and r['T']<=q['D']and(q['C']is None or r['C']<=q['C'])for r in rows[cid]])
        return events[key]
    primary=[]
    for pair in frozen['switch_pairs']:
        for direction,(q,good,other)in enumerate([(pair['query1'],pair['candidate1'],pair['candidate2']),(pair['query2'],pair['candidate2'],pair['candidate1'])],1):
            d=event(good,q).astype(float)-event(other,q).astype(float)
            primary.append(dict(pair_id=pair['pair_id'],direction=direction,query=copy.deepcopy(q),selected=good,comparison=other,
                **one_sided_cluster_test(d,weights),four_batch_sensitivity95=stats.interval(d,bw)))
    correction=holm([r['p_one_sided_centered_bootstrap']for r in primary])
    for i,r in enumerate(primary):r.update(Holm_adjusted_p=correction['adjusted'][i],Holm_reject=correction['reject'][i])
    supported=[p['pair_id']for p in frozen['switch_pairs']if all(r['positive_effect']and r['Holm_reject']for r in primary if r['pair_id']==p['pair_id'])]
    query_scores=[];regret=[]
    for choice in frozen['choices']:
        cid=choice['candidate'];q=choice['query']
        if cid is None:query_scores.append(dict(choice,status=choice['status'],n=None,hits=None,q_observed=None));continue
        v=event(cid,q);best=max(float(event(c,q).mean())for c in ids)
        query_scores.append(dict(choice,status='SCORED',n=64,hits=int(v.sum()),q_observed=float(v.mean()),scene95=stats.interval(v,weights)))
        regret.append(dict(model=choice['model'],query_id=q['query_id'],regret_within_measured_P5_subset=best-float(v.mean())))
    adaptive=[]
    for model in('K1','M0'):
        dual=[c for c in frozen['choices']if c['model']==model and c['query']['p']is None]
        if any(c['candidate']is None for c in dual):adaptive.append(dict(model=model,status='UNDEFINED_INCOMPLETE_DUAL_COVERAGE'));continue
        vector=np.mean([event(c['candidate'],c['query'])for c in dual],axis=0)
        for name,cid in frozen['baselines'].items():
            if cid is None:adaptive.append(dict(model=model,baseline=name,status='UNDEFINED_BASELINE'));continue
            fixed=np.mean([event(cid,c['query'])for c in dual],axis=0);d=vector-fixed
            adaptive.append(dict(model=model,baseline=name,scope='Equal weight9resource queries, dual-max objective; not available-only functionality average',
                difference=float(d.mean()),scene_difference95=stats.interval(d,weights),four_batch_sensitivity95=stats.interval(d,bw),
                noninferiority_established=False))
    resources=frozen['queries']['resources'];held=sorted(set(ids)-set(frozen['measured_combinations']));accuracy=dict(heldout_combinations=held,source='Not present in frozen P3 sparse banks; parent must additionally certify complete historical physical exposure ledger')
    unique_positions=list(dict(((q['D'],q['C']),i)for i,q in enumerate(resources)).values());accuracy['distinct_resource_count']=len(unique_positions)
    if held:
        observed=np.array([[event(c,q).mean()for q in resources]for c in held]);pred={}
        common=[i for i,c in enumerate(held)if all(frozen['predictions']['probabilities'][m][c]is not None for m in('K1','M0'))]
        accuracy.update(common_prediction_candidates=[held[i]for i in common],missing_common_predictions=[c for i,c in enumerate(held)if i not in common],common_coverage=f'{len(common)}/{len(held)}')
        for model in('K1','M0'):
            values=[frozen['predictions']['probabilities'][model][held[i]]for i in common]
            pred[model]=np.asarray(values,float)if values else None
        if common:
            observed=observed[common][:,unique_positions];pred={m:p[:,unique_positions]for m,p in pred.items()}
            diff=float(np.abs(pred['K1']-observed).mean()-np.abs(pred['M0']-observed).mean())
            e=np.array([[event(held[i],q)for q in resources]for i in common],float)
            boot=(np.einsum('bn,cqn->bcq',weights,e)/weights.sum(axis=1)[:,None,None])[:,:,unique_positions]
            draws=np.abs(pred['K1'][None]-boot).mean(axis=(1,2))-np.abs(pred['M0'][None]-boot).mean(axis=(1,2))
            accuracy.update(status='COMMON_COVERAGE',MAE={m:float(np.abs(p-observed).mean())for m,p in pred.items()},
                K1_minus_M0_MAE=diff,conditional_VAL_scene95=np.quantile(draws,[.025,.975]).tolist(),
                per_combination=[dict(candidate=held[k],observed_q=observed[j].tolist(),prediction={m:p[j].tolist()for m,p in pred.items()},MAE={m:float(np.abs(p[j]-observed[j]).mean())for m,p in pred.items()})for j,k in enumerate(common)],
                qualification='Conditional on frozen TRAIN fit; does not include TRAIN/kernel estimation uncertainty')
        else:accuracy.update(status='MISSING_COMMON_PREDICTIONS',MAE=None)
    else:accuracy.update(status='NO_TRAIN_UNMEASURED_P5_SUBJECTS',MAE=None)
    D=frozen['grid']['D'];C=frozen['grid']['C'];fronts={}
    coords=[dict(D=d,C=c)for d in D for c in C];mat=np.array([[event(cid,q).mean()for q in coords]for cid in ids]);env=mat.max(axis=0).reshape(len(D),len(C))
    for p in(.5,.75,.9):
        mask=dependency('grid').front_mask(env>=p);fronts[str(p)]=[dict(D=D[i],C=C[j],witnesses=[ids[k]for k in range(len(ids))if mat[k,i*len(C)+j]>=p])for i,j in zip(*np.where(mask))]
    return dict(protocol='wp10-prospective-P6-v1',primary=primary,Holm=correction,supported_switch_pairs=supported,
        requirement_dependent_composition_supported=bool(supported),all_query_scores=query_scores,
        adaptive_dual_vs_fixed_secondary=adaptive,regret=regret,unmeasured_component_prediction=accuracy,
        VAL_measured_subset_fronts=fronts,cluster_count=dict(scene=len(scenes),process_blocks=len(blocks)),
        bootstrap_replicates=B,bootstrap_seed=rng_seed,all_failures_in_denominator=True,native_predicates_changed=False,
        old_scores_merged=False,VAL_rerouting=False,not_worse_claim=False,
        limitations=['21scene/64state power is not established; no fixed15pp detection guarantee.',
            'Centered cluster bootstrap/Holm are approximate finite-cluster inference, not a universal guarantee.',
            'One-sided basic95 lower bounds are pointwise, not simultaneous Holm-adjusted confidence bounds.',
            'No significant improvement is not evidence of noninferiority or equivalence.',
            'One public parent with action wrappers is not independent RL training replication.',
            'P5 oracle/front use only measured P5 subjects; no full-catalogue optimum if coverage is incomplete.'])


def _write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as handle:json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')


def _csv(path,rows):
    rows=list(rows)
    with Path(path).open('x',newline='')as handle:
        fields=list(dict.fromkeys(k for r in rows for k in r));writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list,tuple))else v for k,v in r.items()})


def write_train_outputs(root,frozen):
    """Parent invokes before sealing P4 choices; does not write the freeze itself."""
    require(frozen['protocol']=='wp10-TRAIN-component-freeze-v1'and frozen['TRAIN_only']and not frozen['VAL_read'],'Wrong P4 content')
    out=Path(root)/OUT/'P4_TRAIN';require(not out.exists(),'Exclusive P4 TRAIN output already exists');out.mkdir(parents=True)
    _write(out/'TRAIN_COMPONENT_PREDICTIONS.json',frozen);_csv(out/'ALL_FROZEN_CHOICE_CONTENT.csv',frozen['choices']);_csv(out/'SWITCH_PAIR_CONTENT.csv',frozen['switch_pairs'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,7),squeeze=False)
    ids=sorted(frozen['predictions']['probabilities']['K1']);palette=plt.get_cmap('turbo');colors={cid:palette(i/max(1,len(ids)-1))for i,cid in enumerate(ids)};seen={}
    for row,(model,fronts)in enumerate(frozen['model_fronts'].items()):
        for col,p in enumerate((.5,.75,.9)):
            ax=axes[row,col];pts=[]if fronts is None else fronts[str(p)]
            if not pts:ax.text(.5,.5,'Empty / unsupported',transform=ax.transAxes,ha='center',fontsize=9)
            else:
                ax.plot([r['D']for r in pts],[r['C']for r in pts],color='#888',lw=1)
                for point in pts:
                    cid=min(point['witnesses']);marker=ax.scatter(point['D'],point['C'],color=colors[cid],s=25);seen[cid]=marker
            ax.set(title=model+f' p={p}',xlabel='Total T (control steps)',ylabel='Contact force-sum');ax.grid(alpha=.2)
    if seen:fig.legend([seen[c]for c in seen],[c.replace('open_original__','O:').replace('pick_original__','P:').replace('|',' → ')for c in seen],loc='lower center',ncol=min(4,len(seen)),fontsize=7)
    fig.suptitle('P4 empirical component-model fronts; color: canonical threshold witness',fontsize=11);fig.tight_layout(rect=(0,.12,1,.95))
    for ext in('png','pdf'):fig.savefig(out/('F1_model_fronts.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    return dict(status='P4_TRAIN_CONTENT_WRITTEN_NOT_FROZEN',new_Env=0,files=len(list(out.iterdir())))


def write_pilot_report(root,pilot_result,rows):
    """Publish supplied closed P1 result/rows, including a hard negative stop.

    rows is {open:{dialCID:[16 or32 native rows]},pick:{...}}. Incomplete
    smoke/runtime-stop banks remain explicitly partial. Raw aliases remain
    separate in pilot_result's implementation checks; never in the library.
    """
    banks={mid:_banks(v)for mid,v in rows.items()};require(set(banks)=={'open','pick'},'Both pilot module banks required')
    summary=[]
    for mid,groups in banks.items():
        expected={f'{mid}_original__{x}'for x in('scale0.6','scale0.8','scale1.0','scale1.25','smooth0.5')}
        require(set(groups)<=expected,'Foreign/raw alias in pilot dial library')
        for cid,rs in groups.items():
            require(len(rs)in(16,32),'Only a complete smoke16 or full32 native bank can be published')
            if len(rs)==32:audit=validate_bank(rs,32)
            else:
                require(len({context(r)for r in rs})==16 and {int(r['lane'])for r in rs}==set(range(16)),'Incomplete16lane smoke bank')
                require(all(r['success']in(0,1,False,True)and all(math.isfinite(float(r[k]))and float(r[k])>=0 for k in('T','C'))for r in rs),'Invalid partial pilot resources')
                require(len({int(r['batch'])for r in rs})==1 and all(float(r['T']).is_integer()and r['T']<=200 for r in rs),'Partial pilot native horizon/block differs')
                audit={k:(sum(bool(r[f])for r in rs)if all(r[f]is not None for r in rs)else None)for k,f in(('timeouts','timeout'),('contact_failures','contact_failure'))}
            require(all(r['cid']==cid for r in rs),'Pilot candidate identity differs')
            summary.append(dict(module=mid,candidate=cid,n=len(rs),successes=sum(bool(r['success'])for r in rs),mean_T=float(np.mean([r['T']for r in rs])),mean_C=float(np.mean([r['C']for r in rs])),**{k:audit[k]for k in('timeouts','contact_failures')}))
    complete=len(summary)==10 and all(r['n']==32 for r in summary)
    target=Path(root)/OUT/'P1_reports';require(not target.exists(),'Exclusive pilot report already exists');target.mkdir(parents=True)
    _write(target/'P1_FIXED_GATE_RESULT.json',pilot_result);_csv(target/'P1_NATIVE_ALL_DIALS.csv',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.8));palette=plt.get_cmap('tab10')
    for ax,mid in zip(axes,('open','pick')):
        points=[r for r in summary if r['module']==mid]
        for i,r in enumerate(points):
            ax.scatter(r['mean_T'],r['mean_C'],color=palette(i),s=45)
            label=r['candidate'].split('__')[-1]+f"  {r['successes']}/{r['n']}"
            ax.annotate(label,(r['mean_T'],r['mean_C']),xytext=(7,8+12*i),textcoords='offset points',fontsize=8,
                        arrowprops=dict(arrowstyle='-',color='#888',lw=.5))
        ax.set(title=mid,xlabel='All-episode mean T (control steps)',ylabel='All-episode mean contact force-sum');ax.grid(alpha=.2);ax.margins(.2)
    fig.suptitle('P1 fixed native effect-size gate; failures included; not chain validation');fig.tight_layout()
    for ext in('png','pdf'):fig.savefig(target/('F1_pilot_native.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    status=pilot_result.get('status',pilot_result.get('phase','UNKNOWN'))
    lines=['# Speed-dial P1 原生试验','',f'固定门槛状态：`{status}`。','',
       f"固定5×2×32完整覆盖：{complete}。缺失/尚未运行的组件不填零；只有完整P1才能解释trade-off门槛。",'',
       '| 模块 | 动作方案 | 成功数/n | 全回合mean T | 全回合mean C |','|---|---|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['module']} | {r['candidate'].split('__')[-1]} | {r['successes']}/{r['n']} | {r['mean_T']:.3f} | {r['mean_C']:.3f} |")
    lines+=['','该门槛只是事先固定的原生效果幅度检查。若在smoke/运行阶段失败，结果是实施检查未完成或失败，不是PILOT_NEGATIVE的科学阴性。失败和资源都保留；相同初始化元数据不等于逐位相同物理轨迹。scale1.0/raw alias宽检查不是等价、不劣或长期硬件修复认证。',
       '若P1为negative或实施检查失败，后续组件组合与独立VAL不执行，不能将停止解释成已经验证没有任何trade-off。表中均值不能代替未来同轨迹joint(T,C)约束；C不是能耗。','',
       '本报告只发布传入的已封闭P1文件；零新环境步、零拟合。实付控制/raw初始化账仍由父流程保留。']
    (target/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n');(target/'SUMMARY_ZH.md').write_text('\n'.join(lines[:4])+'\n')
    (target/'REPORT_EN.md').write_text('# Speed-dial native P1 pilot\n\n'+f'Fixed gate status: `{status}`.\n\n'+
       f'Complete five-dials×two-modules×32coverage: {complete}. Missing or not-run subjects are not zero. A smoke/runtime failure is incomplete/failed implementation evidence, not a scientific negative pilot. Raw Original aliases remain separate implementation controls. Broad alias checks do not establish equivalence/noninferiority. A negative/failed implementation gate stops later phases; it is not evidence that no possible trade-off exists. Native mean-resource effects do not validate chain composition or joint chance constraints. Contact force-sum is not energy. No new simulator interactions or refitting were performed by this report.\n')
    _write(target/'REPORT_MANIFEST.json',dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in target.iterdir()if p.is_file()},new_Env=0))
    return dict(status='P1_REPORTS_WRITTEN',gate_status=status,complete_native_10x32=complete,new_Env=0)


def render(root=ROOT):
    """Read existing completed P6 only; no refit/reselection/bootstrap."""
    base=Path(root)/OUT
    def read(name):return json.loads((base/name).read_text())
    state=read('STATE.json');require(state.get('phase')=='COMPLETE_SCORED','WAIT: P6 physical/scoring closure incomplete')
    frozen=read('FROZEN_CHOICES.json');result=read('RESULTS.json')
    require(frozen.get('frozen_utc')and frozen.get('plan_sha256'),'P4 freeze receipt absent')
    require(result['protocol']=='wp10-prospective-P6-v1'and not result['VAL_rerouting']and not result['old_scores_merged'],'Wrong P6 protocol')
    expected={(r['model'],r['query']['query_id']):r for r in frozen['choices']};actual={(r['model'],r['query']['query_id']):r for r in result['all_query_scores']}
    require(len(expected)==len(actual)==72 and set(expected)==set(actual),'All72fixed labels required')
    require(all(r['candidate']==expected[k]['candidate']and r['query']==expected[k]['query']for k,r in actual.items()),'Frozen choices changed')
    require(all(r['n']==64 and r['q_observed']==r['hits']/64 for r in actual.values()if r['status']=='SCORED'),'Joint64failure denominator differs')
    target=base/'reports';require(not target.exists(),'Exclusive P6 report already exists');target.mkdir()
    _csv(target/'ALL_QUERY_SCORES.csv',result['all_query_scores']);_csv(target/'PRIMARY_SWITCH_DIRECTIONS.csv',result['primary']);_csv(target/'ADAPTIVE_VS_FIXED_SECONDARY.csv',result['adaptive_dual_vs_fixed_secondary'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.8));primary=result['primary']
    if primary:
        labels=[]
        for i,r in enumerate(primary):
            axes[0].plot([r['one_sided_basic_lower95'],r['difference']],[i,i],color='#007f75');axes[0].scatter(r['difference'],i,color='#007f75',s=24)
            labels.append(r['pair_id']+'/'+str(r['direction'])+(' *'if r['Holm_reject']else''))
        axes[0].set_yticks(range(len(labels)),labels,fontsize=8)
    else:axes[0].text(.5,.5,'No frozen resource-switch hypotheses',transform=axes[0].transAxes,ha='center',fontsize=9)
    axes[0].axvline(0,color='#777',lw=1);axes[0].set(xlabel='Selected − alternative joint q',title='Pointwise one-sided95% basic lower → estimate\n* Holm rejection is separate from this bound')
    accuracy=result['unmeasured_component_prediction']
    if accuracy['status']=='COMMON_COVERAGE':
        for r in accuracy['per_combination']:
            for model,color in(('K1','#007f75'),('M0','#c17a00')):axes[1].scatter(r['prediction'][model],r['observed_q'],s=24,color=color,label=model)
        handles,labels=axes[1].get_legend_handles_labels();u=dict(zip(labels,handles));axes[1].legend(u.values(),u.keys())
    else:axes[1].text(.5,.5,accuracy['status'],transform=axes[1].transAxes,ha='center',fontsize=8,wrap=True)
    axes[1].plot([0,1],[0,1],'--',color='#777',lw=1);axes[1].set(xlim=(-.03,1.03),ylim=(-.03,1.03),xlabel='Frozen component q forecast',ylabel='Fresh64 empirical joint q',title='TRAIN-unmeasured P5 subjects only')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout()
    for ext in('png','pdf'):fig.savefig(target/('F2_primary_and_predictions.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    counts=Counter(r['status']for r in result['all_query_scores']);supported=result['supported_switch_pairs'];lines=[
      '# Speed-dial co-design：独立验证','',f"固定72查询标签：{dict(counts)}。双资源方向均为正且通过同一Holm家族的预算切换对：{supported or '未检出'}。",'',
      '主检验要求不同资源预算下，组合A胜B且另一预算下B胜A；只改p不改变同一轨迹事件q，不构成预算切换证据。最多10对、20方向统一Holm。逐点单侧95%基本下界和Holm校正p分别标注，不能把下界称为同时置信保证。','',
      f"未测组合预测状态：{accuracy['status']}，共同覆盖：{accuracy.get('common_coverage','不适用')}，MAE：{accuracy.get('MAE')}。",'',
      '未检出不是不存在，也不是不劣或等价。64初态/约21场景簇的检验能力未获保证；场景bootstrap和Holm都是有限样本近似。4个过程批次的区间只作独立敏感性，不作为另一次确认。',
      'K1池化实际交接后的组件增量核；M0使用原生独立组件。均保留上游失败和联合(T,C)资源，不能用资源均值或成功率乘积替代同轨迹联合事件。',
      '预测误差区间条件于固定TRAIN核，没有包含重新训练或核估计的不确定性；较低相对MAE不保证绝对准确。2×n库的degree-two图已全测时，未测组合预测检验明确不适用。',
      '不同动作包装器共享一个公开父策略，不是独立RL训练重复。C是接触force-sum，不是能耗。回溯前沿/oracle限实际P5子库。所有查询、失败及弃权均保留；不报告可用查询均值来替代完整路由目标。','',
      '完整查询见 [ALL_QUERY_SCORES.csv](ALL_QUERY_SCORES.csv)，主方向见 [PRIMARY_SWITCH_DIRECTIONS.csv](PRIMARY_SWITCH_DIRECTIONS.csv)，固定组对照见 [ADAPTIVE_VS_FIXED_SECONDARY.csv](ADAPTIVE_VS_FIXED_SECONDARY.csv)。',
      '物理实付控制步和raw初始化分别由上级ACTUAL_COSTS记录；报告不新增环境交互。']
    (target/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n');(target/'SUMMARY_ZH.md').write_text('\n'.join(lines[:5])+'\n')
    (target/'REPORT_EN.md').write_text('# Speed-dial component co-design: prospective validation\n\n'+f"All72fixed labels: {dict(counts)}. Supported two-direction resource-switch pairs: {supported}.\n\n"+
      'The primary test requires positive paired effects at two different resource budgets and Holm rejection in both directions (at most20directions). Changing p alone cannot change the joint event q. Pointwise one-sided basic95% lower bounds are not simultaneous Holm intervals. Failure to reject is not noninferiority/equivalence or proof of no trade-off.\n\n'+
      f"Unmeasured-subject component prediction status: {accuracy['status']}; coverage {accuracy.get('common_coverage')}; MAE {accuracy.get('MAE')}. Intervals condition on the fixed TRAIN kernels; lower relative MAE need not imply accurate absolute predictions.\n\n"+
      'All failures and trajectory-resource costs remain in denominators. Contact force-sum is not energy. Shared public-parent wrappers are not independent RL replicates. Scene-cluster inference is approximate and no fixed15pp power is established. Process-block sensitivity is separate. Regret/front oracles are restricted to physically measured P5 subjects. No refit, rerouting or available-only route average is performed; reporting adds zero environment steps.\n')
    inputs={str(base/name):hashlib.sha256((base/name).read_bytes()).hexdigest()for name in('STATE.json','FROZEN_CHOICES.json','RESULTS.json')}
    for name in('PLAN.json','PLAN_P4.json','ACTUAL_COSTS.json'):
        if(base/name).exists():inputs[str(base/name)]=hashlib.sha256((base/name).read_bytes()).hexdigest()
    _write(target/'REPORT_MANIFEST.json',dict(inputs=inputs,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in target.iterdir()if p.is_file()},source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_Env=0,new_bootstrap=0))
    return dict(status='P6_REPORTS_WRITTEN',new_Env=0)
