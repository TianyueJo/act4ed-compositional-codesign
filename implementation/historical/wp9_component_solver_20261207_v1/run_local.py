"""WP9 TRAIN and gated retrospective VAL, isolated CPU processes."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import argparse
import csv
import datetime
import hashlib
import importlib.util
import itertools
import json
import sys
import time
import numpy as np
import data_adapter as data
import solver_core as core
import numeric_experiments as num

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/wp9_component_solver_20261207_v1'
PLAN_SHA = '2e6e0129eaa1bc6033317fc8da5341658d5e98962283bfafbea605a95d6c7d39'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def clean(x):
    if isinstance(x, dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    if isinstance(x, Path): return str(x)
    return x
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(clean(x),f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def csv_write(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(clean(v)) if isinstance(v,(list,dict,tuple)) else clean(v) for k,v in row.items()})
def stable_choice(q):
    q=np.asarray(q,float);valid=np.flatnonzero(np.isfinite(q))
    return None if not len(valid) else int(valid[np.flatnonzero(q[valid]>=np.max(q[valid])-1e-12)[0]])
def cid(index): return f'O{index//4+1}/P{index%4+1}'


def frozen_budgets(seed):
    raw=read(ROOT/f'outputs/wp2_feasibility_surface_20261207_v1/seed{seed}/FROZEN_NEW_QUERIES.json')
    return raw


def find_queries(raw):
    """Read the pinned WP2 schema; do not derive new budget quantiles."""
    rows=raw if isinstance(raw,list) else raw.get('queries',raw.get('new_queries'))
    if rows is None:raise ValueError('Pinned WP2 query schema requires explicit adapter')
    output=[]
    for r in rows:
        q=r.get('query',r)
        output.append(dict(query_id=q.get('query_id',q.get('id')),D=float(q.get('D',q.get('duration_budget'))),
                           C=float(q.get('C',q.get('contact_budget'))),p=float(q.get('pmin',q.get('p_min',q.get('p'))))))
    budgets=[]
    for q in output:
        if (q['D'],q['C']) not in budgets:budgets.append((q['D'],q['C']))
    assert len(output)==18 and len(budgets)==9
    return output,np.asarray(budgets,float)


def grid(bundle):
    module_path=ROOT/'work/wp2_feasibility_surface_20261207_v1/analyze.py'
    spec=importlib.util.spec_from_file_location('wp9_grid_reference',module_path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    arr=[]
    for pair in num.PAIRS:
        rows=[r for r in bundle['records'] if tuple(r['pair'])==pair]
        arr.append([[r['success'],r['total_t'],r['total_c']] for r in rows])
    g=mod.grid_for(np.asarray(arr,float))
    if g is None:raise ValueError('No successful TRAIN trajectory: grid undefined')
    return g


def allocations(open_rows, resources):
    good=[r for r in open_rows if r[0]]
    if not good:return [np.array([[0.,0.]]) for _ in resources]
    T=np.quantile([r[1] for r in good],np.linspace(0,1,10))
    C=np.quantile([r[2] for r in good],np.linspace(0,1,10))
    return [np.asarray(list(itertools.product(np.unique(np.clip(T,0,d)),np.unique(np.clip(C,0,c))))) for d,c in resources]


def contract_surfaces(records,resources):
    results={};meta={}
    for K in (1,3,6):
        kernels=num.build_kernels(records,K);meta[f'K{K}']=dict(cuts=kernels['cuts'],fallback=kernels['fallback'])
        lower=np.full((16,len(resources)),np.nan);point=lower.copy();choices=[]
        for i,j in num.PAIRS:
            upstream=kernels['upstream'][i];bins=kernels['downstream'][j]
            alloc=allocations(upstream,resources)
            for name,target,mode in [('point',point,False),('lower',lower,True)]:
                answer=core.contract_values(upstream,bins,resources,alloc,lower=mode,
                    pooled=kernels['pools'][j],nominal_classes=range(K))
                target[4*i+j]=answer['values']
                # Save query certificates; grid values have no statistical certification.
                if len(resources)>=9:
                    for qi,certificate in enumerate(answer['results'][-9:]):
                        choices.append(dict(candidate=cid(4*i+j),mode=name,query_index=qi,evidence=certificate))
        results[f'K{K}']=dict(point=point,lower=lower,query_evidence=choices)
    return dict(surfaces=results,metadata=meta,guarantee=False,
        limits='Class-average nominal IID CP, not uniform-state or simultaneous confidence; maximization uncorrected.')


def pruning_check(records,queries):
    output={}
    for K in (1,3,6):
        kernel=num.build_kernels(records,K)
        banks={f'P{j+1}':kernel['downstream'][j] for j in range(4)}
        pools={f'P{j+1}':kernel['pools'][j] for j in range(4)}
        pruned=core.prune_last_stage(banks,range(K),pools=pools)
        survivors=pruned['retained']
        if survivors is None:raise ValueError('Core pruning return schema needs explicit adapter')
        surfaces={}
        for i,j in num.PAIRS:
            surfaces[cid(4*i+j)]=num.exact_cdf_convolution(kernel['upstream'][i],kernel['downstream'][j],queries)
        full=np.array(list(surfaces.values())).max(axis=0)
        keep={name:v for name,v in surfaces.items() if name.split('/')[1] in survivors}
        assert keep and np.allclose(np.array(list(keep.values())).max(axis=0),full,atol=1e-12,rtol=0)
        recovery=core.recover_argmax(surfaces,core.envelope(keep))
        output[f'K{K}']=dict(pruning={k:v for k,v in pruned.items() if k!='effective'},
            envelope_unchanged=True,queries_checked=len(queries),ties_recovered=True,
            recovered_argmax=recovery['argmax'])
    return output


def train(seed,bootstrap_seconds=1200):
    assert read(OUT/'CPU_TEST_RECEIPT.json')['status']=='PASS'
    data.bind_plan(PLAN_SHA)
    audit=read(OUT/'DATA_AUDIT.json')
    cache=next(x for x in audit['caches'] if x['kind']=='local_train' and x['seed']==seed)
    bundle=data.read_train_cache(cache['path'],cache['sha256'])
    D,C=grid(bundle);query_labels,budgets=find_queries(frozen_budgets(seed))
    ngrid=len(D)*len(C);queries=np.vstack([np.asarray(list(itertools.product(D,C))),budgets])
    records=bundle['records'];native=bundle['native']
    measured=num.measured(records,queries);predictions,meta=num.crossfit(records,native,queries)
    point=num.common_metrics(predictions,measured,D,C,ngrid)
    best=min((1,3,6),key=lambda K:(point[f'K{K}']['query_mae'] if point[f'K{K}']['query_mae'] is not None else float('inf'),K))
    out=OUT/f'seed{seed}'
    write(out/'E1_POINT.json',dict(seed=seed,D=D,C=C,queries=queries,query_labels=query_labels,
        predictions=predictions,measured=measured,point_metrics=point,folds=meta,best_K=best,
        crossfit_envelope_caveat='Candidate predictions come from different heldout-fit folds, not one deployable fitted library.'))
    csv_write(out/'E1_metrics.csv',[dict(seed=seed,model=m,**v) for m,v in point.items()])
    full={};fullmeta={}
    for m,K in zip(num.MODELS,(0,1,3,6)):
        full[m],fullmeta[m]=num.predict(records,native,queries,K)
    write(out/'FULL_TRAIN_PREDICTIONS.json',dict(seed=seed,D=D,C=C,queries=queries,
        query_labels=query_labels,best_K=best,predictions=full,measured=measured,kernel_meta=fullmeta))
    write(out/'PRUNING_CHECK.json',pruning_check(records,queries))
    contracts=contract_surfaces(records,queries)
    write(out/'CONTRACT_RESULTS.json',dict(seed=seed,D=D,C=C,queries=queries,**contracts))
    learning=num.learning_curve(records,native,queries,D,C,seed)
    write(out/'E5_RESULTS.json',dict(rows=learning,physical_cost_saved=0,already_measured_combinations=16))
    csv_write(out/'E5_learning_curve.csv',learning)
    boot=num.bootstrap(records,native,queries,D,C,seed,seconds=bootstrap_seconds)
    write(out/'E1_bootstrap.json',boot)
    write(out/'TRAIN_RESULTS.json',dict(seed=seed,D=D,C=C,queries=queries,query_labels=query_labels,
        predictions=predictions,measured=measured,point_metrics=point,best_K=best,bootstrap=boot,
        folds=meta,E5_rows=learning,counts=bundle['audit'],input_provenance=bundle['provenance'],costs=bundle['costs']))
    selections=[];contract_choices=[]
    for label in query_labels:
        bi=list(map(tuple,budgets)).index((label['D'],label['C']));qi=ngrid+bi
        for model in dict.fromkeys(['M0','K1',f'K{best}']):
            selected=stable_choice(full[model][:,qi]);q=None if selected is None else float(full[model][selected,qi])
            selections.append(dict(query=label,model=model,dual_candidate=None if selected is None else cid(selected),
                predicted_q=q,candidate=cid(selected) if q is not None and q>=label['p'] else None))
        oracle=stable_choice(measured[:,qi]);oq=float(measured[oracle,qi])
        selections.append(dict(query=label,model='whole_chain_train_table',dual_candidate=cid(oracle),predicted_q=oq,
            candidate=cid(oracle) if oq>=label['p'] else None))
        for K in (1,3,6):
            for mode in ('point','lower'):
                values=contracts['surfaces'][f'K{K}'][mode][:,qi];selected=stable_choice(values)
                bound=None if selected is None else float(values[selected])
                contract_choices.append(dict(query=label,model=f'K{K}',mode=mode,
                    candidate=cid(selected) if bound is not None and bound>=label['p'] else None,
                    best_candidate=None if selected is None else cid(selected),bound=bound))
    # Denominator is the separate N64 measured shortlist, never the N16 screen.
    ref=np.full((16,len(budgets)),np.nan)
    for name,rows in bundle['refinement_n64'].items():
        i,j=[int(x[1:])-1 for x in name.split('/')]
        for bi,(d,c) in enumerate(budgets):
            ref[4*i+j,bi]=np.mean([r['success'] and r['total_t']<=d and r['total_c']<=c for r in rows])
    write(out/'TRAIN_CHOICES.json',dict(seed=seed,E2=selections,E3=contract_choices,refinement_q=ref,
        refinement_candidates=list(bundle['refinement_n64']),budgets=budgets,best_K=best))
    print(json.dumps(dict(seed=seed,status='TRAIN_COMPLETE',best_K=best,bootstrap_completed=boot['completed'])),flush=True)


def paired_ci(diff,layout,rng,B=1000):
    clusters=sorted({r['scene'] for r in layout});sums=[];counts=[]
    for cluster in clusters:
        positions=[i for i,r in enumerate(layout) if r['scene']==cluster]
        sums.append(float(np.asarray(diff)[positions].sum()));counts.append(len(positions))
    draw=rng.integers(0,len(clusters),size=(B,len(clusters)))
    values=np.asarray(sums)[draw].sum(axis=1)/np.asarray(counts)[draw].sum(axis=1)
    return np.quantile(values,[.025,.975]).tolist()


def score_val(seed):
    data.bind_plan(PLAN_SHA);receipt=read(OUT/'FROZEN_CHOICES_RECEIPT.json')
    frozen=data.verify_freeze_receipt(receipt)
    assert frozen['plan_sha256']==PLAN_SHA
    bundle=data.load_val(seed,receipt,include_old=True);cohorts=bundle['cohorts']
    choices=frozen[f'seed{seed}'];rng=np.random.default_rng(91020000+seed);scores=[];contracts=[]
    def score(row,candidate,status_kind):
        label=row['query'];record=dict(row,candidate=candidate,status_kind=status_kind)
        if candidate is None:return dict(record,status='ABSTAIN',n=None,successes=None,q=None)
        cohort=next((cohorts[name] for name in ('new64','old64') if name in cohorts and candidate in cohorts[name]['cids']),None)
        if cohort is None:return dict(record,status='UNSCORABLE',n=None,successes=None,q=None)
        arr=cohort['array'];ci=cohort['cids'].index(candidate);baseline=cohort['cids'].index('O1/P1')
        event=(arr[:,:,0]==1)&(arr[:,:,1]<=label['D'])&(arr[:,:,2]<=label['C'])
        selected=event[ci];base=event[baseline];q=float(selected.mean())
        return dict(record,status='SCORED',cohort=cohort['cohort'],n=64,successes=int(selected.sum()),q=q,
            observed_meets_p=q>=label['p'],baseline_successes=int(base.sum()),baseline_q=float(base.mean()),
            difference=q-float(base.mean()),paired_scene95=paired_ci(selected.astype(float)-base.astype(float),cohort['layout'],rng))
    for row in choices['E2']:
        scores.append(score(row,row['candidate'],'functionality'))
        scores.append(score(row,row['dual_candidate'],'dual_max_function'))
    # Include fixed anchor for every query with the same primary cohort.
    for label in read(OUT/f'seed{seed}/E1_POINT.json')['query_labels']:
        scores.append(score(dict(query=label,model='fixed_O1P1'),'O1/P1','baseline'))
    for row in choices['E3']:contracts.append(score(row,row['candidate'],'nominal_contract'))
    out=OUT/f'seed{seed}'
    write(out/'VAL_RESULTS.json',dict(seed=seed,scores=scores,contracts=contracts,
        retrospective=True,new_simulation=0,cohort_policy=bundle['cohort_policy'],input_provenance={k:v['provenance'] for k,v in cohorts.items()}))
    csv_write(out/'E2_val_scores.csv',scores);csv_write(out/'E3_contracts.csv',contracts)
    print(json.dumps(dict(seed=seed,status='VAL_SCORED',scores=len(scores))),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['train','score']);p.add_argument('--seed',type=int,choices=[7000,7001],required=True)
    p.add_argument('--bootstrap-seconds',type=int,default=1200);a=p.parse_args()
    assert sha(OUT/'PLAN.json')==PLAN_SHA
    if a.phase=='train':train(a.seed,a.bootstrap_seconds)
    else:score_val(a.seed)

if __name__=='__main__':main()
