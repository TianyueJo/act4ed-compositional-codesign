#!/usr/bin/env python3
"""Freeze four fixed TRAIN-only component forecasts before NEW independent VAL."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PLAN=HERE/'PLAN_v2.json'
PLAN_SHA='ca41fe81a3a7fabdd7ac527f1e2cef2a88e5dc0596ba344e19d14a9f7df888ef'
OUTPUT='outputs/wp5_forecast_freeze_20261207_v1'
WP1='work/wp1_prediction_hierarchy_20261207_v1/analyze.py'

def require(ok,text):
    if not ok:raise ValueError(text)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def write(p,data):
    with Path(p).open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def dependencies(root):
    require(sha(PLAN)==PLAN_SHA,'Frozen forecast PLAN changed');cfg=read(PLAN)
    for rel,digest in cfg['source_and_query_pins'].items():
        p=root/rel;require(not Path(rel).is_absolute() and '..' not in Path(rel).parts and p.resolve()==p,'Redirected source/query')
        # Actual forecast inputs are only the fixed TRAIN query files, never VAL.
        require(sha(p)==digest,'Pinned forecast source/query differs: '+rel)
    wp1=module('frozen_forecast_wp1',root/WP1);wp1.verified_plan()
    return cfg,wp1,wp1.dependency(root,'quick'),wp1.dependency(root,'native'),wp1.dependency(root,'compose')

def query_path(root,seed):
    require(seed in (7000,7001),'Unknown forecast seed')
    return root/f'outputs/wp2_feasibility_surface_20261207_v1/seed{seed}/FROZEN_NEW_QUERIES.json'

def inspect(root,seed,quick,loader):
    statuses=[quick.input_status(root,seed),loader.inspect(root,seed)]
    missing=[p for row in statuses for p in row['missing']]
    q=query_path(root,seed)
    if not q.is_file():missing.append(str(q))
    return dict(status='WAIT_COMPLETE_TRAIN_INPUTS' if missing else 'READY_TRAIN_FORECAST_NOT_COMPUTED',missing=missing,outcomes_read=False,old_VAL_read=False,new_VAL_read=False)

def custom_queries(value):
    require(value['status']=='FROZEN_TRAIN_ONLY_FUTURE_INDEPENDENT_VAL_REQUIRED' and value['old_queries_and_VAL_unchanged'] is True,'Not the frozen TRAIN-only WP2 query file')
    rows=[dict(query_id=q['id'],D=q['D'],C=q['C'],p_min=q['p_min']) for q in value['queries']]
    require(len(rows)==18 and len({q['query_id'] for q in rows})==18,'Exactly18 fixed query identities required')
    require({q['p_min'] for q in rows}=={.5,.75} and all(math.isfinite(q['D']) and math.isfinite(q['C']) and q['D']>=0 and q['C']>=0 for q in rows),'Invalid query resources')
    # Selection/scores inside the same TRAIN file are deliberately never used.
    return rows

def predict_all(wp1,quick,records,native,ids,mapping,queries):
    require(len(records)==256 and len({r['sample_id'] for r in records})==256,'Complete balanced16x16 SCREEN required')
    require(set(mapping)=={(i,j) for i in range(4) for j in range(4)},'Incomplete catalogue')
    counts={pair:sum(tuple(r['pair'])==pair for r in records) for pair in mapping}
    require(set(counts.values())=={16},'Unequal SCREEN measurements')
    rows=[]
    for fold in range(4):
        fit_pairs,held_pairs=quick.fold_pairs(fold)
        require(len(fit_pairs)==12 and len(held_pairs)==4 and not fit_pairs&held_pairs,'Bad frozen fold')
        fit=[r for r in records if tuple(r['pair']) in fit_pairs]
        fit_sha=hashlib.sha256(json.dumps(sorted(r['sample_id'] for r in fit)).encode()).hexdigest()
        for i,j in sorted(held_pairs):
            prefix=[r for r in fit if r['pair'][0]==i]
            downstream=[r for r in fit if r['pair'][1]==j and r['open_ok']]
            require(all(tuple(r['pair'])!=(i,j) for r in prefix+downstream),'Target own prefix/kernel contamination')
            preds=[wp1.native_prediction(native['open'][ids['open'][i]],native['pick'][ids['pick'][j]],queries)]
            preds += [quick.predict(prefix,downstream,model,queries,k=8,min_prefix=8,min_downstream=8) for model in quick.MODELS]
            require(tuple(p['model'] for p in preds)==tuple(wp1.MODELS),'Model order changed')
            for model_index,pred in enumerate(preds):
                if pred['probabilities'] is not None:
                    require(set(pred['probabilities'])=={q['query_id'] for q in queries} and all(math.isfinite(v) and -1e-12<=v<=1+1e-12 for v in pred['probabilities'].values()),'Invalid forecast probability')
                rows.append(dict(fold=fold,heldout_pair=[i,j],combination_id=mapping[i,j],open_candidate_id=ids['open'][i],pick_candidate_id=ids['pick'][j],model_label=f'M{model_index}',prediction=pred,chain_fit_combinations=0 if model_index==0 else 12,fit_pair_ids=[] if model_index==0 else [list(x) for x in sorted(fit_pairs)],fit_sample_ids_sha256=None if model_index==0 else fit_sha,target_own_chain_prefix_used=False,reference_outcomes_scored=False))
    require(len(rows)==64 and len({(r['combination_id'],r['model_label']) for r in rows})==64,'All16x4 predictions required')
    return rows

def forecast(root,seed,wp1,quick,loader,compose):
    queryfile=query_path(root,seed);querydata=read(queryfile);queries=custom_queries(querydata)
    records,chain_prov=quick.load_calibration(root,seed)
    cataloguefile=root/f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json';catalogue=read(cataloguefile)
    ids,mapping=quick._ordered_catalogue(catalogue)
    native={};native_prov={}
    for mid in ('open','pick'):
        native[mid],native_prov[mid],_=wp1.load_native_rows(root,seed,mid,loader,catalogue,compose)
    rows=predict_all(wp1,quick,records,native,ids,mapping,queries)
    return dict(protocol='wp2-newquery-prediction-freeze-v1',status='FROZEN_BEFORE_NEW_INDEPENDENT_VAL',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),study_seed=seed,queries=queries,query_source_path=str(queryfile),query_source_sha256=sha(queryfile),candidate_order=ids,predictions=rows,coverage={model:sum(r['prediction']['probabilities'] is not None for r in rows if r['model_label']==model) for model in ('M0','M1','M2','M3')},models=list(wp1.MODELS),training_provenance={'screen':chain_prov,'native':native_prov,'catalogue_path':str(cataloguefile),'catalogue_sha256':sha(cataloguefile)},information_limits=['All18budget queries use allSCREEN TRAIN outcomes including each fold heldout4; only kernel/prefix fitting excludes those4.','All16chain combinations and native banks were physically measured and paid. No12-combination acquisition saving.','Predictions cover all16;NEWVAL covers only already-frozen chosen/baseline union,not full16.','M0 native independent joint product is a diagnostic approximation,not a guarantee or physically paired bank.','Support distances/OODmass and abstention are preserved; probabilities are empirical.','Existing oldVAL never read;new independentVAL is still pending at forecast time,as root admission protocol requires.','No selected routes,candidates,budget queries or hyperparameters changed by forecasts.'],old_VAL_read=False,new_VAL_read=False,new_environment_interactions=0,new_policy_inference=0,new_updates=0,source_sha256=sha(__file__),plan_sha256=PLAN_SHA)

@contextmanager
def cpu_deadline(seconds):
    require(signal.getitimer(signal.ITIMER_REAL)[0]==0,'Active external timer');old=signal.getsignal(signal.SIGALRM)
    def expired(*_):raise TimeoutError('300s CPU forecast bound')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--seed',type=int,required=True,choices=(7000,7001));p.add_argument('--freeze',action='store_true');a=p.parse_args();root=a.root.resolve()
    try:
        cfg,wp1,quick,loader,compose=dependencies(root);state=inspect(root,a.seed,quick,loader)
        if state['missing']:print(json.dumps(state));return 75
        if not a.freeze:print(json.dumps(state));return 0
        out=root/OUTPUT/f'seed{a.seed}';require(out.resolve()==out and not out.exists(),'Exclusive new forecast output required')
        started=time.monotonic()
        with cpu_deadline(300):result=forecast(root,a.seed,wp1,quick,loader,compose)
        out.mkdir(parents=True);write(out/'FROZEN_PREDICTIONS.json',result)
        summary=dict(status=result['status'],created_utc=result['created_utc'],study_seed=a.seed,source_sha256=sha(__file__),plan_sha256=PLAN_SHA,forecast_sha256=sha(out/'FROZEN_PREDICTIONS.json'),query_sha256=result['query_source_sha256'],query_count=len(result['queries']),prediction_rows=len(result['predictions']),probability_cells=16*4*18,coverage=result['coverage'],elapsed_seconds=time.monotonic()-started,old_VAL_read=False,new_VAL_read=False,new_environment_interactions=0)
        write(out/'RESULT.json',summary);write(out/'MANIFEST.json',dict(source_sha256=sha(__file__),plan_sha256=PLAN_SHA,files={f.name:sha(f) for f in out.iterdir() if f.is_file()}))
        print(json.dumps(summary));return 0
    except TimeoutError as e:print(json.dumps(dict(status='CPU_TIMEOUT_NO_FORECAST',error=str(e))));return 124
    except Exception as e:print(json.dumps(dict(status='BLOCKED_INVALID_TRAIN_INPUTS',error=repr(e))));return 2
if __name__=='__main__':raise SystemExit(main())
