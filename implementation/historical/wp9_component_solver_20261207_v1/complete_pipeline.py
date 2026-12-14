"""File-only WP9 barrier: freeze TRAIN decisions, then score existing VAL."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import csv
import datetime
import hashlib
import json
import subprocess
import sys
import time
import numpy as np
import data_adapter as data
import close_experiment as close
import run_local as local

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/wp9_component_solver_20261207_v1'


def state(phase,**kwargs):
    value=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kwargs)
    p=OUT/'RUN_STATUS.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)


def score_close(receipt):
    data.bind_plan(local.PLAN_SHA)
    train=local.read(OUT/'close_s7000/TRAIN_RESULTS.json')
    val=data.load_close_val(7000,receipt)
    # Actual VAL counts are audited after, never before, the choices barrier.
    data.audit_counts(val)
    answer=close.score_e4(train,val,receipt)
    answer['input_provenance']=val['provenance']
    local.write(OUT/'close_s7000/VAL_RESULTS.json',answer)
    rows=[]
    for model,group in train['predictions'].items():
        for candidate,pred in group.items():
            for qi,q in enumerate(train['queries']):
                rows.append(dict(model=model,candidate=candidate,query_id=q['query_id'],
                    D=q['duration_budget'],C=q['contact_budget'],predicted_q=None if pred['q'] is None else pred['q'][qi]))
    local.csv_write(OUT/'close_s7000/E4_predictions.csv',rows)
    return answer


def validate_contracts(seed):
    out=OUT/f'seed{seed}'
    full=local.read(out/'FULL_TRAIN_PREDICTIONS.json');ct=local.read(out/'CONTRACT_RESULTS.json')
    checks={}
    for model,surface in ct['surfaces'].items():
        p=np.array(surface['point'],float);l=np.array(surface['lower'],float)
        q=np.array(full['predictions'][model],float)
        common=np.isfinite(p)&np.isfinite(l)&np.isfinite(q)
        if not np.all(l[common]<=p[common]+1e-12):raise ValueError('Nominal lower exceeds point contract')
        if not np.all(p[common]<=q[common]+1e-12):raise ValueError('Point contract exceeds exact class-kernel convolution')
        checks[model]=dict(checked_cells=int(common.sum()),lower_le_point=True,point_le_composition=True)
    local.write(out/'CONTRACT_VALIDATION.json',checks)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='close-score':
        score_close(local.read(OUT/'FROZEN_CHOICES_RECEIPT.json'));return
    started=time.monotonic();deadline=started+7200
    required=[OUT/f'seed{s}/TRAIN_CHOICES.json' for s in (7000,7001)]+[OUT/'close_s7000/TRAIN_RESULTS.json']
    while not all(p.exists() for p in required):
        if time.monotonic()>=deadline:raise TimeoutError('WP9 bounded CPU coordinator deadline')
        state('WAIT_TRAIN_RESULTS',ready=[str(p.relative_to(OUT)) for p in required if p.exists()])
        time.sleep(5)
    for seed in (7000,7001):validate_contracts(seed)
    choices=dict(plan_sha256=local.PLAN_SHA,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        information='TRAIN-only current computation; humans previously inspected VAL; retrospective fixed-code evaluation',
        seed7000=local.read(required[0]),seed7001=local.read(required[1]),
        E4=local.read(required[2])['choices'])
    local.write(OUT/'FROZEN_CHOICES.json',choices)
    manifest=dict(phase='TRAIN_CHOICES_FROZEN_BEFORE_CURRENT_WP9_VAL_LOAD',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        files={'FROZEN_CHOICES.json':local.sha(OUT/'FROZEN_CHOICES.json')},
        plan_sha256=local.PLAN_SHA,VAL_loaded_by_WP9=False,
        source_sha256={p.name:local.sha(p) for p in HERE.glob('*.py') if p.name!='report_outputs.py'})
    local.write(OUT/'FROZEN_CHOICES_MANIFEST.json',manifest)
    local.write(OUT/'MANIFEST.json',manifest)
    receipt=dict(choices_path=str(OUT/'FROZEN_CHOICES.json'),choices_sha256=local.sha(OUT/'FROZEN_CHOICES.json'),
        manifest_path=str(OUT/'FROZEN_CHOICES_MANIFEST.json'),manifest_sha256=local.sha(OUT/'FROZEN_CHOICES_MANIFEST.json'))
    local.write(OUT/'FROZEN_CHOICES_RECEIPT.json',receipt)
    state('CHOICES_FROZEN_START_EXISTING_VAL_SCORING',**receipt)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    children=[]
    for seed in (7000,7001):
        log=(OUT/f'seed{seed}/VAL_RUN.log').open('x')
        p=subprocess.Popen([sys.executable,'-B',str(HERE/'run_local.py'),'score','--seed',str(seed)],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
        children.append((f'seed{seed}',p,log))
    log=(OUT/'close_s7000/VAL_RUN.log').open('x')
    p=subprocess.Popen([sys.executable,'-B',str(__file__),'close-score'],cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT)
    children.append(('close',p,log))
    statuses={}
    try:
        for label,child,log in children:
            code=child.wait(timeout=max(1,deadline-time.monotonic()));log.close();statuses[label]=code
    finally:
        for label,child,log in children:
            if child.poll() is None:child.terminate()
            if not log.closed:log.close()
    if any(statuses.values()):
        state('SCORE_ERROR',statuses=statuses);raise RuntimeError(statuses)
    state('ALL_EMPIRICAL_SCORES_COMPLETE_WAIT_REPORTS',statuses=statuses,
        seconds=time.monotonic()-started,new_Env=0,GPU_calls=0)
    print(json.dumps(dict(status='SCORES_COMPLETE',statuses=statuses)),flush=True)


if __name__=='__main__':main()
