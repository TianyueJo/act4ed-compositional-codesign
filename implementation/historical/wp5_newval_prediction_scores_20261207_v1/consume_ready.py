"""Report-only, bounded consumer for the two already-submitted NEWVAL jobs."""
from pathlib import Path
import datetime as dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/wp5_newval_prediction_scores_20261207_v1'
SCORE_SHA='9adae06c880114ae379cf23f894167ebf49484e6fb13279fb9b13bf59d08ec24'
PLAN_SHA='6129a844ba5f4298260637bd7a27364e468836da11a1e0d614fa962cfe99cf57'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,value):
    temp=p.with_name(p.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.replace(temp,p)
def now():return dt.datetime.now(dt.timezone.utc).isoformat()

def main():
    assert sha(HERE/'score.py')==SCORE_SHA and sha(HERE/'PLAN.json')==PLAN_SHA
    review=read(OUT/'ROOT_REVIEW.json')
    assert review['source_sha256']==SCORE_SHA and review['admitted_for_later_automatic_report_only_score'] is True
    spec=importlib.util.spec_from_file_location('prospective_newval_score',HERE/'score.py')
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    roots={s:ROOT/f'outputs/next_plan_20261207_v1/local_supplement/seed{s}' for s in (7000,7001)}
    deadline=min(read(p/'PLAN.json')['deadline_epoch'] for p in roots.values())
    status={'created_utc':now(),'source_sha256':sha(__file__),'score_sha256':SCORE_SHA,
            'deadline_epoch':deadline,'seeds':{},'new_environment_interactions':0,
            'physical_jobs_modified':False,'reroute_or_refit':False}
    for seed in roots:status['seeds'][str(seed)]={'phase':'WAIT_PRODUCER_REPORTED'}
    while time.time()<deadline:
        for seed,producer in roots.items():
            entry=status['seeds'][str(seed)]
            if entry['phase'] in ('REPORTED','ANALYSIS_FAILED_NO_RETRY'):continue
            existing=OUT/f'seed{seed}'/'MANIFEST.json'
            if existing.is_file():
                manifest=read(existing)
                assert manifest['source_sha256']==SCORE_SHA and manifest['plan_sha256']==PLAN_SHA
                for name,digest in manifest['files'].items():assert sha(existing.parent/name)==digest
                entry.update(phase='REPORTED',manifest_sha256=sha(existing),observed_utc=now());continue
            producer_status=read(producer/'STATE.json')
            entry['producer_phase']=producer_status['phase']
            check=scorer.inspect(ROOT,seed)
            if producer_status['phase']!='REPORTED' or check['missing']:continue
            entry.update(phase='SCORING_ONCE',started_utc=now());save(OUT/'CONSUMER_STATUS.json',status)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
            try:
                result=subprocess.run([sys.executable,'-B',str(HERE/'score.py'),'--seed',str(seed),'--score'],
                    capture_output=True,text=True,timeout=360,env=env,cwd=ROOT)
                receipt={'utc':now(),'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,
                         'source_sha256':SCORE_SHA,'new_Env':0,'one_attempt':True}
            except subprocess.TimeoutExpired as exc:
                receipt={'utc':now(),'returncode':124,'error':str(exc),'new_Env':0,'one_attempt':True}
            target=OUT/f'ACTUAL_SCORE_ATTEMPT_seed{seed}.json'
            assert not target.exists();save(target,receipt)
            entry.update(phase='REPORTED' if receipt['returncode']==0 else 'ANALYSIS_FAILED_NO_RETRY',
                         returncode=receipt['returncode'],finished_utc=now())
        status['last_poll_utc']=now();save(OUT/'CONSUMER_STATUS.json',status)
        if all(x['phase'] in ('REPORTED','ANALYSIS_FAILED_NO_RETRY') for x in status['seeds'].values()):
            return 0 if all(x['phase']=='REPORTED' for x in status['seeds'].values()) else 2
        time.sleep(min(60,max(0,deadline-time.time())))
    status['deadline_observed_utc']=now();save(OUT/'CONSUMER_STATUS.json',status);return 75

if __name__=='__main__':raise SystemExit(main())
