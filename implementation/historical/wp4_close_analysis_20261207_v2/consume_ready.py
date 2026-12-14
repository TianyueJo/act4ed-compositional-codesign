"""Bounded report-only consumer; never controls physical workers or selections."""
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
CONTROL=ROOT/'outputs/next_plan_20261207_v1/close_center'
SOURCE_SHA='b657fb059184b15a8c81c96d567c7cfb8357d4d4dbd839c7f1df342f50e26b39'
PLAN_SHA='85910f2787bb6bbf9d8760ccf521eedad022684c9d380e3418fb7fae8e7fb85f'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def save(p,value):
    temp=p.with_name(p.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.replace(temp,p)

def main():
    assert sha(HERE/'analyze.py')==SOURCE_SHA and sha(HERE/'PLAN.json')==PLAN_SHA
    review=read(CONTROL/'ANALYSIS_ROOT_REVIEW.json')
    assert review['source_sha256']==SOURCE_SHA and review['admitted_for_actual_file_analysis'] is True
    spec=importlib.util.spec_from_file_location('close_analysis_ready',HERE/'analyze.py')
    analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)
    deadline=read(CONTROL/'PLAN.json')['deadline_epoch']
    target=ROOT/'outputs/wp4_close_analysis_20261207_v2'
    status={'phase':'WAIT_COMPLETE_FROZEN_PHYSICAL_REPORTS','created_utc':now(),
            'source_sha256':sha(__file__),'analysis_sha256':SOURCE_SHA,'deadline_epoch':deadline,
            'physical_jobs_modified':False,'query_or_route_modified':False,'new_Env':0}
    while time.time()<deadline:
        producer=read(CONTROL/'STATE.json');status['producer_phase']=producer['phase']
        check=analysis.inspect(ROOT)
        if producer['phase']=='REPORTED' and not check['missing']:
            if (target/'MANIFEST.json').exists():
                existing=read(target/'MANIFEST.json')
                assert existing['source_sha256']==SOURCE_SHA and existing['plan_sha256']==PLAN_SHA
                for name,digest in existing['files'].items():assert sha(target/name)==digest
                status.update(phase='REPORTED_EXISTING_VALIDATED',finished_utc=now());save(CONTROL/'ANALYSIS_STATUS.json',status);return 0
            status.update(phase='ANALYZE_ONCE',started_utc=now());save(CONTROL/'ANALYSIS_STATUS.json',status)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
            try:
                result=subprocess.run([sys.executable,'-B',str(HERE/'analyze.py'),'--analyze'],
                    cwd=ROOT,env=env,capture_output=True,text=True,timeout=1800)
                receipt={'utc':now(),'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr,
                         'analysis_sha256':SOURCE_SHA,'new_Env':0,'one_attempt':True}
            except subprocess.TimeoutExpired as exc:
                receipt={'utc':now(),'returncode':124,'error':str(exc),'new_Env':0,'one_attempt':True}
            p=CONTROL/'ACTUAL_ANALYSIS_ATTEMPT.json';assert not p.exists();save(p,receipt)
            status.update(phase='REPORTED' if receipt['returncode']==0 else 'ANALYSIS_FAILED_NO_RETRY',
                          finished_utc=now(),returncode=receipt['returncode']);save(CONTROL/'ANALYSIS_STATUS.json',status)
            return receipt['returncode']
        status['last_poll_utc']=now();save(CONTROL/'ANALYSIS_STATUS.json',status)
        time.sleep(min(60,max(0,deadline-time.time())))
    status.update(phase='DEADLINE_PARTIAL',finished_utc=now());save(CONTROL/'ANALYSIS_STATUS.json',status);return 75

if __name__=='__main__':raise SystemExit(main())
