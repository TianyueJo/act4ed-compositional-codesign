"""One bounded file-only supplemental score, after physical reports close."""
from pathlib import Path
import datetime as dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/close_dual_query_supplement_20261207_v1'
CONTROL = ROOT / 'outputs/next_plan_20261207_v1/close_center'
SOURCE = '5d8eabb77013338cc66167c5aa074e861956353b3b065b4008163910fec8dce9'
PLAN = '3580f55942c8f709a1bda3b041930e13b0b38ff46eb2cbc8abc4c5a71c596c40'
SUPPLEMENT = 'cdab33c162c79c08a079d43c7a3bf02af4f09cf58f6b47df728c24f98fd1a60a'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def save(p, value):
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp, p)

def main():
    assert sha(HERE / 'report.py') == SOURCE and sha(HERE / 'PLAN.json') == PLAN
    assert sha(OUT / 'FROZEN_SUPPLEMENT.json') == SUPPLEMENT
    admission = read(OUT / 'ROOT_SCORE_ADMISSION.json')
    assert admission['admitted_for_actual_file_score_only'] is True
    assert admission['source_sha256'] == SOURCE and admission['plan_sha256'] == PLAN
    assert not (OUT / 'ACTUAL_SCORE_ATTEMPT.json').exists()
    spec = importlib.util.spec_from_file_location('dual_score_ready', HERE / 'report.py')
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    deadline = read(CONTROL / 'PLAN.json')['deadline_epoch']
    status = dict(phase='WAIT_COMPLETE_PHYSICAL_REPORTS', created_utc=now(),
                  source_sha256=SOURCE, plan_sha256=PLAN, supplement_sha256=SUPPLEMENT,
                  physical_jobs_modified=False, new_Env=0)
    while time.time() < deadline:
        producer = read(CONTROL / 'STATE.json')
        check = report.inspect(ROOT)  # File existence only; no outcome reads.
        if producer['phase'] == 'REPORTED' and not check['missing']:
            status.update(phase='SCORE_ONCE', started_utc=now())
            save(OUT / 'SCORE_STATUS.json', status)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
            try:
                result = subprocess.run(
                    [sys.executable, '-B', str(HERE / 'report.py'), '--score',
                     '--supplement-sha256', SUPPLEMENT],
                    cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
                receipt = dict(utc=now(), returncode=result.returncode,
                               stdout=result.stdout, stderr=result.stderr,
                               source_sha256=SOURCE, new_Env=0, one_attempt=True)
            except subprocess.TimeoutExpired as exc:
                receipt = dict(utc=now(), returncode=124, error=str(exc),
                               new_Env=0, one_attempt=True)
            assert not (OUT / 'ACTUAL_SCORE_ATTEMPT.json').exists()
            save(OUT / 'ACTUAL_SCORE_ATTEMPT.json', receipt)
            status.update(phase='REPORTED' if receipt['returncode'] == 0 else 'FAILED_NO_RETRY',
                          finished_utc=now(), returncode=receipt['returncode'])
            save(OUT / 'SCORE_STATUS.json', status)
            return receipt['returncode']
        status.update(producer_phase=producer['phase'], last_poll_utc=now())
        save(OUT / 'SCORE_STATUS.json', status)
        time.sleep(min(30, max(0, deadline - time.time())))
    status.update(phase='DEADLINE_PARTIAL', finished_utc=now())
    save(OUT / 'SCORE_STATUS.json', status)
    return 75

if __name__ == '__main__':
    raise SystemExit(main())
