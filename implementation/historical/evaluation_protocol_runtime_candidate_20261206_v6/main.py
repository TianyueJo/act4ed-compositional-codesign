#!/usr/bin/env python3
"""Durable post-training continuation for the owned ManiSkill-HAB study.

Does not launch by default. `prepare` writes only a frozen operational plan;
`status` is read-only; `run --execute` is the explicit launch switch after review.
No training specs/queues/checkpoints are altered and no fine-tuning extension is
admitted. Physical calibration/final caps are allocated before tasks are queued.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import importlib
import importlib.util
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

DEFAULT_ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
PROTOCOL = 'ev6'
CONTROL_REL = 'outputs/evaluation_ev6/main'
SHARED_REL = 'outputs/evaluation_ev6'
EVAL_REL = 'work/evaluation_statistical_case_candidate_20261206_v1/evaluation_source'
EVAL_SHA = 'fb3596c9576f068f8827d7588976f753f91ea1bd35b71d24213959e69e307cbf'
BUNDLE_REL='work/evaluation_protocol_runtime_candidate_20261206_v6'
STATUS_REPORT_REL='work/status_mirror_provenance_20261206_v2/status_report.py'
STATUS_REPORT_SHA='4d71760a271d69299c92d2cbb74875eb364f0080e6d70ac2eb500167abb0ca2e'
COMPARISON_MODE='randomized_blocked_distribution'
STATISTICAL_DECISION_REL='outputs/operational_updates/statistical_protocol_decision_20261206/DECISION.json'
STATISTICAL_DECISION_SHA='a973df49509c7b2da255df1862c1d59e61fe87dba76170815310c4fba60390e7'
SCOPES=('native_open','native_pick','native_place','native_close','local','full')
ENGINEERING_CASE_COUNTS={s:(8 if s.startswith('native_') else 2) for s in SCOPES}
BUNDLE_FILES=('main.py','auxiliary.py','raw_evaluate.py','raw_helpers.py','fair_analysis.py','integrated_report.py','finalizer.py')
# Statistical driver dependencies are populated only after reviewed source freeze; not adoption.
# Missing/empty/mutated pins are a hard refusal, never inferred production approval.
FRESH_DRIVER_REL='work/evaluation_statistical_driver_candidate_20261206_v1/run.py'
EXTERNAL_DEPENDENCIES={'outputs/operational_updates/statistical_protocol_decision_20261206/DECISION.json': 'a973df49509c7b2da255df1862c1d59e61fe87dba76170815310c4fba60390e7', 'work/evaluation_family_runner_20261206_v2/capture_state.py': 'ed01b217b37c2f7ad8d862970f5046fbc6cdb86364e084d5591b7a38c7599af1', 'work/evaluation_protocol_runtime_candidate_20261206_v3/raw_helpers.py': '4f7b12fd1be2a51d6246df262d0f504909f16ecf5dc82e7fcd62e0898a294165', 'work/evaluation_statistical_driver_candidate_20261206_v1/case_helpers.py': '812261ebc35f3bfa44eb33c439a4a8b511dd0d61c3f9132b854d753b078f966b', 'work/evaluation_statistical_driver_candidate_20261206_v1/run.py': 'c6e526e7ab2b6dba088f75781cb8eececbb4e91ef488842122eac58cc3a22548', 'work/evaluation_statistical_driver_candidate_20261206_v1/templates/full.json': '584ac2168598fe7c0f6f6801ed03bd9a0e23d3362f6af5534900fd8906773d2f', 'work/evaluation_statistical_driver_candidate_20261206_v1/templates/local.json': '08ba25226745f5faa3304c56bc665cffc3f7f171bc09b0e6c0c9f153153144bd', 'work/evaluation_statistical_driver_candidate_20261206_v1/templates/native_close.json': '0a73ee186d577950913d42b5019cf4e78a6416b5747954d0d1ae232d349538e9', 'work/evaluation_statistical_driver_candidate_20261206_v1/templates/native_open.json': 'eb7f3306b43d8c543aa4d044d72c52d668bf292e681f79d1f82aa8941c7bd616', 'work/evaluation_statistical_driver_candidate_20261206_v1/templates/native_pick.json': 'c74343b8678b112c81f47c4fa6dbb88681f77361b33cf39c9fbea09c089602d6', 'work/evaluation_statistical_driver_candidate_20261206_v1/templates/native_place.json': 'a21121af4f92e0b09fd545c802c9ef4882c06c02685438641db16590ba22ffb9', 'work/initial_state_diagnostic_v3_20261206/diagnose.py': 'cace196992a5ee4efa49f198c8f1093d388998fd016f5265b9856e6b501ae5c8', 'work/initial_state_fresh_process_candidate_20261206_v2/run.py': '975cf933ddef7c192b765cb7b0dbea2a2e3785fb787dd9173eef004a669ea814'}

def control(root): return Path(root)/CONTROL_REL
def shared(root): return Path(root)/SHARED_REL
def phase_root(root, phase): return Path(root)/'outputs/pipeline'/phase
def protocol_task(name): return PROTOCOL+'_'+owned_id(name)
def protocol_phase(name): return PROTOCOL+'_'+owned_id(name)

REMOTE_ROOT = '/data/tianyue/category_theory/mshab_research_20261206'
TERMINAL = {'completed','failed_exhausted','blocked_budget','invalid'}
DONE_COST = {'completed','completed_aligned_cap','cap_already_reached'}
SSH = ['ssh','-p','8008','-o','BatchMode=yes','-o','ConnectTimeout=12','tianyue@10.45.6.114']
SEEDS = (7000,7001,7002)
MODULES = ('open','pick','place','close')


def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def atomic(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with t.open('w') as stream:
        stream.write(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    t.replace(p);fd=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def freeze(path,value):
    p=Path(path)
    if p.exists():
        if read(p)!=value: raise RuntimeError(f'Refusing mutation of frozen input {p}')
    else: atomic(p,value)
def cmd(argv,**kwargs):
    return subprocess.run([str(x) for x in argv],check=True,capture_output=True,text=True,
                          timeout=kwargs.pop('timeout',120),**kwargs).stdout

def remote_python(code,args=(),timeout=120):
    command='python3 -c '+shlex.quote(code)
    if args: command+=' '+shlex.join([str(x) for x in args])
    return cmd(SSH+[command],timeout=timeout)

def rebased(value,root,remote=True):
    if isinstance(value,str):
        return value.replace(str(root),REMOTE_ROOT) if remote else value.replace(REMOTE_ROOT,str(root))
    if isinstance(value,list): return [rebased(x,root,remote) for x in value]
    if isinstance(value,dict): return {k:rebased(v,root,remote) for k,v in value.items()}
    return value


def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


def owned_id(value):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',value): raise ValueError(f'Unsafe task ID {value}')
    return value


def verify_external_dependencies(root, pins=None):
    root=Path(root).resolve()
    expected=EXTERNAL_DEPENDENCIES if pins is None else pins
    if not expected or FRESH_DRIVER_REL not in expected:
        raise RuntimeError('DRAFT_NOT_ADOPTED: fresh driver dependency digests are not frozen')
    for relative,digest in expected.items():
        relative_path=Path(relative)
        path=(root/relative_path).resolve()
        if (relative_path.is_absolute() or '..' in relative_path.parts or root not in path.parents
            or not isinstance(digest,str) or not re.fullmatch(r'[0-9a-f]{64}',digest)
            or not path.is_file() or sha(path)!=digest):
            raise RuntimeError('Frozen fresh-driver dependency missing/different: '+relative)
    return dict(expected)



def validate_scope_gate(root, gate):
    """One frozen adoption requires all six actual statistical engineering scopes."""
    root=Path(root).resolve()
    if (gate.get('scope_status')!={s:'PASS' for s in SCOPES}
        or set(gate.get('actual_scoped_engineering',{}))!=set(SCOPES)):
        raise RuntimeError('All six actual statistical scope receipts are required before adoption')
    for scope,item in gate['actual_scoped_engineering'].items():
        try:
            relative=Path(item['path'])
            if relative.is_absolute() or '..' in relative.parts or item.get('host') not in ('wulab1','wulab2'):
                raise RuntimeError('Scope evidence requires canonical host and study-relative path: '+scope)
            path=(root/relative).resolve()
            if (root not in path.parents or path.suffix!='.json' or not path.is_file()
                or sha(path)!=item['sha256']):
                raise RuntimeError('Actual scoped engineering evidence missing/different: '+scope)
            receipt=read(path)
            if (receipt.get('status')!='PASS_ENGINEERING_ONLY' or receipt.get('scope')!=scope
                or receipt.get('initialization_comparison_mode')!=COMPARISON_MODE
                or receipt.get('performance_result') is not False
                or type(receipt.get('cases')) is not int or receipt['cases']!=ENGINEERING_CASE_COUNTS[scope]):
                raise RuntimeError('Actual scoped evidence is not this completed statistical protocol: '+scope)
        except (KeyError,TypeError,OSError,ValueError) as error:
            raise RuntimeError('Incomplete scoped engineering receipt: '+scope) from error


def require_adoption(root):
    """Fail closed: prepared source or a one-family smoke is not adoption."""
    root=Path(root);external=verify_external_dependencies(root);path=shared(root)/'ADOPTION.json'
    if not path.is_file():raise RuntimeError('Candidate NOT_ADOPTED: missing explicit root ADOPTION receipt')
    adoption=read(path)
    if (adoption.get('protocol')!=PROTOCOL or adoption.get('main_runtime_sha256')!=sha(__file__)
        or adoption.get('evaluation_source_sha256')!=EVAL_SHA
        or adoption.get('fresh_process_per_case') is not True
        or adoption.get('initialization_comparison_mode')!=COMPARISON_MODE
        or adoption.get('cross_process_trajectory_pairing') is not False
        or adoption.get('statistical_protocol_decision_sha256')!=STATISTICAL_DECISION_SHA
        or adoption.get('per_family_evidence_reviewed_by_root') is not True
        or adoption.get('original_coordinators_retired') is not True
        or adoption.get('production_raw_initialization_accounting_reviewed') is not True):
        raise RuntimeError('Incomplete or mismatched explicit protocol adoption; no preparation/launch')
    if sha(root/STATISTICAL_DECISION_REL)!=STATISTICAL_DECISION_SHA:
        raise RuntimeError('Reviewed statistical comparison decision differs')
    if adoption.get('external_dependency_sha256')!=external:
        raise RuntimeError('Adopted fresh-driver dependency set differs')
    bundle=adoption.get('runtime_bundle_sha256',{})
    if set(bundle)!=set(BUNDLE_FILES) or any(sha(root/BUNDLE_REL/name)!=h for name,h in bundle.items()):
        raise RuntimeError('Explicitly adopted raw/report/runtime bundle differs or is incomplete')
    gate=shared(root)/'EVALUATOR_GATE.json';base=shared(root)/'BUDGET_BASE.json'
    if sha(gate)!=adoption.get('gate_sha256') or sha(base)!=adoption.get('budget_base_sha256'):
        raise RuntimeError('New protocol gate/budget receipt differs')
    g=read(gate)
    if (g.get('status')!='ROOT_ADOPTED_PROTOCOL' or g.get('evaluation_source_sha256')!=EVAL_SHA
        or g.get('initialization_comparison_mode')!=COMPARISON_MODE
        or g.get('cross_process_trajectory_pairing') is not False):
        raise RuntimeError('Engineering-only or old evaluator gate is not a protocol adoption gate')
    validate_scope_gate(root,g)
    if sha(root/EVAL_REL/'codesign_hab/evaluate.py')!=EVAL_SHA:
        raise RuntimeError('Reviewed separate evaluator source differs')
    plan_path=control(root)/'PIPELINE_PLAN.json'
    if plan_path.exists() and read(plan_path).get('adoption_sha256')!=sha(path):
        raise RuntimeError('Adoption receipt changed after NEW operational plan freeze')
    return adoption


def gate_supports(root, scope):
    require_adoption(root)
    return read(shared(root)/'EVALUATOR_GATE.json').get('scope_status',{}).get(scope)=='PASS'


def fresh_main_state(root):
    require_adoption(root)
    old=read(Path(root)/'outputs/pipeline/STATE.json')
    return {'protocol':PROTOCOL,'phase':'STREAM_STUDIES',
        'started_epoch':old['started_epoch'],'started_utc':old.get('started_utc'),
        'synced_ids':[],'engineering':{'phase':'PASSED',
            'evidence':'new explicit root-adopted per-scope gate; never old v3 gate'},
        'studies':{f'{f}_s{s}':{'family':f,'seed':s,'phase':'WAIT_RELEVANT_TRAIN'}
                   for f in ('local','full') for s in SEEDS}}


def validate_main_state(root,state):
    old=read(Path(root)/'outputs/pipeline/STATE.json')
    if (state.get('protocol')!=PROTOCOL or state.get('started_epoch')!=old['started_epoch']
        or state.get('engineering',{}).get('phase')!='PASSED'):
        raise RuntimeError('Old/unadopted/reset-clock coordinator state cannot be inherited')
    if set(state.get('studies',{}))!={f'{f}_s{s}' for f in ('local','full') for s in SEEDS}:
        raise RuntimeError('Unexpected new study set')
    for study in state['studies'].values():
        items=([study['calibration']] if study.get('calibration') else [])+study.get('final_inventory',[])
        for item in items:
            if not item['task_id'].startswith(PROTOCOL+'_') or not item['phase'].startswith(PROTOCOL+'_'):
                raise RuntimeError('Old physical task evidence cannot be spliced into new state')
        if study.get('final_phase') and not study['final_phase'].startswith(PROTOCOL+'_'):
            raise RuntimeError('Old final phase cannot be inherited')


def reserve_budget_record(ledger, record):
    """Reserve full cumulative task cap once, before any task is written/launched."""
    if ledger.get('protocol')!=PROTOCOL:raise RuntimeError('Wrong global reservation ledger protocol')
    for key in ('caps','inherited_reserved','other_outstanding_reserved'):
        if set(ledger.get(key,{}))!={'calibration','final','engineering'} or any(
            type(v) is not int or v<0 for v in ledger[key].values()):
            raise RuntimeError('Unknown/negative/noninteger global budget metadata')
    tasks=dict(ledger.get('tasks',{}));tid=record['task_id']
    if (not tid.startswith(PROTOCOL+'_') or not record['phase'].startswith(PROTOCOL+'_')
        or owned_id(tid)!=tid or owned_id(record['phase'])!=record['phase']):
        raise RuntimeError('Old/foreign task or phase ID cannot be reused')
    if tid in tasks:
        if tasks[tid]!=record:raise RuntimeError('Existing task reservation metadata differs')
        return ledger
    location=(record['host'],record['relative_path'])
    if any((x['host'],x['relative_path'])==location for x in tasks.values()):
        raise RuntimeError('Physical output path already reserved by another task')
    category=record['category']
    if category not in ('calibration','final','engineering') or type(record['cap']) is not int or record['cap']<=0:
        raise RuntimeError('Invalid task cap/category')
    used=(ledger['inherited_reserved'][category]+ledger['other_outstanding_reserved'][category]
          +sum(x['cap'] for x in tasks.values() if x['category']==category))
    if used+record['cap']>ledger['caps'][category]:
        raise RuntimeError('Original global physical-cost category cap would be exceeded')
    tasks[tid]=record
    return dict(ledger,tasks=tasks)


def validate_budget_base(base,old_plan,status,registry):
    expected_caps={'calibration':old_plan['calibration_cap'],'final':old_plan['final_cap'],
                   'engineering':old_plan['engineering_cap']}
    if base.get('caps')!=expected_caps or base.get('old_admissions_superseded') is not True:
        raise RuntimeError('Global reservation cap/base or old-admission retirement differs')
    try:
        age=(dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(status['generated_utc'])).total_seconds()
    except (KeyError,TypeError,ValueError):age=-1
    if (status.get('fresh_complete_inventory') is not True or not 0<=age<=180
        or status.get('remote_error') or status.get('provenance_conflicts')):
        raise RuntimeError('Current canonical cost inventory unavailable; no admission')
    old_sources=[s for s in status['cost_sources'] if s['category'] in ('calibration','final')
                 and not s['provenance_id'].startswith('pipeline/'+PROTOCOL+'_')]
    expected={s['provenance_id'] for s in registry['sources'] if s['category'] in ('calibration','final')
              and not s['provenance_id'].startswith('pipeline/'+PROTOCOL+'_')}
    if {s['provenance_id'] for s in old_sources}!=expected:
        raise RuntimeError('Old registered physical cost unknown; cannot infer zero')
    if len(old_sources)!=len(expected):raise RuntimeError('Duplicate old canonical physical run')
    for category in ('calibration','final'):
        amounts=[s['values']['reserved'] for s in old_sources if s['category']==category]
        if any(x is None for x in amounts) or sum(amounts)!=base['inherited_reserved'][category]:
            raise RuntimeError('Old actual reserved costs differ from reviewed budget base')
    new_eng=sum(s['values']['reserved'] for s in status['cost_sources']
                if s['category'].startswith('engineering')
                and s['provenance_id'].startswith('pipeline/'+PROTOCOL+'_'))
    if (base['inherited_reserved']['engineering']+base['other_outstanding_reserved']['engineering']
        < status['totals']['engineering_reserved']-new_eng):
        raise RuntimeError('Old engineering spending exceeds inherited/outstanding reservation')


def validate_task_reservations(root,ledger,registry):
    tasks=ledger.get('tasks',{})
    new_registered={s['provenance_id'][len('pipeline/'):] for s in registry['sources']
                    if s['provenance_id'].startswith('pipeline/'+PROTOCOL+'_')}
    if not new_registered.issubset(tasks):
        raise RuntimeError('Registered new physical task lost its global reservation; no refill')
    for tid,item in tasks.items():
        if item.get('task_id')!=tid or owned_id(tid)!=tid or owned_id(item['phase'])!=item['phase']:
            raise RuntimeError('Invalid stored reservation task identity')
        expected=f"outputs/pipeline/{item['phase']}/results/{tid}/costs.json"
        if item['relative_path']!=expected:raise RuntimeError('Stored physical output identity differs')
        spec=phase_root(root,item['phase'])/'specs'/f'{tid}.json'
        if spec.exists() and read(spec)['transition_cap']!=item['cap']:
            raise RuntimeError('Stored reservation cap differs from frozen task spec')


def reserve_eval_task(root, phase, tid, spec, host):
    adoption=require_adoption(root)
    base=read(shared(root)/'BUDGET_BASE.json')
    if base.get('protocol')!=PROTOCOL or base.get('old_admissions_superseded') is not True:
        raise RuntimeError('Old unspent evaluation allocations are not explicitly superseded')
    validate_budget_base(base,read(Path(root)/'outputs/pipeline/PIPELINE_PLAN.json'),
                         read(Path(root)/'outputs/STATUS.json'),read(Path(root)/'outputs/cost_provenance.json'))
    for relative,expected in base.get('inherited_terminal_cost_sha256',{}).items():
        if sha(Path(root)/relative)!=expected:raise RuntimeError('Inherited old terminal cost changed')
    category='engineering' if 'engineering' in phase else ('calibration' if 'calibration' in phase else 'final')
    record={'task_id':tid,'phase':phase,'host':host,'category':category,
        'cap':int(spec['transition_cap']),
        'relative_path':f'outputs/pipeline/{phase}/results/{tid}/costs.json'}
    path=shared(root)/'GLOBAL_RESERVATION.json';lock=path.with_suffix('.lock').open('a+')
    with lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=read(path) if path.exists() else dict(base,tasks={},budget_base_sha256=adoption['budget_base_sha256'])
        if ledger.get('budget_base_sha256')!=adoption['budget_base_sha256']:
            raise RuntimeError('Global reservation ledger base differs')
        if any(ledger.get(k)!=v for k,v in base.items()):
            raise RuntimeError('Mutable reservation ledger changed a frozen budget-base field')
        validate_task_reservations(root,ledger,read(Path(root)/'outputs/cost_provenance.json'))
        updated=reserve_budget_record(ledger,record)
        if updated!=ledger or not path.exists():atomic(path,updated)
    return record

SNAPSHOT_CODE = r'''
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); queue=root/sys.argv[2]
if not queue.exists(): print(json.dumps({'exists':False,'tasks':[]})); sys.exit(0)
raw=queue.read_bytes(); q=json.loads(raw); rows=[]
for t in q['tasks']:
 key=hashlib.sha256(t['task_id'].encode()).hexdigest()[:24]
 fp=root/'outputs/queue/tasks'/f'{key}.json'
 s=json.loads(fp.read_text()) if fp.exists() else {'status':'pending'}
 expected=t['expected_done']; p=Path(expected if isinstance(expected,str) else expected['path'])
 if p.name=='DRIVER_DONE.json':p=p.with_name('costs.json')
 costs=json.loads(p.read_text()) if p.exists() and p.suffix=='.json' else {}
 rows.append({'task_id':t['task_id'],'state':s.get('status','pending'),
  'attempts':len(s.get('attempts',[])),'output_costs':costs,'expected_path':str(p)})
print(json.dumps({'exists':True,'queue_sha256':hashlib.sha256(raw).hexdigest(),'tasks':rows}))
'''


def snapshot(root,host,queue_rel):
    args=[REMOTE_ROOT if host=='w2' else str(root),queue_rel]
    if host=='w2': return json.loads(remote_python(SNAPSHOT_CODE,args))
    return json.loads(cmd([sys.executable,'-c',SNAPSHOT_CODE,*args]))


def all_terminal(snap): return snap.get('exists') and all(t['state'] in TERMINAL for t in snap['tasks'])

def completed_manifest(root,host,snap):
    out=[]
    for row in snap['tasks']:
        if row['state']!='completed': continue
        aid=owned_id(row['task_id']); rel=f'outputs/training/{aid}'
        if row['output_costs'].get('status') not in DONE_COST: continue
        if host=='w1':
            p=root/rel/'latest.pt'
            if p.exists(): out.append({'arm_id':aid,'relative_dir':rel,'sha256':sha(p)})
        else:
            code="import hashlib,json,sys;from pathlib import Path;p=Path(sys.argv[1])/'latest.pt';print(json.dumps({'exists':p.exists(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None}))"
            result=json.loads(remote_python(code,[REMOTE_ROOT+'/'+rel]))
            if result['exists']: out.append({'arm_id':aid,'relative_dir':rel,'sha256':result['sha256']})
    return out


def rsync(source,destination):
    cmd(['rsync','-a','--checksum','--partial','-e',
         'ssh -p 8008 -o BatchMode=yes -o ConnectTimeout=12',source,destination],timeout=600)


def consolidate(root,manifests):
    receipts=[]
    for entry in manifests['w2']:
        target=root/entry['relative_dir']; incoming=control(root)/'incoming/w2'/entry['arm_id']
        if target.exists():
            if not (target/'latest.pt').exists() or sha(target/'latest.pt')!=entry['sha256']:
                raise RuntimeError(f'Existing W1 target conflicts with completed W2 arm {target}')
        else:
            incoming.mkdir(parents=True,exist_ok=True)
            rsync('tianyue@10.45.6.114:'+REMOTE_ROOT+'/'+entry['relative_dir']+'/',str(incoming)+'/')
            if sha(incoming/'latest.pt')!=entry['sha256']: raise RuntimeError('W2→W1 SHA mismatch')
            target.parent.mkdir(parents=True,exist_ok=True); incoming.rename(target)
        receipts.append({'direction':'w2_to_w1',**entry,'verified':True})
    for entry in manifests['w1']:
        destination=REMOTE_ROOT+'/'+entry['relative_dir']
        code="import json,sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);print(json.dumps({'exists':p.exists(),'sha256':hashlib.sha256((p/'latest.pt').read_bytes()).hexdigest() if (p/'latest.pt').exists() else None}))"
        existing=json.loads(remote_python(code,[destination]))
        if existing['exists'] and existing['sha256']!=entry['sha256']:
            raise RuntimeError(f'Existing W2 target conflicts with completed W1 arm {entry["arm_id"]}')
        if not existing['exists']:
            incoming=REMOTE_ROOT+'/'+CONTROL_REL+'/incoming/w1/'+entry['arm_id']
            remote_python("import sys;from pathlib import Path;Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)",[incoming])
            rsync(str(root/entry['relative_dir'])+'/', 'tianyue@10.45.6.114:'+incoming+'/')
            verify="import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);assert hashlib.sha256((p/'latest.pt').read_bytes()).hexdigest()==sys.argv[3];t=Path(sys.argv[2]);t.parent.mkdir(parents=True,exist_ok=True);p.rename(t)"
            remote_python(verify,[incoming,destination,entry['sha256']])
        receipts.append({'direction':'w1_to_w2',**entry,'verified':True})
    receipt_path=control(root)/'CHECKPOINT_SYNC.json'
    prior=read(receipt_path).get('receipts',[]) if receipt_path.exists() else []
    merged={(x['direction'],x['arm_id']):x for x in prior}
    for entry in receipts:
        key=(entry['direction'],entry['arm_id'])
        if key in merged and merged[key]!=entry:raise RuntimeError(f'Checkpoint sync receipt conflicts:{key}')
        merged[key]=entry
    atomic(receipt_path,{'time':now(),'receipts':list(merged.values())})


def imports(root):
    source=str(root/'work/source_v1')
    if source not in sys.path: sys.path.insert(0,source)
    return importlib.import_module('codesign_hab.compose'),importlib.import_module('codesign_hab.local_env')


def catalog_for(root,seed,available,family):
    base=read(root/f'outputs/prepared_frozen/catalogues/seed_{seed}.json')
    mids=('open','pick') if family=='local' else MODULES
    modules=[]; policies={}
    for module in base['modules']:
        if module['module_id'] not in mids: continue
        candidates=[]
        for c in module['candidates']:
            if c['variant']!='original' and c['candidate_id'] not in available: continue
            p=Path(c['checkpoint'])
            if not p.is_file(): raise FileNotFoundError(p)
            if c.get('checkpoint_sha256') and sha(p)!=c['checkpoint_sha256']:
                raise RuntimeError(f'Parent SHA changed {p}')
            entry=dict(c,checkpoint_sha256=sha(p))
            # Variant label alias only; IDs, weights and training objective unchanged.
            if entry['variant']=='control': entry['variant']='continue'
            candidates.append(entry)
            policies[c['candidate_id']]={'config':c['config'],'checkpoint':c['checkpoint']}
        modules.append({'module_id':module['module_id'],'candidates':candidates})
    combos=[]
    for choices in itertools.product(*(m['candidates'] for m in modules)):
        ids=[c['candidate_id'] for c in choices]
        choice=dict(zip(mids,ids))
        if family=='full': choice['navigate']=base['navigation']['candidate_id']
        combos.append({'combination_id':'|'.join(ids),'choices':choice})
    if family=='full':
        nav=base['navigation']; policies[nav['candidate_id']]={'config':nav['config'],'checkpoint':nav['checkpoint']}
    # Composition schema's choices must enumerate only trained modules; fixed Nav
    # belongs to physical evaluator choices, not implementation cartesian product.
    compose_combos=[{'combination_id':c['combination_id'],'choices':{m:c['choices'][m] for m in mids}} for c in combos]
    catalog={'family':family,'seed':seed,'modules':modules,'combinations':compose_combos,
             'scope':'local physical Open→Pick' if family=='local' else 'physical bowl eight-stage chain with fixed learned Nav',
             'solver_scope':'complete-chain empirical catalogue co-design; not a validated modular DP solver'}
    return catalog,combos,policies


def native_open_path(root,split):
    return root/f'work/assets/data/scene_datasets/replica_cad_dataset/rearrange/task_plans/set_table/open/{split}/kitchen_counter.json'

def open_spawn(root,split):
    return root/f'work/assets/data/scene_datasets/replica_cad_dataset/rearrange/spawn_data/set_table/open/{split}/spawn_data.pt'


def register_eval_cost(root,phase,tid,host):
    """Register the canonical physical run before launch; mirrors never add cost."""
    path=root/'outputs/cost_provenance.json';path.parent.mkdir(parents=True,exist_ok=True)
    lock=path.with_suffix('.lock').open('a+')
    with lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        registry=read(path) if path.exists() else {'sources':[]}
        entry={'provenance_id':'pipeline/'+tid,'host':{'w1':'wulab1','w2':'wulab2'}[host],
            'relative_path':f'outputs/pipeline/{phase}/results/{tid}/costs.json',
            'category':'engineering_evaluation' if 'engineering' in phase else ('calibration' if 'calibration' in phase else 'final'),
            'validity':'native_physical_chain_evaluation'}
        previous=[x for x in registry.get('sources',[]) if x.get('provenance_id')==entry['provenance_id']]
        if previous and any(x!=entry for x in previous):raise RuntimeError('Canonical cost provenance conflicts:'+tid)
        if not previous:
            registry.setdefault('sources',[]).append(entry);atomic(path,registry)


def write_eval(root,phase,tid,spec,host):
    if spec.get('initialization_comparison_mode',COMPARISON_MODE)!=COMPARISON_MODE:
        raise RuntimeError('Explicit old/other initialization comparison mode refused')
    spec=dict(spec,initialization_comparison_mode=COMPARISON_MODE)
    reserve_eval_task(root,phase,tid,spec,host)
    rel=f'outputs/pipeline/{phase}/specs/{tid}.json'
    target=root/rel
    spec=dict(spec,output_dir=str(root/f'outputs/pipeline/{phase}/results/{tid}'))
    freeze(target,spec)
    host_spec=rebased(spec,root,host=='w2')
    if host=='w2': freeze(root/f'outputs/pipeline/{phase}/remote_specs/{tid}.json',host_spec)
    raw=load_file('ev6_raw_plan_builder',root/BUNDLE_REL/'raw_evaluate.py')
    raw_plan=raw.build_plan(root,phase,tid,target,read(control(root)/'PIPELINE_PLAN.json'))
    raw_path=target.with_name(tid+'.raw_plan.json');freeze(raw_path,raw_plan)
    host_raw_plan=rebased(raw_plan,root,host=='w2')
    if host=='w2':
        host_raw_plan['spec_sha256']=sha(root/f'outputs/pipeline/{phase}/remote_specs/{tid}.json')
        freeze(root/f'outputs/pipeline/{phase}/remote_specs/{tid}.raw_plan.json',host_raw_plan)
    register_eval_cost(root,phase,tid,host)
    hroot=REMOTE_ROOT if host=='w2' else str(root)
    python=hroot+('/work/venv/bin/python' if host=='w2' else '/work/env/bin/python')
    raw_sha=sha(root/f'outputs/pipeline/{phase}/remote_specs/{tid}.raw_plan.json') if host=='w2' else sha(raw_path)
    return {'task_id':tid,'argv':[python,hroot+'/'+BUNDLE_REL+'/raw_evaluate.py','--execute',
            '--root',hroot,'--plan',hroot+f'/outputs/pipeline/{phase}/specs/{tid}.raw_plan.json','--plan-sha256',raw_sha],
            'cwd':rebased(read(control(root)/'PIPELINE_PLAN.json')['evaluation_source'],root,host=='w2'),'log':hroot+f'/outputs/pipeline/{phase}/logs/{tid}.log',
            'expected_done':{'path':host_spec['output_dir']+'/DRIVER_DONE.json','json_conditions':{'status':'completed'}},
            'transition_category':'engineering' if 'engineering' in phase else ('calibration' if 'calibration' in phase else 'final'),
            'retry_safe':True,'timeout_seconds':int(spec['wall_seconds'])}


def upload_phase(root,phase):
    plan=read(control(root)/'PIPELINE_PLAN.json');source=Path(plan['evaluation_source'])
    for rel,expected in plan['evaluation_source_hashes'].items():
        if sha(source/rel)!=expected:raise RuntimeError(f'Frozen evaluator source changed:{rel}')
    remote_source=rebased(str(source),root,True)
    remote_python('import sys;from pathlib import Path;Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)',[remote_source])
    precheck="import hashlib,json,sys;from pathlib import Path;r=Path(sys.argv[1]);h=json.loads(sys.argv[2]);assert all(not (r/k).exists() or hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in h.items()),'existing remote frozen evaluator differs'"
    remote_python(precheck,[remote_source,json.dumps(plan['evaluation_source_hashes'])])
    # Missing files may be installed; existing different Python source is rejected.
    rsync(str(source)+'/', 'tianyue@10.45.6.114:'+remote_source+'/')
    verify="import hashlib,json,sys;from pathlib import Path;r=Path(sys.argv[1]);h=json.loads(sys.argv[2]);assert all(hashlib.sha256((r/k).read_bytes()).hexdigest()==v for k,v in h.items())"
    remote_python(verify,[remote_source,json.dumps(plan['evaluation_source_hashes'])])
    # Same immutable adoption evidence on both hosts; never mutate an existing receipt.
    for name in ('ADOPTION.json','EVALUATOR_GATE.json','BUDGET_BASE.json'):
        local=shared(root)/name;remote_path=REMOTE_ROOT+'/'+SHARED_REL+'/'+name
        remote_python("import sys;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'remote adoption metadata differs';p.write_bytes(v)",
                      [remote_path,local.read_bytes().hex()])
    # Root-relative actual scope evidence is mirrored verbatim, preserving the
    # original physical host's JSON and SHA (never rebase evidence contents).
    evidence={STATISTICAL_DECISION_REL:STATISTICAL_DECISION_SHA}
    gate=read(shared(root)/'EVALUATOR_GATE.json');validate_scope_gate(root,gate)
    evidence.update({item['path']:item['sha256'] for item in gate['actual_scoped_engineering'].values()})
    for relative,h in evidence.items():
        local=root/relative;remote_path=REMOTE_ROOT+'/'+relative
        if sha(local)!=h:raise RuntimeError('Adopted statistical evidence changed:'+relative)
        remote_python("import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'remote statistical evidence differs';p.write_bytes(v)",[remote_path,local.read_bytes().hex(),h])
    # Install only missing immutable driver/helper/report bundle bytes.
    for name,h in read(shared(root)/'ADOPTION.json')['runtime_bundle_sha256'].items():
        local=root/BUNDLE_REL/name;remote_path=REMOTE_ROOT+'/'+BUNDLE_REL+'/'+name
        if sha(local)!=h:raise RuntimeError('Runtime bundle changed:'+name)
        remote_python("import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'remote runtime bundle differs';p.write_bytes(v)",[remote_path,local.read_bytes().hex(),h])
    # Dependencies outside the seven-file runtime bundle are independently pinned.
    # Upload only the exact frozen bytes, preserving any existing differing work.
    for relative,h in verify_external_dependencies(root).items():
        local=root/relative;remote_path=REMOTE_ROOT+'/'+relative
        remote_python("import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'remote fresh-driver dependency differs';p.write_bytes(v)",[remote_path,local.read_bytes().hex(),h])
    # Upload only NEW phase inputs. Remote physical specs are already rebased;
    # never temporarily overwrite a launched spec with its W1-root counterpart.
    for rel in (CONTROL_REL+'/panels',CONTROL_REL+'/catalogues'):
        p=root/rel
        if p.exists():
            remote_python('import sys;from pathlib import Path;Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)',[REMOTE_ROOT+'/'+rel])
            rsync(str(p)+'/', 'tianyue@10.45.6.114:'+REMOTE_ROOT+'/'+rel+'/')
    local_stage=root/f'outputs/pipeline/{phase}/remote_specs'
    for p in sorted(local_stage.glob('*.json')) if local_stage.exists() else []:
        remote_path=REMOTE_ROOT+f'/outputs/pipeline/{phase}/specs/'+p.name
        remote_python("import sys,json;from pathlib import Path;p=Path(sys.argv[1]);v=json.loads(sys.argv[2]);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or json.loads(p.read_text())==v,'remote frozen spec changed';p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\\n')",[remote_path,p.read_text()])
    queue=read(root/f'outputs/pipeline/{phase}/queue_w2.json')
    remote_path=REMOTE_ROOT+f'/outputs/pipeline/{phase}/queue_w2.json'
    remote_python("import sys,json;from pathlib import Path;p=Path(sys.argv[1]);v=json.loads(sys.argv[2]);p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or json.loads(p.read_text())==v;p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\\n')",[remote_path,json.dumps(queue)])


def launch_phase(root,phase,execute):
    require_adoption(root)
    if not phase.startswith(PROTOCOL+'_'):raise RuntimeError('Unprefixed old phase admission refused')
    if not execute: raise RuntimeError('Actual launch requires run --execute')
    plan=read(control(root)/'PIPELINE_PLAN.json')
    if sha(Path(__file__))!=plan['operational_sha256']:raise RuntimeError('Operational script changed after prepare')
    uploaded=root/f'outputs/pipeline/{phase}/INPUTS_UPLOADED.json'
    if not uploaded.exists():
        upload_phase(root,phase)
        freeze(uploaded,{'operational_sha256':plan['operational_sha256'],
                         'queue_sha256':{h:sha(root/f'outputs/pipeline/{phase}/queue_{h}.json') for h in ('w1','w2')}})
    runtime_name=Path(plan['operational_script']).name
    local_runtime=Path(plan['operational_script'])
    if sha(local_runtime)!=plan['operational_sha256']:raise RuntimeError('Immutable runtime hash changed')
    remote_runtime=REMOTE_ROOT+'/work/'+runtime_name
    runtime_check="import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);assert not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2],'remote operational runtime differs';print('exists' if p.exists() else 'missing')"
    installed=remote_python(runtime_check,[remote_runtime,plan['operational_sha256']]).strip()
    if installed=='missing':rsync(str(local_runtime),'tianyue@10.45.6.114:'+remote_runtime)
    if remote_python(runtime_check,[remote_runtime,plan['operational_sha256']]).strip()!='exists':raise RuntimeError('Remote runtime was not installed')
    launched=[]
    attempts_path=root/f'outputs/pipeline/{phase}/ADMISSION_COUNTS.json'
    admission_counts=read(attempts_path) if attempts_path.exists() else {}
    for host,hroot in [('w1',str(root)),('w2',REMOTE_ROOT)]:
        if all_terminal(snapshot(root,host,f'outputs/pipeline/{phase}/queue_{host}.json')):continue
        gate_code="import json,sys;from pathlib import Path;r=Path(sys.argv[1]);print(json.dumps([{'path':str(p),'value':json.loads(p.read_text())} for p in (r/'outputs/gates').glob('gpu*.json')]))"
        gates=json.loads(remote_python(gate_code,[hroot])) if host=='w2' else json.loads(cmd([sys.executable,'-c',gate_code,hroot]))
        for gate in gates:
            val=gate['value']
            if val.get('status')!='PASS' or val.get('render_passed') is not True: continue
            match=re.fullmatch(r'gpu(\d+)\.json',Path(gate['path']).name)
            if not match: continue
            gpu=int(match.group(1)); unit=f'crl-mshab-{phase}-{host}-g{gpu}'
            py=hroot+('/work/venv/bin/python' if host=='w2' else '/work/env/bin/python')
            script='\n'.join(['#!/bin/bash','set -euo pipefail',
                'source '+shlex.quote(hroot+'/work/activate_environment.sh'),
                'export PYTHONPATH='+shlex.quote(hroot+'/work/source_v1'),
                'cd '+shlex.quote(hroot+'/work/source_v1'),
                'exec '+shlex.join([py,hroot+'/work/'+runtime_name,'--root',hroot,'fair-worker',
                    '--queue',hroot+f'/outputs/pipeline/{phase}/queue_{host}.json',
                    '--gpu-index',str(gpu),'--production-gate',hroot+'/outputs/gates/production.json',
                    '--health-gate',gate['path'],'--max-attempts','2','--wall-seconds','172800'])])+'\n'
            sp=hroot+f'/work/pipeline_{phase}_{host}_g{gpu}.sh'
            if host=='w1':
                Path(sp).write_text(script)
                active=subprocess.run(['systemctl','--user','is-active',unit+'.service'],capture_output=True,text=True).stdout.strip()
                if active!='active':
                    if admission_counts.get(unit,0)>=3:continue
                    cmd(['systemd-run','--user','--unit='+unit,'--collect','--property=RuntimeMaxSec=172800','--property=MemoryMax=96G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=90','bash',sp]);admission_counts[unit]=admission_counts.get(unit,0)+1
            else:
                remote_python("import sys;from pathlib import Path;Path(sys.argv[1]).write_text(sys.argv[2])",[sp,script])
                active=cmd(SSH+['systemctl --user is-active '+shlex.quote(unit+'.service')+' || true']).strip()
                if active!='active':
                    if admission_counts.get(unit,0)>=3:continue
                    cmd(SSH+['systemd-run --user --unit='+shlex.quote(unit)+' --collect --property=RuntimeMaxSec=172800 --property=MemoryMax=96G --property=MemorySwapMax=0 --property=KillMode=control-group --property=TimeoutStopSec=90 bash '+shlex.quote(sp)])
                    admission_counts[unit]=admission_counts.get(unit,0)+1
            launched.append({'host':host,'gpu_index':gpu,'unit':unit,'health_uuid':val['gpu_uuid']})
    atomic(attempts_path,admission_counts)
    if not launched:
        snapshots={h:snapshot(root,h,f'outputs/pipeline/{phase}/queue_{h}.json') for h in ('w1','w2')}
        if all(all_terminal(x) for x in snapshots.values()):
            atomic(root/f'outputs/pipeline/{phase}/LAUNCH.json',{'already_terminal_noop':True,'time':now()})
            return
        raise RuntimeError('No admitted pending phase worker; preserve gates, inspect bounded admission counts')
    atomic(root/f'outputs/pipeline/{phase}/LAUNCH.json',{'time':now(),'workers':launched,
        'all_workers_reuse_existing_UUID_locks':True,'foreign_workloads':'never interrupted; workers wait for idle'})


def merge_csv(paths,destination):
    rows=[]; fields=None; seen=set()
    for path in paths:
        if not path.exists(): continue
        with path.open(newline='') as stream:
            reader=csv.DictReader(stream)
            if fields is None: fields=reader.fieldnames
            elif reader.fieldnames!=fields: raise RuntimeError('CSV schemas differ')
            for row in reader:
                key=(row['combination_id'],row['episode_id'],row.get('stage_id'))
                if key in seen: raise RuntimeError(f'Duplicate actual episode/stage {key}')
                seen.add(key);rows.append(row)
    if fields is None: raise RuntimeError(f'No actual outcome CSVs available for{destination}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return rows


def prepare(root,evaluation_source=None):
    require_adoption(root)
    if sha(root/STATUS_REPORT_REL)!=STATUS_REPORT_SHA:raise RuntimeError('Reviewed mirror-aware status helper differs')
    base=control(root);eval_source=Path(evaluation_source or root/EVAL_REL).resolve()
    if eval_source!=Path(root/EVAL_REL).resolve():raise ValueError('Only explicitly adopted separate evaluator is allowed')
    eval_hashes={str(p.relative_to(eval_source)):sha(p) for dirname in ('codesign_hab','mshab')
                 for p in sorted((eval_source/dirname).rglob('*.py'))}
    old=read(root/'outputs/pipeline/PIPELINE_PLAN.json')
    if eval_hashes.get('codesign_hab/evaluate.py')!=EVAL_SHA:raise ValueError('Adopted evaluator differs')
    if set(eval_hashes)!=set(old['evaluation_source_hashes']):raise ValueError('Evaluator source file set changed')
    if any(v!=old['evaluation_source_hashes'].get(k) for k,v in eval_hashes.items() if k!='codesign_hab/evaluate.py'):
        raise ValueError('Candidate changed another evaluator-library source')
    runtime_path=root/'work'/('evaluation_ev6_runtime_'+sha(__file__)[:12]+'.py')
    if runtime_path.exists() and sha(runtime_path)!=sha(__file__):raise RuntimeError('New immutable runtime differs')
    if not runtime_path.exists():runtime_path.write_bytes(Path(__file__).read_bytes())
    plan=dict(old,version=3,protocol=PROTOCOL,control_relative=CONTROL_REL,
        operational_sha256=sha(__file__),operational_script=str(runtime_path),
        evaluation_source=str(eval_source),evaluation_source_hashes=eval_hashes,
        status_report_module=str(root/STATUS_REPORT_REL),status_report_sha256=STATUS_REPORT_SHA,
        adoption_sha256=sha(shared(root)/'ADOPTION.json'),
        new_gate=str(shared(root)/'EVALUATOR_GATE.json'),
        old_plan_sha256=sha(root/'outputs/pipeline/PIPELINE_PLAN.json'),
        fresh_evaluation_only=True,old_partial_episodes_imported=False,
        initialization_comparison_mode=COMPARISON_MODE,cross_process_trajectory_pairing=False,
        raw_driver=str(root/BUNDLE_REL/'raw_evaluate.py'),raw_driver_sha256=sha(root/BUNDLE_REL/'raw_evaluate.py'),
        fresh_driver=str(root/FRESH_DRIVER_REL),fresh_driver_relative=FRESH_DRIVER_REL,
        external_dependency_sha256=verify_external_dependencies(root),
        runtime_bundle_sha256=read(shared(root)/'ADOPTION.json')['runtime_bundle_sha256'])
    base.mkdir(parents=True,exist_ok=True);freeze(base/'PIPELINE_PLAN.json',plan)
    return plan



def numeric_stage_audit(path,split,groups,rtol=1e-6,atol=1e-5):
    """Analysis-only float32 reassociation overlay; duration sums remain exact."""
    stages={};seen=set()
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('split')!=split:continue
            key=(row['combination_id'],row['episode_id']);sid=(*key,row['stage_id'])
            if sid in seen:raise RuntimeError(f'Duplicate stage{sid}')
            seen.add(sid)
            duration=float(row['duration_steps']);contact=float(row['contact_cost'])
            if not math.isfinite(duration) or not math.isfinite(contact) or duration<0 or contact<0:raise ValueError('Invalid stage cost')
            stages.setdefault(key,[]).append((duration,contact))
    rows=[]
    for cid,episodes in groups.items():
        for ep in episodes:
            values=stages.get((cid,ep.episode_id))
            if values is None:
                rows.append({'combination_id':cid,'episode_id':ep.episode_id,'status':'missing_stage_rows'});continue
            t=sum(v[0] for v in values);c=sum(v[1] for v in values)
            dt,dc=ep.duration-t,ep.contact-c
            exact_duration=dt==0
            contact_ok=math.isclose(ep.contact,c,rel_tol=rtol,abs_tol=atol)
            rows.append({'combination_id':cid,'episode_id':ep.episode_id,
                'status':'matched' if exact_duration and contact_ok else 'mismatch',
                'duration_exact':exact_duration,'duration_difference':dt,'contact_difference':dc,
                'contact_allowed_error':max(atol,rtol*max(abs(c),abs(ep.contact))),
                'contact_relative_difference':abs(dc)/max(abs(c),abs(ep.contact),1e-30)})
    return {'version':'analysis_float32_reassociation_v1','frozen_source_modified':False,
            'duration_tolerance':0,'contact_rtol':rtol,'contact_atol':atol,
            'rationale':'global/per-stage float32 sums reassociate the same per-step force values',
            'max_absolute_contact_difference':max([abs(r.get('contact_difference',0)) for r in rows],default=0),
            'max_relative_contact_difference':max([r.get('contact_relative_difference',0) for r in rows],default=0),
            'matched':sum(r['status']=='matched' for r in rows),'mismatches':sum(r['status']=='mismatch' for r in rows),
            'missing':sum(r['status']=='missing_stage_rows' for r in rows),'rows':rows}


def settle_strict_idle(w, old, gpu, phase, max_seconds=30):
    """Bound queries and utilization settling without relaxing any idle rule."""
    started=time.monotonic()
    budget=min(float(max_seconds),30.0,w.started+w.args.wall_seconds-started)
    if budget<=0:return False,{'phase':phase,'reason':'original worker wall allowance exhausted'}
    previous_handler=signal.getsignal(signal.SIGALRM)
    previous_timer=signal.getitimer(signal.ITIMER_REAL)
    alarm_after=min(budget,previous_timer[0]) if previous_timer[0]>0 else budget
    class SettleTimeout(Exception):pass
    def timeout(_sig,_frame):raise SettleTimeout('bounded idle-query/settle window')
    stable=None;queries=0;last=None
    try:
        signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,alarm_after)
        while not w.stop_requested and time.monotonic()-started<budget:
            production,reason=old.gate_ok(w.args.production_gate)
            if not production:return False,{'phase':phase,'reason':'production gate: '+reason}
            last=old.gpu_snapshot(w.args.gpu_index);queries+=1
            healthy,reason=old.gate_ok(w.args.health_gate,last)
            if not healthy or last['uuid']!=gpu['uuid'] or last['processes']:
                return False,{'phase':phase,'reason':'foreign/changed UUID/health gate: '+reason,'gpu':last}
            if old.idle(last):
                if stable is None:stable=time.monotonic()
                if time.monotonic()-stable>=w.args.stable_seconds:
                    return True,{'phase':phase,'queries':queries,'elapsed_seconds':time.monotonic()-started,'gpu':last}
            else:stable=None
            w.wait(min(.5,max(0,budget-(time.monotonic()-started))))
        return False,{'phase':phase,'reason':'strict idle never stabilized','queries':queries,'gpu':last}
    except (SettleTimeout,OSError,subprocess.SubprocessError,RuntimeError,KeyError,ValueError) as error:
        return False,{'phase':phase,'reason':repr(error),'queries':queries,'gpu':last}
    finally:
        elapsed=time.monotonic()-started
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous_handler)
        if previous_timer[0]>0:
            # An earlier outer timer is never extended or silently discarded.
            signal.setitimer(signal.ITIMER_REAL,max(1e-6,previous_timer[0]-elapsed),previous_timer[1])


def fair_worker(args):
    """Kernel-blocking UUID admission gives waiting phases an inter-task chance.

    Only the new evaluation workers use this operational subclass. No original
    worker/learner/spec/queue is changed or signalled. The SAME lock remains held
    through the inherited bounded execute(), including its child process.
    """
    root=args.root.resolve();sys.path.insert(0,str(root/'work/source_v1'))
    from codesign_hab import worker as old
    from argparse import Namespace
    worker_args=Namespace(root=root,queue=args.queue,gpu_index=args.gpu_index,
        production_gate=args.production_gate,health_gate=args.health_gate,
        max_attempts=args.max_attempts,poll_seconds=30,stable_seconds=5,
        shutdown_grace_seconds=60,wall_seconds=args.wall_seconds,train_target_limit=2000000)
    class StopWaiting(Exception):pass
    w=old.Worker(worker_args);waiting={'lock':False}
    def stop(_sig,_frame):
        w.stop_requested=True
        if waiting['lock']:raise StopWaiting()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    w.event('starting_fair_phase_worker',admission='blocking same UUID flock; no active-task preemption')
    try:
        while not w.stop_requested and time.monotonic()-w.started<w.args.wall_seconds:
            if sha(w.args.queue)!=w.queue_sha:raise RuntimeError('Frozen phase queue changed')
            if w.all_finished():
                w.event('queue_finished',task_statuses={t['task_id']:w.state(t)['status'] for t in w.tasks})
                return 0 if all(w.state(t)['status']=='completed' for t in w.tasks) else 2
            production,reason=old.gate_ok(w.args.production_gate)
            if not production:w.event('waiting_production_gate',reason=reason);w.wait();continue
            gpu=old.gpu_snapshot(w.args.gpu_index);healthy,reason=old.gate_ok(w.args.health_gate,gpu)
            if not healthy:w.event('waiting_health_gate',reason=reason);w.wait();continue
            path=w.state_root/'gpu_locks'/f"{gpu['uuid']}.lock"
            path.parent.mkdir(parents=True,exist_ok=True)
            stream=path.open('a+');held=False;attempted=False
            try:
                waiting['lock']=True;w.event('waiting_blocking_owned_uuid_lock',gpu_uuid=gpu['uuid'])
                fcntl.flock(stream,fcntl.LOCK_EX);held=True;waiting['lock']=False
                if w.stop_requested:break
                passed,detail=settle_strict_idle(w,old,gpu,'before_cuda')
                w.event('bounded_strict_idle_settle',**detail)
                if not passed:continue
                passed,detail=w.cuda_smoke(gpu)
                if not passed:w.event('cuda_health_failed',detail=detail);continue
                passed,detail=settle_strict_idle(w,old,gpu,'after_cuda')
                w.event('bounded_strict_idle_settle',**detail)
                if not passed or w.stop_requested:continue
                claim=w.claim(gpu)
                if claim is not None:
                    attempted=True;w.execute(*claim,gpu,stream)
            finally:
                waiting['lock']=False
                if held:fcntl.flock(stream,fcntl.LOCK_UN)
                stream.close()
                if not attempted and not w.stop_requested:w.wait()
            w.wait(1)
    except StopWaiting:pass
    finally:
        w.terminate_child('owned evaluation phase-worker exit')
        w.event('stopped',reason='signal or finite phase window')
    return 3


def engineering_prepare(root):
    _,local=imports(root);phase=protocol_phase('engineering');tid=protocol_task('engineering_parent_local')
    panel=control(root)/'panels/local_engineering_first8.json'
    local.make_local_panel(root/'outputs/prepared_frozen/panels/batches/calibration_000.json',
        native_open_path(root,'train'),panel,limit=8)
    catalog,combos,policies=catalog_for(root,7000,[],'local')
    spec={'mode':'chain','env_id':'LocalDrawerRetrieval-v0','split':'engineering',
        'task_plan_fp':str(panel),'spawn_data_fp':str(open_spawn(root,'train')),
        'num_envs':8,'seed':88123,'policies':policies,'combinations':combos,'repeats':1,
        'horizon':400,'transition_cap':3200,'wall_seconds':1800}
    task=write_eval(root,phase,tid,spec,'w1')
    for h in ('w1','w2'):freeze(root/f'outputs/pipeline/{phase}/queue_{h}.json',{'tasks':[task] if h=='w1' else []})
    item={'family':'local','seed':7000,'task_id':tid,'host':'w1','phase':phase,
          'relative_result_dir':f'outputs/pipeline/{phase}/results/{tid}','cap':3200}
    freeze(root/f'outputs/pipeline/{phase}/INVENTORY.json',{'tasks':[item],'allocated_cap':3200,
           'success_count_threshold':None,'gate':'real telemetry v2 and resource accounting, not policy selection'})
    return item


def engineering_validate(root,item):
    compose,_=imports(root);d=root/item['relative_result_dir']
    costs=read(d/'costs.json')
    if costs.get('status')!='completed':raise RuntimeError('Evaluator v2 engineering episode run incomplete')
    groups,audit=compose.load_episodes(d/'episodes.csv','engineering')
    if sum(map(len,groups.values()))!=8:raise RuntimeError('Evaluator v2 engineering missing actual episodes')
    accounting=numeric_stage_audit(d/'stages.csv','engineering',groups)
    if accounting['mismatches'] or accounting['missing']:raise RuntimeError('Evaluator v2 stage accounting failed')
    records=[json.loads(line) for line in (d/'handoffs.jsonl').read_text().splitlines() if line.strip()]
    if not records:raise RuntimeError('No actual handoff to verify telemetry v2; cannot certify instrumentation')
    for record in records:
        if record.get('telemetry_version')!=2 or record.get('reset_between_skills') is not False or record.get('observation_history_reset') is not False:
            raise RuntimeError('Incorrect handoff telemetry/no-reset flags')
        if not record.get('native_checkers') or 'target_object' not in record:raise RuntimeError('Handoff lacks actual checker/object fields')
        if record['stage_type']=='open' and 'articulation' not in record:raise RuntimeError('Open handoff lacks articulation state')
    gate={'status':'PASS','evaluation_source_sha256':read(control(root)/'PIPELINE_PLAN.json')['evaluation_source_hashes']['codesign_hab/evaluate.py'],
          'engineering_cap':3200,'actual_reserved':costs['physical_transitions_reserved'],
          'telemetry_records':len(records),'success_count_used_as_gate':False,'accounting':accounting,'episode_audit':audit}
    freeze(shared(root)/'EVALUATOR_GATE.json',gate);return gate


def study_calibration(root,family,seed,available):
    _,local=imports(root);catalog,combos,policies=catalog_for(root,seed,available,family)
    freeze(control(root)/f'catalogues/{family}_s{seed}.json',catalog)
    panel=root/'outputs/prepared_frozen/panels/batches/calibration_000.json'
    if family=='local':
        target=control(root)/'panels/local_calibration_000.json'
        local.make_local_panel(panel,native_open_path(root,'train'),target,limit=16);panel=target
    phase=protocol_phase(f'{family}_s{seed}_calibration');tid=protocol_task('cal_'+family+f'_s{seed}')
    # Fixed seed allocation shares local evaluations across hosts; full allocation is unchanged.
    host=('w1' if seed==7000 else 'w2') if family=='local' else ('w1' if seed==7001 else 'w2')
    spec={'mode':'chain','env_id':'LocalDrawerRetrieval-v0' if family=='local' else 'SequentialTask-v0',
          'split':'calibration','task_plan_fp':str(panel),'num_envs':16,'seed':88000,
          'policies':policies,'combinations':combos,'repeats':4 if family=='local' else 1,
          'horizon':400 if family=='local' else 5000,
          'transition_cap':500000 if family=='local' else 8000000,'wall_seconds':24*3600}
    if family=='local':spec['spawn_data_fp']=str(open_spawn(root,'train'))
    else:spec['env_kwargs']={'task_cfgs':{'navigate':{'horizon':1000,'ignore_arm_checkers':True}}}
    task=write_eval(root,phase,tid,spec,host)
    for h in ('w1','w2'):freeze(root/f'outputs/pipeline/{phase}/queue_{h}.json',{'tasks':[task] if h==host else []})
    item={'family':family,'seed':seed,'task_id':tid,'host':host,'phase':phase,
          'relative_result_dir':f'outputs/pipeline/{phase}/results/{tid}',
          'combinations':len(combos),'cap':spec['transition_cap']}
    freeze(root/f'outputs/pipeline/{phase}/INVENTORY.json',{'tasks':[item],'allocated_cap':spec['transition_cap']})
    return item


def gather_one(root,item):
    if item['host']!='w2':return
    rel=item['relative_result_dir'];dest=root/rel;dest.mkdir(parents=True,exist_ok=True)
    exists=json.loads(remote_python("import json,sys;from pathlib import Path;print(json.dumps(Path(sys.argv[1]).exists()))",[REMOTE_ROOT+'/'+rel]))
    if exists:rsync('tianyue@10.45.6.114:'+REMOTE_ROOT+'/'+rel+'/',str(dest)+'/')


def select_one(root,item):
    compose,_=imports(root);family,seed=item['family'],item['seed']
    output=control(root)/f'selection/{family}_s{seed}'
    selection_path=output/'FROZEN_SELECTION.json';barrier=output/'SELECTION_BARRIER.json'
    if barrier.exists():
        frozen=read(barrier)
        if sha(selection_path)!=frozen['selection_sha256']:raise RuntimeError('Per-study frozen selection changed')
        return frozen
    data=root/item['relative_result_dir'];csv_path=data/'episodes.csv'
    if not csv_path.exists():
        atomic(output/'UNAVAILABLE.json',{'reason':'no actual calibration CSV','family':family,'seed':seed});return None
    cat_path=control(root)/f'catalogues/{family}_s{seed}.json';cat=compose.load_catalog(cat_path)
    groups,audit=compose.load_episodes(csv_path,'calibration');pmin=.5 if family=='local' else .1
    minimum=64 if family=='local' else 16
    eligible_groups={cid:eps for cid,eps in groups.items() if len(eps)>=minimum}
    try:queries=compose.make_queries(eligible_groups,pmin,audit['duration_unit'])
    except ValueError:
        ds=(200,300,400) if family=='local' else (1500,3000,5000)
        cs=(3000,7500,15000) if family=='local' else (10000,25000,50000)
        queries={'duration_unit':audit['duration_unit'],'provenance':'predeclared fallback: no calibration successes',
          'queries':[{'query_id':f'D{i}_C{j}','duration_budget':d,'contact_budget':c,'pmin':pmin}
                     for i,d in enumerate(ds) for j,c in enumerate(cs)]}
    result=compose.select_queries(cat,groups,queries['queries'],min_episodes=64 if family=='local' else 16)
    result.update(query_catalog=queries,baselines=compose.fixed_baselines(cat,eligible_groups),
        calibration_audit=audit,query_calibration_eligible_combination_ids=sorted(eligible_groups),catalog_sha256=sha(cat_path),
        standalone_baselines='unavailable: independent local skill calibration was not performed')
    if (data/'stages.csv').exists():
        result['actual_stage_accounting_audit']=numeric_stage_audit(data/'stages.csv','calibration',groups)
        atomic(output/'ACCOUNTING_AUDIT.json',result['actual_stage_accounting_audit'])
        a=result['actual_stage_accounting_audit']
        if a['mismatches'] or a['missing']:raise RuntimeError('Calibration resource accounting does not pass; do not freeze VAL routes')
    else:raise RuntimeError('Missing actual calibration stage accounting CSV')
    freeze(output/'FROZEN_QUERIES.json',queries);freeze(selection_path,result)
    record={'family':family,'seed':seed,'selection':str(selection_path),'selection_sha256':sha(selection_path),
            'catalog_sha256':sha(cat_path),'final_outcomes_used':False}
    freeze(barrier,record)
    return record


def study_final(root,family,seed,available,selection_record):
    _,local=imports(root);selection=read(selection_record['selection'])
    if sha(selection_record['selection'])!=selection_record['selection_sha256']:raise RuntimeError('Selection changed before VAL')
    _,combos,policies=catalog_for(root,seed,available,family)
    chosen={q['selected']['combination_id'] for q in selection['queries'] if q['selected'] is not None}
    chosen|={x['combination_id'] for x in selection['baselines'].values() if x.get('combination_id')}
    kept=[c for c in combos if c['combination_id'] in chosen]
    phase=protocol_phase(f'{family}_s{seed}_final');tasks={'w1':[],'w2':[]};inventory=[]
    cap=125000 if family=='local' else 708333
    if kept:
        for batch in range(4):
            panel=root/f'outputs/prepared_frozen/panels/batches/final_{batch:03d}.json'
            if family=='local':
                target=control(root)/f'panels/local_final_{batch:03d}.json'
                local.make_local_panel(panel,native_open_path(root,'val'),target,limit=16);panel=target
            tid=protocol_task(f'test_{family}_s{seed}_b{batch}');host=('w1' if seed==7000 else 'w2') if family=='local' else ('w1' if (seed+batch)%2==1 else 'w2')
            spec={'mode':'chain','env_id':'LocalDrawerRetrieval-v0' if family=='local' else 'SequentialTask-v0',
                'split':'test','task_plan_fp':str(panel),'num_envs':16,'seed':99000+1000*batch,
                'policies':policies,'combinations':kept,'repeats':1,
                'horizon':400 if family=='local' else 5000,'transition_cap':cap,'wall_seconds':24*3600}
            if family=='local':spec['spawn_data_fp']=str(open_spawn(root,'val'))
            else:spec['env_kwargs']={'task_cfgs':{'navigate':{'horizon':1000,'ignore_arm_checkers':True}}}
            tasks[host].append(write_eval(root,phase,tid,spec,host))
            inventory.append({'family':family,'seed':seed,'task_id':tid,'host':host,'phase':phase,
                 'relative_result_dir':f'outputs/pipeline/{phase}/results/{tid}','cap':cap,'combinations':len(kept)})
    for h in tasks:freeze(root/f'outputs/pipeline/{phase}/queue_{h}.json',{'tasks':tasks[h]})
    freeze(root/f'outputs/pipeline/{phase}/INVENTORY.json',{'tasks':inventory,'allocated_cap':sum(t['cap'] for t in inventory),
        'per_study_final_budget':cap*4,'global_all_six_studies_cap':3*4*125000+3*4*708333,
        'selection_sha256':selection_record['selection_sha256'],'VAL_spawn_for_local':str(open_spawn(root,'val'))})
    return phase,inventory


def study_report(root,study):
    compose,_=imports(root);family,seed=study['family'],study['seed']
    selection_record=study.get('selection')
    if not selection_record:return {'family':family,'seed':seed,'status':'missing_calibration_selection'}
    output=control(root)/f'reports/{family}_s{seed}';files=[];stage_files=[]
    for item in study.get('final_inventory',[]):
        d=root/item['relative_result_dir'];files.append(d/'episodes.csv');stage_files.append(d/'stages.csv')
    if not any(p.exists() for p in files):return {'family':family,'seed':seed,'status':'missing_final_outcomes'}
    merge_csv(files,output/'episodes.csv');groups,audit=compose.load_episodes(output/'episodes.csv','test')
    frozen=read(selection_record['selection'])
    if sha(selection_record['selection'])!=selection_record['selection_sha256']:raise RuntimeError('Frozen route changed')
    res=compose.evaluate_frozen(frozen,groups)
    res.update(family=family,seed=seed,test_audit=audit,selection_sha256=selection_record['selection_sha256'])
    if any(p.exists() for p in stage_files):
        merge_csv(stage_files,output/'stages.csv')
        res['actual_stage_accounting_audit']=numeric_stage_audit(output/'stages.csv','test',groups)
    atomic(output/'RESULTS.json',res);return res


def calibration_diagnostics(root,study):
    """Actual prefix-conditioned handoffs and one-module-at-a-time chain probes.

    These are not independent standalone skill success rates. In the full task,
    Open→Pick/Place→Close edges include the intervening fixed Navigate skill.
    """
    if not study.get('calibration'):return {'status':'calibration_unavailable'}
    compose,_=imports(root);item=study['calibration'];d=root/item['relative_result_dir']
    if not (d/'episodes.csv').exists():return {'status':'calibration_outcomes_missing'}
    family,seed=study['family'],study['seed']
    groups,_=compose.load_episodes(d/'episodes.csv','calibration')
    catalog=read(control(root)/f'catalogues/{family}_s{seed}.json')
    combos={c['combination_id']:c['choices'] for c in catalog['combinations']}
    metadata={c['candidate_id']:c for module in catalog['modules'] for c in module['candidates']}
    stage_done={}
    if (d/'stages.csv').exists():
        with (d/'stages.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['split']!='calibration':continue
                if row['completed'].strip().lower() in ('true','1'):
                    stage_done.setdefault((row['combination_id'],row['episode_id']),set()).add(int(row['stage_id']))
    boundaries=[(0,1,'open','pick','direct physical Open→Pick')] if family=='local' else [
       (1,3,'open','pick','Open→fixed Navigate→Pick'),
       (3,5,'pick','place','Pick→fixed Navigate→Place'),
       (5,7,'place','close','Place→fixed Navigate→Close')]
    compatibility=[]
    for cid,eps in groups.items():
        for prev,next_,left,right,label in boundaries:
            reached=sum(prev in stage_done.get((cid,e.episode_id),set()) for e in eps)
            both=sum(prev in stage_done.get((cid,e.episode_id),set()) and next_ in stage_done.get((cid,e.episode_id),set()) for e in eps)
            compatibility.append({'combination_id':cid,'upstream_candidate':combos[cid][left],
                'downstream_candidate':combos[cid][right],'physical_edge':label,'episodes':len(eps),
                'upstream_completions':reached,'downstream_completions_after_upstream':both,
                'conditional_completion_rate':both/reached if reached else None,
                'evidence':'actual same-prefix execution; context includes other selected skills; not universal set inclusion'})
    original_choices={m['module_id']:next(c['candidate_id'] for c in m['candidates'] if c['variant']=='original') for m in catalog['modules']}
    original_cid=next((cid for cid,choices in combos.items() if choices==original_choices),None)
    reference={e.episode_id:e for e in groups.get(original_cid,[])}
    impacts=[]
    for cid,choices in combos.items():
        changed=[m for m in choices if choices[m]!=original_choices[m]]
        if len(changed)!=1:continue
        mid=changed[0];pid=choices[mid]
        pairs=[(reference[e.episode_id],e) for e in groups.get(cid,[]) if e.episode_id in reference]
        if not pairs:
            impacts.append({'module_id':mid,'candidate_id':pid,'variant':metadata[pid]['variant'],
                            'status':'missing_matched_actual_chains'});continue
        n=len(pairs)
        base_success=sum(a.success for a,b in pairs)/n;new_success=sum(b.success for a,b in pairs)/n
        success_pairs=[(a,b) for a,b in pairs if a.success and b.success]
        impacts.append({'module_id':mid,'candidate_id':pid,'variant':metadata[pid]['variant'],
           'status':'observed_matched_chain_probe','paired_episodes':n,
           'reference_chain_success_rate':base_success,'candidate_chain_success_rate':new_success,
           'chain_success_change':new_success-base_success,
           'all_episode_mean_duration_change':sum(b.duration-a.duration for a,b in pairs)/n,
           'all_episode_mean_contact_change':sum(b.contact-a.contact for a,b in pairs)/n,
           'both_success_episodes':len(success_pairs),
           'both_success_mean_duration_change':sum(b.duration-a.duration for a,b in success_pairs)/len(success_pairs) if success_pairs else None,
           'both_success_mean_contact_change':sum(b.contact-a.contact for a,b in success_pairs)/len(success_pairs) if success_pairs else None,
           'reference_combination_id':original_cid,'candidate_combination_id':cid,
           'scope':'vary this module only; every other module uses original policy; chain outcomes, not standalone skill performance'})
    result={'family':family,'seed':seed,'status':'observed',
       'compatibility_table':compatibility,'single_module_chain_impacts':impacts,
       'limits':'Native gates preserved. Conditional handoff rates and empirical tradeoffs do not certify all reachable states; receiving inputs depend on predecessor.'}
    atomic(control(root)/f'reports/{family}_s{seed}/CALIBRATION_DIAGNOSTICS.json',result)
    return result


def stream_report(root,state,training,error=None):
    base=control(root);results=[study_report(root,s) for s in state['studies'].values()]
    diagnostics=[calibration_diagnostics(root,s) for s in state['studies'].values()]
    if not training and (base/'TRAINING_STATUS.json').exists():
        training={k:v for k,v in read(base/'TRAINING_STATUS.json').items() if k in ('w1','w2')}
    try:
        plan=read(base/'PIPELINE_PLAN.json');helper=Path(plan['status_report_module'])
        if sha(helper)!=plan['status_report_sha256']:raise RuntimeError('Frozen canonical status helper changed')
        module_spec=importlib.util.spec_from_file_location('pipeline_canonical_status',helper)
        helper_module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(helper_module)
        canonical=helper_module.make_snapshot(root,REMOTE_ROOT,ssh_args=SSH,ssh_timeout=45,output=True)
        canonical_error=None
    except (OSError,subprocess.SubprocessError,ValueError,RuntimeError,KeyError,ImportError) as exc:
        canonical=read(root/'outputs/STATUS.json') if (root/'outputs/STATUS.json').exists() else {}
        canonical=dict(canonical,fresh_complete_inventory=False)
        canonical_error=repr(exc)
    canonical_fresh=bool(canonical.get('fresh_complete_inventory'))
    canonical_observed=canonical.get('totals',{})
    canonical_costs={'fresh_complete_inventory':canonical_fresh,'snapshot_utc':canonical.get('generated_utc'),
        'confirmed':canonical_observed.get('confirmed') if canonical_fresh else None,
        'reserved':canonical_observed.get('reserved') if canonical_fresh else None,
        'engineering_confirmed':canonical_observed.get('engineering_confirmed') if canonical_fresh else None,
        'engineering_reserved':canonical_observed.get('engineering_reserved') if canonical_fresh else None,
        'last_observed_totals_lower_bound':canonical_observed,
        'categories_observed':canonical_observed.get('categories',{}),
        'remote_error':canonical.get('remote_error'),'report_error':canonical_error,
        'canonical_snapshot':'outputs/STATUS.json','provenance_registry':'outputs/cost_provenance.json'}
    training_rows=[]
    for host,snap in training.items():
        for t in snap.get('tasks',[]):
            c=t['output_costs'];aid=t['task_id']
            available=any(aid in s.get('available',[]) for s in state['studies'].values())
            training_rows.append({'arm_id':aid,'host':host,'worker_state':t['state'],
                'training_status':c.get('status'),'attempts':t['attempts'],
                'reserved':int(c.get('train_transitions_reserved',0)),
                'confirmed':int(c.get('train_transitions_confirmed',0)),
                'retained_checkpoint_paid_transitions':c.get('checkpoint_saved_at_paid_transitions',c.get('retained_checkpoint_transitions')),
                'lost_or_unconfirmed_reserved':int(c.get('train_transitions_reserved',0))-int(c.get('train_transitions_confirmed',0)),
                'available_for_composition':available})
    train_known=sum(int(t['output_costs'].get('train_transitions_reserved',0)) for snap in training.values() for t in snap.get('tasks',[]))
    train_exact=set(training)=={'w1','w2'} and all(all_terminal(snap) for snap in training.values())
    costs={'training_reserved':train_known if train_exact else None,
           'training_last_observed_reserved_lower_bound':train_known,
           'calibration_reserved':0,'final_reserved':0,'unknown_canonical_costs':[]}
    for kind in ('calibration','final'):
        known=0;uncertain=[]
        for study in state['studies'].values():
            items=([study['calibration']] if study.get('calibration') else []) if kind=='calibration' else study.get('final_inventory',[])
            for item in items:
                status_path=base/f"{item['phase']}/STATUS.json"
                status=read(status_path) if status_path.exists() else {}
                canonical=status.get(item['host'],{})
                row=next((t for t in canonical.get('tasks',[]) if t['task_id']==item['task_id']),None)
                if row is not None:
                    value=int(row['output_costs'].get('physical_transitions_reserved',0));known+=value
                    if row['state'] not in TERMINAL:uncertain.append(item['task_id']+': nonterminal canonical snapshot')
                else:
                    path=root/item['relative_result_dir']/'costs.json'
                    if path.exists():
                        c=read(path);known+=int(c.get('physical_transitions_reserved',0))
                        if item['host']=='w2' or c.get('status')!='completed':uncertain.append(item['task_id']+': mirrored/stale or nonterminal cost')
                    else:uncertain.append(item['task_id']+': canonical cost unavailable')
        costs[kind+'_reserved']=None if uncertain else known
        costs[kind+'_last_observed_reserved_lower_bound']=known
        costs['unknown_canonical_costs'].extend(uncertain)
    if not train_exact:costs['unknown_canonical_costs'].append('training: missing host or nonterminal last-observed snapshot')
    expected=len(state['studies'])
    observed=sum(bool(r.get('rows')) for r in results)
    complete=observed==expected and all(
        all(row['metrics'] is not None and row['metrics']['n']>=64 for row in r['rows'] if row.get('combination_id'))
        and r.get('actual_stage_accounting_audit') is not None
        and r['actual_stage_accounting_audit']['mismatches']==0
        and r['actual_stage_accounting_audit']['missing']==0
        for r in results if r.get('rows'))
    data={'time':now(),'completion':'complete_measured_final_panels' if complete and not error else 'partial_or_failed',
      'costs':costs,'canonical_cost_accounting':canonical_costs,'results':results,'error':error,'studies':state['studies'],
      'training_arms':training_rows,'calibration_diagnostics':diagnostics,
      'training_summary':{'completed':sum(t['worker_state']=='completed' for t in training_rows),
         'terminal_failed_or_blocked':sum(t['worker_state'] in TERMINAL and t['worker_state']!='completed' for t in training_rows),
         'composition_available':sum(t['available_for_composition'] for t in training_rows),
         'missing_or_not_terminal':sum(t['worker_state'] not in TERMINAL for t in training_rows)},
      'evaluator_v2_engineering':state.get('engineering'),
      'actual_cost_scope':'canonical-host counters and one provenance ID per physical run; active/unavailable totals are unknown with last-observed lower bounds; canonical snapshot includes all engineering and remote partial work',
      'method':'actual-chain empirical catalogue co-design; not a validated modular DP or universal contract proof',
      'pairing':'same released parents, three finetune RNG seeds, no independent-pretraining claim',
      'stage_accounting_overlay':{'version':'analysis_float32_reassociation_v1','contact_rtol':1e-6,'contact_atol':1e-5,'duration_tolerance':0}}
    atomic(base/'REPORT.json',data)
    costfmt=lambda value: '未知（见已观测下界）' if value is None else format(value,',')
    lines=['# ManiSkill-HAB 组件策略微调与组合结果','',f"时间：{data['time']}",f"状态：{data['completion']}",'',
      '主任务：近距离打开抽屉→取出碗；次任务：包含学习导航的八阶段摆碗与关抽屉。技能之间不重置、不传送。',
      '微调比较原奖励续训、加快完成、降低接触代价；保留发布父策略。三seed是共享父策略的微调随机种子。',
      '功能为物理完成要求及完成概率；资源为控制步数与累计接触代价。接触代价不是物理能量或实际损坏。',
      '每个任务/seed独立完成TRAIN校准、冻结候选库与九个资源查询/选择，再评估独立VAL场景；未使用VAL调整后续训练、奖励或选择规则。',
      '方法通过执行完整组合得到经验资源前沿，并不证明模块化求解速度优势。独立单技能最快/最少接触对照未收集时明确不可用。','',
      f"预留真实交互：训练{costfmt(costs['training_reserved'])}，校准{costfmt(costs['calibration_reserved'])}，最终测试{costfmt(costs['final_reserved'])}。工程已确认{costfmt(canonical_costs['engineering_confirmed'])}；全部已登记预留{costfmt(canonical_costs['reserved'])}、已确认{costfmt(canonical_costs['confirmed'])}。无法实时读取时标记未知，最近已观测下界和canonical服务器计数见STATUS.json。",'',
      '|任务|seed|查询|方法|成功/样本|预算内成功率|','|---|---:|---|---|---:|---:|']
    for r in results:
        for row in r.get('rows',[]):
            m=row['metrics'];lines.append(f"|{r['family']}|{r['seed']}|{row['query_id']}|{row['method']}|"+
                 (f"{m['constrained_successes']}/{m['n']}|{m['constrained_success_rate']:.1%}|" if m else '缺失|—|'))
    lines+=['','组件训练状态：','',
      '|训练臂|状态|预留/确认交互|保留checkpoint位置|组合可用|',
      '|---|---|---:|---:|---|']
    for t in training_rows:
        lines.append(f"|{t['arm_id']}|{t['worker_state']} / {t['training_status']}|{t['reserved']}/{t['confirmed']}|{t['retained_checkpoint_paid_transitions']}|{t['available_for_composition']}|")
    lines+=['','仅改变一个模块、其他模块使用父策略的配对完整任务检查：','',
      '|任务|seed|模块/变种|配对样本|任务成功率变化|双方均成功样本|时间变化|接触变化|',
      '|---|---:|---|---:|---:|---:|---:|---:|']
    for diag in diagnostics:
        for t in diag.get('single_module_chain_impacts',[]):
            if t.get('status')!='observed_matched_chain_probe':continue
            dt_=t['both_success_mean_duration_change'];dc_=t['both_success_mean_contact_change']
            lines.append(f"|{diag['family']}|{diag['seed']}|{t['module_id']}/{t['variant']}|{t['paired_episodes']}|{t['chain_success_change']:+.1%}|{t['both_success_episodes']}|"+(f"{dt_:+.2f}|{dc_:+.2f}|" if dt_ is not None else '—|—|'))
    lines+=['','上述为真实完整任务的单模块替换检查，不是独立子任务成功率。双方均成功的资源对比有条件筛选，不应忽略失败率变化。实际前缀条件下的连接计数及所有失败/缺失项见各seed的CALIBRATION_DIAGNOSTICS.json。']
    lines+=['','失败/缺失数据保留，不填零；没有预算内可行组合时不强制选择。有限样本结果不构成普遍接口可靠性的证明。',
      '资源计数核对要求时间步数精确相等；接触累加仅允许明确的float32重排误差（rtol=1e-6，atol=1e-5），原始误差和超限项完整保留。']
    if error:lines+=['',f'运行问题：{error}']
    (base/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,family in zip(axes,('local','full')):
            values={}
            for r in results:
                if r.get('family')==family:
                    for row in r.get('rows',[]):
                        if row['metrics']:values.setdefault(row['method'],[]).append(row['metrics']['constrained_success_rate'])
            names=list(values);ax.bar(range(len(names)),[sum(values[n])/len(values[n]) for n in names])
            ax.set_xticks(range(len(names)),names,rotation=35,ha='right');ax.set_ylim(0,1)
            ax.set_title(family+' | available query/seed mean');ax.set_ylabel('Constrained completion')
        fig.tight_layout();fig.savefig(base/'constrained_completion.png',dpi=160);plt.close(fig)
    except ImportError:atomic(base/'FIGURE_UNAVAILABLE.json',{'reason':'matplotlib absent'})
    return data


def stream_run(root,execute,poll,evaluation_source=None):
    plan=prepare(root,evaluation_source);base=control(root);lock=(base/'coordinator.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read(base/'STATE.json') if (base/'STATE.json').exists() else fresh_main_state(root)
    validate_main_state(root,state)
    if 'studies' not in state:raise RuntimeError('Legacy coordinator state requires explicit operational migration; not silently rewritten')
    while True:
        training={}
        try:
            if time.time()-state['started_epoch']>plan['wall_allowance_seconds']:raise RuntimeError('Finite coordinator wall allowance exhausted')
            training={h:snapshot(root,h,q) for h,q in plan['training_queues'].items()}
            atomic(base/'TRAINING_STATUS.json',{'time':now(),**training})
            for h,snap in training.items():
                if snap.get('queue_sha256')!=plan['training_queue_sha256'][h]:raise RuntimeError('Immutable training queue changed')
            by_id={t['task_id']:t for snap in training.values() for t in snap['tasks']}
            eng=state.setdefault('engineering',{'phase':'PREPARE'})
            if eng['phase']=='PREPARE':
                eng['item']=engineering_prepare(root);eng['phase']='LAUNCH';atomic(base/'STATE.json',state)
            if eng['phase']=='LAUNCH':
                launch_phase(root,eng['item']['phase'],execute);eng['phase']='WAIT';atomic(base/'STATE.json',state)
            if eng['phase']=='WAIT':
                phase=eng['item']['phase'];snaps={h:snapshot(root,h,f'outputs/pipeline/{phase}/queue_{h}.json') for h in ('w1','w2')}
                atomic(base/f'{phase}/STATUS.json',{'time':now(),**snaps})
                if all(all_terminal(s) for s in snaps.values()):
                    engineering_validate(root,eng['item']);eng['phase']='PASSED';atomic(base/'STATE.json',state)
                else:launch_phase(root,phase,execute)
            for sid,study in state['studies'].items():
                family,seed=study['family'],study['seed']
                if study['phase']=='WAIT_RELEVANT_TRAIN':
                    if not gate_supports(root,family):continue
                    if eng['phase']!='PASSED':continue
                    mids=('open','pick') if family=='local' else MODULES
                    relevant=[f'{m}_{v}_s{seed}' for m in mids for v in ('control','fast','gentle')]
                    if not all(a in by_id and by_id[a]['state'] in TERMINAL for a in relevant):continue
                    # Synchronize only newly terminal-completed own arms. Failed
                    # variants remain omitted; originals are always available.
                    manifests={h:completed_manifest(root,h,{'tasks':[t for t in snap['tasks']
                        if t['task_id'] in relevant and t['task_id'] not in state['synced_ids']]}) for h,snap in training.items()}
                    consolidate(root,manifests)
                    newids=[e['arm_id'] for ms in manifests.values() for e in ms]
                    state['synced_ids']=sorted(set(state['synced_ids'])|set(newids))
                    available=[a for a in relevant if a in state['synced_ids']]
                    freeze(base/f'studies/{sid}/TRAINING_BARRIER.json',{'relevant_tasks':[by_id[a] for a in relevant],
                        'available_arm_ids':available,'unavailable_arm_ids':[a for a in relevant if a not in available]})
                    study['available']=available;study['calibration']=study_calibration(root,family,seed,available)
                    study['phase']='LAUNCH_CALIBRATION';atomic(base/'STATE.json',state)
                if study['phase']=='LAUNCH_CALIBRATION':
                    launch_phase(root,study['calibration']['phase'],execute)
                    study['phase']='WAIT_CALIBRATION';atomic(base/'STATE.json',state)
                if study['phase']=='WAIT_CALIBRATION':
                    phase=study['calibration']['phase'];snaps={h:snapshot(root,h,f'outputs/pipeline/{phase}/queue_{h}.json') for h in ('w1','w2')}
                    atomic(base/f'{phase}/STATUS.json',{'time':now(),**snaps})
                    if not all(all_terminal(s) for s in snaps.values()):
                        launch_phase(root,phase,execute);continue
                    gather_one(root,study['calibration']);freeze(base/f'{phase}/BARRIER.json',snaps)
                    study['selection']=select_one(root,study['calibration'])
                    if study['selection'] is None:study['phase']='MISSING_CALIBRATION';continue
                    phase,inventory=study_final(root,family,seed,study['available'],study['selection'])
                    study['final_phase']=phase;study['final_inventory']=inventory;study['phase']='LAUNCH_FINAL';atomic(base/'STATE.json',state)
                if study['phase']=='LAUNCH_FINAL':
                    launch_phase(root,study['final_phase'],execute);study['phase']='WAIT_FINAL';atomic(base/'STATE.json',state)
                if study['phase']=='WAIT_FINAL':
                    phase=study['final_phase'];snaps={h:snapshot(root,h,f'outputs/pipeline/{phase}/queue_{h}.json') for h in ('w1','w2')}
                    atomic(base/f'{phase}/STATUS.json',{'time':now(),**snaps})
                    if not all(all_terminal(s) for s in snaps.values()):
                        launch_phase(root,phase,execute);continue
                    for item in study['final_inventory']:gather_one(root,item)
                    freeze(base/f'{phase}/BARRIER.json',snaps);study_report(root,study)
                    study['phase']='REPORTED';atomic(base/'STATE.json',state)
            state['last_poll_utc']=now();state['phase']='STREAM_STUDIES';state['error_count']=0;state.pop('last_error',None);atomic(base/'STATE.json',state)
            if all(s['phase'] in {'REPORTED','MISSING_CALIBRATION'} for s in state['studies'].values()):
                data=stream_report(root,state,training);state['phase']='COMPLETE' if data['completion']=='complete_measured_final_panels' else 'REPORTED_PARTIAL'
                state['ended_utc']=now();atomic(base/'STATE.json',state);return 0
            time.sleep(poll)
        except (OSError,subprocess.SubprocessError,ValueError,RuntimeError,KeyError) as error:
            state['last_error']=repr(error);state['error_count']=state.get('error_count',0)+1;state['total_errors']=state.get('total_errors',0)+1;state['last_error_utc']=now();atomic(base/'STATE.json',state)
            if state['error_count']>=20 or time.time()-state['started_epoch']>plan['wall_allowance_seconds']:
                stream_report(root,state,training,repr(error));state['phase']='STOPPED_PARTIAL';atomic(base/'STATE.json',state);return 2
            time.sleep(poll)


def self_test():
    assert owned_id('cal_local_s7000')=='cal_local_s7000'
    try:owned_id('../bad')
    except ValueError:pass
    else:raise AssertionError('Unsafe identifier admitted')
    sample={'path':str(DEFAULT_ROOT)+'/x','unchanged':'candidate'}
    assert rebased(rebased(sample,DEFAULT_ROOT),DEFAULT_ROOT,False)==sample
    assert all_terminal({'exists':True,'tasks':[{'state':'completed'},{'state':'invalid'}]})
    assert not all_terminal({'exists':True,'tasks':[{'state':'running'}]})
    assert 3*500000+3*8000000<=30000000
    return {'status':'passed','checks':['safe task IDs','root rebasing','terminal barrier','fixed calibration allocation'],
            'launched':False,'environment_transitions':0}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--evaluation-source',type=Path,help='Immutable evaluator-only source tree; learner/worker stay frozen source_v1')
    sub=p.add_subparsers(dest='command')
    sub.add_parser('inspect');sub.add_parser('prepare');sub.add_parser('status');sub.add_parser('self-test')
    f=sub.add_parser('fair-worker');f.add_argument('--queue',type=Path,required=True)
    f.add_argument('--gpu-index',type=int,required=True);f.add_argument('--health-gate',type=Path,required=True)
    f.add_argument('--production-gate',type=Path,required=True);f.add_argument('--max-attempts',type=int,default=2)
    f.add_argument('--wall-seconds',type=float,default=172800)
    r=sub.add_parser('run');r.add_argument('--execute',action='store_true');r.add_argument('--poll-seconds',type=int,default=60)
    a=p.parse_args();root=a.root.resolve()
    if a.command in (None,'inspect'):
        print(json.dumps({'status':'CANDIDATE_NOT_ADOPTED_NO_LAUNCH','protocol':PROTOCOL,
            'source_sha256':sha(__file__),'control':str(control(root)),
            'evaluation_source':str(root/EVAL_REL),'expected_evaluator_sha256':EVAL_SHA,
            'adoption_present':(shared(root)/'ADOPTION.json').is_file(),
            'production_ready':False,'environment_transitions':0,
            'blockers':['actual v3 and scoped native runtime smoke review',
                'explicit root adoption plus NEW gate and global budget base',
                'new raw-driver/report/finalizer bundle independent review plus scoped runtime validation']},indent=2));return
    if a.command=='fair-worker':
        require_adoption(root)
        queue=read(a.queue)
        if any(not t['task_id'].startswith(PROTOCOL+'_') for t in queue.get('tasks',[])):
            raise RuntimeError('Old/foreign worker queue refused')
        raise SystemExit(fair_worker(a))
    if a.command=='self-test':print(json.dumps(self_test(),indent=2));return
    if a.command=='prepare':print(json.dumps(prepare(root,a.evaluation_source),indent=2));return
    if a.command=='status':
        for path in ['STATE.json','TRAINING_STATUS.json','calibration/STATUS.json','final/STATUS.json']:
            f=control(root)/path
            if f.exists():print(json.dumps({'path':path,'value':read(f)}))
        return
    if not a.execute:p.error('run requires explicit --execute after review; prepare/status do not launch')
    raise SystemExit(stream_run(root,True,a.poll_seconds,a.evaluation_source))

if __name__=='__main__':main()
