"""Bounded pooled-catalogue prospective validation, using immutable WP9 runtime."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shlex
import sys
import time
import numpy as np

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/wp10a_pooled_catalogue_20261207_v1'
PLAN_SHA='e45cb82545a09d66c864d960de9e11b78e0a4acc95d4fd1d50332b8c05ff1dd0'
MAIN_SHA='2349854158e6cf63fed72a72a3bfd087ae8f5ce46a9bb0b8704e0214a053c09c'
PREFIX='ev6_wp10a_pooled'


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def freeze(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    blob=(json.dumps(clean(v),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==blob,'Frozen bytes differ: '+str(p)
    else:
        with p.open('xb') as f:f.write(blob)

def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(clean(v),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n');t.replace(p)

def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def base():
    assert sha(OUT/'PLAN.json')==PLAN_SHA
    for p,h in read(OUT/'PLAN.json')['source_pins'].items():assert sha(p)==h,p
    q=load('wp10a_transport',ROOT/'work/localquick_20261206_v1/coordinator.py');q.install_transport(ROOT)
    m=load('wp10a_original_runtime',ROOT/'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py')
    assert sha(m.__file__)==MAIN_SHA;m.require_adoption(ROOT);return m

def catalogue():
    policies={};maps={'open':{},'pick':{}}
    for seed in (7000,7001):
        cat=read(ROOT/f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json')
        for module in cat['modules']:
            name=module['module_id']
            for c in module['candidates']:
                assert sha(c['checkpoint'])==c['checkpoint_sha256']
                entry=dict(config=c['config'],checkpoint=c['checkpoint'])
                old=policies.get(c['candidate_id']);assert old is None or old==entry
                policies[c['candidate_id']]=entry
                idx=1 if c['variant']=='original' else {'continue':2,'control':2,'fast':3,'gentle':4}[c['variant']]+(3 if seed==7001 else 0)
                anon=name[0].upper()+str(idx)
                assert anon not in maps[name] or maps[name][anon]==c['candidate_id']
                maps[name][anon]=c['candidate_id']
    assert len(policies)==14 and all(len(v)==7 for v in maps.values())
    return policies,maps

def pair(rawmaps,cid):
    o,p=cid.split('/');a,b=rawmaps['open'][o],rawmaps['pick'][p]
    return dict(combination_id=a+'|'+b,choices=dict(open=a,pick=b))

def task(main,phase,tid,cids,batch,panels,policies,maps):
    assert 1<=len(cids)<=8 and len(set(cids))==len(cids)
    result=ROOT/f'outputs/pipeline/{phase}/results/{tid}'
    assert not result.exists(),'New physical result already exists'
    spec=dict(mode='chain',env_id='LocalDrawerRetrieval-v0',split='test',
        task_plan_fp=panels['local_panel_path'],spawn_data_fp=str(main.open_spawn(ROOT,'val')),
        num_envs=16,seed=panels['seed'],policies=policies,combinations=[pair(maps,c) for c in cids],
        repeats=1,horizon=400,transition_cap=6400*len(cids),wall_seconds=3600,
        output_dir=str(result),initialization_comparison_mode=main.COMPARISON_MODE)
    sp=ROOT/f'outputs/pipeline/{phase}/specs/{tid}.json';freeze(sp,spec)
    rp=ROOT/f'outputs/pipeline/{phase}/remote_specs/{tid}.json';freeze(rp,main.rebased(spec,ROOT,True))
    dispatcher=main.load_file('wp10a_original_dispatcher',ROOT/main.BUNDLE_REL/'raw_evaluate.py')
    raw=dispatcher.build_plan(ROOT,phase,tid,sp,read(ROOT/'outputs/evaluation_ev6/main/PIPELINE_PLAN.json'))
    rawsp=sp.with_name(tid+'.raw_plan.json');freeze(rawsp,raw)
    remote_raw=main.rebased(raw,ROOT,True);remote_raw['spec_sha256']=sha(rp)
    rr=rp.with_name(tid+'.raw_plan.json');freeze(rr,remote_raw)
    h=main.REMOTE_ROOT
    t=dict(task_id=tid,argv=[h+'/work/venv/bin/python',h+'/'+main.BUNDLE_REL+'/raw_evaluate.py','--execute','--root',h,
        '--plan',h+f'/outputs/pipeline/{phase}/specs/{tid}.raw_plan.json','--plan-sha256',sha(rr)],
        cwd=main.rebased(read(ROOT/'outputs/evaluation_ev6/main/PIPELINE_PLAN.json')['evaluation_source'],ROOT,True),
        log=h+f'/outputs/pipeline/{phase}/logs/{tid}.log',expected_done=dict(path=main.rebased(str(result),ROOT,True)+'/DRIVER_DONE.json',json_conditions=dict(status='completed')),
        transition_category='final',retry_safe=True,timeout_seconds=3600)
    item=dict(host='w2',phase=phase,task_id=tid,batch=batch,candidates=cids,relative_result_dir=str(result.relative_to(ROOT)),
        cap=spec['transition_cap'],raw_cap=raw['raw_initialization_lane_step_cap'],episodes_per_combination=16,
        planned_combinations=len(cids),local_spec_sha256=sha(sp),remote_spec_sha256=sha(rp),remote_raw_plan_sha256=sha(rr))
    return t,item

def physical_prepare():
    main=base();assert not (OUT/'EXECUTION_PLAN.json').exists()
    assert read(OUT/'CPU_TEST_RECEIPT.json')['status']=='PASS'
    frozen=read(OUT/'FROZEN_CHOICES.json');assert frozen['plan_sha256']==PLAN_SHA
    cids=frozen['validation_candidates'];assert 2<=len(cids)<=8 and len(set(cids))==len(cids) and 'O1/P1' in cids
    policies,maps=catalogue();assert frozen['mapping']==maps
    utility=load('wp10a_new_val_panels',HERE/'val_panels.py')
    panels=utility.prepare(ROOT,OUT/'FROZEN_CHOICES.json',sha(OUT/'FROZEN_CHOICES.json'))
    freeze(OUT/'VAL_PANEL_MANIFEST.json',panels)
    identity={c:pair(maps,c)['combination_id'] for c in cids};freeze(OUT/'IDENTITY_MAP.json',identity)
    unseen=frozen['crossseed_unmeasured_candidates'];assert len(unseen)>=2 and set(unseen)<=set(cids)
    smoke=unseen[0];inventory=[];stage_queues={}
    for label in ('smoke','final'):
        phase=PREFIX+'_'+label;tasks=[]
        for b in panels['batches']:
            bi=b['batch'];own=[smoke] if label=='smoke' and bi==0 else ([] if label=='smoke' else [c for c in cids if not (bi==0 and c==smoke)])
            for chunk in range(0,len(own),4):
                part=own[chunk:chunk+4];tid=f'{phase}_b{bi}_g{chunk//4}'
                t,item=task(main,phase,tid,part,bi,b,policies,maps);tasks.append(t);inventory.append(item)
        assert tasks
        for host,rows in [('w2',tasks),('w1',[])]:freeze(ROOT/f'outputs/pipeline/{phase}/queue_{host}.json',dict(tasks=rows))
        freeze(ROOT/f'outputs/pipeline/{phase}/INVENTORY.json',dict(tasks=[i for i in inventory if i['phase']==phase]))
        stage_queues[label]=phase
    assert sum(x['cap'] for x in inventory)==len(cids)*64*400<=204800
    assert sum(x['raw_cap'] for x in inventory)<=24576
    freeze(OUT/'INVENTORY.json',dict(tasks=inventory,episodes=len(cids)*64))
    freeze(OUT/'RESERVATIONS.json',dict(control_cap=204800,raw_lane_tick_cap=24576,reserved_control=sum(x['cap'] for x in inventory),reserved_raw=sum(x['raw_cap'] for x in inventory),new_training=0,new_updates=0,tasks=inventory,original_global_ledger_unchanged=True))
    freeze(OUT/'COST_PROVENANCE.json',dict(sources=[dict(canonical_host='wulab2',category='wp10a_new_final',relative_path=i['relative_result_dir']+'/costs.json',mirrors_count_once=True) for i in inventory]))
    pins={str(p):sha(p) for p in HERE.glob('*.py')}
    inputs={str(p):sha(p) for p in OUT.rglob('*.json') if p.name not in ('STATE.json','EXECUTION_PLAN.json','ACTUAL_COSTS.json')}
    for phase in stage_queues.values():
        for p in (ROOT/f'outputs/pipeline/{phase}').rglob('*.json'):inputs[str(p)]=sha(p)
    remote_paths=[main.rebased(str(ROOT/i['relative_result_dir']),ROOT,True) for i in inventory]
    remote_absence=json.loads(main.remote_python("import sys,json;from pathlib import Path;ps=json.loads(sys.argv[1]);print(json.dumps({'all_absent':all(not Path(p).exists() for p in ps),'paths':ps}))",[json.dumps(remote_paths)]))
    assert remote_absence['all_absent'],'Remote prospective result already exists'
    freeze(OUT/'ACTUAL_PRE_DATA_REMOTE_ABSENCE.json',dict(checked_utc=now(),**remote_absence))
    inputs[str(OUT/'ACTUAL_PRE_DATA_REMOTE_ABSENCE.json')]=sha(OUT/'ACTUAL_PRE_DATA_REMOTE_ABSENCE.json')
    e=dict(created_utc=now(),plan_sha256=PLAN_SHA,frozen_choices_sha256=sha(OUT/'FROZEN_CHOICES.json'),
        stages=stage_queues,deadline_epoch=time.time()+7200,worker_attempts=1,allowed_host='w2',allowed_gpus=[0,1,3],
        source_sha256=pins,input_sha256=inputs,physical_results_absent=all(not (ROOT/i['relative_result_dir']).exists() for i in inventory))
    assert e['physical_results_absent'];freeze(OUT/'EXECUTION_PLAN.json',e)
    freeze(OUT/'PRE_DATA_ADMISSION.json',dict(created_utc=now(),execution_plan_sha256=sha(OUT/'EXECUTION_PLAN.json'),choices_sha256=sha(OUT/'FROZEN_CHOICES.json'),PLAN_sha256=PLAN_SHA,new_data_absent=True))
    atomic(OUT/'STATE.json',dict(phase='PREPARED_NOT_LAUNCHED',created_utc=now()))
    return e

def verify():
    main=base();e=read(OUT/'EXECUTION_PLAN.json')
    assert sha(OUT/'EXECUTION_PLAN.json')==read(OUT/'PRE_DATA_ADMISSION.json')['execution_plan_sha256']
    assert time.time()<e['deadline_epoch'],'New validation deadline expired'
    for p,h in {**e['source_sha256'],**e['input_sha256']}.items():assert sha(p)==h,p
    return main,e

def sync_panels(main):
    code="import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v;p.write_bytes(v)"
    for p in sorted((OUT/'panels').glob('*.json')):
        main.remote_python(code,[main.rebased(str(p),ROOT,True),p.read_bytes().hex(),sha(p)])

def launch(main,e,label):
    phase=e['stages'][label];main.upload_phase(ROOT,phase)
    remaining=int(e['deadline_epoch']-time.time());assert remaining>0
    runtime=main.REMOTE_ROOT+'/work/evaluation_ev6_runtime_2349854158e6.py'
    workers=[]
    for gpu in (0,1,3):
        h=main.REMOTE_ROOT;gate=json.loads(main.remote_python("import sys;from pathlib import Path;print(Path(sys.argv[1]).read_text())",[h+f'/outputs/gates/gpu{gpu}.json']))
        assert gate['status']=='PASS' and gate['render_passed'] is True
        unit=f'crl-mshab-wp10a-{label}-w2-g{gpu}'
        argv=[h+'/work/venv/bin/python',runtime,'--root',h,'fair-worker','--queue',h+f'/outputs/pipeline/{phase}/queue_w2.json','--gpu-index',str(gpu),'--production-gate',h+'/outputs/gates/production.json','--health-gate',h+f'/outputs/gates/gpu{gpu}.json','--max-attempts','1','--wall-seconds',str(remaining)]
        script='\n'.join(['#!/bin/bash','set -euo pipefail','source '+shlex.quote(h+'/work/activate_environment.sh'),'export PYTHONPATH='+shlex.quote(h+'/work/source_v1'),'cd '+shlex.quote(h+'/work/source_v1'),'exec '+shlex.join(argv)])+'\n'
        scriptp=h+f'/work/wp10a_{label}_w2_g{gpu}.sh'
        main.remote_python("import sys;from pathlib import Path;p=Path(sys.argv[1]);assert not p.exists() or p.read_text()==sys.argv[2];p.write_text(sys.argv[2])",[scriptp,script])
        output=main.cmd(main.SSH+['systemd-run --user --unit='+shlex.quote(unit)+f' --collect --property=RuntimeMaxSec={remaining} --property=MemoryMax=64G --property=MemorySwapMax=0 --property=KillMode=control-group --property=TimeoutStopSec=90 bash '+shlex.quote(scriptp)])
        workers.append(dict(host='w2',gpu=gpu,unit=unit,uuid=gate['gpu_uuid'],launch_output=output))
    freeze(OUT/f'ACTUAL_{label.upper()}_LAUNCH.json',dict(created_utc=now(),workers=workers,original_UUID_locks_unchanged=True))

def collect(main,label):
    reader=load('wp10a_receipt_reader',ROOT/'work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py')
    items=[i for i in read(OUT/'INVENTORY.json')['tasks'] if i['phase'].endswith('_'+label)];receipts=[]
    for i in items:
        main.gather_one(ROOT,i)
        d=ROOT/i['relative_result_dir'];done=read(d/'DRIVER_DONE.json');cost=read(d/'costs.json');raw=read(d/'raw_initialization_costs.json')
        assert done['status']==cost['status']==raw['status']=='completed'
        assert done['plan_sha256']==i['remote_raw_plan_sha256'] and done['spec_sha256']==i['remote_spec_sha256']
        assert done['costs_sha256']==sha(d/'costs.json') and done['raw_sha256']==sha(d/'raw_initialization_costs.json')
        assert cost['gradient_updates']==0 and cost['physical_transitions_confirmed']==cost['physical_transitions_reserved']<=i['cap']
        assert raw['raw_physics_lane_steps_confirmed']==raw['raw_physics_lane_steps_reserved']<=i['raw_cap']
        sd=ROOT/f"outputs/pipeline/{i['phase']}/remote_specs"
        spec=read(sd/(i['task_id']+'.json'));rp=read(sd/(i['task_id']+'.raw_plan.json'));ev=reader.Inputs(ROOT)
        closure=reader.fresh_receipt_integrity(ROOT,ev,rp,spec,done,cost,raw)
        assert closure['complete'] and not ev.errors and not ev.missing,closure['reasons']
        for p,h in rp['source_sha256'].items():assert sha(ROOT/p)==h,p
        compose=main.imports(ROOT)[0];groups,audit=compose.load_episodes(d/'episodes.csv','test')
        assert len(groups)==i['planned_combinations'] and {len(v) for v in groups.values()}=={16}
        audit2=main.numeric_stage_audit(d/'stages.csv','test',groups);assert not audit2['missing'] and not audit2['mismatches']
        receipts.append(dict(task_id=i['task_id'],done_sha256=sha(d/'DRIVER_DONE.json'),closure=closure,physical_input_hashes=ev.hashes,confirmed_controls=cost['physical_transitions_confirmed'],reserved_controls=cost['physical_transitions_reserved'],raw_confirmed=raw['raw_physics_lane_steps_confirmed'],raw_reserved=raw['raw_physics_lane_steps_reserved']))
    freeze(OUT/f'{label.upper()}_CLOSURE.json',dict(created_utc=now(),tasks=receipts))

def wait_stage(main,e,label):
    phase=e['stages'][label]
    while time.time()<e['deadline_epoch']:
        snap=main.snapshot(ROOT,'w2',f'outputs/pipeline/{phase}/queue_w2.json')
        atomic(OUT/'STATE.json',dict(phase=label.upper()+'_RUNNING',last_poll_utc=now(),actual_snapshot=snap))
        if main.all_terminal(snap):
            assert all(x['state']=='completed' for x in snap['tasks']),'No imputation/retry of incomplete validation'
            verify();collect(main,label);return
        time.sleep(30)
    raise RuntimeError('WP10A deadline partial; original data/costs preserved')

def observed(main):
    cids=read(OUT/'FROZEN_CHOICES.json')['validation_candidates'];identity=read(OUT/'IDENTITY_MAP.json')
    panels=read(OUT/'VAL_PANEL_MANIFEST.json');items=read(OUT/'INVENTORY.json')['tasks'];arr=np.full((len(cids),64,3),np.nan)
    layout=[]
    for b in panels['batches']:
        for x in b['layout']:layout.append(dict(scene=x['scene'],initial=x.get('init',x.get('init_config_name')),block=b['batch'],lane=x['lane']))
    compose=main.imports(ROOT)[0]
    for i in items:
        d=ROOT/i['relative_result_dir'];groups,_=compose.load_episodes(d/'episodes.csv','test');b=next(x for x in panels['batches'] if x['batch']==i['batch'])
        done=read(d/'DRIVER_DONE.json')
        for x in done['merged']['sources']:
            p=Path(x['commit_path']);local=ROOT/p.relative_to(main.REMOTE_ROOT);success=read(local.parents[2]/'SUCCESS.json')
            lp=ROOT/Path(success['lane_scenarios_path']).relative_to(main.REMOTE_ROOT);lanes=read(lp)
            for expected in b['layout']:
                a=next(z for z in lanes if z['lane']==expected['lane'])
                assert a['build_config_name']==expected['scene'] and a['init_config_name']==expected['init_config_name']
                assert a['build_index']==expected['build_index'] and a['task_plan_index']==expected['task_plan_index']
        for cid in i['candidates']:
            es=groups[identity[cid]];by={int(x.episode_id.split(':')[1]):x for x in es};assert set(by)==set(range(16))
            for lane,x in by.items():
                assert int(x.episode_id.split(':')[0])==b['seed']
                assert not np.isfinite(arr[cids.index(cid),16*i['batch']+lane]).any()
                arr[cids.index(cid),16*i['batch']+lane]=[x.success,x.duration,x.contact]
    assert np.isfinite(arr).all();return arr,layout,cids

def run():
    main,e=verify();state=read(OUT/'STATE.json');assert state['phase']=='PREPARED_NOT_LAUNCHED','No blind restart'
    sync_panels(main);launch(main,e,'smoke');wait_stage(main,e,'smoke')
    freeze(OUT/'MIXED_CHECKPOINT_SMOKE.json',dict(created_utc=now(),status='PASS_ACTUAL_16_LANE_FRESH_MIXED_CHECKPOINT_BATCH',included_in_planned64=True,additional_controls=0,closure_sha256=sha(OUT/'SMOKE_CLOSURE.json'),native_success_gate_unchanged=True))
    launch(main,e,'final');wait_stage(main,e,'final');verify()
    arr,layout,cids=observed(main);freeze(OUT/'OBSERVED_ARRAY.json',dict(cids=cids,array=arr.tolist(),layout=layout))
    closures=[read(OUT/(x+'_CLOSURE.json')) for x in ('SMOKE','FINAL')];tasks=[t for c in closures for t in c['tasks']]
    costs=dict(new_control_confirmed=sum(t['confirmed_controls'] for t in tasks),new_control_reserved=sum(t['reserved_controls'] for t in tasks),raw_lane_ticks_confirmed=sum(t['raw_confirmed'] for t in tasks),raw_lane_ticks_reserved=sum(t['raw_reserved'] for t in tasks),control_cap=204800,raw_lane_tick_cap=24576,new_training=0,new_updates=0,mirrored_counted_once=True)
    assert costs['new_control_reserved']<=204800 and costs['raw_lane_ticks_reserved']<=24576;freeze(OUT/'ACTUAL_COSTS.json',costs)
    analyzer=load('wp10a_frozen_analysis',HERE/'pooled_analysis.py');result=analyzer.score_validation(arr,layout,cids,read(OUT/'FROZEN_CHOICES.json'),B=2000)
    freeze(OUT/'RESULTS.json',result);atomic(OUT/'STATE.json',dict(phase='COMPLETE_SCORED',completed_utc=now()))
    analyzer.render(ROOT)
    atomic(OUT/'REPORT_STATUS.json',dict(phase='COMPLETE_WITH_REPORTS',completed_utc=now(),results_sha256=sha(OUT/'RESULTS.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--execute',action='store_true');a=p.parse_args()
    try:
        if a.command=='prepare':physical_prepare()
        else:assert a.execute;run()
    except BaseException as ex:
        atomic(OUT/'COORDINATOR_ERROR.json',dict(utc=now(),error=repr(ex),no_automatic_retry=True));raise
