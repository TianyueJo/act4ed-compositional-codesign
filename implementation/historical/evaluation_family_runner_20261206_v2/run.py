"""NEW engineering-only scope runner. Default inspects; never adopts production."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
BUNDLE='work/evaluation_protocol_runtime_candidate_20261206_v3'
INPUTS='work/evaluation_native_family_panels_20261206_v1/prepared/INPUTS.json'
OUT='outputs/engineering/native_family_validation_20261206_v2'
SCOPES=('native_open','native_pick','native_place','native_close','local','full')
CAPS={**{x:256 for x in SCOPES[:4]},'local':12800,'full':160000}
WALL={**{x:900 for x in SCOPES[:4]},'local':1800,'full':7200}
DEADLINE='2026-12-13T09:34:27.239513+00:00'

def require(ok,message):
    if not ok:raise ValueError(message)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as stream:stream.write(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    tmp.replace(path);fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def freeze(p,v):
    if Path(p).exists():require(read(p)==v,'Frozen engineering input differs')
    else:atomic(p,v)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value);return value

def prepared_specs(root,inputs):
    result={}
    for item in inputs['scopes']:
        module_id=item['module_id'];scope='native_'+module_id;spec=read(item['spec_path'])
        require(sha(item['spec_path'])==item['spec_sha256'],'Native engineering spec changed')
        spec=dict(spec,output_dir=str(root/OUT/module_id/'evaluation'))
        result[scope]=spec
    cat=read(root/'outputs/prepared_frozen/catalogues/seed_7000.json')
    parents={m['module_id']:next(c for c in m['candidates'] if c['variant']=='original') for m in cat['modules']}
    for family in ('local','full'):
        x=inputs['chain_inputs_for_separate_runner'][family]
        modules=('open','pick') if family=='local' else ('open','pick','place','close')
        policies={parents[m]['candidate_id']:{'config':parents[m]['config'],'checkpoint':parents[m]['checkpoint']} for m in modules}
        choices={m:parents[m]['candidate_id'] for m in modules}
        if family=='full':
            nav=cat['navigation'];policies['navigate_original']={'config':nav['config'],'checkpoint':nav['checkpoint']};choices['navigate']='navigate_original'
        spec={'mode':'chain','env_id':'LocalDrawerRetrieval-v0' if family=='local' else 'SequentialTask-v0',
            'split':'engineering','task_plan_fp':x['panel'],'num_envs':16,'seed':92300 if family=='local' else 93300,
            'policies':policies,'combinations':[{'combination_id':family+'_parent_alias_'+c,'choices':dict(choices)} for c in ('a','b')],
            'repeats':1,'horizon':400 if family=='local' else 5000,'transition_cap':CAPS[family],
            'wall_seconds':WALL[family],'output_dir':str(root/OUT/family/'evaluation')}
        if family=='local':spec['spawn_data_fp']=x['spawn_bank']
        else:spec['env_kwargs']=x['env_kwargs']
        result[family]=spec
    require(set(result)==set(SCOPES),'All six explicit scopes required')
    return result

def prepare(root):
    root=Path(root).resolve();require(root==ROOT,'Exact W1 root required')
    inputs=read(root/INPUTS);specs=prepared_specs(root,inputs)
    source=Path(inputs['evaluator_source']);require(inputs['evaluator_sha256']=='5a3e4af340ecf38653ab6c9c1e171bf8cc70f2dfcb66b1f98c6d9a48ab4c9f2f','Wrong conditional evaluator')
    pins=dict(inputs['input_sha256']);pins[str(root/INPUTS)]=sha(root/INPUTS)
    for p in source.rglob('*.py'):pins[str(p)]=sha(p)
    for rel in ('raw_evaluate.py','raw_helpers.py','main.py'):pins[str(root/BUNDLE/rel)]=sha(root/BUNDLE/rel)
    for p in (HERE/'run.py',HERE/'capture_state.py',root/'work/source_v1/codesign_hab/worker.py',root/'work/initial_state_diagnostic_v3_20261206/diagnose.py',root/'work/reconfigure_smoke_candidate_20261206_v2/run.py'):
        pins[str(p)]=sha(p)
    entries={}
    raw=module('family_prepared_raw',root/BUNDLE/'raw_evaluate.py')
    for rel in raw.SITES:pins[str(root/rel)]=sha(root/rel)
    for scope,spec in specs.items():
        validate_spec(scope,spec,root)
        path=HERE/'specs'/f'{scope}.json';freeze(path,spec);pins[str(path)]=sha(path)
        for entry in spec['policies'].values():
            for p in entry.values():pins[p]=sha(p)
        for key in ('task_plan_fp','spawn_data_fp'):
            if key in spec:pins[spec[key]]=sha(spec[key])
        entries[scope]={'spec':str(path),'spec_sha256':sha(path),'control_cap':CAPS[scope],
            'raw_cap':8*16*(2+len(spec['combinations'])*spec['repeats']),
            'wall_seconds':WALL[scope],'snapshot_byte_cap':536870912,'expected_initial_captures':len(spec['combinations'])*spec['repeats']}
    plan={'protocol':'family-engineering-only-v2','root':str(root),'source':str(source),'entries':entries,
        'source_sha256':pins,'runner_sha256':sha(__file__),'raw_initialization_call_sites':raw.SITES,
        'evaluator_capture_line':193,'original_admission_deadline_utc':DEADLINE,
        'prior_other_outstanding_engineering_cap':2560,'shared_engineering_cap':1000000,
        'total_new_control_cap':sum(CAPS.values()),'no_retry':True,'performance_result':False,
        'no_production_adoption_or_scope_gate_written':True,'env_transitions_added_by_prepare':0}
    freeze(HERE/'PLAN.json',plan);return plan

def validate_spec(scope,spec,root):
    require(scope in SCOPES and spec['split']=='engineering' and spec['num_envs']==16,'Only fixed TRAIN16 engineering admitted')
    require(spec['transition_cap']==CAPS[scope] and spec['wall_seconds']==WALL[scope],'Original engineering bound changed')
    require(spec['horizon']==(2 if scope.startswith('native_') else 400 if scope=='local' else 5000),'Horizon changed')
    require(len(spec['combinations'])==2 and spec['repeats']==(4 if scope.startswith('native_') else 1),'Alias/repeat count changed')
    panel=read(spec['task_plan_fp']);require('Train' in panel['dataset'] and len(panel['plans'])==16
        and all(p['init_config_name'].startswith('train/') for p in panel['plans']),'Actual16 TRAIN tasks required; no VAL')
    require(Path(spec['output_dir']).resolve()==root/OUT/scope.removeprefix('native_')/'evaluation','New exact engineering output required')
    cat=read(root/'outputs/prepared_frozen/catalogues/seed_7000.json')
    parents={m['module_id']:next(c for c in m['candidates'] if c['variant']=='original') for m in cat['modules']}
    require(len({c['combination_id'] for c in spec['combinations']})==2,'Two distinct alias IDs required')
    if scope.startswith('native_'):
        m=scope.removeprefix('native_');p=parents[m]
        expected={'config':p['config'],'checkpoint':p['checkpoint']}
        entries=list(spec['policies'].values())
        require(spec['mode']=='standalone' and spec['module_id']==m and spec['env_id']==m.capitalize()+'SubtaskTrain-v0','Native module/env changed')
        require(len(entries)==2 and entries[0]==entries[1]==expected,'Two aliases must share exact immutable released parent')
        require({c['candidate_id'] for c in spec['combinations']}==set(spec['policies']),'Native alias policy routing changed')
    else:
        require(spec['mode']=='chain' and spec['env_id']==('LocalDrawerRetrieval-v0' if scope=='local' else 'SequentialTask-v0'),'Actual native chain mode/env required')
        mids=('open','pick') if scope=='local' else ('open','pick','place','close')
        policies={parents[m]['candidate_id']:{'config':parents[m]['config'],'checkpoint':parents[m]['checkpoint']} for m in mids}
        choices={m:parents[m]['candidate_id'] for m in mids}
        if scope=='full':
            nav=cat['navigation'];policies['navigate_original']={'config':nav['config'],'checkpoint':nav['checkpoint']};choices['navigate']='navigate_original'
            require(spec.get('env_kwargs')=={'task_cfgs':{'navigate':{'horizon':1000,'ignore_arm_checkers':True}}},'Released navigation semantics changed')
        require(spec['policies']==policies and all(c['choices']==choices for c in spec['combinations']),'Parent-only chain tuple/routing changed')

def verify_source_pins(plan):
    audit=str(ROOT/BUNDLE/'main.py')
    require(audit in plan['source_sha256'],'Actual stage-accounting implementation must be pinned')
    for path,h in plan['source_sha256'].items():require(sha(path)==h,'Pinned engineering source/input changed:'+path)

def verify(expected):
    p=HERE/'PLAN.json';require(len(expected or '')==64 and sha(p)==expected,'External reviewed engineering PLAN SHA required')
    plan=read(p);require(plan['root']==str(ROOT) and plan['runner_sha256']==sha(__file__) and plan['no_retry'] is True,'Runner/root/one-attempt changed')
    require(plan['shared_engineering_cap']==1000000 and plan['total_new_control_cap']==173824 and plan['original_admission_deadline_utc']==DEADLINE,'Cap/deadline changed')
    verify_source_pins(plan)
    require(set(plan['entries'])==set(SCOPES),'Missing/unknown family scope')
    raw=module('family_verified_raw',ROOT/BUNDLE/'raw_evaluate.py')
    require(plan['raw_initialization_call_sites']==raw.SITES and plan['evaluator_capture_line']==193,'Pinned three-site trace/capture line changed')
    for scope,e in plan['entries'].items():
        spec=read(e['spec']);validate_spec(scope,spec,ROOT)
        require(sha(e['spec'])==e['spec_sha256'] and e['control_cap']==CAPS[scope] and e['wall_seconds']==WALL[scope]
            and e['raw_cap']==8*16*(2+len(spec['combinations'])*spec['repeats'])
            and e['snapshot_byte_cap']==536870912 and e['expected_initial_captures']==len(spec['combinations'])*spec['repeats'], 'Family entry cap/source/capture count changed')
    return plan

def actual_diagnostic_gate(root):
    helper=module('family_smoke_gate',root/'work/reconfigure_smoke_candidate_20261206_v2/run.py')
    p=root/'work/initial_state_diagnostic_v3_20261206/PLAN.json';d=read(p);out=Path(d['output_dir'])
    costs=read(out/'costs.json');require(costs.get('plan_sha256')==sha(p),'Actual diagnostic plan mismatch')
    result=helper.diagnostic_gate(d,costs,read(out/'comparisons.json'))
    result['input_sha256']={str(x):sha(x) for x in (p,out/'costs.json',out/'comparisons.json')};return result

def admission(plan,index):
    require(socket.gethostname().split('.')[0].lower()=='wulab1','W1-only engineering task')
    require(dt.datetime.now(dt.timezone.utc)<dt.datetime.fromisoformat(DEADLINE),'Original admission deadline passed')
    h=module('family_lock_helper',ROOT/BUNDLE/'raw_helpers.py');uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
    lock=h.existing_lock_receipt(ROOT,uuid)
    w=module('family_worker_helper',ROOT/'work/source_v1/codesign_hab/worker.py')
    require(index in (0,1,2,3) and w.gate_ok(ROOT/'outputs/gates/production.json')[0],'Explicit physical GPU and existing production engineering gate required')
    gpu=w.gpu_snapshot(index)
    require(gpu['uuid']==uuid and w.idle(gpu) and w.gate_ok(ROOT/f'outputs/gates/gpu{index}.json',gpu)[0],'Current UUID/idle/render health gate required')
    return {'uuid_lock':lock,'gpu_index':index,'gpu_uuid':uuid,'health_gate_sha256':sha(ROOT/f'outputs/gates/gpu{index}.json')}

def reservation_upper(status,ledger,extra,prior=2560):
    try:age=(dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(status['generated_utc'])).total_seconds()
    except (KeyError,TypeError,ValueError):age=-1
    require(status.get('fresh_complete_inventory') is True and 0<=age<=180 and not status.get('remote_error') and not status.get('provenance_conflicts'),'Fresh complete canonical cost inventory required')
    amounts={s['provenance_id']:s['values']['reserved'] for s in status['cost_sources']}
    unused=0
    for job in ledger.get('jobs',{}).values():
        require(job['provenance_id'] in amounts and type(amounts[job['provenance_id']]) is int,'Existing family reservation missing from canonical costs')
        unused+=max(0,job['cap']-amounts[job['provenance_id']])
    upper=status['totals']['engineering_reserved']+unused+prior+extra
    require(upper<=1000000,'Original shared1M engineering cap would be exceeded')
    return upper

def reserve(plan,scope,receipt,diagnostic):
    spec=read(plan['entries'][scope]['spec']);out=Path(spec['output_dir']).parent
    registry=ROOT/'outputs/cost_provenance.json';ledger_path=ROOT/OUT/'RESERVATIONS.json'
    with registry.with_suffix('.lock').open('r+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=read(ledger_path) if ledger_path.exists() else {'protocol':plan['protocol'],'jobs':{}}
        require(scope not in ledger['jobs'] and not out.exists(),'One durable attempt only; existing output never resumed/spliced')
        upper=reservation_upper(read(ROOT/'outputs/STATUS.json'),ledger,spec['transition_cap'])
        out.mkdir(parents=True,exist_ok=False);evaluation=out/'evaluation';evaluation.mkdir()
        atomic(evaluation/'costs.json',{'physical_transitions_reserved':0,'physical_transitions_confirmed':0,'gradient_updates':0,'finished_combinations':[],'status':'preparing'})
        prov='engineering/family_validation_v2/'+scope
        row={'provenance_id':prov,'host':'wulab1','relative_path':str((evaluation/'costs.json').relative_to(ROOT)),
             'category':'engineering_evaluation','validity':'TRAIN_scope_runtime_check_not_performance'}
        reg=read(registry);require(not any(x['provenance_id']==prov for x in reg['sources']),'Existing physical provenance cannot refill')
        ledger['jobs'][scope]={'provenance_id':prov,'cap':spec['transition_cap'],'plan_sha256':sha(HERE/'PLAN.json')}
        atomic(ledger_path,ledger);reg['sources'].append(row);atomic(registry,reg)
        atomic(out/'ADMISSION.json',{'plan_sha256':sha(HERE/'PLAN.json'),'scope':scope,'receipt':receipt,'diagnostic':diagnostic,
            'control_cap':spec['transition_cap'],'engineering_upper_reservation':upper,'parent_pid':os.getpid(),
            'parent_ticks':Path(f'/proc/{os.getpid()}/stat').read_text().split()[21],'production_adoption_created':False})
    return out

class InitialTrace:
    def __init__(self,evaluator,raw,callback):self.evaluator=str(evaluator);self.raw=raw;self.callback=callback
    def global_trace(self,frame,event,arg):
        if frame.f_code.co_filename==self.evaluator and event=='call':return self.local_trace
        return self.raw.global_trace(frame,event,arg)
    def local_trace(self,frame,event,arg):
        if event=='line' and frame.f_lineno==193:self.callback(frame)
        return self.local_trace


def child(plan,scope,index):
    spec=read(plan['entries'][scope]['spec']);out=Path(spec['output_dir']).parent;entry=plan['entries'][scope]
    receipt=read(out/'ADMISSION.json');ppid=os.getppid()
    require(receipt['parent_pid']==ppid and receipt['parent_ticks']==Path(f'/proc/{ppid}/stat').read_text().split()[21]
        and receipt['plan_sha256']==sha(HERE/'PLAN.json'),'Owned live engineering parent required')
    actual_diagnostic_gate(ROOT);admission(plan,index)
    R=module('family_raw_bookkeeping',ROOT/BUNDLE/'raw_evaluate.py');H=module('family_raw_counter',ROOT/BUNDLE/'raw_helpers.py')
    C=module('family_initial_capture',HERE/'capture_state.py');D=module('family_diagnostic_capture',ROOT/'work/initial_state_diagnostic_v3_20261206/diagnose.py')
    core_plan={'task_id':'family_engineering_'+scope,'spec_sha256':entry['spec_sha256'],
        'raw_initialization_lane_step_cap':entry['raw_cap'],'counting_scope':'exact three initialization sites; Env.step control excluded',
        'units_not_additive':'initialization lane-ticks never added to Env.step transitions'}
    raw_path=out/'raw_initialization_costs.json';raw=R.ledger_start(raw_path,core_plan,sha(HERE/'PLAN.json'))
    save=lambda:atomic(raw_path,raw)
    counter=H.RawPhysicsCounter({str(ROOT/p):v for p,v in plan['raw_initialization_call_sites'].items()},16,raw,save,entry['raw_cap'])
    references={};comparisons=[];captures=[]
    def capture(frame):
        loc=frame.f_locals;label=str(loc['combination']['combination_id'])+'_r'+str(loc['repeat'])
        basic,full=C.capture(frame,out/'snapshots',label,atomic,sha,D,entry['snapshot_byte_cap'])
        captures.append(label);atomic(out/'CAPTURES.json',captures)
        repeat=int(loc['repeat'])
        if repeat not in references:references[repeat]=(basic,full)
        else:
            ref,rf=references[repeat]
            b=C.compare_values(basic['components'],ref['components']);same=basic['spawn_indices']==ref['spawn_indices']
            aux=C.compare_values({k:full[k] for k in ('agent_state','controller','drive_targets','frame_history','wrapped_observation')},
                                 {k:rf[k] for k in ('agent_state','controller','drive_targets','frame_history','wrapped_observation')})
            row={'repeat':repeat,'same_spawn':same,'basic_physics':b,'controller_history_observation':aux,'rtol':1e-5,'atol':5e-5}
            comparisons.append(row);atomic(out/'COMPARISONS.json',comparisons)
            require(same and b['allclose'] and aux['allclose'],'Full paired initial state/controller/history differs at original tolerance')
    require(sys.gettrace() is None,'Existing debugger/trace hook refused')
    trace=InitialTrace(Path(plan['source'])/'codesign_hab/evaluate.py',counter,capture)
    try:
        sys.path.insert(0,plan['source']);sys.settrace(trace.global_trace)
        evaluator=module('family_pinned_evaluator',Path(plan['source'])/'codesign_hab/evaluate.py');evaluator.run(spec)
        require(len(captures)==entry['expected_initial_captures'] and len(comparisons)==spec['repeats'],'All planned paired captures required')
        require(not counter.pending and raw['raw_physics_lane_steps_confirmed']==raw['raw_physics_lane_steps_reserved']>0,'Raw initialization trace incomplete/unknown')
        raw['status']='completed'
    except BaseException as error:raw.update(status='failed_or_partial',error=repr(error));raise
    finally:
        sys.settrace(None);raw['attempts'][-1].update(ended_utc=dt.datetime.now(dt.timezone.utc).isoformat(),raw_reserved_after=raw['raw_physics_lane_steps_reserved'],raw_confirmed_after=raw['raw_physics_lane_steps_confirmed']);save()


def finalize_checks(plan,scope):
    e=plan['entries'][scope];spec=read(e['spec']);out=Path(spec['output_dir']).parent
    costs=read(out/'evaluation/costs.json');raw=read(out/'raw_initialization_costs.json');comparisons=read(out/'COMPARISONS.json')
    require(costs['status']=='completed' and costs.get('gradient_updates')==0
        and set(costs.get('finished_combinations',[]))=={x['combination_id'] for x in spec['combinations']}
        and 0<=costs['physical_transitions_confirmed']==costs['physical_transitions_reserved']<=e['control_cap'],'Control accounting incomplete')
    require(raw['status']=='completed' and 0<raw['raw_physics_lane_steps_confirmed']==raw['raw_physics_lane_steps_reserved']<=e['raw_cap'],'Raw accounting incomplete')
    require(len(comparisons)==spec['repeats'] and all(x['same_spawn'] and x['basic_physics']['allclose'] and x['controller_history_observation']['allclose'] for x in comparisons),'Initial pairing incomplete')
    raw_ledger=read(out/'evaluation/costs.json')
    M=module('family_numeric_stage_audit',ROOT/BUNDLE/'main.py')
    compose=module('family_compose',Path(plan['source'])/'codesign_hab/compose.py')
    groups,parse=compose.load_episodes(out/'evaluation/episodes.csv',split='engineering')
    require(not parse['invalid_groups_excluded'] and set(groups)=={x['combination_id'] for x in spec['combinations']}
        and all(len(v)==16*spec['repeats'] for v in groups.values()),'Complete planned synthetic-alias episode groups required')
    audit=M.numeric_stage_audit(out/'evaluation/stages.csv','engineering',groups)
    require(audit['missing']==audit['mismatches']==0,'Actual stage accounting mismatch')
    handoffs=[json.loads(x) for x in (out/'evaluation/handoffs.jsonl').read_text().splitlines() if x.strip()]
    if scope in ('local','full'):
        needed=set(range(1 if scope=='local' else 7))
        observed={int(h['stage']) for h in handoffs if int(h['next_stage'])==int(h['stage'])+1}
        require(needed<=observed,'Required native handoff types not observed; scope evidence insufficient')
        require(all(h.get('reset_between_skills') is False and h.get('observation_history_reset') is False for h in handoffs),'Actual handoff reset/history protocol invalid')
        with (out/'evaluation/stages.csv').open(newline='') as stream:
            active_stages={int(x['stage_id']) for x in csv.DictReader(stream) if float(x['duration_steps'])>0}
        require(set(range(2 if scope=='local' else 8))<=active_stages,'Every family stage must actually execute before scope validation')
    return {'status':'PASS_ENGINEERING_ONLY','plan_sha256':sha(HERE/'PLAN.json'),'scope':scope,'production_scope_gate_written':False,'performance_result':False,
        'actual_control_transitions':costs['physical_transitions_confirmed'],'actual_raw_initialization_lane_ticks':raw['raw_physics_lane_steps_confirmed'],
        'paired_initial_comparisons':len(comparisons),'actual_handoff_records':len(handoffs),'stage_accounting':audit,
        'input_sha256':{str(p):sha(p) for p in (out/'evaluation/costs.json',out/'raw_initialization_costs.json',out/'COMPARISONS.json')},
        'protocol_note':'Only this family runtime/reset/accounting was checked; no reward-quality or other-family claim.'}


def engineering_dependencies(plan,scope):
    if scope.startswith('native_'):return []
    required=('open','pick') if scope=='local' else ('open','pick','place','close')
    receipts=[]
    for m in required:
        path=ROOT/OUT/m/'RESULT.json';value=read(path)
        require(value.get('status')=='PASS_ENGINEERING_ONLY' and value.get('scope')=='native_'+m
            and value.get('plan_sha256')==sha(HERE/'PLAN.json') and value.get('performance_result') is False,
            'Required native engineering family result is missing, failed, or from another plan')
        for p,h in value['input_sha256'].items():require(sha(p)==h,'Native engineering evidence changed before chain validation')
        receipts.append({'scope':'native_'+m,'path':str(path),'sha256':sha(path)})
    return receipts


def execute(plan,scope,index):
    require(Path(sys.executable).absolute()==ROOT/'work/env/bin/python','Owned study interpreter required')
    dependencies=engineering_dependencies(plan,scope)
    diagnostic=actual_diagnostic_gate(ROOT);receipt=admission(plan,index);receipt['native_engineering_dependencies']=dependencies
    out=reserve(plan,scope,receipt,diagnostic)
    proc=None;stop={'requested':False};handlers={}
    for sig in (signal.SIGTERM,signal.SIGINT):handlers[sig]=signal.signal(sig,lambda *_:stop.update(requested=True))
    def terminate():
        if proc is None or proc.poll() is not None:return
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:return
        try:proc.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=15)
    began=time.monotonic();worker=module('family_foreign_monitor',ROOT/'work/source_v1/codesign_hab/worker.py')
    try:
        with (out/'stdout.log').open('xb') as log:
            proc=subprocess.Popen([sys.executable,'-B',str(HERE/'run.py'),'--child','--scope',scope,'--gpu-index',str(index),'--plan-sha256',sha(HERE/'PLAN.json')],
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=tuple(receipt['uuid_lock']['inherited_fds']))
            atomic(out/'CHILD.json',{'pid':proc.pid,'start_ticks':Path(f'/proc/{proc.pid}/stat').read_text().split()[21]})
            while proc.poll() is None:
                require(not stop['requested'] and time.monotonic()-began<plan['entries'][scope]['wall_seconds'],'Bounded engineering child stopped/deadline')
                for path,key,cap in [(out/'evaluation/costs.json','physical_transitions_reserved',CAPS[scope]),
                        (out/'raw_initialization_costs.json','raw_physics_lane_steps_reserved',plan['entries'][scope]['raw_cap'])]:
                    if path.exists():require(read(path).get(key,0)<=cap,'Actual engineering counter over cap')
                snapshot=worker.gpu_snapshot(index)
                require(snapshot['uuid']==receipt['gpu_uuid'] and not any(
                    not worker.own_group(p['pid'],proc.pid) for p in snapshot['processes']),
                    'Foreign GPU workload/UUID change: yield only owned engineering child')
                time.sleep(1)
        require(proc.returncode==0,'Owned engineering child failed; no automatic retry')
        atomic(out/'RESULT.json',finalize_checks(plan,scope))
    except BaseException as error:
        terminate();atomic(out/'RESULT.json',{'status':'FAILED_OR_PARTIAL','scope':scope,'error':repr(error),'performance_result':False,'production_scope_gate_written':False});raise
    finally:
        terminate()
        for sig,handler in handlers.items():signal.signal(sig,handler)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--scope',choices=SCOPES);p.add_argument('--gpu-index',type=int);p.add_argument('--plan-sha256');a=p.parse_args()
    if a.prepare:
        require(not a.execute and not a.child,'One explicit mode required');plan=prepare(ROOT)
        print(json.dumps({'status':'PREPARED_NOT_LAUNCHED','plan_sha256':sha(HERE/'PLAN.json'),'new_control_cap':plan['total_new_control_cap']}));return
    if a.execute or a.child:
        require(a.scope and a.gpu_index is not None and not(a.execute and a.child),'Explicit single scope/GPU/mode required')
        plan=verify(a.plan_sha256);(child if a.child else execute)(plan,a.scope,a.gpu_index);return
    print(json.dumps({'status':'CANDIDATE_ENGINEERING_RUNNER_NOT_LAUNCHED','environment_transitions':0,'production_ready':False,'adoption_written':False}))
if __name__=='__main__':main()
