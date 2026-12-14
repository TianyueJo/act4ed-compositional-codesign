#!/usr/bin/env python3
"""Bounded report-only finalizer for the existing main and auxiliary studies.

No environment, policy, training, route, queue, or service mutation is performed.
The only subprocess operations are read-only systemd inspection and canonical
remote file inventory. Reviewed analysis never overlaps the original watcher.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
PINS={'status': ('work/status_mirror_provenance_20261206_v2/status_report.py', '4d71760a271d69299c92d2cbb74875eb364f0080e6d70ac2eb500167abb0ca2e'), 'analysis': ('work/evaluation_protocol_runtime_candidate_20261206_v6/fair_analysis.py', '7c9fb7b6b67e8f3c212a7ef64f7cbac9131efb51ae9d430916abefb5ea964138'), 'renderer': ('work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py', 'e789d7fd19576e7e84b4eed238a2b23130a2204962db457fb1458f7c1262b92b')}
ANALYSIS_UNIT='mshab-ev6-fair-analysis-20261206.service'
TERMINAL={'COMPLETE','REPORTED_PARTIAL','STOPPED_PARTIAL'}
TASK_TERMINAL={'completed','failed_exhausted','blocked_budget','invalid'}
STOP=False


def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p,default=None):
    p=Path(p)
    if not p.exists():return {} if default is None else default
    return json.loads(p.read_text())
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(value,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def freeze(p,value):
    p=Path(p)
    if p.exists():
        if read(p)!=value:raise RuntimeError('Frozen report-only plan differs:'+str(p))
    else:atomic(p,value)
def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def stop(_sig,_frame):
    global STOP
    STOP=True


def require_protocol(root):
    import importlib.util
    path=Path(root)/'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
    spec=importlib.util.spec_from_file_location('report_adopted_ev6_main',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    obj.require_adoption(root)
    return obj


def prepare(root):
    require_protocol(root)
    base=root/'outputs/evaluation_ev6/report_finalizer';base.mkdir(parents=True,exist_ok=True)
    own=sha(__file__);runtime=root/'work'/f'finalize_reports_runtime_{own[:12]}.py'
    if runtime.exists() and sha(runtime)!=own:raise RuntimeError('Frozen finalizer runtime differs')
    if not runtime.exists():runtime.write_bytes(Path(__file__).read_bytes())
    source_files={}
    for role,(relative,expected) in PINS.items():
        source=root/relative
        if sha(source)!=expected:raise RuntimeError('Reviewed report source differs:'+relative)
        # The mutable renderer receives its own immutable operational copy.
        if role=='renderer':
            frozen=root/'work'/f'integrated_report_reviewed_{expected[:12]}.py'
            if frozen.exists() and sha(frozen)!=expected:raise RuntimeError('Frozen renderer differs')
            if not frozen.exists():frozen.write_bytes(source.read_bytes())
            source=frozen
        source_files[role]={'path':str(source),'sha256':expected}
    plan={'version':1,'operational_script':str(runtime),'operational_sha256':own,
      'sources':source_files,'original_analysis_unit':ANALYSIS_UNIT,
      'original_analysis_reference_sha256':PINS['analysis'][1],
      'wall_seconds':7*24*3600,'max_consecutive_errors':20,
      'physical_transitions_added':0,'training_or_selection_changes':False,
      'writes':'report/status artifacts only; no service controls, policy calls or task submission'}
    freeze(base/'PLAN.json',plan);return plan


def verified_modules(root,plan):
    if sha(__file__)!=plan['operational_sha256']:raise RuntimeError('Report-only runtime changed after prepare')
    modules={}
    for role,source in plan['sources'].items():
        path=Path(source['path'])
        if sha(path)!=source['sha256']:raise RuntimeError('Pinned report source changed:'+role)
        modules[role]=import_file('finalizer_'+role,path)
    # fair_current currently checks this reference; do not mask a later edit.
    if sha(root/'work/evaluation_protocol_runtime_candidate_20261206_v6/fair_analysis.py')!=plan['original_analysis_reference_sha256']:
        raise RuntimeError('Original analyzer reference differs from reviewed analyzer; explicit review required')
    return modules


def analysis_service_state(unit=ANALYSIS_UNIT):
    result=subprocess.run(['systemctl','--user','show',unit,'-p','ActiveState','--value'],
                          capture_output=True,text=True,timeout=15)
    if result.returncode:raise RuntimeError('Cannot inspect original analysis service:'+result.stderr.strip())
    value=result.stdout.strip()
    if value not in {'active','activating','reloading','deactivating','inactive','failed','maintenance'}:
        raise RuntimeError('Unknown original analysis service state:'+repr(value))
    return value
def analysis_busy(value):return value not in {'inactive','failed'}


def phases(root):
    return {'main':read(root/'outputs/evaluation_ev6/main/STATE.json').get('phase'),
            'aux':read(root/'outputs/evaluation_ev6/aux/STATE.json').get('phase')}
def both_terminal(value):return all(value.get(k) in TERMINAL for k in ('main','aux'))


def report_fingerprints(root):
    """Include absent expected inputs, so creation is a detectable change."""
    paths={root/relative for relative in (
        'outputs/evaluation_ev6/main/STATE.json','outputs/evaluation_ev6/aux/STATE.json',
        'outputs/evaluation_ev6/GLOBAL_RESERVATION.json','outputs/evaluation_ev6/ADOPTION.json',
        'outputs/evaluation_ev6/main/PIPELINE_PLAN.json','outputs/evaluation_ev6/aux/PLAN.json',
        'outputs/evaluation_ev6/main/REPORT.json','outputs/evaluation_ev6/aux/REPORT.json')}
    for family in ('local','full'):
        for seed in (7000,7001,7002):
            sid=f'{family}_s{seed}'
            paths.update(root/f'outputs/evaluation_ev6/main/reports/{sid}/{name}' for name in (
                'RESULTS.json','CALIBRATION_DIAGNOSTICS.json','episodes.csv','stages.csv'))
            paths.update(root/f'outputs/evaluation_ev6/main/selection/{sid}/{name}' for name in (
                'SELECTION_BARRIER.json','FROZEN_SELECTION.json','FROZEN_QUERIES.json'))
            paths.add(root/f'outputs/evaluation_ev6/main/catalogues/{sid}.json')
    ledger=read(root/'outputs/evaluation_ev6/GLOBAL_RESERVATION.json')
    for tid,item in ledger.get('tasks',{}).items():
        result=root/f"outputs/pipeline/{item['phase']}/results/{tid}"
        for name in ('costs.json','raw_initialization_costs.json','DRIVER_DONE.json','DRIVER_STATE.json'):
            paths.add(result/name)
        for pattern in ('fresh_cases/*/attempt_*/SUCCESS.json','fresh_cases/*/attempt_*/HOOKS.json',
                        'fresh_cases/*/attempt_*/raw_initialization_costs.json',
                        'fresh_cases/*/attempt_*/evaluation/costs.json'):
            paths.update(result.glob(pattern))
    return {str(p.relative_to(root)):sha(p) if p.is_file() else None for p in sorted(paths)}


def local_activity(root,label):
    """Read canonical task states; nonterminal admitted work may still add cost."""
    root=Path(root);rows=[]
    queues=[root/f'outputs/queue_{label}.json',*sorted((root/'outputs/pipeline').glob(f'*/queue_{label}.json'))]
    for path in queues:
        if not path.exists():continue
        for task in read(path).get('tasks',[]):
            tid=task['task_id'];key=hashlib.sha256(tid.encode()).hexdigest()[:24]
            state=read(root/f'outputs/queue/tasks/{key}.json')
            status=state.get('status','pending')
            if status not in TASK_TERMINAL:
                rows.append({'task_id':tid,'queue':str(path.relative_to(root)),
                             'status':status,'host':label})
    return {'host':label,'nonterminal_tasks':rows,'inventory_known':True}


def canonical_activity(root,status_helper):
    # Only this small pure reader is serialized; no simulator/worker is imported.
    import inspect
    source=inspect.getsource(read)+'\n'+inspect.getsource(local_activity)
    program=('import json,hashlib\nfrom pathlib import Path\n'
        +'TASK_TERMINAL='+repr(TASK_TERMINAL)+'\n'+source
        +'\nprint(json.dumps(local_activity('+repr(status_helper.REMOTE_ROOT)+",'w2')))\n")
    try:
        result=subprocess.run(status_helper.SSH+['python3','-'],input=program,
            capture_output=True,text=True,check=True,timeout=45)
        remote=json.loads(result.stdout)
    except (OSError,subprocess.SubprocessError,ValueError) as exc:
        remote={'host':'w2','inventory_known':False,'nonterminal_tasks':None,'error':repr(exc)}
    local=local_activity(root,'w1')
    return {'hosts':{'w1':local,'w2':remote},
            'known':bool(local['inventory_known'] and remote['inventory_known']),
            'drained':bool(remote['inventory_known'] and not local['nonterminal_tasks'] and not remote['nonterminal_tasks'])}


def refresh(root,modules,run_analysis,plots=True):
    analysis={'status':'not_run_original_service_active'}
    if run_analysis:
        # Recheck directly before calling the analyzer; do not share its output
        # directory while the original watcher is active/deactivating.
        original=analysis_service_state()
        if analysis_busy(original):return None,{'status':'deferred_original_service_active','service_state':original},None
        try:
            result=modules['analysis'].make_analysis(root,root/'outputs/evaluation_ev6/main/analysis/fair_query_v1',plots=plots)
            analysis={'status':'refreshed_from_current_actual_inputs','generated_utc':result['generated_utc'],
                      'study_statuses':{s['study_id']:s['status'] for s in result['studies']}}
        except RuntimeError as exc:
            if str(exc)!='No frozen selections exist; no experimental analysis outputs written':raise
            analysis={'status':'unavailable_no_frozen_selections','reason':str(exc)}
    snapshot=modules['status'].make_snapshot(root,modules['status'].REMOTE_ROOT,ssh_timeout=45,output=True)
    renderer=modules['renderer'];data=renderer.build(root,900)
    renderer.atomic(root/'outputs/evaluation_ev6/reports/INTEGRATED_RESEARCH_REPORT.json',data)
    path=root/'outputs/evaluation_ev6/reports/INTEGRATED_RESEARCH_REPORT_ZH.md';tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(renderer.markdown(data));tmp.replace(path)
    return data,analysis,snapshot


def final_conditions(before,after,phase_after,service_after,data,analysis,activity):
    stable=before==after
    analysis_current=bool(data and data.get('fair_analysis',{}).get('current'))
    honest_no_analysis=analysis.get('status')=='unavailable_no_frozen_selections'
    checks={'inputs_stable':stable,'both_coordinators_terminal':both_terminal(phase_after),
      'original_analysis_service_exited':not analysis_busy(service_after),
      'fair_analysis_current_or_explicitly_unavailable':analysis_current or honest_no_analysis,
      'canonical_costs_current':bool(data and data.get('costs',{}).get('fresh_for_this_report')),
      'canonical_owned_tasks_drained':activity.get('drained') is True}
    return {'can_finish':all(checks.values()),'checks':checks}


def run(root,poll,plots=True):
    global STOP
    plan=prepare(root);base=root/'outputs/evaluation_ev6/report_finalizer';lock=(base/'coordinator.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    modules=verified_modules(root,plan)
    old_state=read(root/'outputs/report_finalizer/STATE.json')
    if 'started_epoch' not in old_state:raise RuntimeError('Original report deadline anchor unavailable')
    state=read(base/'STATE.json') or {'protocol':'ev6','started_epoch':old_state['started_epoch'],
        'started_utc':old_state.get('started_utc'),'consecutive_errors':0,'total_errors':0}
    if state.get('protocol')!='ev6' or state['started_epoch']!=old_state['started_epoch']:
        raise RuntimeError('Old report state or reset finalizer clock refused')
    if state.get('status') in {'complete_measurements_finalized','terminal_partial_finalized'}:return
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    previous=None
    while not STOP and time.time()-state['started_epoch']<plan['wall_seconds']:
        try:
            # Hash verification never mutates any scientific inputs.
            for role,source in plan['sources'].items():
                if sha(source['path'])!=source['sha256']:raise RuntimeError('Pinned source changed:'+role)
            if sha(root/'work/evaluation_protocol_runtime_candidate_20261206_v6/fair_analysis.py')!=plan['original_analysis_reference_sha256']:
                raise RuntimeError('Reviewed/original analyzer bytes diverged')
            phase_before=phases(root);fingerprint=report_fingerprints(root)
            original=analysis_service_state();terminal=both_terminal(phase_before)
            force=terminal and not analysis_busy(original)
            run_analysis=not analysis_busy(original) and (force or fingerprint!=previous)
            data,analysis,snapshot=refresh(root,modules,run_analysis,plots)
            if data is None:
                state.update(status='waiting_original_analysis_service_exit',updated_utc=utc(),original_analysis_service=analysis,consecutive_errors=0)
                atomic(base/'STATE.json',state)
            else:
                previous=fingerprint if run_analysis else previous
                event={'updated_utc':utc(),'status':'partial_report_refreshed','phases':phase_before,
                  'original_analysis_service':original,'analysis_refresh':analysis,
                  'integrated_report_state':data['report_state'],
                  'experimental_work_complete':data['experimental_work_complete'],
                  'canonical_costs_current':snapshot.get('fresh_complete_inventory'),
                  'physical_transitions_added':0,'service_or_selection_changes':False,'agent_goal_status_unchanged':True}
                if force:
                    activity=canonical_activity(root,modules['status'])
                    final=final_conditions(fingerprint,report_fingerprints(root),phases(root),analysis_service_state(),data,analysis,activity)
                    event.update(final_checks=final,canonical_activity=activity)
                    if final['can_finish']:
                        event['status']='complete_measurements_finalized' if data['experimental_work_complete'] else 'terminal_partial_finalized'
                        state.update(event,ended_utc=utc(),consecutive_errors=0);atomic(base/'STATE.json',state)
                        atomic(root/'outputs/evaluation_ev6/REPORT_FINALIZER.json',event);return
                    if not final['checks']['canonical_costs_current'] or not activity['known']:
                        state.update(event)
                        raise RuntimeError('Terminal outputs refreshed but current canonical costs/activity unavailable; retrying read-only')
                    event['status']='waiting_terminal_snapshot_stability_or_drain'
                state.update(event,consecutive_errors=0);atomic(base/'STATE.json',state)
                atomic(root/'outputs/evaluation_ev6/REPORT_FINALIZER.json',event)
        except (OSError,subprocess.SubprocessError,ValueError,RuntimeError,KeyError) as exc:
            state.update(updated_utc=utc(),status='report_refresh_error',last_error=repr(exc),
              consecutive_errors=state.get('consecutive_errors',0)+1,total_errors=state.get('total_errors',0)+1,
              physical_transitions_added=0,agent_goal_status_unchanged=True)
            atomic(base/'STATE.json',state);atomic(root/'outputs/evaluation_ev6/REPORT_FINALIZER.json',state)
            if state['consecutive_errors']>=plan['max_consecutive_errors']:break
        until=min(time.time()+poll,state['started_epoch']+plan['wall_seconds'])
        while not STOP and time.time()<until:time.sleep(min(1,max(0,until-time.time())))
    state.update(status='stopped_partial_report_only',ended_utc=utc(),
      stop_reason='signal' if STOP else ('consecutive_error_limit' if state.get('consecutive_errors',0)>=plan['max_consecutive_errors'] else 'finite_seven_day_window'),
      physical_transitions_added=0,agent_goal_status_unchanged=True)
    atomic(base/'STATE.json',state);atomic(root/'outputs/evaluation_ev6/REPORT_FINALIZER.json',state)


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);before=report_fingerprints(root)
        atomic(root/'outputs/evaluation_ev6/main/reports/local_s7000/RESULTS.json',{'test_only':True})
        after=report_fingerprints(root);assert before!=after
        atomic(root/'outputs/evaluation_ev6/main/reports/local_s7000/CALIBRATION_DIAGNOSTICS.json',{'test_only':True})
        assert after!=report_fingerprints(root)
        assert not both_terminal({'main':'COMPLETE','aux':'RUNNING'})
        assert both_terminal({'main':'COMPLETE','aux':'REPORTED_PARTIAL'})
        assert all(analysis_busy(v) for v in ('active','activating','deactivating'))
        assert not analysis_busy('inactive')
        data={'fair_analysis':{'current':True},'costs':{'fresh_for_this_report':True}}
        values=({'x':'a'},{'x':'a'},{'main':'COMPLETE','aux':'REPORTED_PARTIAL'},'inactive',data,{'status':'refreshed'}, {'drained':True})
        assert final_conditions(*values)['can_finish']
        changed=list(values);changed[1]={'x':'b'};assert not final_conditions(*changed)['can_finish']
        changed=list(values);changed[6]={'drained':False};assert not final_conditions(*changed)['can_finish']
        changed=list(values);changed[4]={'fair_analysis':{'current':False},'costs':{'fresh_for_this_report':True}}
        assert not final_conditions(*changed)['can_finish']
        changed[5]={'status':'unavailable_no_frozen_selections'};assert final_conditions(*changed)['can_finish']
        atomic(root/'outputs/pipeline/some_phase/queue_w1.json',{'tasks':[{'task_id':'owned_phase'}]})
        assert len(local_activity(root,'w1')['nonterminal_tasks'])==1
        key=hashlib.sha256(b'owned_phase').hexdigest()[:24]
        atomic(root/f'outputs/queue/tasks/{key}.json',{'status':'completed'})
        assert local_activity(root,'w1')['nonterminal_tasks']==[]
    return {'status':'PASS','environment_transitions':0,'service_mutations':0,
      'checks':['new final report detected','new calibration diagnostics detected','wait both terminal',
                'no concurrent original analyzer','changed final inputs rejected','active task drain required',
                'stale analysis rejected','explicitly unavailable analysis remains terminal partial','canonical owned task state reader']}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    sub=p.add_subparsers(dest='command')
    sub.add_parser('inspect')
    sub.add_parser('prepare');sub.add_parser('status');sub.add_parser('self-test')
    r=sub.add_parser('run');r.add_argument('--poll-seconds',type=float,default=300);r.add_argument('--no-plots',action='store_true')
    args=p.parse_args();root=args.root.resolve()
    if args.command in (None,'inspect'):
        print(json.dumps({'status':'CANDIDATE_REPORT_FINALIZER_NOT_ADOPTED','physical_transitions_added':0}));return
    if args.command=='self-test':print(json.dumps(self_test(),indent=2));return
    if args.command=='prepare':print(json.dumps(prepare(root),indent=2));return
    if args.command=='status':print(json.dumps(read(root/'outputs/evaluation_ev6/report_finalizer/STATE.json'),indent=2));return
    if args.poll_seconds<=0 or args.poll_seconds>3600:p.error('poll seconds must be in(0,3600]')
    run(root,args.poll_seconds,not args.no_plots)

if __name__=='__main__':main()
