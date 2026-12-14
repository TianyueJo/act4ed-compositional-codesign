"""WP11 prospective pair confirmation; metadata preparation is not a rollout.

Reuses pinned mixed-checkpoint evaluation and receipt closure without consuming
any previous validation outcomes. Only the new namespace is written.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import sys
import time
import numpy as np

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/wp11_tradeoff_confirmation_20261207_v1'
PREFIX = 'ev6_wp11_confirmation'
MAIN_SHA = '2349854158e6cf63fed72a72a3bfd087ae8f5ce46a9bb0b8704e0214a053c09c'
GPUS = (0, 1, 3)
CIDS = ['O6/P3', 'O4/P7']
_MAIN = None
_SHARED = None


def now(): return datetime.now(timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    digest=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):digest.update(chunk)
    return digest.hexdigest()
def freeze(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    if p.exists(): assert p.read_bytes() == data, 'Frozen bytes differ: ' + str(p)
    else:
        with p.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
def atomic(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    t.replace(p)
def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); sys.modules[name] = result
    spec.loader.exec_module(result); return result


def dependencies():
    global _MAIN, _SHARED
    if _MAIN is None:
        transport = module('wp11_pinned_transport', ROOT / 'work/localquick_20261206_v1/coordinator.py')
        transport.install_transport(ROOT)
        path = ROOT / 'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
        assert sha(path) == MAIN_SHA
        _MAIN = module('wp11_original_runtime', path); _MAIN.require_adoption(ROOT)
        _SHARED = module('wp11_metadata_and_closure_reuse', ROOT / 'work/wp10a_pooled_catalogue_20261207_v1/coordinator.py')
        # Namespace-only bindings. Never invoke the prior study's run/prepare,
        # scorer, choices, or observed-data reader.
        _SHARED.OUT = OUT
    return _MAIN, _SHARED


def freeze_plan():
    assert not (OUT / 'PLAN.json').exists(), 'WP11 PLAN is write-once'
    main, shared = dependencies()
    policies, maps = shared.catalogue()
    identity_path = ROOT / 'outputs/wp10a_pooled_catalogue_20261207_v1/IDENTITY_MAP.json'
    identities = read(identity_path)
    combos = []
    for name, cid in zip(('A', 'B'), CIDS):
        pair = shared.pair(maps, cid)
        assert pair['combination_id'] == identities[cid]
        entries = {skill: dict(policies[pid], candidate_id=pid,
                   checkpoint_sha256=sha(policies[pid]['checkpoint']),
                   config_sha256=sha(policies[pid]['config'])) for skill, pid in pair['choices'].items()}
        combos.append(dict(label=name, cid=cid, **pair, policies=entries))
    expected = ['open_fast_s7001|pick_fast_s7000', 'open_gentle_s7000|pick_gentle_s7001']
    assert [x['combination_id'] for x in combos] == expected
    required = ['coordinator.py', 'analysis.py', 'panel_builder.py']
    assert all((HERE / n).is_file() for n in required)
    pins = {str(p): sha(p) for p in HERE.glob('*.py')}
    for rel in ['work/wp10a_pooled_catalogue_20261207_v1/coordinator.py',
                'work/localquick_20261206_v1/coordinator.py',
                'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py',
                'work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py',
                'work/evaluation_protocol_runtime_candidate_20261206_v6/raw_evaluate.py']:
        pins[str(ROOT / rel)] = sha(ROOT / rel)
    user_plan = Path('/home/tianyuez/.codex/attachments/c6c5299d-8ab6-4818-ad45-e1005062c45c/WP11_tradeoff_confirmation_PLAN.md')
    document = dict(protocol='wp11-tradeoff-confirmation-v1', created_utc=now(),
        user_plan_path=str(user_plan), user_plan_sha256=sha(user_plan),
        hypotheses=[dict(id='H-tight', D=93, C=6040.713852596283, positive='A', negative='B'),
                    dict(id='H-loose', D=106, C=6040.713852596283, positive='B', negative='A')],
        combinations=combos, cids=CIDS, source_identity_map=str(identity_path),
        source_identity_sha256=sha(identity_path), source_pins=pins,
        analysis=dict(bootstrap_replicates=20000, bootstrap_seed=2026120711, alpha=.05,
            primary='paired scene-cluster percentile bootstrap; pooled episode ratio per resample',
            p_value='mean(bootstrap signed difference <= 0), as requested; approximate bootstrap-tail statistic',
            multiplicity='Holm step-down, exactly two preregistered one-sided tests',
            confirmation='BOTH observed signed differences > 0 AND both Holm adjusted p < 0.05',
            one_sided_lower_quantile=.05, figure_two_sided_quantiles=[.025,.975],
            sensitivity=['batch cluster paired bootstrap', 'exact one-sided McNemar binomial discordance tail'],
            no_independent_training_seed_or_universal_calibration_claim=True),
        descriptive=dict(D=[93,97,106], C=[4511.794372558594,6040.713852596283,8352.916269746423]),
        panel=dict(main_batches=8, lanes=16, configurations=128,
            seeds=[211000 + i*1000 for i in range(8)], smoke_seed=219000,
            selection_salt='wp11-prospective-128-plus-independent-smoke16-20261207-v1',
            same_declared_initial_states_across_A_B=True, physical_trajectory_bitwise_pairing=False,
            exclude_all_prior_operational_panels_both_hosts=True, known_scene_families=21,
            OOD=False, history_source_inventory_is_not_prior_execution=True),
        panel_spec=dict(main_initializations=128,smoke_initializations=16,num_envs=16,
            main_seeds=[211000+i*1000 for i in range(8)],smoke_seed=219000),
        technical_smoke_amendment=dict(reason='Immutable adopted evaluator requires exactly 16 lanes; single-lane execution would change the evaluator',
            requested_per_combination=1, actual_per_combination=16,
            independent_configurations=16, excluded_from_main_analysis=True,
            inference_episodes_unchanged=256, total_physical_episodes=288),
        physical=dict(env_id='LocalDrawerRetrieval-v0', split='test', module_step_limit=200,
            chain_step_limit=400, native_success_unchanged=True, accounting_unchanged=True,
            intermediate_teleports_or_resets=False, num_envs=16,
            failed_episodes_retained_in_denominator=True,
            stage_time_tolerance=0, stage_contact_rtol=1e-6, stage_contact_atol=1e-5),
        resources=dict(allowed_host='w2', allowed_gpus=list(GPUS), control_cap=115200,
            raw_lane_tick_cap=13824, new_training_cap=0, new_update_cap=0,
            max_worker_attempts=1, deadline_epoch=time.time()+7200,
            separate_new_scope_not_borrowed_old_budget=True),
        interpretation=dict(pair_selected_from_prior_WP10A=True, confirms_solver_selection_ability=False,
            tests_pair_crossing_only=True, familiarity='New initializations in familiar 21 scene families',
            only_one_direction='Report direction separately; do not call crossing confirmed',
            neither_direction='WP10A observed crossing was not confirmed on the new initializations',
            both_directions='Among this preselected pair, the preferred combination changes with the requirement'),
        no_prior_VAL_outcomes_read_by_this_protocol=True)
    freeze(OUT / 'PLAN.json', document)
    freeze(OUT / 'PLAN_SHA256.json', dict(sha256=sha(OUT/'PLAN.json'), frozen_utc=now()))
    return document


def verify_plan():
    plan = read(OUT/'PLAN.json'); assert sha(OUT/'PLAN.json') == read(OUT/'PLAN_SHA256.json')['sha256']
    for p, h in plan['source_pins'].items(): assert sha(p) == h, p
    assert time.time() < plan['resources']['deadline_epoch'], 'Fixed WP11 deadline expired'
    return plan


def prepare_tasks():
    plan = verify_plan(); main, shared = dependencies()
    assert not (OUT/'EXECUTION_PLAN.json').exists()
    panels = read(OUT/'VAL_PANEL_MANIFEST.json')
    # Final panel schema is checked by the separately reviewed panel utility.
    batches = panels.get('main_batches', panels.get('batches'))
    smoke = panels['smoke_batch']
    assert len(batches) == 8 and all(len(b['layout']) == 16 for b in batches)
    assert len(smoke['layout']) == 16
    policies, maps = shared.catalogue(); inventory=[]; stages={}
    for label, selected in [('smoke',[smoke]), ('final',batches)]:
        phase = PREFIX+'_'+label; tasks=[]
        for b in selected:
            bi = b['batch']
            tid = f'{phase}_b{bi}'
            task, item = shared.task(main, phase, tid, CIDS, bi, b, policies, maps)
            tasks.append(task); inventory.append(item)
        for host, rows in [('w2',tasks), ('w1',[])]:
            freeze(ROOT/f'outputs/pipeline/{phase}/queue_{host}.json', dict(tasks=rows))
        freeze(ROOT/f'outputs/pipeline/{phase}/INVENTORY.json', dict(tasks=[i for i in inventory if i['phase']==phase]))
        stages[label]=phase
    caps = plan['resources']
    reserved_control = sum(x['cap'] for x in inventory)
    reserved_raw = sum(x['raw_cap'] for x in inventory)
    assert reserved_control == caps['control_cap'] and reserved_raw <= caps['raw_lane_tick_cap']
    freeze(OUT/'INVENTORY.json', dict(tasks=inventory, smoke_episodes=32, analysis_episodes=256))
    freeze(OUT/'RESERVATIONS.json', dict(control_cap=caps['control_cap'],raw_lane_tick_cap=caps['raw_lane_tick_cap'],
        reserved_control=reserved_control,reserved_raw=reserved_raw,new_training=0,new_updates=0,
        previous_study_budgets_unchanged=True))
    paths=[main.rebased(str(ROOT/i['relative_result_dir']),ROOT,True) for i in inventory]
    absent=json.loads(main.remote_python("import sys,json;from pathlib import Path;p=json.loads(sys.argv[1]);print(json.dumps({'all_absent':all(not Path(x).exists()for x in p),'paths':p}))",[json.dumps(paths)]))
    assert absent['all_absent'] and all(not(ROOT/i['relative_result_dir']).exists()for i in inventory)
    freeze(OUT/'PRE_DATA_ABSENCE.json',dict(checked_utc=now(),**absent))
    inputs={str(p):sha(p) for p in OUT.rglob('*.json') if p.name not in ('STATE.json','EXECUTION_PLAN.json')}
    for phase in stages.values():
        for p in (ROOT/f'outputs/pipeline/{phase}').rglob('*.json'):inputs[str(p)]=sha(p)
    e=dict(created_utc=now(),plan_sha256=sha(OUT/'PLAN.json'),input_sha256=inputs,stages=stages,
        deadline_epoch=caps['deadline_epoch'],allowed_gpus=list(GPUS),allowed_host='w2',worker_attempts=1)
    freeze(OUT/'EXECUTION_PLAN.json',e)
    atomic(OUT/'STATE.json',dict(phase='PREPARED_NOT_LAUNCHED',created_utc=now()))
    return e


def verify_execution():
    verify_plan(); e=read(OUT/'EXECUTION_PLAN.json')
    for p,h in e['input_sha256'].items():assert sha(p)==h,p
    return e


def sync_panels(main):
    code="import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists()or p.read_bytes()==v;p.write_bytes(v)"
    for p in sorted((OUT/'panels').glob('*.json')):
        main.remote_python(code,[main.rebased(str(p),ROOT,True),p.read_bytes().hex(),sha(p)])


def launch(main,e,label):
    phase=e['stages'][label];main.upload_phase(ROOT,phase)
    remaining=int(e['deadline_epoch']-time.time());assert remaining>0
    runtime=main.REMOTE_ROOT+'/work/evaluation_ev6_runtime_2349854158e6.py'
    workers=[]
    for gpu in GPUS:
        h=main.REMOTE_ROOT
        gate=json.loads(main.remote_python("import sys;from pathlib import Path;print(Path(sys.argv[1]).read_text())",[h+f'/outputs/gates/gpu{gpu}.json']))
        assert gate['status']=='PASS' and gate['render_passed']is True
        unit=f'crl-mshab-wp11-{label}-w2-g{gpu}'
        argv=[h+'/work/venv/bin/python',runtime,'--root',h,'fair-worker','--queue',h+f'/outputs/pipeline/{phase}/queue_w2.json',
            '--gpu-index',str(gpu),'--production-gate',h+'/outputs/gates/production.json',
            '--health-gate',h+f'/outputs/gates/gpu{gpu}.json','--max-attempts','1','--wall-seconds',str(remaining)]
        script='\n'.join(['#!/bin/bash','set -euo pipefail','source '+shlex.quote(h+'/work/activate_environment.sh'),
            'export PYTHONPATH='+shlex.quote(h+'/work/source_v1'),'cd '+shlex.quote(h+'/work/source_v1'),'exec '+shlex.join(argv)])+'\n'
        scriptp=h+f'/work/wp11_{label}_w2_g{gpu}.sh'
        main.remote_python("import sys;from pathlib import Path;p=Path(sys.argv[1]);assert not p.exists()or p.read_text()==sys.argv[2];p.write_text(sys.argv[2])",[scriptp,script])
        output=main.cmd(main.SSH+['systemd-run --user --unit='+shlex.quote(unit)+f' --collect --property=RuntimeMaxSec={remaining} --property=MemoryMax=64G --property=MemorySwapMax=0 --property=KillMode=control-group --property=TimeoutStopSec=90 bash '+shlex.quote(scriptp)])
        workers.append(dict(host='w2',gpu=gpu,unit=unit,uuid=gate['gpu_uuid'],launch_output=output))
    freeze(OUT/f'ACTUAL_{label.upper()}_LAUNCH.json',dict(created_utc=now(),workers=workers,original_UUID_locks_unchanged=True))


def wait_stage(main,shared,e,label):
    phase=e['stages'][label]
    while time.time()<e['deadline_epoch']:
        snap=main.snapshot(ROOT,'w2',f'outputs/pipeline/{phase}/queue_w2.json')
        atomic(OUT/'STATE.json',dict(phase=label.upper()+'_RUNNING',last_poll_utc=now(),actual_snapshot=snap))
        if main.all_terminal(snap):
            assert all(x['state']=='completed'for x in snap['tasks']), 'No imputation or automatic validation retry'
            verify_execution();shared.collect(main,label);return
        time.sleep(15)
    raise RuntimeError('WP11 deadline partial; all paid and uncertain costs preserved')


def observed(main,shared):
    panels=read(OUT/'VAL_PANEL_MANIFEST.json')
    batches=panels.get('main_batches',panels.get('batches'))
    arr=np.full((2,128,3),np.nan);layout=[]
    for b in batches:
        for x in b['layout']:
            layout.append(dict(scene=x['scene'],init=x.get('init',x.get('init_config_name')),
                batch=b['batch'],block=b['batch'],lane=x['lane'],evaluation_seed=b['seed']))
    assert len({(x['scene'],x['init'])for x in layout})==128
    identities={x['cid']:x['combination_id']for x in read(OUT/'PLAN.json')['combinations']}
    compose=main.imports(ROOT)[0]
    for item in read(OUT/'INVENTORY.json')['tasks']:
        if not item['phase'].endswith('_final'):continue
        d=ROOT/item['relative_result_dir'];groups,_=compose.load_episodes(d/'episodes.csv','test')
        b=next(x for x in batches if x['batch']==item['batch']);done=read(d/'DRIVER_DONE.json')
        for source in done['merged']['sources']:
            p=ROOT/Path(source['commit_path']).relative_to(main.REMOTE_ROOT)
            success=read(p.parents[2]/'SUCCESS.json')
            lanes=read(ROOT/Path(success['lane_scenarios_path']).relative_to(main.REMOTE_ROOT))
            for expected in b['layout']:
                actual=next(x for x in lanes if x['lane']==expected['lane'])
                for key,lk in [('build_config_name','scene'),('init_config_name','init_config_name'),('build_index','build_index'),('task_plan_index','task_plan_index')]:
                    assert actual[key]==expected[lk], (key,actual,expected)
        for cid in CIDS:
            episodes=groups[identities[cid]];by={int(x.episode_id.split(':')[1]):x for x in episodes}
            assert set(by)==set(range(16))
            for lane,ep in by.items():
                assert int(ep.episode_id.split(':')[0])==b['seed']
                j=16*item['batch']+lane;assert not np.isfinite(arr[CIDS.index(cid),j]).any()
                arr[CIDS.index(cid),j]=[ep.success,ep.duration,ep.contact]
    assert np.isfinite(arr).all()
    return arr,layout


def run(admission_sha):
    plan=verify_plan();e=verify_execution();main,shared=dependencies()
    assert sha(OUT/'ROOT_ADMISSION.json')==admission_sha
    admission=read(OUT/'ROOT_ADMISSION.json')
    assert admission['execution_plan_sha256']==sha(OUT/'EXECUTION_PLAN.json')
    assert read(OUT/'STATE.json')['phase']=='PREPARED_NOT_LAUNCHED', 'No blind restart'
    freeze(OUT/'ONE_ATTEMPT.json',dict(started_utc=now(),pid=os.getpid(),admission_sha256=admission_sha))
    sync_panels(main);launch(main,e,'smoke');wait_stage(main,shared,e,'smoke')
    freeze(OUT/'MIXED_CHECKPOINT_SMOKE.json',dict(created_utc=now(),status='PASS_ACTUAL_16_LANE_BATCH_PER_COMBINATION',
        episodes=32,included_in_analysis=False,closure_sha256=sha(OUT/'SMOKE_CLOSURE.json')))
    launch(main,e,'final');wait_stage(main,shared,e,'final');verify_execution()
    arr,layout=observed(main,shared)
    freeze(OUT/'OBSERVED_ARRAY.json',dict(cids=CIDS,array=arr.tolist(),layout=layout,smoke_excluded=True))
    receipts=[x for label in('SMOKE','FINAL')for x in read(OUT/(label+'_CLOSURE.json'))['tasks']]
    costs=dict(new_control_confirmed=sum(x['confirmed_controls']for x in receipts),
        new_control_reserved=sum(x['reserved_controls']for x in receipts),
        raw_lane_ticks_confirmed=sum(x['raw_confirmed']for x in receipts),raw_lane_ticks_reserved=sum(x['raw_reserved']for x in receipts),
        control_cap=plan['resources']['control_cap'],raw_lane_tick_cap=plan['resources']['raw_lane_tick_cap'],
        smoke_episodes=32,analysis_episodes=256,physical_episodes=288,new_training=0,new_updates=0,mirrored_counted_once=True)
    assert costs['new_control_reserved']<=costs['control_cap'] and costs['raw_lane_ticks_reserved']<=costs['raw_lane_tick_cap']
    freeze(OUT/'ACTUAL_COSTS.json',costs)
    # Byte-exact report-facing mirrors; their costs stay charged only once.
    raw_files=[]
    for item in read(OUT/'INVENTORY.json')['tasks']:
        source_dir=ROOT/item['relative_result_dir']
        for name in ('episodes.csv','stages.csv','handoffs.jsonl'):
            source=source_dir/name;assert source.is_file(),str(source)
            target=OUT/'raw'/('smoke'if item['phase'].endswith('_smoke')else 'final')/item['task_id']/name
            target.parent.mkdir(parents=True,exist_ok=True)
            with source.open('rb')as src,target.open('xb')as dst:shutil.copyfileobj(src,dst)
            assert sha(target)==sha(source)
            raw_files.append(dict(path=str(target),sha256=sha(target),canonical_path=str(source),count_costs_once=True))
    freeze(OUT/'RAW_DATA_MANIFEST.json',dict(files=raw_files,smoke_excluded_from_inference=True))
    analyzer=module('wp11_frozen_analysis',HERE/'analysis.py')
    result=analyzer.score_bundle(arr,layout,CIDS,plan,plan_sha256=sha(OUT/'PLAN.json'),
        closure=dict(final_closure_path=str(OUT/'FINAL_CLOSURE.json'),
            final_closure_sha256=sha(OUT/'FINAL_CLOSURE.json'),stage_additivity_checked=True,
            exact_128_per_combination=True,smoke_excluded=True))
    freeze(OUT/'RESULTS.json',result)
    atomic(OUT/'STATE.json',dict(phase='COMPLETE_SCORED',completed_utc=now()))
    analyzer.render(OUT)
    atomic(OUT/'REPORT_STATUS.json',dict(phase='COMPLETE_WITH_REPORTS',completed_utc=now(),results_sha256=sha(OUT/'RESULTS.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['freeze-plan','prepare-tasks','run'])
    parser.add_argument('--execute',action='store_true');parser.add_argument('--admission-sha256');a=parser.parse_args()
    try:
        if a.command=='freeze-plan':print(json.dumps(freeze_plan(),ensure_ascii=False))
        elif a.command=='prepare-tasks':print(json.dumps(prepare_tasks(),ensure_ascii=False))
        else:assert a.execute and a.admission_sha256;run(a.admission_sha256)
    except BaseException as ex:
        atomic(OUT/'COORDINATOR_ERROR.json',dict(utc=now(),error=repr(ex),no_automatic_retry=True));raise
