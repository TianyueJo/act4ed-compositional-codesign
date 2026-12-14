"""Bounded WP10 P1, using the existing UUID worker and fresh-case accounting.

prepare creates metadata only. run requires an externally pinned root admission.
The generic task/reservation/submit/closure APIs also serve later frozen stages.
No training, old-budget mutation, GPU reset or foreign-process control occurs.
"""
from pathlib import Path
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import shlex
import sys
import time

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE = Path(__file__).resolve().parent
REL = 'outputs/wp10_speed_dial_20261207_v1'
OUT = ROOT / REL
MAIN_REL = 'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
MAIN_SHA = '2349854158e6cf63fed72a72a3bfd087ae8f5ce46a9bb0b8704e0214a053c09c'
TRANSPORT_REL = 'work/localquick_20261206_v1/coordinator.py'
TRANSPORT_SHA = '9ef20ea34ddbbee93209fca3fefe8eabaaebfcbb40983dc1acbc308ef675e86c'
READER_REL = 'work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py'
STUDY_CAP = 755200
STUDY_RAW_CAP = 107520
P1_CAP = 76800
P1_RAW_CAP = 18432
GPUS = (0, 1, 3)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def freeze(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == blob, 'Immutable metadata differs: ' + str(path)
    else:
        with path.open('xb') as f:
            f.write(blob); f.flush(); os.fsync(f.fileno())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def dependencies():
    assert sha(ROOT / MAIN_REL) == MAIN_SHA
    assert sha(ROOT / TRANSPORT_REL) == TRANSPORT_SHA
    module('wp10_exact_transport', ROOT / TRANSPORT_REL).install_transport(ROOT)
    main = module('wp10_original_phase_worker', ROOT / MAIN_REL)
    main.require_adoption(ROOT)  # Base-family prerequisite, not wrapper certification.
    driver = module('wp10_new_fresh_driver', HERE / 'run.py')
    return main, driver


def candidate_configs(skill):
    configs = {f'{skill}_original_raw_control': None}
    configs.update({f'{skill}_original__scale{s}': dict(kind='scale', value=float(s))
                    for s in ('0.6', '0.8', '1.0', '1.25')})
    configs[f'{skill}_original__smooth0.5'] = dict(kind='smooth', value=.5)
    return configs


def native_template(skill):
    assert skill in ('open', 'pick')
    return ROOT / f'outputs/pipeline/ev6_aux_standalone_{skill}_s7000_calibration/specs/ev6_aux_standalone_{skill}_s7000.json'


def native_spec(skill, batch, selected_ids=None):
    """Six aliases share unchanged Original weights and a complete load order."""
    old = read(native_template(skill)); configs = candidate_configs(skill)
    original = old['policies'][f'{skill}_original']
    full_library = {cid: dict(original, action_dial=cfg) for cid, cfg in configs.items()}
    chosen = list(configs) if selected_ids is None else list(selected_ids)
    assert len(chosen) == len(set(chosen)) and set(chosen) <= set(configs)
    return dict(mode='standalone', module_id=skill, env_id=old['env_id'], split='calibration',
        task_plan_fp=old['task_plan_fp'], spawn_data_fp=old['spawn_data_fp'], policies=full_library,
        combinations=[dict(combination_id=c, candidate_id=c) for c in chosen],
        num_envs=16, horizon=200, repeats=1, seed=(88300 if skill == 'open' else 89300) + batch,
        transition_cap=len(chosen) * 16 * 200, wall_seconds=3600,
        initialization_comparison_mode='randomized_blocked_distribution')


def create_task(main, driver, phase, task_id, spec, *, stage, skill='', batch=0):
    """Metadata-only factory. Never calls old write_eval or its reservations."""
    assert phase.startswith('ev6_wp10_') and task_id.startswith('ev6_wp10_')
    spec = copy.deepcopy(spec)
    spec['output_dir'] = str(ROOT / f'outputs/pipeline/{phase}/results/{task_id}')
    sp = ROOT / f'outputs/pipeline/{phase}/specs/{task_id}.json'
    freeze(sp, spec)
    rsp = ROOT / f'outputs/pipeline/{phase}/remote_specs/{task_id}.json'
    freeze(rsp, main.rebased(spec, ROOT, True))
    previous = read(ROOT / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json')
    previous['evaluation_source'] = str(HERE / 'evaluation_source')
    raw = driver.build_plan(ROOT, phase, task_id, sp, previous)
    rp = sp.with_name(task_id + '.raw_plan.json'); freeze(rp, raw)
    rraw = main.rebased(raw, ROOT, True); rraw['spec_sha256'] = sha(rsp)
    rrp = rsp.with_name(task_id + '.raw_plan.json'); freeze(rrp, rraw)
    hroot = main.REMOTE_ROOT
    task = dict(task_id=task_id, argv=[hroot + '/work/venv/bin/python',
        main.rebased(str(HERE / 'run.py'), ROOT, True), '--execute', '--root', hroot,
        '--plan', hroot + f'/outputs/pipeline/{phase}/specs/{task_id}.raw_plan.json',
        '--plan-sha256', sha(rrp)], cwd=main.rebased(str(HERE / 'evaluation_source'), ROOT, True),
        log=hroot + f'/outputs/pipeline/{phase}/logs/{task_id}.log',
        expected_done=dict(path=main.rebased(spec['output_dir'], ROOT, True) + '/DRIVER_DONE.json',
                           json_conditions=dict(status='completed')),
        transition_category='calibration' if spec['split'] != 'test' else 'final',
        retry_safe=True, timeout_seconds=spec['wall_seconds'])
    item = dict(stage=stage, phase=phase, task_id=task_id, host='w2', skill=skill, batch=batch,
        relative_result_dir=f'outputs/pipeline/{phase}/results/{task_id}',
        cap=spec['transition_cap'], raw_cap=raw['raw_initialization_lane_step_cap'],
        combinations=len(spec['combinations']), episodes=16 * spec['repeats'] * len(spec['combinations']),
        spec_sha256=sha(sp), remote_spec_sha256=sha(rsp), remote_raw_plan_sha256=sha(rrp))
    return task, item


def register_phase(phase, stage, tasks, items):
    """New finite reservation/provenance scope; no old refund or ledger writes."""
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'RESERVATIONS.lock').open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        ledger_path = OUT / 'RESERVATIONS.json'
        ledger = read(ledger_path) if ledger_path.exists() else dict(
            protocol='wp10-new-paid-evaluation-reservations-v1', control_cap=STUDY_CAP,
            raw_tick_cap=STUDY_RAW_CAP, phases={}, old_budget_mutated=False)
        assert ledger['control_cap'] == STUDY_CAP and ledger['raw_tick_cap'] == STUDY_RAW_CAP
        entry = dict(stage=stage, tasks=items, control_cap=sum(i['cap'] for i in items),
                     raw_cap=sum(i['raw_cap'] for i in items))
        assert phase not in ledger['phases'] or ledger['phases'][phase] == entry
        ledger['phases'][phase] = entry
        assert sum(x['control_cap'] for x in ledger['phases'].values()) <= STUDY_CAP
        assert sum(x['raw_cap'] for x in ledger['phases'].values()) <= STUDY_RAW_CAP
        assert sum(x['control_cap'] for x in ledger['phases'].values() if x['stage'] == 'P1') <= P1_CAP
        assert sum(x['raw_cap'] for x in ledger['phases'].values() if x['stage'] == 'P1') <= P1_RAW_CAP
        base = ROOT / f'outputs/pipeline/{phase}'
        freeze(base / 'queue_w1.json', dict(tasks=[])); freeze(base / 'queue_w2.json', dict(tasks=tasks))
        freeze(base / 'INVENTORY.json', dict(tasks=items, allocated_cap=entry['control_cap']))
        freeze(base / 'NEW_RESERVATION.json', entry)
        atomic(ledger_path, ledger)


def prepare():
    assert not (OUT / 'PLAN_P1.json').exists(), 'P1 already frozen'
    main, driver = dependencies()
    stages = {}
    for label in ('smoke', 'rest'):
        phase = 'ev6_wp10_p1_' + label; tasks = []; items = []
        for skill in ('open', 'pick'):
            raw = skill + '_original_raw_control'; identity = skill + '_original__scale1.0'
            for batch in ((0,) if label == 'smoke' else (0, 1)):
                kept = [raw, identity] if label == 'smoke' else (
                    [c for c in candidate_configs(skill) if c not in (raw, identity)] if batch == 0
                    else list(candidate_configs(skill)))
                spec = native_spec(skill, batch, kept)
                task, item = create_task(main, driver, phase,
                    f'ev6_wp10_p1_{label}_{skill}_b{batch}', spec, stage='P1', skill=skill, batch=batch)
                tasks.append(task); items.append(item)
        register_phase(phase, 'P1', tasks, items); stages[label] = dict(phase=phase, items=items)
    all_items = [x for s in stages.values() for x in s['items']]
    assert sum(i['cap'] for i in all_items) == P1_CAP and sum(i['raw_cap'] for i in all_items) == P1_RAW_CAP
    assert sum(i['episodes'] for i in all_items) == 384
    inputs = {}
    for skill in ('open', 'pick'):
        p = native_template(skill); inputs[str(p)] = sha(p)
    required = [HERE / name for name in ('pilot_coordinator.py', 'run.py', 'case_helpers.py',
                'action_dial.py', 'phase_analysis.py', 'test_action_dial_cpu.py', 'test_phase_analysis_cpu.py',
                'test_pilot_integration_cpu.py')]
    required += list((HERE / 'evaluation_source').rglob('*.py'))
    # Later-stage analysis is developed separately and is not executed by P1.
    pins = {str(p): sha(p) for p in required}
    pins[str(ROOT / MAIN_REL)] = MAIN_SHA; pins[str(ROOT / TRANSPORT_REL)] = TRANSPORT_SHA
    for stage in stages.values():
        for p in (ROOT / f'outputs/pipeline/{stage["phase"]}').rglob('*.json'):
            inputs[str(p)] = sha(p)
    for p in HERE.glob('*.json'):
        pins[str(p)] = sha(p)
    deadlines = [time.time() + 5 * 3600, dt.datetime.fromisoformat(driver.DEADLINE).timestamp()]
    window_path = ROOT / 'outputs/wp10a_pooled_catalogue_20261207_v1/USER_RUN_WINDOW.json'
    if window_path.exists():
        window = read(window_path)
        end = dt.datetime.fromisoformat(window['deadline_utc'].replace('Z', '+00:00'))
        assert end.tzinfo is not None, 'User run window needs an explicit timezone'
        deadlines.append(end.timestamp()); inputs[str(window_path)] = sha(window_path)
    deadline = min(deadlines); assert time.time() < deadline, 'Shared user window expired'
    local_absent = all(not (ROOT / i['relative_result_dir']).exists() for i in all_items)
    expected_remote = [main.REMOTE_ROOT + '/' + i['relative_result_dir'] for i in all_items]
    remote_absence = json.loads(main.remote_python(
        "import json,sys;from pathlib import Path;print(json.dumps({'existing_new_outputs':[p for p in json.loads(sys.argv[1]) if Path(p).exists()]}))",
        [json.dumps(expected_remote)]))
    assert local_absent and remote_absence['existing_new_outputs'] == [], 'New P1 physical output already exists'
    plan = dict(protocol='wp10-speed-dial-p1-v1', created_utc=now(), deadline_epoch=deadline,
        stages=stages, episodes=384, control_cap=P1_CAP, raw_lane_tick_cap=P1_RAW_CAP,
        num_envs=16, module_horizon=200, raw_controls_per_module=32, five_dials_per_module=32,
        aliases_first_smoke_included=True, smoke_actual_cases=4, smoke_episodes=64,
        full_same_order_library_per_module=True, worker_max_attempts=1, allowed_gpus=list(GPUS),
        copied_evaluator_changed_only_for_action_dial_and_readonly_terminal_telemetry=True,
        source_sha256=pins, input_sha256=inputs, new_training=0, new_updates=0,
        gate_source='Frozen phase_analysis.smoke_gate, alias_diagnostic and pilot_gate; no VAL used',
        native_success_rules_changed=False, runtime=MAIN_REL, new_driver=str(HERE / 'run.py'),
        prospective_physical_outputs_absent=dict(checked_utc=now(), local_absent=local_absent,
            remote=remote_absence, existing_old_results_not_reused=True))
    freeze(OUT / 'PLAN_P1.json', plan)
    freeze(OUT / 'COST_PROVENANCE_P1.json', dict(sources=[dict(provenance_id='wp10/' + i['task_id'],
        canonical_host='wulab2', relative_path=i['relative_result_dir'] + '/costs.json',
        category='new_wp10_calibration', mirror_not_another_run=True) for i in all_items]))
    atomic(OUT / 'STATE_P1.json', dict(phase='PREPARED_NOT_LAUNCHED', plan_sha256=sha(OUT / 'PLAN_P1.json')))
    print(json.dumps(dict(status='PREPARED_NOT_LAUNCHED', episodes=384, cap=P1_CAP, raw_cap=P1_RAW_CAP)))


def verify(admission_sha256=None):
    plan = read(OUT / 'PLAN_P1.json')
    for path, digest in {**plan['source_sha256'], **plan['input_sha256']}.items():
        assert sha(path) == digest, 'Changed frozen P1 input/source: ' + path
    assert time.time() < plan['deadline_epoch'], 'P1 fixed window exhausted'
    if admission_sha256 is not None:
        path = OUT / 'P1_ROOT_ADMISSION.json'; assert sha(path) == admission_sha256
        admission = read(path)
        assert admission['status'] == 'APPROVED_FOR_BOUNDED_P1'
        assert admission['plan_p1_sha256'] == sha(OUT / 'PLAN_P1.json')
        assert admission['coordinator_sha256'] == sha(__file__)
        assert admission['source_sha256'] == plan['source_sha256']
        assert admission['control_cap'] == P1_CAP and admission['raw_lane_tick_cap'] == P1_RAW_CAP
        assert admission['cpu_action_identity_passed'] is True
    return plan


def upload_exact(main, path, remote_path=None):
    path = Path(path); remote_path = remote_path or main.rebased(str(path), ROOT, True)
    main.remote_python("import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'immutable new input differs';p.write_bytes(v)",
                       [remote_path, path.read_bytes().hex(), sha(path)])


def submit_phase(main, phase, plan):
    """Only three healthy W2 UUIDs; unchanged fair worker admits under old locks."""
    main.upload_phase(ROOT, phase)  # Installs old dependencies/specs/queue, not a new evaluator overwrite.
    main_plan = read(ROOT / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json')
    remote_runtime = main.REMOTE_ROOT + '/work/' + Path(main_plan['operational_script']).name
    main.remote_python("import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]", [remote_runtime, MAIN_SHA])
    # The original uploader deliberately knows no new wrapper source. Upload
    # every frozen new driver/evaluator/helper/template byte explicitly.
    for path, digest in plan['source_sha256'].items():
        p = Path(path)
        if p.is_relative_to(HERE):
            assert sha(p) == digest; upload_exact(main, p)
    for p in (HERE / 'templates').glob('*.json'):
        upload_exact(main, p)
    for item in read(ROOT / f'outputs/pipeline/{phase}/INVENTORY.json')['tasks']:
        spec = read(ROOT / f'outputs/pipeline/{phase}/specs/{item["task_id"]}.json')
        for field in ('task_plan_fp', 'spawn_data_fp'):
            if spec.get(field):
                upload_exact(main, Path(spec[field]))
    receipt_path = OUT / f'launches/{phase}.json'
    assert not receipt_path.exists(), 'No automatic second service launch'
    remaining = int(plan['deadline_epoch'] - time.time()); assert remaining > 0
    workers = []
    for gpu in GPUS:
        hroot = main.REMOTE_ROOT
        gate = json.loads(main.remote_python("import sys;from pathlib import Path;print((Path(sys.argv[1])/'outputs/gates'/('gpu'+sys.argv[2]+'.json')).read_text())", [hroot, gpu]))
        assert gate['status'] == 'PASS' and gate['render_passed'] is True
        argv = [hroot + '/work/venv/bin/python', remote_runtime, '--root', hroot, 'fair-worker',
            '--queue', hroot + f'/outputs/pipeline/{phase}/queue_w2.json', '--gpu-index', str(gpu),
            '--production-gate', hroot + '/outputs/gates/production.json',
            '--health-gate', hroot + f'/outputs/gates/gpu{gpu}.json',
            '--max-attempts', '1', '--wall-seconds', str(remaining)]
        wrapper = '\n'.join(['#!/bin/bash', 'set -euo pipefail',
            'source ' + shlex.quote(hroot + '/work/activate_environment.sh'),
            'export PYTHONPATH=' + shlex.quote(hroot + '/work/source_v1'),
            'cd ' + shlex.quote(hroot + '/work/source_v1'), 'exec ' + shlex.join(argv)]) + '\n'
        script = hroot + f'/work/{phase}_gpu{gpu}.sh'
        main.remote_python("import sys;from pathlib import Path;p=Path(sys.argv[1]);s=sys.argv[2];assert not p.exists() or p.read_text()==s;p.write_text(s)", [script, wrapper])
        unit = f'crl-mshab-{phase}-w2-g{gpu}'
        main.cmd(main.SSH + ['systemd-run --user --collect --unit=' + shlex.quote(unit) +
            f' --property=RuntimeMaxSec={remaining} --property=MemoryMax=64G --property=MemorySwapMax=0 --property=KillMode=control-group --property=TimeoutStopSec=90 bash ' + shlex.quote(script)])
        workers.append(dict(gpu=gpu, uuid=gate['gpu_uuid'], unit=unit))
    freeze(receipt_path, dict(created_utc=now(), workers=workers, source='unchanged original fair-worker', phase=phase))


def wait_phase(main, phase, plan):
    while time.time() < plan['deadline_epoch']:
        snapshot = main.snapshot(ROOT, 'w2', f'outputs/pipeline/{phase}/queue_w2.json')
        atomic(OUT / f'progress/{phase}.json', dict(utc=now(), snapshot=snapshot))
        if main.all_terminal(snapshot):
            assert snapshot['tasks'] and all(x['state'] == 'completed' for x in snapshot['tasks']), 'Incomplete physical P1 remains partial'
            return
        time.sleep(20)
    raise TimeoutError('Frozen P1 deadline reached; no counters or incomplete outcomes reset')


def collect_phase(main, phase):
    """Verify actual original receipts, native rows and independently keyed telemetry."""
    reader = module('wp10_original_receipt_reader', ROOT / READER_REL)
    items = read(ROOT / f'outputs/pipeline/{phase}/INVENTORY.json')['tasks']; banks = {}; proofs = []
    for item in items:
        main.gather_one(ROOT, item); result = ROOT / item['relative_result_dir']
        done = read(result / 'DRIVER_DONE.json')
        assert done['status'] == 'completed' and done['plan_sha256'] == item['remote_raw_plan_sha256']
        base = ROOT / f'outputs/pipeline/{phase}/remote_specs'
        spec = read(base / (item['task_id'] + '.json'))
        rawplan = read(base / (item['task_id'] + '.raw_plan.json'))
        assert sha(base / (item['task_id'] + '.json')) == done['spec_sha256'] == item['remote_spec_sha256']
        costs, raw = read(result / 'costs.json'), read(result / 'raw_initialization_costs.json')
        assert sha(result / 'costs.json') == done['costs_sha256'] and sha(result / 'raw_initialization_costs.json') == done['raw_sha256']
        assert costs['status'] == raw['status'] == 'completed' and costs['gradient_updates'] == 0
        assert costs['physical_transitions_confirmed'] <= costs['physical_transitions_reserved'] <= item['cap']
        assert raw['raw_physics_lane_steps_confirmed'] <= raw['raw_physics_lane_steps_reserved'] <= item['raw_cap']
        evidence = reader.Inputs(ROOT)
        integrity = reader.fresh_receipt_integrity(ROOT, evidence, rawplan, spec, done, costs, raw)
        assert integrity['complete'] and not evidence.errors and not evidence.missing, integrity
        compose, _ = main.imports(ROOT)
        groups, episode_audit = compose.load_episodes(result / 'episodes.csv', spec['split'])
        assert not episode_audit['invalid_groups_excluded'] and len(groups) == item['combinations']
        assert {len(v) for v in groups.values()} == {16 * spec['repeats']}
        stage_audit = main.numeric_stage_audit(result / 'stages.csv', spec['split'], groups)
        assert not stage_audit['mismatches'] and not stage_audit['missing']
        def local(value):
            return ROOT / Path(value).relative_to(rawplan['root'])
        for source in done['merged']['sources']:
            cp = local(source['commit_path']); assert sha(cp) == source['commit_sha256']
            commit = read(cp); success = read(cp.parents[2] / 'SUCCESS.json')
            lanes = read(local(success['lane_scenarios_path'])); by_lane = {x['lane']: x for x in lanes}
            diag = {x['episode_id']: x for x in commit['native_terminal_diagnostics']}
            assert len(diag) == 16 and set(diag) == {x['episode_id'] for x in commit['episodes']}
            for ep in commit['episodes']:
                seed, lane, build, task = map(int, ep['episode_id'].split(':'))
                scenario = by_lane[lane]; assert seed == spec['seed'] and build == scenario['build_index'] and task == scenario['task_plan_index']
                ds = diag[ep['episode_id']]
                assert all(type(ds[k]) is bool for k in ('timeout_failure', 'contact_failure', 'evaluator_horizon_exhausted'))
                assert not ep['success'] or not (ds['timeout_failure'] or ds['contact_failure'] or ds['evaluator_horizon_exhausted'])
                row = dict(ep, scene=scenario['build_config_name'], init=scenario['init_config_name'],
                    batch=item['batch'], lane=lane, source_phase=phase, physical_commit_sha256=source['commit_sha256'],
                    timeout_failure=ds['timeout_failure'], contact_failure=ds['contact_failure'],
                    native_horizon_exhausted=ds['evaluator_horizon_exhausted'], native_terminal_diagnostics=ds)
                banks.setdefault(item['skill'], {}).setdefault(source['cid'], []).append(row)
        proofs.append(dict(task_id=item['task_id'], integrity=integrity, stage_accounting=stage_audit,
            cost_sha256=done['costs_sha256'], raw_sha256=done['raw_sha256'],
            confirmed=costs['physical_transitions_confirmed'], reserved=costs['physical_transitions_reserved'],
            raw_confirmed=raw['raw_physics_lane_steps_confirmed'], raw_reserved=raw['raw_physics_lane_steps_reserved']))
    return banks, proofs


def run(admission_sha256):
    assert admission_sha256 and len(admission_sha256) == 64, 'External root admission SHA required'
    plan = verify(admission_sha256); main, _ = dependencies()
    analysis = module('wp10_frozen_phase_analysis', HERE / 'phase_analysis.py')
    state_path = OUT / 'STATE_P1.json'; state = read(state_path)
    assert state['phase'] == 'PREPARED_NOT_LAUNCHED', 'One actual coordinator attempt; no automatic relaunch'
    atomic(state_path, dict(phase='SMOKE_RUNNING', started_utc=now(), plan_sha256=sha(OUT / 'PLAN_P1.json')))
    smoke = plan['stages']['smoke']['phase']; submit_phase(main, smoke, plan); wait_phase(main, smoke, plan)
    smoke_rows, smoke_proofs = collect_phase(main, smoke)
    alias = {skill: {'raw': smoke_rows[skill][skill + '_original_raw_control'],
                     'identity': smoke_rows[skill][skill + '_original__scale1.0']} for skill in ('open', 'pick')}
    smoke_gate = analysis.smoke_gate(alias, effective_action_identity_passed=True)
    freeze(OUT / 'P1_SMOKE_RESULT.json', dict(gate=smoke_gate, physical_provenance=smoke_proofs))
    assert smoke_gate['passed'], 'P1 native alias smoke did not pass; no remaining P1 submitted'
    verify(admission_sha256)
    atomic(state_path, dict(phase='REMAINING_P1_RUNNING', plan_sha256=sha(OUT / 'PLAN_P1.json')))
    rest = plan['stages']['rest']['phase']; submit_phase(main, rest, plan); wait_phase(main, rest, plan)
    rest_rows, rest_proofs = collect_phase(main, rest)
    banks = copy.deepcopy(smoke_rows)
    for skill, groups in rest_rows.items():
        for cid, rows in groups.items():
            banks.setdefault(skill, {}).setdefault(cid, []).extend(rows)
    aliases = {skill: analysis.alias_diagnostic(banks[skill][skill + '_original__scale1.0'],
        banks[skill][skill + '_original_raw_control'], effective_action_identity_passed=True, expected_n=32)
        for skill in ('open', 'pick')}
    native = {skill: {cid: rows for cid, rows in groups.items() if not cid.endswith('_raw_control')} for skill, groups in banks.items()}
    gate = analysis.pilot_gate(native)
    alias_ok = all(x['passed'] for x in aliases.values())
    if not alias_ok:
        gate = dict(gate, passed=False, status='FAILED_FULL32_IDENTITY_DIAGNOSTIC')
    proof = smoke_proofs + rest_proofs
    actual = dict(controls_confirmed=sum(x['confirmed'] for x in proof), controls_reserved=sum(x['reserved'] for x in proof),
        raw_confirmed=sum(x['raw_confirmed'] for x in proof), raw_reserved=sum(x['raw_reserved'] for x in proof),
        control_cap=P1_CAP, raw_cap=P1_RAW_CAP, new_training=0, new_updates=0)
    assert actual['controls_reserved'] <= P1_CAP and actual['raw_reserved'] <= P1_RAW_CAP
    freeze(OUT / 'P1_NATIVE_ROWS.json', banks)
    freeze(OUT / 'P1_RESULTS.json', dict(gate=gate, alias_diagnostics=aliases, actual_costs=actual, physical_provenance=proof))
    atomic(state_path, dict(phase='P1_COMPLETE', completed_utc=now(), gate_status=gate['status'], allow_P2=bool(gate['passed']),
                          result_sha256=sha(OUT / 'P1_RESULTS.json'), plan_sha256=sha(OUT / 'PLAN_P1.json')))
    if not gate['passed']:
        p = OUT / 'PILOT_NEGATIVE.md'
        with p.open('x') as f:
            f.write('P1 stopped at its frozen gate: ' + gate['status'] + '. No P2/chain/VAL task was submitted.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run'))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--admission-sha256')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    else:
        assert args.execute, 'run requires --execute and root admission'
        try:
            run(args.admission_sha256)
        except BaseException as exc:
            atomic(OUT / 'P1_ERROR.json', dict(utc=now(), error=repr(exc), no_automatic_retry=True,
                all_actual_paid_and_uncertain_costs_preserved=True))
            raise
