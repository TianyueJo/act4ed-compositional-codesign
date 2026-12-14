"""New, bounded prospective VAL; preserves the frozen WP9 solver and old runs."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE = Path(__file__).resolve().parent
REL = 'outputs/wp9_prospective_val_20261207_v1'
OUT = ROOT / REL
OLD = ROOT / 'outputs/wp9_component_solver_20261207_v1'
PHASE = 'ev6_wp9_prospective_final'
MAIN_REL = 'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
MAIN_SHA = '2349854158e6cf63fed72a72a3bfd087ae8f5ce46a9bb0b8704e0214a053c09c'
CHOICES_SHA = 'a63f435c1e221b83edb58f387011145e35c543241973d5ce8a97ba0a06c7ca28'
CAP = 588800
RAW_CAP = 70656


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for blob in iter(lambda: handle.read(1048576), b''):
            h.update(blob)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def freeze(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    if path.exists():
        if path.read_bytes() != blob:
            raise RuntimeError('Existing frozen file differs: ' + str(path))
    else:
        with path.open('xb') as handle:
            handle.write(blob)


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def copy_original(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    blob = source.read_bytes()
    if destination.exists():
        assert destination.read_bytes() == blob
    else:
        with destination.open('xb') as handle:
            handle.write(blob)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def dependencies():
    assert sha(ROOT / MAIN_REL) == MAIN_SHA
    quick = load('prospective_transport', ROOT / 'work/localquick_20261206_v1/coordinator.py')
    assert sha(quick.__file__) == '9ef20ea34ddbbee93209fca3fefe8eabaaebfcbb40983dc1acbc308ef675e86c'
    quick.install_transport(ROOT)
    main = load('prospective_old_runtime', ROOT / MAIN_REL)
    main.require_adoption(ROOT)
    return main


def selected(choices, seed):
    ids = {'O1/P1'}
    for row in choices[f'seed{seed}']['E2']:
        ids.update(row[key] for key in ('candidate', 'dual_candidate') if row.get(key))
    assert len(ids) == {7000: 12, 7001: 11}[seed]
    return sorted(ids)


def subjects(choices, mapping, catalogue, seed):
    pairs = mapping['local'][str(seed)]
    wanted = selected(choices, seed)
    raw = {name: pairs['open'][name.split('/')[0]] + '|' + pairs['pick'][name.split('/')[1]] for name in wanted}
    combos = {c['combination_id']: c for c in catalogue['combinations']}
    assert set(raw.values()).issubset(combos)
    # Full same-order eight-policy library: changing loading order would be an extra treatment.
    policies = {c['candidate_id']: dict(config=c['config'], checkpoint=c['checkpoint'])
                for module in catalogue['modules'] for c in module['candidates']}
    assert len(policies) == 8
    for module in catalogue['modules']:
        for item in module['candidates']:
            assert sha(item['checkpoint']) == item['checkpoint_sha256'], item['candidate_id']
    return raw, [combos[raw[name]] for name in wanted], policies


def prepare():
    assert not (OUT / 'PLAN.json').exists(), 'Never re-prepare a frozen prospective study'
    main = dependencies()
    assert sha(OLD / 'FROZEN_CHOICES.json') == CHOICES_SHA
    choices, mapping = read(OLD / 'FROZEN_CHOICES.json'), read(OLD / 'CANDIDATE_MAPPING.json')
    panel_module = load('prospective_panels', HERE / 'panels.py')
    panels = panel_module.prepare(ROOT, OUT / 'panels', episode_seed_base=589927000)
    copy_original(OLD / 'FROZEN_CHOICES.json', OUT / 'FROZEN_CHOICES.json')
    copy_original(OLD / 'CANDIDATE_MAPPING.json', OUT / 'CANDIDATE_MAPPING.json')
    freeze(OUT / 'AUTHORIZATION.json', dict(user_request='全部重新测试',
        accepted_scope='All 23 unique E2 frozen choices and controls on shared new64 initializations; no retraining',
        contextual_episode_count=1472, new_control_cap=CAP, raw_lane_tick_cap_separate=RAW_CAP,
        old_budgets_not_borrowed_or_refilled=True,
        recorded_utc=read(OUT / 'AUTHORIZATION.json')['recorded_utc'] if (OUT / 'AUTHORIZATION.json').exists() else now()))
    inventory, tasks, catalogue_maps = [], [], {}
    old_plan = read(ROOT / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json')
    dispatcher = main.load_file('prospective_pinned_dispatcher', ROOT / main.BUNDLE_REL / 'raw_evaluate.py')
    all_inputs = {str(OLD / 'FROZEN_CHOICES.json'): CHOICES_SHA,
                  str(OLD / 'CANDIDATE_MAPPING.json'): sha(OLD / 'CANDIDATE_MAPPING.json')}
    for seed in (7000, 7001):
        cp = ROOT / f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json'
        catalogue = read(cp)
        identity, combinations, policies = subjects(choices, mapping, catalogue, seed)
        catalogue_maps[str(seed)] = identity
        all_inputs[str(cp)] = sha(cp)
        for name in ('FULL_TRAIN_PREDICTIONS.json', 'TRAIN_CHOICES.json'):
            path = OLD / f'seed{seed}' / name
            all_inputs[str(path)] = sha(path)
        freeze(OUT / f'seed{seed}/CATALOGUE.json', catalogue)
        for batch in panels['batches']:
            bi = batch['batch']
            tid = f'ev6_wp9_prospective_s{seed}_b{bi}'
            result = ROOT / f'outputs/pipeline/{PHASE}/results/{tid}'
            spec = dict(mode='chain', env_id='LocalDrawerRetrieval-v0', split='test',
                task_plan_fp=batch['local_panel_path'], spawn_data_fp=str(main.open_spawn(ROOT, 'val')),
                num_envs=16, seed=batch['seed'], policies=policies, combinations=combinations,
                repeats=1, horizon=400, transition_cap=len(combinations) * 16 * 400,
                wall_seconds=5400, output_dir=str(result), initialization_comparison_mode=main.COMPARISON_MODE)
            sp = ROOT / f'outputs/pipeline/{PHASE}/specs/{tid}.json'
            freeze(sp, spec)
            remote_spec = main.rebased(spec, ROOT, True)
            freeze(ROOT / f'outputs/pipeline/{PHASE}/remote_specs/{tid}.json', remote_spec)
            rp = dispatcher.build_plan(ROOT, PHASE, tid, sp, old_plan)
            raw_path = sp.with_name(tid + '.raw_plan.json')
            freeze(raw_path, rp)
            remote_raw = main.rebased(rp, ROOT, True)
            remote_raw['spec_sha256'] = sha(ROOT / f'outputs/pipeline/{PHASE}/remote_specs/{tid}.json')
            remote_raw_path = ROOT / f'outputs/pipeline/{PHASE}/remote_specs/{tid}.raw_plan.json'
            freeze(remote_raw_path, remote_raw)
            remote_root = main.REMOTE_ROOT
            remote_result = main.rebased(str(result), ROOT, True)
            tasks.append(dict(task_id=tid, argv=[remote_root + '/work/venv/bin/python',
                remote_root + '/' + main.BUNDLE_REL + '/raw_evaluate.py', '--execute', '--root', remote_root,
                '--plan', remote_root + f'/outputs/pipeline/{PHASE}/specs/{tid}.raw_plan.json',
                '--plan-sha256', sha(remote_raw_path)], cwd=main.rebased(old_plan['evaluation_source'], ROOT, True),
                log=remote_root + f'/outputs/pipeline/{PHASE}/logs/{tid}.log',
                expected_done=dict(path=remote_result + '/DRIVER_DONE.json', json_conditions=dict(status='completed')),
                transition_category='final', retry_safe=True, timeout_seconds=5400))
            inventory.append(dict(family='local', seed=seed, batch=bi, host='w2', phase=PHASE, task_id=tid,
                relative_result_dir=f'outputs/pipeline/{PHASE}/results/{tid}',
                cap=spec['transition_cap'], raw_cap=rp['raw_initialization_lane_step_cap'],
                planned_combinations=len(combinations), episodes_per_combination=16,
                local_spec_sha256=sha(sp), remote_spec_sha256=remote_raw['spec_sha256'],
                remote_raw_plan_sha256=sha(remote_raw_path)))
    assert sum(i['cap'] for i in inventory) == CAP
    assert sum(i['raw_cap'] for i in inventory) == RAW_CAP
    assert len(inventory) == 8
    # New, user-authorized reservation scope. No mutation of old GLOBAL_RESERVATION/registry.
    freeze(OUT / 'RESERVATIONS.json', dict(protocol='wp9-prospective-new-budget-v1',
        control_cap=CAP, raw_tick_cap=RAW_CAP, new_training=0, tasks=inventory,
        no_old_budget_transfer=True, max_auto_worker_attempts=1,
        inherited_driver_parent_limit=3, inherited_driver_raw_budget_retained=True))
    freeze(OUT / 'COST_PROVENANCE.json', dict(sources=[dict(provenance_id='wp9-prospective/' + i['task_id'],
        canonical_host='wulab2', category='new_prospective_final',
        relative_path=i['relative_result_dir'] + '/costs.json', mirror_is_not_another_run=True) for i in inventory]))
    freeze(OUT / 'IDENTITY_MAP.json', catalogue_maps)
    for host, rows in (('w1', []), ('w2', tasks)):
        freeze(ROOT / f'outputs/pipeline/{PHASE}/queue_{host}.json', dict(tasks=rows))
    freeze(ROOT / f'outputs/pipeline/{PHASE}/INVENTORY.json', dict(tasks=inventory, allocated_cap=CAP))
    freeze(OUT / 'INVENTORY.json', dict(tasks=inventory, allocated_cap=CAP, total_episodes=1472))
    for path in sorted((OUT / 'panels').glob('*.json')):
        all_inputs[str(path)] = sha(path)
    for path in sorted((ROOT / f'outputs/pipeline/{PHASE}').rglob('*.json')):
        all_inputs[str(path)] = sha(path)
    for path in sorted(OUT.rglob('*.json')):
        if path.name not in ('STATE.json', 'PLAN.json', 'PROSPECTIVE_FREEZE.json'):
            all_inputs[str(path)] = sha(path)
    source_pins = {str(p): sha(p) for p in HERE.glob('*') if p.is_file() and p.suffix in ('.py', '.json')}
    for relative in (MAIN_REL, 'work/localquick_20261206_v1/coordinator.py',
                     'work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py',
                     'work/localquick_original_val_report_20261207_v1/analyze.py'):
        source_pins[str(ROOT / relative)] = sha(ROOT / relative)
    assert any(Path(p).name == 'scoring.py' for p in source_pins)
    assert any(Path(p).name == 'SCORER_PLAN_DRAFT.json' for p in source_pins)
    assert read(OUT / 'CPU_TEST_RECEIPT.json')['status'] == 'PASS'
    plan = dict(protocol='wp9-prospective-val-v1', created_utc=now(), deadline_epoch=time.time() + 7200,
        scope='All E2 selected/dual/table/fixed-baseline candidates; E3 scored only where covered',
        fixed_choice_sha256=CHOICES_SHA, selected_counts={'7000': 12, '7001': 11},
        total_episodes=1472, control_cap=CAP, raw_tick_cap_separate=RAW_CAP, new_training=0,
        num_envs=16, horizon=400, repeats=1, batches=4, same_new_panel_both_seeds=True,
        allowed_host='w2', allowed_gpus=[0, 1, 3], exclude_gpu2=True,
        worker_attempts=1, task_wall_seconds=5400, wall_seconds=7200,
        source_sha256=source_pins, input_sha256=all_inputs,
        scorer_plan_sha256=sha(HERE / 'SCORER_PLAN_DRAFT.json'),
        choices_preexist_fresh_panel=True, no_refit_reselection_or_success_rule_change=True,
        known_scene_family_new_initializations=True, OOD_claim=False,
        cross_process_bitwise_pairing=False, paired_design='same scene/init panel and common prospective spawn; independently fresh processes',
        inherited_evaluator_SHA=MAIN_SHA, old_outputs_and_training_unchanged=True)
    freeze(OUT / 'PLAN.json', plan)
    freeze(OUT / 'PROSPECTIVE_FREEZE.json', dict(frozen_utc=now(), PLAN_sha256=sha(OUT / 'PLAN.json'),
        choices_sha256=CHOICES_SHA, panels_manifest_sha256=sha(OUT / 'panels/PANELS_MANIFEST.json'),
        input_sha256=all_inputs, new_outcomes_not_created=True,
        source_sha256=source_pins, physical_result_dirs_absent=all(not (ROOT / i['relative_result_dir']).exists() for i in inventory)))
    assert read(OUT / 'PROSPECTIVE_FREEZE.json')['physical_result_dirs_absent']
    atomic(OUT / 'STATE.json', dict(phase='PREPARED_NOT_LAUNCHED', created_utc=now(), plan_sha256=sha(OUT / 'PLAN.json')))
    print(json.dumps(dict(status='PREPARED_NOT_LAUNCHED', subjects=23, episodes=1472, cap=CAP)))


def verify():
    plan = read(OUT / 'PLAN.json')
    receipt = read(OUT / 'PROSPECTIVE_FREEZE.json')
    assert sha(OUT / 'PLAN.json') == receipt['PLAN_sha256']
    assert sha(OLD / 'FROZEN_CHOICES.json') == CHOICES_SHA == plan['fixed_choice_sha256']
    for path, expected in {**plan['input_sha256'], **plan['source_sha256']}.items():
        assert sha(path) == expected, path
    assert time.time() < plan['deadline_epoch'], 'Prospective deadline expired'
    return plan, receipt


def sync(main):
    code = "import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'new immutable metadata differs';p.write_bytes(v)"
    for path in sorted((OUT / 'panels').glob('*.json')):
        main.remote_python(code, [main.rebased(str(path), ROOT, True), path.read_bytes().hex(), sha(path)])
    main.upload_phase(ROOT, PHASE)
    for path in (OUT / 'PLAN.json', OUT / 'PROSPECTIVE_FREEZE.json', OUT / 'RESERVATIONS.json', OUT / 'AUTHORIZATION.json'):
        main.remote_python(code, [main.rebased(str(path), ROOT, True), path.read_bytes().hex(), sha(path)])


def launch(main, plan):
    sync(main)
    runtime = read(ROOT / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json')
    local = Path(runtime['operational_script'])
    assert sha(local) == MAIN_SHA
    remote_runtime = main.REMOTE_ROOT + '/work/' + local.name
    main.remote_python("import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]", [remote_runtime, MAIN_SHA])
    remaining = int(plan['deadline_epoch'] - time.time())
    assert 0 < remaining <= 7200
    workers = []
    for gpu in (0, 1, 3):
        hroot = main.REMOTE_ROOT
        gate = json.loads(main.remote_python("import json,sys;from pathlib import Path;print((Path(sys.argv[1])/'outputs/gates'/('gpu'+sys.argv[2]+'.json')).read_text())", [hroot, gpu]))
        assert gate['status'] == 'PASS' and gate['render_passed'] is True
        unit = f'crl-mshab-wp9-prospective-w2-g{gpu}'
        argv = [hroot + '/work/venv/bin/python', remote_runtime, '--root', hroot, 'fair-worker',
            '--queue', hroot + f'/outputs/pipeline/{PHASE}/queue_w2.json', '--gpu-index', str(gpu),
            '--production-gate', hroot + '/outputs/gates/production.json',
            '--health-gate', hroot + f'/outputs/gates/gpu{gpu}.json', '--max-attempts', '1', '--wall-seconds', str(remaining)]
        script = '\n'.join(['#!/bin/bash', 'set -euo pipefail',
            'source ' + shlex.quote(hroot + '/work/activate_environment.sh'),
            'export PYTHONPATH=' + shlex.quote(hroot + '/work/source_v1'),
            'cd ' + shlex.quote(hroot + '/work/source_v1'), 'exec ' + shlex.join(argv)]) + '\n'
        script_path = hroot + f'/work/wp9_prospective_w2_g{gpu}.sh'
        main.remote_python("import sys;from pathlib import Path;p=Path(sys.argv[1]);v=sys.argv[2];assert not p.exists() or p.read_text()==v;p.write_text(v)", [script_path, script])
        output = main.cmd(main.SSH + ['systemd-run --user --unit=' + shlex.quote(unit) +
            f' --collect --property=RuntimeMaxSec={remaining} --property=MemoryMax=64G --property=MemorySwapMax=0 --property=KillMode=control-group --property=TimeoutStopSec=90 bash ' + shlex.quote(script_path)])
        workers.append(dict(host='w2', gpu=gpu, unit=unit, uuid=gate['gpu_uuid'], launch_output=output))
    freeze(OUT / 'ACTUAL_WORKER_LAUNCH.json', dict(created_utc=now(), workers=workers,
        unchanged_UUID_locks_and_health_checks=True, no_other_service_interrupted=True))


def collect_and_score(main, plan):
    import numpy as np
    scorer = load('prospective_fixed_scorer', HERE / 'scoring.py')
    quick = load('prospective_frozen_closure_reader', ROOT / 'work/localquick_20261206_v1/coordinator.py')
    identity = read(OUT / 'IDENTITY_MAP.json')
    panels = read(OUT / 'panels/PANELS_MANIFEST.json')
    inventory = read(OUT / 'INVENTORY.json')['tasks']
    total_controls, total_reserved, raw_confirmed, raw_reserved = 0, 0, 0, 0
    for item in inventory:
        main.gather_one(ROOT, item)
    for seed in (7000, 7001):
        own = OUT / f'seed{seed}'
        items = sorted((x for x in inventory if x['seed'] == seed), key=lambda x: x['batch'])
        main.merge_csv([ROOT / i['relative_result_dir'] / 'episodes.csv' for i in items], own / 'episodes.csv')
        main.merge_csv([ROOT / i['relative_result_dir'] / 'stages.csv' for i in items], own / 'stages.csv')
        compose, _ = main.imports(ROOT)
        groups, audit = compose.load_episodes(own / 'episodes.csv', 'test')
        assert set(groups) == set(identity[str(seed)].values())
        assert {len(es) for es in groups.values()} == {64}
        accounting = main.numeric_stage_audit(own / 'stages.csv', 'test', groups)
        assert not accounting['mismatches'] and not accounting['missing']
        anon = sorted(identity[str(seed)])
        layout = []
        for panel in panels['batches']:
            for lane in panel['layout']:
                layout.append(dict(scene=lane['scene'], initial=lane.get('init', lane.get('init_config_name')),
                                   block=panel['batch'], lane=lane['lane']))
        arr = np.empty((len(anon), 64, 3), dtype=float)
        provenance = []
        for item in items:
            directory = ROOT / item['relative_result_dir']
            batch_groups, closure = quick.validate_calibration(ROOT, item, main, split='test')
            done, costs, raw = read(directory / 'DRIVER_DONE.json'), closure['actual_costs'], closure['actual_raw']
            assert done['status'] == 'completed'
            assert done['plan_sha256'] == item['remote_raw_plan_sha256']
            assert done['spec_sha256'] == item['remote_spec_sha256']
            assert sha(directory / 'costs.json') == done['costs_sha256']
            assert sha(directory / 'raw_initialization_costs.json') == done['raw_sha256']
            assert done['all_planned_cases'] == item['planned_combinations']
            assert costs['physical_transitions_reserved'] <= item['cap']
            assert raw['raw_physics_lane_steps_reserved'] <= item['raw_cap']
            total_controls += costs['physical_transitions_confirmed']
            total_reserved += costs['physical_transitions_reserved']
            raw_confirmed += raw['raw_physics_lane_steps_confirmed']
            raw_reserved += raw['raw_physics_lane_steps_reserved']
            provenance.append(dict(task_id=item['task_id'], done_sha256=sha(directory / 'DRIVER_DONE.json'),
                costs_sha256=done['costs_sha256'], raw_sha256=done['raw_sha256'], canonical_host='wulab2',
                closure=closure))
            panel = next(p for p in panels['batches'] if p['batch'] == item['batch'])
            actual_metadata = {}
            for case in closure['integrity']['cases']:
                success = read(ROOT / case['success_relative_path'])
                remote_lanes = Path(success['lane_scenarios_path'])
                lanes_path = ROOT / remote_lanes.relative_to(main.REMOTE_ROOT)
                lanes = read(lanes_path)
                assert len(lanes) == 16
                lane_map = {int(l['lane']): l for l in lanes}
                assert set(lane_map) == set(range(16))
                for expected in panel['layout']:
                    actual = lane_map[expected['lane']]
                    assert actual['build_config_name'] == expected['scene']
                    assert actual['init_config_name'] == expected['init_config_name']
                    assert actual['build_index'] == expected['build_index']
                    assert actual['task_plan_index'] == expected['task_plan_index']
                actual_metadata[case['cid']] = lane_map
            for ci, name in enumerate(anon):
                eps = batch_groups[identity[str(seed)][name]]
                by_lane = {int(e.episode_id.split(':')[1]): e for e in eps}
                assert set(by_lane) == set(range(16))
                for lane, episode in by_lane.items():
                    effective_seed, parsed_lane, build, repeat = map(int, episode.episode_id.split(':'))
                    assert (effective_seed, parsed_lane, repeat) == (panel['seed'], lane, 0)
                    assert build == actual_metadata[identity[str(seed)][name]][lane]['build_index']
                    arr[ci, item['batch'] * 16 + lane] = [episode.success, episode.duration, episode.contact]
        # Physical closure is validated before handing pure arrays to the frozen scorer.
        result = scorer.score_bundle(seed, arr, layout, anon, read(OUT / 'FROZEN_CHOICES.json'), B=2000, rng_seed=91092700,
                                     forecasts=read(OLD / f'seed{seed}/FULL_TRAIN_PREDICTIONS.json'))
        result.update(physical_audit=audit, actual_stage_accounting=accounting, physical_provenance=provenance,
                      prospective_freeze_sha256=sha(OUT / 'PROSPECTIVE_FREEZE.json'))
        freeze(own / 'RESULTS.json', result)
        freeze(own / 'OBSERVED_ARRAY.json', dict(cids=anon, layout=layout, array=arr.tolist()))
    assert total_reserved <= CAP and raw_reserved <= RAW_CAP
    freeze(OUT / 'ACTUAL_COSTS.json', dict(new_control_confirmed=total_controls, new_control_reserved=total_reserved,
        control_cap=CAP, raw_lane_ticks_confirmed=raw_confirmed, raw_lane_ticks_reserved=raw_reserved,
        raw_lane_tick_cap=RAW_CAP, new_training=0, new_updates=0, mirrored_data_counted_once=True))


def run(execute):
    assert execute
    plan, receipt = verify()
    main = dependencies()
    state = read(OUT / 'STATE.json')
    if state['phase'] == 'PREPARED_NOT_LAUNCHED':
        launch(main, plan)
        state.update(phase='RUNNING', launched_utc=now())
        atomic(OUT / 'STATE.json', state)
    while time.time() < plan['deadline_epoch']:
        snap = main.snapshot(ROOT, 'w2', f'outputs/pipeline/{PHASE}/queue_w2.json')
        state.update(last_poll_utc=now(), actual_snapshot=snap)
        atomic(OUT / 'STATE.json', state)
        if main.all_terminal(snap):
            assert all(item['state'] == 'completed' for item in snap['tasks']), 'Incomplete tasks are not zero-success or complete evidence'
            verify()
            collect_and_score(main, plan)
            state.update(phase='COMPLETE_SCORED', completed_utc=now())
            atomic(OUT / 'STATE.json', state)
            reporter = load('prospective_result_renderer', HERE / 'report_outputs.py')
            reporter.render(ROOT)
            # STATE is already pinned by REPORT_MANIFEST; preserve its exact bytes.
            atomic(OUT / 'REPORT_STATUS.json', dict(phase='COMPLETE_WITH_REPORTS', completed_utc=now(),
                report_manifest_sha256=sha(OUT / 'REPORT_MANIFEST.json'),
                scored_state_sha256=sha(OUT / 'STATE.json')))
            return
        time.sleep(30)
    state.update(phase='DEADLINE_PARTIAL', completed_utc=now())
    atomic(OUT / 'STATE.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    else:
        try:
            run(args.execute)
        except Exception as error:
            atomic(OUT / 'COORDINATOR_ERROR.json', dict(utc=now(), error=repr(error), no_automatic_retry=True))
            raise
