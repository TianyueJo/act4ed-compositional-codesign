"""WP10A metadata audit only: no performance CSV, fitting, policy or simulator.

Validates actual completed TRAIN lane/spawn metadata and inventories previous
physical combination identities. It never reads episode/stage/handoff outcomes.
"""
from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import re

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
REMOTE = Path('/data/tianyue/category_theory/mshab_research_20261206')
PLAN_SHA = 'e45cb82545a09d66c864d960de9e11b78e0a4acc95d4fd1d50332b8c05ff1dd0'
PINS = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    path = Path(path)
    PINS[str(path)] = sha(path)
    return json.loads(path.read_text())


def local(path, root=ROOT):
    p = Path(path)
    if p.is_relative_to(REMOTE):
        p = root / p.relative_to(REMOTE)
    assert p.is_relative_to(root), 'Outside study metadata'
    return p


def check_hash(path, expected):
    actual = sha(path)
    assert actual == expected, str(path)
    PINS[str(path)] = actual


def parent(seed, stage, root=ROOT):
    phase = root / f'outputs/pipeline/ev6_localquick_s{seed}_{stage}_calibration'
    tid = f'ev6_cal_localquick_s{seed}_{stage}'
    result = phase / 'results' / tid
    done = read(result / 'DRIVER_DONE.json')
    assert done['status'] == 'completed'
    matched = []
    for folder in ('specs', 'remote_specs'):
        p = phase / folder / (tid + '.raw_plan.json')
        if p.exists() and sha(p) == done['plan_sha256']:
            matched.append(p)
    assert len(matched) == 1
    rp = read(matched[0]); sp = matched[0].with_name(tid + '.json')
    check_hash(sp, rp['spec_sha256']); spec = read(sp)
    assert spec['split'] == 'calibration' and spec['env_id'] == 'LocalDrawerRetrieval-v0'
    assert spec['seed'] == (88000 if stage == 'screen' else 88001)
    assert spec['repeats'] == (1 if stage == 'screen' else 3)
    assert spec['num_envs'] == 16 and spec['horizon'] == 400
    assert done['all_planned_cases'] == len(spec['combinations']) * spec['repeats']
    for name, field in (('costs.json', 'costs_sha256'), ('raw_initialization_costs.json', 'raw_sha256')):
        check_hash(result / name, done[field])
        assert read(result / name)['status'] == 'completed'
    panel_path = local(spec['task_plan_fp'], root); panel = read(panel_path)
    assert len(panel['plans']) == 16
    contexts = [(p['build_config_name'], p['init_config_name']) for p in panel['plans']]
    assert len(set(contexts)) == 16 and all(i.startswith('train/') for _, i in contexts)
    raw_spawn = rp['prospective_spawn']
    assert raw_spawn['bank_sha256'] == rp['source_sha256'][str(local(spec['spawn_data_fp'], root).relative_to(root))]
    uid = [p['subtasks'][0]['uid'] for p in panel['plans']]
    assert uid == raw_spawn['uids']
    cases = []; normalized_lanes = None
    for s in done['merged']['sources']:
        cp = local(s['commit_path'], root)
        # Hash bytes only; this audit never parses the physical outcome commit.
        check_hash(cp, s['commit_sha256'])
        directory = cp.parents[2]
        success = read(directory / 'SUCCESS.json')
        assert success['status'] == 'completed' and success['cid'] == s['cid']
        assert success['original_repeat'] == s['original_repeat']
        lanes_path = local(success['lane_scenarios_path'], root)
        check_hash(lanes_path, success['lane_scenarios_sha256'])
        lanes = sorted(read(lanes_path), key=lambda x: x['lane'])
        assert [x['lane'] for x in lanes] == list(range(16))
        assert [(x['build_config_name'], x['init_config_name']) for x in lanes] == contexts
        if normalized_lanes is None:
            normalized_lanes = lanes
        assert normalized_lanes == lanes
        child_path = directory / 'spec.json'
        check_hash(child_path, success['child_spec_sha256']); child = read(child_path)
        assert child['fresh_process_case']['original_repeat'] == s['original_repeat']
        assert child['fresh_process_case']['spawn_selection_idxs'] == raw_spawn['by_repeat'][str(s['original_repeat'])]
        cases.append(dict(cid=s['cid'], original_repeat=s['original_repeat'],
                          effective_seed=spec['seed'] + s['original_repeat'], source=str(directory / 'SUCCESS.json')))
    return dict(seed=seed, stage=stage, actual_physical_root=rp['root'], panel_path=str(panel_path),
                panel_sha256=sha(panel_path), contexts=contexts, actual_lane_scenarios=normalized_lanes,
                base_seed=spec['seed'], repeats=spec['repeats'],
                effective_seeds=list(range(spec['seed'], spec['seed'] + spec['repeats'])),
                official_spawn_bank_sha256=raw_spawn['bank_sha256'], spawn_uids=uid,
                spawn_draws=raw_spawn['by_repeat'], case_count=len(cases),
                combinations=len(spec['combinations']), cases=cases)


def choices(combination):
    c = combination.get('choices', {})
    if isinstance(c, dict) and 'open' in c and 'pick' in c:
        return c['open'], c['pick']
    cid = combination['combination_id'].split('|')
    return tuple(cid) if len(cid) == 2 else None


def seed_of(candidate):
    found = re.search(r'_s(7000|7001)$', candidate)
    return int(found.group(1)) if found else None


def audit(root=ROOT):
    root = Path(root).resolve()
    plan_path = root / 'outputs/wp10a_pooled_catalogue_20261207_v1/PLAN.json'
    check_hash(plan_path, PLAN_SHA)
    read(plan_path)
    banks = {(s, k): parent(s, k, root) for s in (7000, 7001) for k in ('screen', 'refine')}
    for kind in ('screen', 'refine'):
        a, b = banks[7000, kind], banks[7001, kind]
        for key in ('panel_sha256', 'contexts', 'actual_lane_scenarios', 'base_seed', 'repeats',
                    'official_spawn_bank_sha256', 'spawn_uids', 'spawn_draws'):
            assert a[key] == b[key], 'Cross-seed metadata differs: ' + kind + '/' + key
    for seed in (7000, 7001):
        a, b = banks[seed, 'screen'], banks[seed, 'refine']
        assert a['contexts'] == b['contexts'] and not set(a['effective_seeds']) & set(b['effective_seeds'])
    candidates = {skill: [f'{skill}_original'] + [f'{skill}_{mode}_s{s}' for s in (7000, 7001)
                   for mode in ('control', 'fast', 'gentle')] for skill in ('open', 'pick')}
    cat = {}
    for seed in (7000, 7001):
        path = root / f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json'
        cat[seed] = read(path)
    original_identity = {}
    for skill in ('open', 'pick'):
        rows = [next(c for m in cat[s]['modules'] if m['module_id'] == skill
                     for c in m['candidates'] if c['candidate_id'] == skill + '_original') for s in (7000, 7001)]
        assert all(rows[0][k] == rows[1][k] for k in ('config', 'checkpoint', 'checkpoint_sha256'))
        original_identity[skill] = {k: rows[0][k] for k in ('config', 'checkpoint', 'checkpoint_sha256')}
    expected = {(a, b) for a in candidates['open'] for b in candidates['pick']}
    observed = {(s['cid'].split('|')[0], s['cid'].split('|')[1]) for bank in banks.values() for s in bank['cases']}
    assert observed <= expected and len(observed) == 31
    unseen = expected - observed
    assert len(unseen) == 18 and all(seed_of(a) and seed_of(b) and seed_of(a) != seed_of(b) for a, b in unseen)
    # Inventory every historical chain spec with physical evidence, including
    # canceled/partial full-factorial studies and both WP9 VAL namespaces.
    actual_records = []; mixed = []; historical_covered = set()
    for sp in sorted((root / 'outputs/pipeline').glob('*/specs/*.json')):
        if sp.name.endswith('.raw_plan.json'):
            continue
        spec = read(sp)
        if spec.get('mode') != 'chain':
            continue
        result = local(spec['output_dir'], root)
        done_path = result / 'DRIVER_DONE.json'
        registered = {}
        if done_path.exists():
            done = read(done_path)
            registered.update((s['cid'], 'completed-parent') for s in done.get('merged', {}).get('sources', []))
        for p in result.glob('fresh_cases/*/attempt_*/SUCCESS.json'):
            success = read(p)
            registered[success['cid']] = 'actual-completed-case'
        for p in result.glob('fresh_cases/*/attempt_*/evaluation/costs.json'):
            c = read(p)
            if c.get('physical_transitions_confirmed', 0) > 0:
                for cid in c.get('finished_combinations', []):
                    registered[cid] = 'actual-paid-case'
        for c in spec.get('combinations', []):
            pair = choices(c)
            if pair is None or pair not in expected or c['combination_id'] not in registered:
                continue
            historical_covered.add(pair)
            entry = dict(spec=str(sp), cid=c['combination_id'], pair=pair,
                         evidence=registered[c['combination_id']])
            actual_records.append(entry)
            if seed_of(pair[0]) and seed_of(pair[1]) and seed_of(pair[0]) != seed_of(pair[1]):
                mixed.append(entry)
    assert not mixed and historical_covered == observed, 'Unexpected previously measured cross-seed combination'
    return dict(protocol='wp10a-read-only-metadata-preflight-v1', status='PASS_METADATA_ONLY',
        audited_utc=dt.datetime.now(dt.timezone.utc).isoformat(), plan_sha256=PLAN_SHA,
        same_TRAIN_configuration_panel_across_seeds=True, exact_context_pairs=banks[7000, 'screen']['contexts'],
        same_actual_lane_scenarios_across_all_cases=True,
        same_official_spawn_draw_metadata_across_seeds=True, bitwise_trajectory_equivalence_claim=False,
        refinement=dict(seed7000_combinations=5, seed7001_combinations=6, screen_episodes_per_pair=16,
            added_refine_episodes_per_selected_pair=48, total_selected_pair_episodes=64,
            unique_configuration_count=16, effective_seeds=[88000, 88001, 88002, 88003],
            duplicated_stored_screen_16_in_N64_must_not_be_added_twice=True),
        original_identity=original_identity, original_samples=dict(native_per_skill=128,
            original_pair_chain_screen=32, original_pair_chain_refine_additional=96,
            original_pair_chain_total=128, independent_128_initializations_claim=False,
            require_source_seed_and_phase_in_sample_identity=True),
        coverage=dict(total=49, measured=31, unmeasured=18,
            measured_pairs=sorted(observed), unmeasured_crossseed_pairs=sorted(unseen),
            historical_chain_record_count=len(actual_records), mixed_seed_actual_records=mixed,
            includes_old_partial_full_and_all_WP9_chain_metadata=True),
        banks=list(banks.values()), historical_chain_identity_sources=actual_records,
        reused_adapter=dict(screen_native='WP9 data_adapter.load_train / frozen TRAIN caches',
            refine_actual='WP2.actual_plan + quick.validate_calibration then quick.records_from_commit',
            records_params='effective_seed=actual_spec.seed+source.original_repeat; expected_split=calibration',
            episode_id_last_field='task_plan_index, not original_repeat',
            use_only_extra48='WP9 refinement_n64 already includes screen16; it has joint outcomes but no handoff kernel rows'),
        required_smoke_amendment='Frozen evaluator requires16 lanes: chosen mixed pair first16 batch, counted within planned64; no literal1-lane shortcut',
        new_environment_interactions=0, new_policy_inference=0, new_optimizer_updates=0,
        performance_CSVs_read=False, outcomes_fitted_or_queried=False, VAL_outcomes_read=False,
        source_sha256=sha(Path(__file__)), input_sha256=PINS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = audit()
    if args.output:
        assert args.output.resolve().parent == (ROOT / 'outputs/remote_audits').resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False); f.write('\n')
        print(json.dumps({'status': report['status'], 'output': str(args.output), 'sha256': sha(args.output)}))
    else:
        print(json.dumps(report, indent=2, allow_nan=False))
