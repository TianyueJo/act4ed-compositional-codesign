"""Synthetic metadata/launch-contract tests; no network, simulator or real bank.

The production prepare/run entry points are never invoked against the real root.
Every call which could reach SSH or a physical worker is a recording fake.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import copy
import importlib.util
import json
import shlex
import tempfile
import time
import unittest


HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('wp9_prospective_coordinator_cpu', HERE / 'coordinator.py')
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def choices_fixture():
    names = [f'O{i}/P{j}' for i in range(1, 5) for j in range(1, 5)]
    out = {}
    for seed, count in ((7000, 12), (7001, 11)):
        chosen = names[:count]
        # Include some choices only through the dual objective and preserve abstention.
        out[f'seed{seed}'] = {'E2': [dict(candidate=None if i % 2 else x, dual_candidate=x)
                                      for i, x in enumerate(chosen)]}
    return out


class Sandbox:
    def __init__(self, root):
        self.root = root
        self.out = root / m.REL
        self.old = root / 'outputs/wp9_component_solver_20261207_v1'
        self.here = root / 'work/prospective_fake_source'
        self.remote = '/synthetic_w2/study'
        self.remote_calls, self.commands, self.uploads = [], [], []
        self.choices = choices_fixture()
        put(self.old / 'FROZEN_CHOICES.json', self.choices)
        self.choices_sha = m.sha(self.old / 'FROZEN_CHOICES.json')
        self.mapping = {'local': {str(s): {
            'open': {f'O{i}': f'open_{i}' for i in range(1, 5)},
            'pick': {f'P{i}': f'pick_{i}' for i in range(1, 5)}} for s in (7000, 7001)}}
        put(self.old / 'CANDIDATE_MAPPING.json', self.mapping)
        self.catalogue = {'modules': [], 'combinations': []}
        for module in ('open', 'pick'):
            candidates = []
            for i in range(1, 5):
                cp = root / f'fake_checkpoints/{module}_{i}.pt'
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_bytes(f'not-a-model:{module}:{i}'.encode())
                candidates.append(dict(candidate_id=f'{module}_{i}', config=f'config_{module}_{i}',
                                       checkpoint=str(cp), checkpoint_sha256=m.sha(cp)))
            self.catalogue['modules'].append(dict(module_id=module, candidates=candidates))
        for i in range(1, 5):
            for j in range(1, 5):
                self.catalogue['combinations'].append(dict(combination_id=f'open_{i}|pick_{j}',
                                                         policies=[f'open_{i}', f'pick_{j}']))
        for seed in (7000, 7001):
            put(root / f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json', self.catalogue)
            for name in ('FULL_TRAIN_PREDICTIONS.json', 'TRAIN_CHOICES.json'):
                put(self.old / f'seed{seed}' / name, {'synthetic': True, 'seed': seed})
        # Canary files stand in for old ledgers. Any attempted use is also trapped.
        self.canaries = [root / 'outputs/evaluation_ev6/GLOBAL_RESERVATION.json',
                         root / 'outputs/cost_provenance_registry.json']
        for path in self.canaries:
            put(path, {'old_study_do_not_mutate': True})
        self.before = {p: p.read_bytes() for p in self.canaries}
        runtime = root / 'work/evaluation_ev6_runtime_fake.py'
        runtime.parent.mkdir(parents=True, exist_ok=True)
        runtime.write_text('# synthetic original runtime\n')
        self.runtime_sha = m.sha(runtime)
        put(root / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json',
            dict(evaluation_source=str(root / 'work/fake_frozen_evaluator'), operational_script=str(runtime)))
        self.here.mkdir(parents=True)
        (self.here / 'scoring.py').write_text('# synthetic source only\n')
        put(self.here / 'SCORER_PLAN_DRAFT.json', {'synthetic': True})
        for relative in (m.MAIN_REL, 'work/localquick_20261206_v1/coordinator.py',
                         'work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py',
                         'work/localquick_original_val_report_20261207_v1/analyze.py'):
            p = root / relative
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text('# synthetic pinned dependency\n')
        put(self.out / 'CPU_TEST_RECEIPT.json', {'status': 'PASS', 'synthetic': True})

        def forbidden(*args, **kwargs):
            raise AssertionError('Old budget/registry/worker mutation API must not be called')

        def rebase(value, root, remote=True):
            if isinstance(value, dict):
                return {k: rebase(v, root, remote) for k, v in value.items()}
            if isinstance(value, list):
                return [rebase(v, root, remote) for v in value]
            if isinstance(value, str):
                return value.replace(str(root), self.remote) if remote else value.replace(self.remote, str(root))
            return value

        def build_plan(root, phase, tid, spec_path, original):
            spec = m.read(spec_path)
            assert spec_path == root / f'outputs/pipeline/{phase}/specs/{tid}.json'
            assert spec['num_envs'] == 16 and spec['repeats'] == 1 and spec['horizon'] == 400
            n = len(spec['combinations'])
            return dict(spec=str(spec_path), spec_sha256=m.sha(spec_path), phase=phase, task_id=tid,
                        raw_initialization_lane_step_cap=n * 256 * 3,
                        source_sha256={'relative/source.py': 'synthetic'}, output_dir=spec['output_dir'])

        def remote_python(code, args=(), **kwargs):
            self.remote_calls.append((code, copy.deepcopy(list(args)), kwargs))
            if 'gpu' in code and 'json' in code and len(args) == 2:
                return json.dumps(dict(status='PASS', render_passed=True, gpu_uuid=f'GPU-synthetic-{args[1]}'))
            return ''

        def command(argv, **kwargs):
            self.commands.append((copy.deepcopy(argv), kwargs))
            return 'synthetic systemd unit accepted'

        self.main = SimpleNamespace(REMOTE_ROOT=self.remote, BUNDLE_REL='work/fake_bundle',
            COMPARISON_MODE='randomized_blocked_distribution', SSH=['synthetic-ssh'], rebased=rebase,
            load_file=lambda *args: SimpleNamespace(build_plan=build_plan),
            open_spawn=lambda root, split: root / 'fake_spawns' / (split + '.pt'),
            write_eval=forbidden, reserve_eval_task=forbidden, register_eval_cost=forbidden,
            launch_phase=forbidden, remote_python=remote_python, cmd=command,
            upload_phase=lambda root, phase: self.uploads.append((root, phase)))

        def prepare_panels(root, out, episode_seed_base):
            batches = []
            for b in range(4):
                path = out / f'local_batch_{b}.json'
                put(path, {'synthetic': True, 'batch': b})
                batches.append(dict(batch=b, seed=episode_seed_base + b * 1000,
                                    local_panel_path=str(path), layout=[]))
            panel = dict(batches=batches, synthetic=True)
            put(out / 'PANELS_MANIFEST.json', panel)
            return panel

        self.panel_module = SimpleNamespace(prepare=prepare_panels)

    def patches(self):
        return mock.patch.multiple(m, ROOT=self.root, OUT=self.out, OLD=self.old, HERE=self.here,
                                   CHOICES_SHA=self.choices_sha, MAIN_SHA=self.runtime_sha)

    def prepare(self):
        with self.patches(), mock.patch.object(m, 'dependencies', return_value=self.main), \
                mock.patch.object(m, 'load', return_value=self.panel_module), mock.patch('builtins.print'):
            m.prepare()


class Tests(unittest.TestCase):
    def test_1_frozen_candidate_union_12_11_and_dual_only_inclusion(self):
        c = choices_fixture()
        for seed, n in ((7000, 12), (7001, 11)):
            selected = m.selected(c, seed)
            self.assertEqual(len(selected), n)
            self.assertIn('O1/P1', selected)
            self.assertIn(c[f'seed{seed}']['E2'][1]['dual_candidate'], selected)
        c['seed7000']['E2'] = c['seed7000']['E2'][:-1]
        with self.assertRaises(AssertionError):
            m.selected(c, 7000)

    def test_2_full_eight_policy_library_order_and_checkpoint_pin(self):
        with tempfile.TemporaryDirectory() as t:
            f = Sandbox(Path(t))
            raw, combinations, policies = m.subjects(f.choices, f.mapping, f.catalogue, 7001)
            self.assertEqual(len(combinations), 11)
            self.assertEqual(list(policies), [f'{skill}_{i}' for skill in ('open', 'pick') for i in range(1, 5)])
            self.assertEqual(set(c['combination_id'] for c in combinations), set(raw.values()))
            cp = Path(f.catalogue['modules'][0]['candidates'][0]['checkpoint'])
            cp.write_bytes(b'tampered synthetic checkpoint')
            with self.assertRaises(AssertionError):
                m.subjects(f.choices, f.mapping, f.catalogue, 7001)

    def test_3_actual_metadata_prepare_8_tasks_caps_remote_args_and_old_ledger_untouched(self):
        with tempfile.TemporaryDirectory() as t:
            f = Sandbox(Path(t)); f.prepare()
            inventory = m.read(f.out / 'INVENTORY.json')['tasks']
            reservations = m.read(f.out / 'RESERVATIONS.json')
            self.assertEqual(len(inventory), 8)
            self.assertEqual(sum(x['cap'] for x in inventory), 588800)
            self.assertEqual(sum(x['raw_cap'] for x in inventory), 70656)
            self.assertEqual(reservations['max_auto_worker_attempts'], 1)
            self.assertEqual(reservations['inherited_driver_parent_limit'], 3)
            self.assertEqual({x['seed'] for x in inventory}, {7000, 7001})
            queue = m.read(f.root / f'outputs/pipeline/{m.PHASE}/queue_w2.json')['tasks']
            self.assertEqual(len(queue), 8)
            self.assertEqual(len({x['task_id'] for x in queue}), 8)
            self.assertEqual(m.read(f.root / f'outputs/pipeline/{m.PHASE}/queue_w1.json')['tasks'], [])
            for task, item in zip(queue, inventory):
                self.assertTrue(task['task_id'].startswith('ev6_wp9_prospective_'))
                args = task['argv']
                self.assertEqual(args[args.index('--root') + 1], f.remote)
                self.assertIn(f'/outputs/pipeline/{m.PHASE}/specs/{task["task_id"]}.raw_plan.json', args[args.index('--plan')+1])
                physical = f.root / f'outputs/pipeline/{m.PHASE}/remote_specs/{task["task_id"]}.json'
                rawp = physical.with_name(task['task_id'] + '.raw_plan.json')
                self.assertEqual(m.sha(rawp), args[args.index('--plan-sha256')+1])
                self.assertEqual(m.read(rawp)['spec_sha256'], m.sha(physical))
                spec = m.read(physical)
                self.assertEqual(spec['transition_cap'], item['planned_combinations'] * 16 * 400)
                self.assertEqual((spec['repeats'], spec['horizon'], spec['num_envs'], spec['wall_seconds']), (1,400,16,5400))
                self.assertEqual(len(spec['policies']), 8)
                self.assertTrue(spec['task_plan_fp'].startswith(f.remote + '/outputs/'))
                self.assertEqual(task['timeout_seconds'], 5400)
                self.assertEqual(task['transition_category'], 'final')
            self.assertEqual({p: p.read_bytes() for p in f.canaries}, f.before)
            self.assertEqual(f.commands, [])
            self.assertEqual(f.remote_calls, [])

    def test_4_three_fixed_gpu_launches_match_only_new_queue_and_single_attempt(self):
        with tempfile.TemporaryDirectory() as t:
            f = Sandbox(Path(t)); f.prepare()
            with f.patches():
                m.launch(f.main, {'deadline_epoch': time.time() + 7100})
            self.assertEqual(f.uploads, [(f.root, m.PHASE)])
            self.assertEqual(len(f.commands), 3)
            scripts = [a[1] for code, a, _ in f.remote_calls if 'v=sys.argv[2]' in code]
            self.assertEqual(len(scripts), 3)
            seen = []
            for script in scripts:
                argv = shlex.split(next(line[5:] for line in script.splitlines() if line.startswith('exec ')))
                seen.append(int(argv[argv.index('--gpu-index') + 1]))
                self.assertEqual(argv[argv.index('--max-attempts') + 1], '1')
                self.assertEqual(argv[argv.index('--queue') + 1], f.remote + f'/outputs/pipeline/{m.PHASE}/queue_w2.json')
                self.assertTrue(0 < int(argv[argv.index('--wall-seconds')+1]) <= 7200)
                self.assertEqual(argv[argv.index('--root')+1], f.remote)
            self.assertEqual(seen, [0, 1, 3])
            for command, kwargs in f.commands:
                self.assertEqual(command[0], 'synthetic-ssh')
                self.assertIn('systemd-run --user', command[-1])
                self.assertIn('RuntimeMaxSec=', command[-1])
                self.assertNotIn('systemctl stop', command[-1])
                self.assertNotIn('--gpu-index 2', command[-1])

    def test_5_freeze_rechecks_all_inputs_and_refuses_reprepare(self):
        with tempfile.TemporaryDirectory() as t:
            f = Sandbox(Path(t)); f.prepare()
            with f.patches():
                plan, _ = m.verify()
                self.assertEqual(plan['total_episodes'], 1472)
                source = f.here / 'scoring.py'
                source.write_text('# changed after source freeze\n')
                with self.assertRaises(AssertionError):
                    m.verify()
            with self.assertRaises(AssertionError):
                f.prepare()

    def test_6_partial_terminal_is_error_without_scoring_or_second_launch(self):
        with tempfile.TemporaryDirectory() as t:
            f = Sandbox(Path(t)); f.prepare()
            put(f.out / 'STATE.json', {'phase': 'RUNNING'})
            f.main.snapshot = lambda *args: dict(exists=True, tasks=[dict(task_id='synthetic', state='failed_exhausted')])
            f.main.all_terminal = lambda snap: True
            with f.patches(), mock.patch.object(m, 'dependencies', return_value=f.main), \
                    mock.patch.object(m, 'launch') as launch, mock.patch.object(m, 'collect_and_score') as collect:
                with self.assertRaisesRegex(AssertionError, 'Incomplete tasks'):
                    m.run(True)
                launch.assert_not_called()
                collect.assert_not_called()
            self.assertEqual({p: p.read_bytes() for p in f.canaries}, f.before)


if __name__ == '__main__':
    unittest.main()
