"""Synthetic CPU contracts for the new P1 metadata and narrow evaluator delta.

No production prepare/run, SSH, policy inference or simulator is invoked.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import ast
import copy
import importlib.util
import json
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
spec = importlib.util.spec_from_file_location('wp10_pilot_integration_cpu', HERE / 'pilot_coordinator.py')
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n')


class FakeStudy:
    def __init__(self, root):
        self.root = root; self.out = root / p.REL; self.here = root / 'work/wp10_speed_dial_20261207_v1'
        self.remote = '/synthetic_w2/wp10'; self.commands = []; self.remote_calls = []
        self.here.mkdir(parents=True)
        for name in ('pilot_coordinator.py','run.py','case_helpers.py','action_dial.py','phase_analysis.py',
                     'test_action_dial_cpu.py','test_phase_analysis_cpu.py','test_pilot_integration_cpu.py'):
            (self.here / name).write_text('# synthetic immutable code\n')
        ev = self.here / 'evaluation_source/codesign_hab/evaluate.py'
        ev.parent.mkdir(parents=True); ev.write_text('# synthetic evaluator\n')
        for kind in ('native_open','native_pick','native_place','native_close','local','full'):
            put(self.here / 'templates' / (kind + '.json'), {'synthetic': True})
        mainp = root / p.MAIN_REL; mainp.parent.mkdir(parents=True); mainp.write_text('# synthetic original runtime\n')
        trans = root / p.TRANSPORT_REL; trans.parent.mkdir(parents=True); trans.write_text('# synthetic transport\n')
        self.main_sha = p.sha(mainp); self.transport_sha = p.sha(trans)
        self.canaries = [root / 'outputs/evaluation_ev6/GLOBAL_RESERVATION.json', root / 'outputs/cost_provenance_registry.json']
        for f in self.canaries:put(f, {'old': 'must remain unchanged'})
        self.before = {f:f.read_bytes() for f in self.canaries}
        put(root / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json', dict(
            evaluation_source=str(root / 'work/old_evaluation_source'),
            operational_script=str(mainp), operational_sha256=self.main_sha))
        for skill in ('open','pick'):
            template = root / f'outputs/pipeline/ev6_aux_standalone_{skill}_s7000_calibration/specs/ev6_aux_standalone_{skill}_s7000.json'
            panel = root / f'fake_assets/{skill}_train16.json'; spawn = root / f'fake_assets/{skill}.pt'
            put(panel, {'synthetic': True}); spawn.write_bytes(b'not-a-torch-model')
            put(template, dict(env_id=skill.title()+'SubtaskTrain-v0',task_plan_fp=str(panel),spawn_data_fp=str(spawn),
                policies={skill+'_original':dict(config='/unchanged/config.yml',checkpoint='/unchanged/Original.pt')}))
        def forbidden(*args,**kwargs):raise AssertionError('Old budget/write_eval/registry API called')
        def rebase(v,root,remote=True):
            if isinstance(v,dict):return {k:rebase(x,root,remote)for k,x in v.items()}
            if isinstance(v,list):return [rebase(x,root,remote)for x in v]
            if isinstance(v,str):return v.replace(str(root),self.remote)if remote else v.replace(self.remote,str(root))
            return v
        def build(root,phase,tid,path,main_plan):
            sp=p.read(path)
            assert main_plan['evaluation_source']==str(self.here/'evaluation_source')
            assert path==root/f'outputs/pipeline/{phase}/specs/{tid}.json'
            return dict(root=str(root),phase=phase,task_id=tid,spec=str(path),spec_sha256=p.sha(path),
                raw_initialization_lane_step_cap=len(sp['combinations'])*sp['repeats']*768,
                source_sha256={'relative/source.py':'synthetic'},env_step_transition_cap=sp['transition_cap'])
        def remote(code,args=(),**kwargs):
            self.remote_calls.append((code,copy.deepcopy(list(args))))
            if 'outputs/gates' in code:return json.dumps(dict(status='PASS',render_passed=True,gpu_uuid='GPU-fake-'+str(args[-1])))
            if 'existing_new_outputs' in code:return json.dumps(dict(existing_new_outputs=[]))
            return ''
        self.main=SimpleNamespace(REMOTE_ROOT=self.remote,SSH=['synthetic-ssh'],rebased=rebase,
            remote_python=remote,cmd=lambda argv:self.commands.append(copy.deepcopy(argv)),
            upload_phase=lambda *args:None,write_eval=forbidden,register_eval_cost=forbidden,reserve_eval_task=forbidden)
        self.driver=SimpleNamespace(build_plan=build,DEADLINE='2026-12-13T09:34:27.239513+00:00')

    def patched(self):
        return mock.patch.multiple(p,ROOT=self.root,OUT=self.out,HERE=self.here,MAIN_SHA=self.main_sha,TRANSPORT_SHA=self.transport_sha)

    def prepare(self):
        with self.patched(),mock.patch.object(p,'dependencies',return_value=(self.main,self.driver)),mock.patch('builtins.print'):
            p.prepare()


class IntegrationTests(unittest.TestCase):
    def test01_fixed_six_ids_share_original_and_exact_native_limits(self):
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t))
            with f.patched():
                for skill,seed in [('open',88300),('pick',89300)]:
                    s=p.native_spec(skill,1)
                    self.assertEqual(len(s['policies']),6);self.assertEqual(len(s['combinations']),6)
                    self.assertEqual((s['num_envs'],s['horizon'],s['repeats'],s['seed']),(16,200,1,seed+1))
                    self.assertEqual(s['transition_cap'],19200)
                    self.assertEqual({(v['config'],v['checkpoint'])for v in s['policies'].values()}, {('/unchanged/config.yml','/unchanged/Original.pt')})
                    self.assertIsNone(s['policies'][skill+'_original_raw_control']['action_dial'])
                    self.assertEqual(s['policies'][skill+'_original__scale1.0']['action_dial'],{'kind':'scale','value':1.0})

    def test02_actual_fake_metadata_prepare_384_caps_6_tasks_and_disjoint_smoke(self):
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t));f.prepare();plan=p.read(f.out/'PLAN_P1.json')
            items=[x for s in plan['stages'].values()for x in s['items']]
            self.assertEqual((len(items),sum(x['episodes']for x in items),sum(x['cap']for x in items),sum(x['raw_cap']for x in items)),(6,384,76800,18432))
            smoke=plan['stages']['smoke']['items'];self.assertEqual(sum(x['episodes']for x in smoke),64)
            all_samples=set()
            for item in items:
                base=f.root/f'outputs/pipeline/{item["phase"]}'
                sp=p.read(base/'specs'/(item['task_id']+'.json'))
                rsp=base/'remote_specs'/(item['task_id']+'.json')
                rp=base/'remote_specs'/(item['task_id']+'.raw_plan.json')
                self.assertEqual(p.read(rp)['spec_sha256'],p.sha(rsp))
                self.assertEqual(item['remote_raw_plan_sha256'],p.sha(rp))
                self.assertEqual(len(sp['policies']),6)
                for c in sp['combinations']:
                    key=(item['skill'],item['batch'],c['candidate_id'])
                    self.assertNotIn(key,all_samples);all_samples.add(key)
                q=p.read(base/'queue_w2.json')['tasks']
                task=next(x for x in q if x['task_id']==item['task_id'])
                self.assertTrue(task['argv'][1].endswith('/wp10_speed_dial_20261207_v1/run.py'))
                self.assertEqual(task['argv'][task['argv'].index('--plan-sha256')+1],p.sha(rp))
                self.assertEqual(task['transition_category'],'calibration')
            self.assertEqual(len(all_samples),24)
            self.assertEqual({x:x.read_bytes()for x in f.canaries},f.before)
            self.assertEqual(f.commands,[])
            self.assertEqual(len(f.remote_calls),1)
            self.assertIn('existing_new_outputs',f.remote_calls[0][0])

    def test03_new_reservation_no_refill_and_original_ledger_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t));f.prepare()
            with f.patched():
                with self.assertRaises(AssertionError):
                    p.register_phase('ev6_wp10_p1_overflow','P1',[],[dict(cap=16,raw_cap=16)])
            self.assertEqual(sum(x['control_cap']for x in p.read(f.out/'RESERVATIONS.json')['phases'].values()),76800)
            self.assertEqual({x:x.read_bytes()for x in f.canaries},f.before)

    def test04_source_tamper_missing_root_admission_and_no_actual_run(self):
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t));f.prepare()
            with f.patched():
                p.verify()
                with self.assertRaises(FileNotFoundError):p.verify('a'*64)
                (f.here/'action_dial.py').write_text('# changed source\n')
                with self.assertRaises(AssertionError):p.verify()
                with self.assertRaises(AssertionError):p.run(None)
            self.assertEqual(f.commands,[])

    def test05_three_fixed_worker_argv_and_upload_new_source(self):
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t));f.prepare();plan=p.read(f.out/'PLAN_P1.json')
            phase=plan['stages']['smoke']['phase']
            with f.patched():p.submit_phase(f.main,phase,plan)
            self.assertEqual(len(f.commands),3)
            self.assertTrue(all('systemd-run --user' in x[-1]for x in f.commands))
            wrappers=[args[1]for code,args in f.remote_calls if 's=sys.argv[2]'in code]
            self.assertEqual(len(wrappers),3)
            for gpu,body in zip((0,1,3),wrappers):
                self.assertIn('--gpu-index '+str(gpu),body);self.assertIn('--max-attempts 1',body)
                self.assertIn('/'+phase+'/queue_w2.json',body)
                self.assertNotIn('gpu-index 2',body)
            uploads=[args[0]for code,args in f.remote_calls if 'bytes.fromhex'in code]
            self.assertTrue(any(x.endswith('/wp10_speed_dial_20261207_v1/run.py')for x in uploads))
            self.assertTrue(any(x.endswith('/codesign_hab/evaluate.py')for x in uploads))
            self.assertEqual({x:x.read_bytes()for x in f.canaries},f.before)

    def test06_original_driver_delta_exactly_two_constants(self):
        old=(ROOT/'work/evaluation_statistical_driver_candidate_20261206_v1/run.py').read_text()
        new=(HERE/'run.py').read_text()
        expected=old.replace('work/evaluation_statistical_case_candidate_20261206_v1/evaluation_source',
                             'work/wp10_speed_dial_20261207_v1/evaluation_source').replace(
            'fb3596c9576f068f8827d7588976f753f91ea1bd35b71d24213959e69e307cbf',
            p.sha(HERE/'evaluation_source/codesign_hab/evaluate.py'))
        self.assertEqual(new,expected)
        self.assertEqual(p.sha(HERE/'case_helpers.py'),'812261ebc35f3bfa44eb33c439a4a8b511dd0d61c3f9132b854d753b078f966b')
        self.assertEqual((HERE/'action_dial.py').read_bytes(),(HERE/'evaluation_source/codesign_hab/wp10_action_dial.py').read_bytes())

    def test07_actual_evaluator_step_reset_and_loader_AST_unchanged_dial_before_reserve(self):
        original=ast.parse((ROOT/'work/evaluation_statistical_case_candidate_20261206_v1/evaluation_source/codesign_hab/evaluate.py').read_text())
        revised=ast.parse((HERE/'evaluation_source/codesign_hab/evaluate.py').read_text())
        def named(tree,name):return next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name)
        self.assertEqual(ast.dump(named(original,'load_policy')),ast.dump(named(revised,'load_policy')))
        def calls(tree,method):
            return [ast.dump(n)for n in ast.walk(tree)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)
                    and isinstance(n.func.value,ast.Name)and n.func.value.id=='env'and n.func.attr==method]
        for method in ('step','reset'):self.assertEqual(calls(original,method),calls(revised,method))
        src=(HERE/'evaluation_source/codesign_hab/evaluate.py').read_text()
        self.assertLess(src.index('action = dial.transform'),src.index('costs["physical_transitions_reserved"] += n'))
        self.assertEqual(src.count('action = dial.transform'),1)
        transform=next(n for n in ast.walk(revised)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='transform')
        self.assertEqual({x.arg:ast.unparse(x.value)for x in transform.keywords},{'stage_ids':'pointer','active_mask':'active'})
        self.assertIn('native_terminal_diagnostics=diagnostics',src)

    def test08_actual_native_checker_AST_cpu_flags_and_missing_telemetry_refusal(self):
        import torch
        tree=ast.parse((HERE/'evaluation_source/codesign_hab/evaluate.py').read_text())
        step=next(n for n in ast.walk(tree)if isinstance(n,ast.For)and isinstance(n.target,ast.Name)and n.target.id=='step')
        start=next(i for i,n in enumerate(step.body)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='stage_left'for t in n.targets))
        end=next(i for i,n in enumerate(step.body)if isinstance(n,ast.AugAssign)and isinstance(n.target,ast.Name)and n.target.id=='succeeded')
        segment=ast.Module(body=step.body[start:end],type_ignores=[]);ast.fix_missing_locations(segment)
        def namespace():
            done=torch.zeros(4,dtype=torch.bool);success=torch.tensor([True,False,False,False]);fail=torch.tensor([False,True,True,True])
            return dict(torch=torch,n=4,done=done,success=success,fail=fail,term=fail,trunc=done,newly_done=success|fail,
                info={'subtasks_steps_left':torch.tensor([0,0,20,20]),'cumulative_force_within_limit':torch.tensor([True,True,False,True])},
                native_timeout=done.clone(),contact_failure=done.clone(),terminal_truncation=done.clone(),
                other_native_failure=done.clone(),terminal_details={})
        ns=namespace();exec(compile(segment,'actual_wp10_checker_segment','exec'),ns)
        self.assertEqual(ns['native_timeout'].tolist(),[False,True,False,False])
        self.assertEqual(ns['contact_failure'].tolist(),[False,False,True,False])
        self.assertEqual(ns['other_native_failure'].tolist(),[False,False,False,True])
        ns=namespace();del ns['info']['subtasks_steps_left']
        with self.assertRaisesRegex(RuntimeError,'Missing native'):exec(compile(segment,'actual_wp10_checker_segment','exec'),ns)

    def test09_shared_user_window_not_extended_and_actual_absence_gate(self):
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t))
            end=p.dt.datetime.now(p.dt.timezone.utc)+p.dt.timedelta(minutes=15)
            window=f.root/'outputs/wp10a_pooled_catalogue_20261207_v1/USER_RUN_WINDOW.json'
            put(window,dict(deadline_utc=end.isoformat()));f.prepare()
            plan=p.read(f.out/'PLAN_P1.json')
            self.assertEqual(plan['deadline_epoch'],end.timestamp())
            self.assertEqual(plan['input_sha256'][str(window)],p.sha(window))
            self.assertTrue(plan['prospective_physical_outputs_absent']['local_absent'])
            self.assertEqual(plan['prospective_physical_outputs_absent']['remote']['existing_new_outputs'],[])
        with tempfile.TemporaryDirectory() as t:
            f=FakeStudy(Path(t))
            f.main.remote_python=lambda *args,**kwargs:json.dumps(dict(existing_new_outputs=['/synthetic_existing_P1_result']))
            with self.assertRaisesRegex(AssertionError,'physical output already exists'):f.prepare()
            self.assertFalse((f.out/'PLAN_P1.json').exists())


if __name__=='__main__':unittest.main()
