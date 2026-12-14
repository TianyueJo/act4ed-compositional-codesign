"""Synthetic WP11 coordinator contracts, only temporary fake study roots.

No real PLAN/task preparation, SSH, service, policy inference, prior VAL result,
or simulator call occurs. Tests of factories use fake dispatcher/queue objects.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import copy
import importlib.util
import json
import sys
import tempfile
import time
import unittest

HERE=Path(__file__).resolve().parent
STUDY_ROOT=HERE.parent.parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
c=module('wp11_coordinator_synthetic_cpu',HERE/'coordinator.py')
shared=module('wp11_original_mixed_factory_cpu',STUDY_ROOT/'work/wp10a_pooled_catalogue_20261207_v1/coordinator.py')

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')

class FakeStudy:
    def __init__(self,root):
        self.root=root;self.out=root/'outputs/wp11_tradeoff_confirmation_20261207_v1';self.here=root/'work/wp11_tradeoff_confirmation_20261207_v1'
        self.here.mkdir(parents=True);self.remote='/synthetic_W2/study';self.commands=[];self.loads=[]
        for name in('coordinator.py','analysis.py','panel_builder.py','test_coordinator_cpu.py'):(self.here/name).write_text('# fake immutable source\n')
        for rel in('work/wp10a_pooled_catalogue_20261207_v1/coordinator.py','work/localquick_20261206_v1/coordinator.py',
                    'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py','work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py',
                    'work/evaluation_protocol_runtime_candidate_20261206_v6/raw_evaluate.py'):
            p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# fake pinned dependency\n')
        self.maps={'open':{'O1':'open_original','O2':'open_control_s7000','O3':'open_fast_s7000','O4':'open_gentle_s7000','O5':'open_control_s7001','O6':'open_fast_s7001','O7':'open_gentle_s7001'},
                   'pick':{'P1':'pick_original','P2':'pick_control_s7000','P3':'pick_fast_s7000','P4':'pick_gentle_s7000','P5':'pick_control_s7001','P6':'pick_fast_s7001','P7':'pick_gentle_s7001'}}
        self.policies={}
        for mid,mp in self.maps.items():
            for pid in mp.values():
                cp=root/f'fake_checkpoints/{pid}.pt';cfg=root/f'fake_config/{mid}.yml';cp.parent.mkdir(parents=True,exist_ok=True);cfg.parent.mkdir(parents=True,exist_ok=True)
                cp.write_bytes(('frozen-'+pid).encode());cfg.write_text('frozen config\n');self.policies[pid]=dict(checkpoint=str(cp),config=str(cfg))
        self.identity={'O6/P3':'open_fast_s7001|pick_fast_s7000','O4/P7':'open_gentle_s7000|pick_gentle_s7001'}
        put(root/'outputs/wp10a_pooled_catalogue_20261207_v1/IDENTITY_MAP.json',self.identity)
        self.old_canaries=[root/'outputs/evaluation_ev6/GLOBAL_RESERVATION.json',root/'outputs/wp10a_pooled_catalogue_20261207_v1/RESULTS.json',root/'outputs/wp9_prospective_val_20261207_v1/RESULTS.json']
        for p in self.old_canaries:put(p,dict(forbidden_old_result_or_ledger=True))
        self.old_bytes={p:p.read_bytes()for p in self.old_canaries}
        put(root/'outputs/evaluation_ev6/main/PIPELINE_PLAN.json',dict(evaluation_source=str(root/'work/frozen_eval'),operational_script='/frozen/runtime.py'))
        self.main=SimpleNamespace(REMOTE_ROOT=self.remote,BUNDLE_REL='work/frozen_bundle',COMPARISON_MODE='randomized_blocked_distribution',
            open_spawn=lambda *args:root/'fake_val_bank.pt',rebased=self.rebased,load_file=self.load_dispatcher,
            remote_python=lambda *args,**kwargs:json.dumps(dict(all_absent=True,paths=[])))
        self.adapter=SimpleNamespace(catalogue=lambda:(copy.deepcopy(self.policies),copy.deepcopy(self.maps)),pair=shared.pair,
            task=self.task,collect=mock.Mock())

    def rebased(self,v,root,remote=True):
        if isinstance(v,dict):return {k:self.rebased(x,root,remote)for k,x in v.items()}
        if isinstance(v,list):return [self.rebased(x,root,remote)for x in v]
        if isinstance(v,str):return v.replace(str(root),self.remote)if remote else v
        return v

    def load_dispatcher(self,*args):
        def build(root,phase,tid,sp,main_plan):
            spec=json.loads(sp.read_text());self.loads.append(copy.deepcopy(spec))
            return dict(root=str(root),phase=phase,task_id=tid,spec_sha256=shared.sha(sp),scope='local',
                env_step_transition_cap=spec['transition_cap'],raw_initialization_lane_step_cap=len(spec['combinations'])*768,
                source_sha256={'fake/frozen_eval.py':'a'*64})
        return SimpleNamespace(build_plan=build)

    def task(self,*args,**kwargs):
        with mock.patch.multiple(shared,ROOT=self.root,OUT=self.out):return shared.task(*args,**kwargs)

    def patched(self):return mock.patch.multiple(c,ROOT=self.root,OUT=self.out,HERE=self.here,_MAIN=self.main,_SHARED=self.adapter)

    def freeze_fake_plan(self):
        with self.patched():return c.freeze_plan()

    def write_panels(self):
        def batch(b,smoke=False):
            rows=[dict(scene=f'scene{i%21}',build_config_name=f'scene{i%21}',init=f'val/{b*16+i+(1000 if smoke else 0)}.json',
                init_config_name=f'val/{b*16+i+(1000 if smoke else 0)}.json',lane=i,batch=b,build_index=i%21,task_plan_index=0)for i in range(16)]
            return dict(batch=b,seed=219000 if smoke else 211000+1000*b,layout=rows,local_panel_path=str(self.out/f'panels/batch{b}_{smoke}.json'))
        put(self.out/'VAL_PANEL_MANIFEST.json',dict(main_batches=[batch(b)for b in range(8)],smoke_batch=batch(8,True)))

class Tests(unittest.TestCase):
    def test01_hash_helper_runs_in_actual_Python310(self):
        with tempfile.TemporaryDirectory()as td:
            p=Path(td)/'bytes';p.write_bytes(b'WP11 immutable')
            import hashlib
            self.assertEqual(c.sha(p),hashlib.sha256(b'WP11 immutable').hexdigest())

    def test02_exact_two_directions_queries_identities_and_frozen_PLAN(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));plan=s.freeze_fake_plan()
            self.assertEqual(plan['hypotheses'],[dict(id='H-tight',D=93,C=6040.713852596283,positive='A',negative='B'),dict(id='H-loose',D=106,C=6040.713852596283,positive='B',negative='A')])
            self.assertEqual(plan['descriptive'],dict(D=[93,97,106],C=[4511.794372558594,6040.713852596283,8352.916269746423]))
            self.assertEqual([x['cid']for x in plan['combinations']],c.CIDS)
            self.assertEqual([x['combination_id']for x in plan['combinations']],list(s.identity.values()))
            self.assertEqual(plan['analysis']['bootstrap_replicates'],20000)
            with s.patched():
                c.verify_plan()
                wrong=copy.deepcopy(plan);wrong['hypotheses'][0]['D']=94;put(s.out/'PLAN.json',wrong)
                with self.assertRaises(AssertionError):c.verify_plan()

    def test03_actual_mixed_factory_14library_9tasks_same2subjects_exact_new_budget(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));s.freeze_fake_plan();s.write_panels()
            with s.patched():e=c.prepare_tasks()
            inv=json.loads((s.out/'INVENTORY.json').read_text());budget=json.loads((s.out/'RESERVATIONS.json').read_text())
            self.assertEqual(len(inv['tasks']),9)
            self.assertEqual((inv['smoke_episodes'],inv['analysis_episodes']),(32,256))
            self.assertEqual((budget['reserved_control'],budget['reserved_raw']),(115200,13824))
            self.assertEqual((len(s.loads),{len(x['policies'])for x in s.loads}),(9,{14}))
            for sp in s.loads:
                self.assertEqual((sp['mode'],sp['env_id'],sp['num_envs'],sp['horizon'],sp['repeats']),('chain','LocalDrawerRetrieval-v0',16,400,1))
                self.assertEqual([x['combination_id']for x in sp['combinations']],list(s.identity.values()))
                self.assertEqual(sp['transition_cap'],12800)
            self.assertEqual({x['seed']for x in s.loads},{211000+i*1000 for i in range(8)}|{219000})
            self.assertEqual(e['allowed_gpus'],[0,1,3]);self.assertEqual(e['worker_attempts'],1)
            for p,b in s.old_bytes.items():self.assertEqual(p.read_bytes(),b)

    def test04_old_VAL_outcomes_never_read_and_no_old_budget_API(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));seen=[];oldread=c.read
            def read(path):
                path=Path(path);seen.append(path)
                if path in s.old_canaries:raise AssertionError('Prior VAL/old budget read')
                return oldread(path)
            with s.patched(),mock.patch.object(c,'read',side_effect=read):c.freeze_plan()
            self.assertFalse(set(seen)&set(s.old_canaries))
            tree=__import__('ast').parse((HERE/'coordinator.py').read_text())
            calls=[__import__('ast').unparse(n.func)for n in __import__('ast').walk(tree)if isinstance(n,__import__('ast').Call)]
            self.assertNotIn('main.write_eval',calls);self.assertNotIn('main.reserve_eval_task',calls)
            self.assertNotIn('shared.observed',calls);self.assertNotIn('shared.run',calls)

    def test05_exact_identity_map_mismatch_rejected_before_any_task(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));put(s.root/'outputs/wp10a_pooled_catalogue_20261207_v1/IDENTITY_MAP.json',dict(s.identity,**{'O6/P3':'open_original|pick_original'}))
            with s.patched():
                with self.assertRaises(AssertionError):c.freeze_plan()
            self.assertFalse((s.out/'PLAN.json').exists());self.assertFalse((s.root/'outputs/pipeline').exists())

    def test06_nonterminal_phase_cannot_collect_or_impute_zero(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));e=dict(stages={'final':'ev6_fake_final'},deadline_epoch=time.time()+100)
            s.main.snapshot=lambda *args:dict(tasks=[dict(state='failed_exhausted')]);s.main.all_terminal=lambda *args:True
            with s.patched():
                with self.assertRaises(AssertionError):c.wait_stage(s.main,s.adapter,e,'final')
            s.adapter.collect.assert_not_called()

    def test07_launch_only_3healthy_UUID_workers_oneattempt_original_runtime(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));uploaded=[];calls=[]
            def remote(code,args):
                if 'print(Path'in code:
                    gpu=int(str(args[0]).split('gpu')[-1].split('.')[0]);return json.dumps(dict(status='PASS',render_passed=True,gpu_uuid='GPU-'+str(gpu)))
                return ''
            s.main.remote_python=remote;s.main.upload_phase=lambda *args:uploaded.append(args)
            s.main.SSH=['fake-ssh'];s.main.cmd=lambda argv:calls.append(argv)or'created'
            e=dict(stages={'final':'ev6_wp11_confirmation_final'},deadline_epoch=time.time()+600)
            with s.patched():c.launch(s.main,e,'final')
            self.assertEqual(len(calls),3);self.assertEqual(len(uploaded),1)
            receipt=json.loads((s.out/'ACTUAL_FINAL_LAUNCH.json').read_text())
            self.assertEqual([x['gpu']for x in receipt['workers']],[0,1,3])
            self.assertTrue(all('gpu2'not in str(x)for x in calls))

    def test08_observed_main_only_never_smoke_with_128paired_slots(self):
        with tempfile.TemporaryDirectory()as td:
            s=FakeStudy(Path(td));plan=s.freeze_fake_plan();s.write_panels()
            manifest=json.loads((s.out/'VAL_PANEL_MANIFEST.json').read_text());items=[];groups_by_path={}
            for b in manifest['main_batches']:
                tid='test_b'+str(b['batch']);relative=f'outputs/pipeline/ev6_test_final/results/{tid}';d=s.root/relative
                items.append(dict(phase='ev6_test_final',batch=b['batch'],relative_result_dir=relative))
                groups={}
                for cid,actual in s.identity.items():
                    es=[]
                    for lane in range(16):
                        e=b['layout'][lane];es.append(SimpleNamespace(episode_id=f"{b['seed']}:{lane}:{e['build_index']}:0",success=1,duration=90,contact=1000))
                    groups[actual]=es
                groups_by_path[str(d/'episodes.csv')]=groups
                cp=s.remote+f'/{relative}/fresh_cases/key/attempt_0001/evaluation/episode_commits/c.json'
                lp=s.remote+f'/{relative}/fresh_cases/key/attempt_0001/lane_scenarios.json'
                localcp=s.root/Path(cp).relative_to(s.remote);locallp=s.root/Path(lp).relative_to(s.remote)
                put(localcp.parents[2]/'SUCCESS.json',dict(lane_scenarios_path=lp));put(locallp,[dict(lane=x['lane'],build_config_name=x['scene'],init_config_name=x['init_config_name'],build_index=x['build_index'],task_plan_index=x['task_plan_index'])for x in b['layout']])
                put(d/'DRIVER_DONE.json',dict(merged=dict(sources=[dict(commit_path=cp)])))
            items.append(dict(phase='ev6_test_smoke',batch=8,relative_result_dir='FORBIDDEN_SMOKE_RESULT'))
            put(s.out/'INVENTORY.json',dict(tasks=items));seen=[]
            def episodes(path,split):seen.append(str(path));return groups_by_path[str(path)],{}
            s.main.imports=lambda root:(SimpleNamespace(load_episodes=episodes),None)
            with s.patched():arr,layout=c.observed(s.main,s.adapter)
            self.assertEqual(arr.shape,(2,128,3));self.assertEqual(len(layout),128)
            self.assertEqual(len({(x['scene'],x['init'])for x in layout}),128)
            self.assertFalse(any('SMOKE'in x for x in seen))

if __name__=='__main__':unittest.main()
