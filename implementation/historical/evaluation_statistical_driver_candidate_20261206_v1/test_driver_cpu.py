"""CPU-only driver integration tests. Synthetic child, real subprocess/PGID/flock/cost schema.

Historical TRAIN episode bytes check original commit format only. No physics,
policy inference, GPU API, service, routing, or held-out outcome access.
"""
import ast
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location("driver_under_test", HERE / "run.py")
r = importlib.util.module_from_spec(sp)
sp.loader.exec_module(r)
ROOT = r.ROOT
OLD = ROOT / "outputs/pipeline/aux_standalone_open_s7000_calibration/results/aux_standalone_open_s7000"
COMMIT = OLD / "episode_commits/ec15a140707f00de2b6fcff0.json"


def put(path, value):
    r.atomic(path, value)
    return path


DUMMY = r'''
import fcntl,hashlib,json,os,sys,time
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v));t.replace(p)
def tick():return int(Path('/proc/self/stat').read_text().split()[21])
d=Path(sys.argv[2]);fixture=Path(sys.argv[3]);mode=sys.argv[4];spec=json.loads((d/'spec.json').read_text());cid=spec['combinations'][0]['combination_id'];rep=spec['fresh_process_case']['original_repeat']
case=json.loads(sys.argv[5]);parent_sha=sys.argv[6]
write(d/'READY.json',dict(pid=os.getpid(),ticks=tick()))
while not(d/'ACK.json').exists():time.sleep(.01)
write(d/'CPU_IDENTITY.json',dict(pid=os.getpid(),ppid=os.getppid(),pgid=os.getpgrp()))
if mode=='resume_once':
 pp=json.loads((Path(__file__).parent/'plan.json').read_text());flag=Path(__file__).parent/'FAILED_ONCE'
 if case['key']==pp['execution_case_keys'][1] and not flag.exists():flag.write_text('CPU fixture paid failure');mode='fail'
if mode=='hang':
 while True:time.sleep(.1)
ev=d/'evaluation';cost=dict(status='completed',physical_transitions_reserved=3200,physical_transitions_confirmed=3200,gradient_updates=0,finished_combinations=[cid])
if mode in ('fail','malformed'):
 cost.update(status='failed',physical_transitions_reserved=32,physical_transitions_confirmed=16)
 write(ev/'costs.json',cost);write(d/'raw_initialization_costs.json',dict(status='failed',raw_physics_lane_steps_reserved=32,raw_physics_lane_steps_confirmed=16,raw_physics_by_phase={'init':dict(reserved=32,confirmed=16)}))
 if mode=='malformed':(d/'raw_initialization_costs.json').write_text('{"not_valid":true}')
 sys.exit(9)
commit=json.loads((fixture/'episode_commits/ec15a140707f00de2b6fcff0.json').read_text());commit['repeat']=rep;commit['combination_id']=cid
ids={}
for row in commit['episodes']:
 oldid=row['episode_id'];row['episode_id']=str(spec['seed']+rep)+':'+oldid.split(':',1)[1];ids[oldid]=row['episode_id'];row['combination_id']=cid;row['seed']=spec['seed']+rep
for row in commit['stages']:row['episode_id']=ids[row['episode_id']];row['combination_id']=cid
for row in commit['handoffs']:row['combination_id']=cid;row['repeat']=rep
cost['physical_transitions_reserved']=cost['physical_transitions_confirmed']=16*max(row['duration_steps'] for row in commit['episodes'])
token=hashlib.sha256((cid+':'+str(rep)).encode()).hexdigest()[:24];cp=ev/'episode_commits'/(token+'.json');write(cp,commit)
write(ev/'costs.json',cost);write(ev/'lane_scenarios.json',json.loads((fixture/'lane_scenarios.json').read_text()))
raw=d/'raw_initialization_costs.json';write(raw,dict(status='completed',raw_physics_lane_steps_reserved=64,raw_physics_lane_steps_confirmed=64,raw_physics_by_phase={'init':dict(reserved=64,confirmed=64)}))
phases={}
for phase,check in [('before_policy_load','cross_process_fixed_reference_pairing'),('after_policy_load','within_child_policy_load_side_effect_invariance')]:
 snap=d/(phase+'.cpu_fixture');snap.write_bytes(b'CPU SYNTHETIC SNAPSHOT, NOT SIMULATION');count=d/(phase+'.counters.cpu_fixture');count.write_bytes(b'CPU COUNTERS')
 phases[phase]=dict(phase=phase,comparison_mode='randomized_blocked_distribution',original_tolerance={'rtol':1e-5,'atol':5e-5},check=check,snapshot_path=str(snap),snapshot_sha256=sha(snap),counters_path=str(count),counters_sha256=sha(count),comparison={'allclose':True})
 if phase=='before_policy_load':phases[phase].update(hard_checks={k:True for k in ('scenario_seed_library','actual_build_task_spawn','full_snapshot_finite','native_counters_finite_and_source_legal','no_native_goal_outcome_filter')},initialization_valid=True,cross_process_allclose=False,check='native_initialization_validity_with_cross_process_diagnostic',comparison={'allclose':False})
 else:phases[phase]['unchanged']=True
hook=d/'HOOKS.json';write(hook,dict(case_key=case['key'],phases=phases));write(d/'POLICY_LOADS.json',dict(attempted=0,confirmed=0,fixture_only=True))
before=phases['before_policy_load'];metadata=d/'reference_metadata.json';write(metadata,dict(fixture_only=True));reference=d/'reference.json';write(reference,dict(snapshot_path=before['snapshot_path'],snapshot_sha256=before['snapshot_sha256'],counters_path=before['counters_path'],counters_sha256=before['counters_sha256'],metadata_path=str(metadata),metadata_sha256=sha(metadata),parent_spec_sha256=parent_sha,reference_case_key=json.loads((Path(__file__).parent/'plan.json').read_text())['reference_case_by_repeat'][str(rep)],reference_original_repeat=rep,created_before_any_policy_load_or_action=True))
before.update(reference_path=str(reference),reference_sha256=sha(reference));write(hook,dict(case_key=case['key'],phases=phases))
receipt=dict(status='completed',case_key=case['key'],cid=cid,original_repeat=rep,parent_spec_sha256=parent_sha,child_spec_sha256=sha(d/'spec.json'))
for stem,path in [('commit',cp),('costs',ev/'costs.json'),('raw',raw),('hooks',hook),('lane_scenarios',ev/'lane_scenarios.json')]:receipt[stem+'_path']=str(path);receipt[stem+'_sha256']=sha(path)
write(d/'SUCCESS.json',receipt)
'''


BOOTSTRAP = r'''
import importlib.util,json,os,subprocess,sys
from pathlib import Path
here=Path(sys.argv[1]);tmp=Path(sys.argv[2]);mode=sys.argv[3];s=importlib.util.spec_from_file_location('driver',here/'run.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
plan=json.loads((tmp/'plan.json').read_text());spec=json.loads((tmp/'spec.json').read_text());r.verify=lambda *a,**k:(plan,spec)
original=subprocess.Popen
def popen(argv,**kwargs):
 d=Path(argv[argv.index('--attempt-dir')+1]);key=argv[argv.index('--case-key')+1];case=next(c for c in plan['cases'] if c['key']==key)
 return original([sys.executable,str(tmp/'dummy.py'),'--child',str(d),str(tmp/'fixture'),mode,json.dumps(case),plan['spec_sha256']],**kwargs)
r.subprocess.Popen=popen
try:
 r.execute(tmp,tmp/'plan.json','expected')
 before=len(json.loads((tmp/'out/DRIVER_STATE.json').read_text())['attempts'])
 r.execute(tmp,tmp/'plan.json','expected')
 result=dict(ok=True,idempotent_case_attempts=before==len(json.loads((tmp/'out/DRIVER_STATE.json').read_text())['attempts']))
except BaseException as e:result=dict(ok=False,error=repr(e))
r.atomic(tmp/'RESULT.json',result)
'''


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)

    def native_spec(self, scope="native_open"):
        return r.read(ROOT / "work/evaluation_family_runner_20261206_v2/specs" / (scope + ".json"))

    def test01_default_is_metadata_only(self):
        code = "import run,sys;run.main();assert not any(k=='torch' or k.startswith(('mshab','sapien','mani_skill')) for k in sys.modules)"
        out = subprocess.run([sys.executable, "-B", "-c", code], cwd=HERE, check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(out.stdout)["status"], "CANDIDATE_NOT_ADOPTED")

    def test02_real_official_bank_metadata_all_families(self):
        for scope, expected in [("native_open",100),("native_pick",100),("native_place",10),("native_close",100),("local",100)]:
            spec = self.native_spec(scope)
            before = (r.sha(spec["task_plan_fp"]), r.sha(spec["spawn_data_fp"]))
            a, b = r.prospective_spawns(spec), r.prospective_spawns(copy.deepcopy(spec))
            self.assertEqual(a, b)
            self.assertEqual(a["row_counts"], [expected] * 16)
            self.assertEqual(len(a["uids"]), 16)
            for values in a["by_repeat"].values():
                self.assertEqual(len(values), 16)
                self.assertTrue(all(type(v) is int and 0 <= v < expected for v in values))
            self.assertEqual(before, (r.sha(spec["task_plan_fp"]), r.sha(spec["spawn_data_fp"])))
        full = self.native_spec("full")
        self.assertEqual(r.prospective_spawns(full), {})
        full["spawn_data_fp"] = "not-allowed"
        with self.assertRaises(ValueError):r.prospective_spawns(full)

    def test03_frozen_case_library_repeat_and_remaining_cap(self):
        spec = self.native_spec()
        cases = r.helper().build_cases(spec)
        child = r.helper().make_child_spec(spec,cases[3],self.tmp,33,[0]*16)
        self.assertEqual(child["transition_cap"],32)
        self.assertEqual(child["fresh_process_case"]["original_repeat"],3)
        self.assertEqual(child["policies"],spec["policies"])
        self.assertEqual(list(child["policies"]),list(spec["policies"]))
        self.assertEqual(child["seed"],88300)

    def attempt(self, name, reserved, confirmed, raw_reserved, raw_confirmed):
        d=self.tmp/name;d.mkdir()
        cp=put(d/'costs.json',dict(status='failed',physical_transitions_reserved=reserved,physical_transitions_confirmed=confirmed,gradient_updates=0))
        rp=put(d/'raw.json',dict(status='failed',raw_physics_lane_steps_reserved=raw_reserved,raw_physics_lane_steps_confirmed=raw_confirmed,raw_physics_by_phase={'init':dict(reserved=raw_reserved,confirmed=raw_confirmed)}))
        return dict(directory=str(d),costs_path=str(cp),raw_path=str(rp),case_key=name)

    def test04_cumulative_failed_unknown_paid_and_raw_separate(self):
        attempts=[self.attempt('a',32,16,64,48),self.attempt('b',16,16,32,32)]
        state=dict(attempts=attempts,plan_sha256='p',parent_attempts=[{}],elapsed_seconds=1)
        plan=dict(task_id='t',spec_sha256='s',env_step_transition_cap=48,raw_initialization_lane_step_cap=96)
        cost,raw=r.aggregate(self.tmp/'out',state,plan)
        self.assertEqual((cost['physical_transitions_reserved'],cost['physical_transitions_confirmed']),(48,32))
        self.assertEqual((raw['raw_physics_lane_steps_reserved'],raw['raw_physics_lane_steps_confirmed']),(96,80))
        self.assertEqual(cost['unconfirmed_reserved'],16)
        self.assertEqual(raw['plan_sha256'],'p')
        Path(attempts[0]['costs_path']).unlink()
        with self.assertRaises(ValueError):r.aggregate(self.tmp/'out',state,plan)

    def test05_source_has_no_new_session_or_native_rollout(self):
        tree=ast.parse((HERE/'run.py').read_text())
        creates=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Popen']
        self.assertEqual(len(creates),1)
        self.assertTrue(any(k.arg=='start_new_session' and isinstance(k.value,ast.Constant) and k.value.value is False for k in creates[0].keywords))
        for n in ast.walk(tree):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):
                self.assertNotIn(n.func.attr,('reset','step','evaluate','get_info','killpg'))

    def bootstrap(self, mode, repeats=1, combinations=1):
        require_sha = '1d723a0aca4826bedab615af19981312d05b90056cd780d22abf1f0f54a4c3e7'
        self.assertEqual(r.sha(COMMIT),require_sha)
        fixture=self.tmp/'fixture';(fixture/'episode_commits').mkdir(parents=True)
        (fixture/'episode_commits'/COMMIT.name).write_bytes(COMMIT.read_bytes())
        (fixture/'lane_scenarios.json').write_bytes((OLD/'lane_scenarios.json').read_bytes())
        spec=r.read(OLD/'evaluation_spec.json');spec.update(initialization_comparison_mode='randomized_blocked_distribution',seed=88302,repeats=repeats,output_dir=str(self.tmp/'out'),transition_cap=3200*repeats*combinations,wall_seconds=30)
        selected=next(c for c in spec['combinations'] if c['combination_id']=='open_control_s7000')
        spec['combinations']=[dict(selected,combination_id=selected['combination_id']+('_alias'+str(i) if combinations>1 else '')) for i in range(combinations)]
        sp=put(self.tmp/'spec.json',spec);cases=r.helper().build_cases(spec)
        plan=dict(comparison_mode='randomized_blocked_distribution',protocol='ev6',kind='engineering',root=str(self.tmp),task_id='cpu_fixture',scope='native_open',spec=str(sp),spec_sha256=r.sha(sp),output_dir=spec['output_dir'],
            cases=cases,env_step_transition_cap=spec['transition_cap'],raw_initialization_lane_step_cap=768*len(cases),child_raw_initialization_cap=256,max_parent_attempts=3,prospective_spawn={'by_repeat':{str(rep):[0]*16 for rep in range(repeats)}},**r.execution_schedule(spec,cases))
        put(self.tmp/'plan.json',plan)
        raw=self.tmp/r.PINS['raw'][0];raw.parent.mkdir(parents=True);raw.write_bytes((ROOT/r.PINS['raw'][0]).read_bytes())
        (self.tmp/'dummy.py').write_text(DUMMY);(self.tmp/'bootstrap.py').write_text(BOOTSTRAP)
        return self.launch(mode)

    def launch(self,mode):
        uuid='GPU-CPU-TEST';lock=self.tmp/'outputs/queue/gpu_locks'/f'{uuid}.lock';lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a+') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX)
            p=subprocess.Popen([sys.executable,'-B',str(self.tmp/'bootstrap.py'),str(HERE),str(self.tmp),mode],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid),start_new_session=True,pass_fds=(fd.fileno(),),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            stdout,stderr=p.communicate(timeout=45)
            self.assertEqual(p.returncode,0,(stdout,stderr))
        return r.read(self.tmp/'RESULT.json'),r.read(self.tmp/'out/DRIVER_STATE.json'),p.pid

    def test06_real_same_pgid_child_complete_merge_and_idempotent_done(self):
        result,state,pid=self.bootstrap('success')
        self.assertTrue(result['ok'],result)
        self.assertEqual(len(state['attempts']),1)
        d=Path(state['attempts'][0]['directory']);ident=r.read(d/'CPU_IDENTITY.json')
        self.assertEqual(ident['pgid'],pid);self.assertEqual(ident['ppid'],pid)
        done=r.read(self.tmp/'out/DRIVER_DONE.json')
        self.assertEqual(done['all_planned_cases'],1)
        self.assertEqual(done['merged']['episodes'],16)
        self.assertEqual(done['costs_sha256'],r.sha(self.tmp/'out/costs.json'))
        self.assertTrue(result['idempotent_case_attempts'])
        self.assertEqual(r.read(self.tmp/'out/costs.json')['physical_transitions_reserved'],1920)
        self.assertEqual(r.read(self.tmp/'out/raw_initialization_costs.json')['raw_physics_lane_steps_reserved'],64)
        self.assertIsNone(r.tick(ident['pid']))

    def test07_real_failed_child_retains_paid_work_without_done(self):
        result,state,pid=self.bootstrap('fail')
        self.assertFalse(result['ok'])
        self.assertFalse((self.tmp/'out/DRIVER_DONE.json').exists())
        cost=r.read(self.tmp/'out/costs.json');raw=r.read(self.tmp/'out/raw_initialization_costs.json')
        self.assertEqual((cost['physical_transitions_reserved'],cost['physical_transitions_confirmed']),(32,16))
        self.assertEqual((raw['raw_physics_lane_steps_reserved'],raw['raw_physics_lane_steps_confirmed']),(32,16))
        self.assertEqual(cost['status'],'failed_or_partial')
        self.assertTrue((self.tmp/'out/ERROR_parent_001.json').exists())
        self.assertIsNone(r.tick(state['attempts'][0]['child_pid']))

    def test08_real_bounded_monitor_terminates_only_own_same_pgid_child(self):
        d=self.tmp/'d';d.mkdir();script=self.tmp/'hang.py'
        script.write_text("import os,json,time,sys;from pathlib import Path;d=Path(sys.argv[2]);t=int(Path('/proc/self/stat').read_text().split()[21]);(d/'READY.json').write_text(json.dumps(dict(ticks=t)));time.sleep(60)")
        p=subprocess.Popen([sys.executable,str(script),'--child',str(d)],start_new_session=False)
        with self.assertRaises(ValueError):r.monitor_child(p,d,[],lambda:None,__import__('time').monotonic()+.3)
        self.assertIsNotNone(p.poll());self.assertIsNone(r.tick(p.pid))

    def test09_unknown_child_refusal_does_not_signal(self):
        fake=type('Child',(),{'pid':os.getpid(),'poll':lambda self:None})()
        with patch.object(r.os,'kill') as kill:
            with self.assertRaises(ValueError):r.stop_owned(fake,dict(pid=os.getpid(),ticks=-1,pgid=os.getpgrp(),uid=os.getuid(),cuda='',argv=[]))
            kill.assert_not_called()

    def test10_independent_original_error_receipt_on_bad_accounting(self):
        result,state,pid=self.bootstrap('malformed')
        self.assertFalse(result['ok'])
        self.assertTrue((self.tmp/'out/ERROR_parent_001.json').exists())
        accounting=r.read(self.tmp/'out/ACCOUNTING_ERROR_parent_001.json')
        self.assertTrue(accounting['costs_unknown_not_zero'])
        self.assertIn('original_error',accounting)
        self.assertFalse((self.tmp/'out/DRIVER_DONE.json').exists())

    def test11_three_original_parent_attempts_no_refill_or_fourth(self):
        self.bootstrap('fail')
        self.launch('fail');self.launch('fail')
        cost=r.read(self.tmp/'out/costs.json')
        self.assertEqual((cost['physical_transitions_reserved'],cost['physical_transitions_confirmed']),(96,48))
        result,state,pid=self.launch('fail')
        self.assertFalse(result['ok'])
        self.assertIn('attempt limit',result['error'])
        self.assertEqual(len(state['parent_attempts']),3)
        self.assertEqual(len(state['attempts']),3)
        self.assertEqual(r.read(self.tmp/'out/costs.json')['physical_transitions_reserved'],96)

    def hook_fixture(self, mutations):
        import torch
        torch.set_num_threads(1)
        cap=r.module('cpu_capture_reference',ROOT/r.PINS['capture'][0])
        validate=r.module('cpu_snapshot_reference',ROOT/r.PINS['snapshot'][0])
        def snapshot():
            return dict(components={'robot':torch.zeros(16,3)},full_sim_state={'actors':{'non_target_furniture':torch.zeros(16,13)},'articulations':{'fetch':torch.zeros(16,43)}},
                agent_state={'qpos':torch.zeros(16,3)},controller={'target':torch.zeros(16,3)},drive_targets={'target_qpos':torch.zeros(16,3),'target_qvel':torch.zeros(16,3)},
                frame_history={'FrameStack':{k:[torch.zeros(16,1,128,128) for _ in range(3)] for k in ('fetch_head_depth','fetch_hand_depth')}},
                wrapped_observation={'pixels':{'camera':torch.zeros(16,1)},'state':torch.zeros(16,3)})
        def capture(frame,folder,label,*args):
            full=snapshot()
            if mutations:mutations.pop(0)(full)
            folder=Path(folder);folder.mkdir(exist_ok=True);torch.save(full,folder/(label+'.pt'))
            return {},full
        original=r.module
        def mod(name,path):
            if Path(path)==ROOT/r.PINS['capture'][0]:return types.SimpleNamespace(capture=capture,compare_values=cap.compare_values,BoundedSnapshotWriter=cap.BoundedSnapshotWriter)
            if Path(path)==ROOT/r.PINS['diagnostic'][0]:return types.SimpleNamespace()
            if Path(path)==ROOT/r.PINS['snapshot'][0]:return validate
            return original(name,path)
        out=self.tmp/'hooks_parent';out.mkdir()
        plan=dict(output_dir=str(out),spec_sha256='parent',snapshot_byte_cap_per_case=134217728,prospective_spawn={'by_repeat':{'0':[0]*16}})
        spec=self.native_spec();spec['initialization_comparison_mode']='randomized_blocked_distribution';case=r.helper().build_cases(spec)[0];plan['reference_case_by_repeat']={'0':case['key']}
        plans=r.read(spec['task_plan_fp'])['plans']
        builds={p['build_config_name']:i for i,p in enumerate(plans)}
        u=types.SimpleNamespace(subtask_pointer=torch.zeros(16,dtype=torch.long),subtask_steps_left=torch.full((16,),199,dtype=torch.long),robot_cumulative_force=torch.zeros(16),_elapsed_steps=torch.zeros(16,dtype=torch.long),
            scene_builder=types.SimpleNamespace(build_config_names_to_idxs=builds),build_config_idxs=list(range(16)),task_plan_idxs=torch.zeros(16,dtype=torch.long),spawn_selection_idxs=[0]*16,task_horizons=torch.tensor([200]),task_plan=[types.SimpleNamespace(type='open')])
        metadata=dict(original_seed=88300,original_repeat=0,effective_seed=88300,num_envs=16,mode='standalone',env_id='OpenSubtaskTrain-v0',spawn_selection_idxs=[0]*16,
            policy_library_order=list(spec['policies']),selected_reset_count=1,build_indices=list(range(16)),task_plan_indices=[0]*16)
        def make(case,index):
            d=self.tmp/('hook_'+str(index));d.mkdir()
            with patch.object(r,'module',side_effect=mod):hook=r.hook_factory(ROOT,plan,case,d)
            return hook,d
        def call(h,phase):return h(phase=phase,case=metadata,unwrapped=u,env=None,observation={},spec=spec)
        call.u=u;call.metadata=metadata;call.spec=spec;call.plan=plan
        return make,call,case,out

    def test12_hook_reference_frozen_and_policy_load_check_separate(self):
        def unchanged(x):pass
        def change_drive(x):x['drive_targets']['target_qpos'][0,0]=1
        make,call,case,out=self.hook_fixture([unchanged,change_drive])
        hook,d=make(case,0)
        before=call(hook,'before_policy_load')
        self.assertTrue(before['initialization_valid']);self.assertTrue(before['cross_process_allclose']);self.assertNotIn('unchanged',before);self.assertEqual(before['check'],'native_initialization_validity_with_cross_process_diagnostic')
        reference=out/'references/repeat_0000.json';pin=r.sha(reference)
        with self.assertRaises(ValueError):call(hook,'after_policy_load')
        receipt=r.read(d/'HOOKS.json')['phases']['after_policy_load']
        self.assertFalse(receipt['unchanged']);self.assertEqual(receipt['check'],'within_child_policy_load_side_effect_invariance')
        self.assertEqual(pin,r.sha(reference))

    def test13_nontarget_difference_is_diagnostic_not_fake_strict_pass(self):
        def unchanged(x):pass
        def change_furniture(x):x['full_sim_state']['actors']['non_target_furniture'][0,7]=.1
        make,call,case,out=self.hook_fixture([unchanged,change_furniture])
        h,_=make(case,0);call(h,'before_policy_load')
        second=dict(case,combination_index=1)
        h,d=make(second,1)
        call(h,'before_policy_load')
        row=r.read(d/'HOOKS.json')['phases']['before_policy_load']
        self.assertFalse(row['reference_created']);self.assertFalse(row['cross_process_allclose']);self.assertTrue(row['initialization_valid']);self.assertNotIn('unchanged',row)
        self.assertIn('non_target_furniture',str(row['comparison']['first_failures']))

    def test14_missing_native_history_is_not_verified_pairing(self):
        def empty_history(x):x['frame_history']={}
        make,call,case,out=self.hook_fixture([empty_history])
        hook,_=make(case,0)
        with self.assertRaises(ValueError):call(hook,'before_policy_load')
        self.assertFalse((out/'references/repeat_0000.json').exists())

    def test15_existing_done_refuses_tampered_csv_commit_or_full_snapshot(self):
        self.bootstrap('success')
        out=self.tmp/'out';state=r.read(out/'DRIVER_STATE.json');d=Path(state['attempts'][0]['directory'])
        paths=[out/'episodes.csv',next((out/'episode_commits').glob('*.json')),d/'before_policy_load.cpu_fixture',d/'reference_metadata.json']
        for path in paths:
            original=path.read_bytes();path.write_bytes(original+b' TAMPER')
            result,_,_=self.launch('success')
            self.assertFalse(result['ok'],str(path))
            self.assertEqual(len(r.read(out/'DRIVER_STATE.json')['attempts']),1)
            path.write_bytes(original)
        paths[0].unlink()
        result,_,_=self.launch('success');self.assertFalse(result['ok'])

    def test16_child_spec_json_preserves_unsorted_full_library_order(self):
        spec=self.native_spec();spec['policies']={'z_last_by_name':{'checkpoint':'z','config':'z'},'a_first_by_name':{'checkpoint':'a','config':'a'}}
        child=r.helper().make_child_spec(spec,r.helper().build_cases(spec)[0],self.tmp,32,[0]*16)
        path=self.tmp/'spec.json';r.atomic(path,child,sort_keys=False)
        self.assertEqual(list(r.read(path)['policies']),['z_last_by_name','a_first_by_name'])

    def test17_actual_source_pins_survive_real_main_w2_metadata_rebase(self):
        spec=self.native_spec();pins=r.source_pins(ROOT,spec,ROOT/r.EVALUATION_REL)
        main=r.module('old_main_rebase_cpu',ROOT/'work/evaluation_protocol_runtime_candidate_20261206_v3/main.py')
        value=dict(root=str(ROOT),evaluation_source=str(ROOT/r.EVALUATION_REL),source_sha256=pins,spec=spec)
        rebased=main.rebased(value,ROOT,remote=True)
        self.assertEqual(rebased['root'],main.REMOTE_ROOT)
        self.assertEqual(rebased['source_sha256'],pins)
        for relative,digest in pins.items():
            self.assertFalse(Path(relative).is_absolute());self.assertNotIn('..',Path(relative).parts)
            self.assertEqual(r.sha(r.pinned_path(ROOT,relative)),digest)
            self.assertTrue(str(r.pinned_path(main.REMOTE_ROOT,relative)).startswith(main.REMOTE_ROOT+'/'))
        self.assertTrue(rebased['spec']['policies']['open_parent_alias_a']['checkpoint'].startswith(main.REMOTE_ROOT+'/'))
        for bad in (str(ROOT/'run.py'),'../outside','work/../../outside'):
            with self.assertRaises(ValueError):r.pinned_path(ROOT,bad)


    def test18_frozen_seeded_repeat_schedule_canonical_ids_and_balanced_aliases(self):
        spec=self.native_spec();canonical=r.helper().build_cases(spec);before=__import__('copy').deepcopy(canonical)
        a=r.execution_schedule(spec,canonical);b=r.execution_schedule(__import__('copy').deepcopy(spec),canonical)
        self.assertEqual(a,b);self.assertEqual(canonical,before);self.assertEqual(len(a['execution_case_keys']),8)
        self.assertEqual(set(a['execution_case_keys']),{c['key'] for c in canonical})
        first=[]
        for repeat in range(4):
            block=a['execution_case_keys'][repeat*2:(repeat+1)*2]
            self.assertTrue(all(next(c for c in canonical if c['key']==key)['original_repeat']==repeat for key in block))
            self.assertEqual(a['reference_case_by_repeat'][str(repeat)],block[0])
            first.append(next(c for c in canonical if c['key']==block[0])['cid'])
        self.assertEqual(sorted(__import__('collections').Counter(first).values()),[2,2])
        self.assertTrue(all(v==[2,2] for v in a['execution_position_counts_by_cid'].values()))
        four=__import__('copy').deepcopy(spec);four['combinations']=[dict(spec['combinations'][0],combination_id='c'+str(i)) for i in range(4)]
        fs=r.execution_schedule(four,r.helper().build_cases(four));self.assertTrue(all(v==[1,1,1,1] for v in fs['execution_position_counts_by_cid'].values()))
        self.assertFalse(a['execution_order_uses_outcomes'])
        reordered=__import__('copy').deepcopy(spec);reordered['combinations'].reverse()
        # Prospective candidate identity ranking is stable even if canonical array reorders.
        rr=r.execution_schedule(reordered,r.helper().build_cases(reordered))
        self.assertEqual(a['execution_case_keys'],rr['execution_case_keys'])

    def test19_native_counter_legality_no_initial_goal_or_force_filter(self):
        import torch
        make,call,case,out=self.hook_fixture([])
        u=call.u;meta=call.metadata;spec=call.spec;plan=call.plan
        def counters():return {k:getattr(u,k).detach().cpu().clone() for k in ('subtask_pointer','subtask_steps_left','robot_cumulative_force','_elapsed_steps')}
        u.robot_cumulative_force[:]=99999 # Native reset contact may be high; do not outcome-filter.
        self.assertTrue(r.initialization_checks(u,meta,spec,case,plan,counters())['no_native_goal_outcome_filter'])
        for name,value in [('_elapsed_steps',1),('subtask_pointer',1),('subtask_steps_left',200),('robot_cumulative_force',-1),('robot_cumulative_force',float('nan'))]:
            c=counters();c[name][0]=value
            with self.subTest(counter=name,value=value),self.assertRaises(ValueError):r.initialization_checks(u,meta,spec,case,plan,c)
        c=counters();c['subtask_pointer']=c['subtask_pointer'].float()
        with self.assertRaises(ValueError):r.initialization_checks(u,meta,spec,case,plan,c)
        # Chain reset may advance once via the original initial evaluate(), with next horizon restored.
        chain=dict(spec,mode='chain',env_id='LocalDrawerRetrieval-v0');mm=dict(meta,mode='chain',env_id='LocalDrawerRetrieval-v0')
        u.task_horizons=torch.tensor([200,200]);u.task_plan=[object(),object()];c=counters();c['subtask_pointer'][0]=1;c['subtask_steps_left'][0]=200
        self.assertTrue(r.initialization_checks(u,mm,chain,case,plan,c)['native_counters_finite_and_source_legal'])
        c['subtask_pointer'][0]=2
        with self.assertRaises(ValueError):r.initialization_checks(u,mm,chain,case,plan,c)

    def test20_invalid_native_recipe_refused_before_reference_freeze(self):
        for field,value in [('spawn_selection_idxs',[1]*16),('effective_seed',1),('policy_library_order',['wrong'])]:
            make,call,case,out=self.hook_fixture([]);call.metadata[field]=value;h,d=make(case,0)
            with self.subTest(field=field),self.assertRaises(ValueError):call(h,'before_policy_load')
            self.assertFalse((out/'references/repeat_0000.json').exists())
            # Clear temporary helper fixture folders between subcases.
            __import__('shutil').rmtree(out);__import__('shutil').rmtree(d)

    def test21_phase_receipt_accepts_diagnostic_false_refuses_fake_pass_or_after_drift(self):
        make,call,case,out=self.hook_fixture([]);h,d=make(case,0);call(h,'before_policy_load');call(h,'after_policy_load')
        hooks=r.read(d/'HOOKS.json');r.validate_hook_receipts(hooks)
        before=hooks['phases']['before_policy_load'];before['cross_process_allclose']=False;before['comparison']['allclose']=False
        r.validate_hook_receipts(hooks);self.assertNotIn('unchanged',before)
        for mutation in ('fake_unchanged','wrong_mode','bad_hardcheck','after_drift'):
            changed=__import__('copy').deepcopy(hooks)
            if mutation=='fake_unchanged':changed['phases']['before_policy_load']['unchanged']=True
            if mutation=='wrong_mode':changed['phases']['before_policy_load']['comparison_mode']='strict'
            if mutation=='bad_hardcheck':changed['phases']['before_policy_load']['hard_checks']['actual_build_task_spawn']=False
            if mutation=='after_drift':changed['phases']['after_policy_load']['unchanged']=False
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):r.validate_hook_receipts(changed)


    def test22_real_random_execution_then_canonical_multi_case_merge(self):
        result,state,pid=self.bootstrap('success',repeats=2,combinations=2);self.assertTrue(result['ok'],result)
        plan=r.read(self.tmp/'plan.json');self.assertEqual([a['case_key'] for a in state['attempts']],plan['execution_case_keys'])
        self.assertEqual([a['execution_order_index'] for a in state['attempts']],list(range(4)))
        done=r.read(self.tmp/'out/DRIVER_DONE.json');self.assertEqual([v['case_key'] for v in done['merged']['sources']],[c['key'] for c in plan['cases']])
        self.assertEqual(done['merged']['episodes'],64);self.assertEqual(done['all_planned_cases'],4)
        self.assertEqual(r.read(self.tmp/'out/costs.json')['physical_transitions_reserved'],4*1920)
        self.assertTrue(result['idempotent_case_attempts'])

    def test23_real_resume_skips_completed_case_and_carries_failed_costs(self):
        result,state,pid=self.bootstrap('resume_once',repeats=2,combinations=2);self.assertFalse(result['ok'])
        self.assertEqual(len(state['attempts']),2);first=state['attempts'][0];first_pin=r.sha(Path(first['directory'])/'SUCCESS.json')
        result,state,pid=self.launch('resume_once');self.assertTrue(result['ok'],result)
        self.assertEqual(len(state['attempts']),5);self.assertEqual(r.sha(Path(first['directory'])/'SUCCESS.json'),first_pin)
        self.assertEqual(sum(a['case_key']==first['case_key'] for a in state['attempts']),1)
        c=r.read(self.tmp/'out/costs.json');raw=r.read(self.tmp/'out/raw_initialization_costs.json')
        self.assertEqual((c['physical_transitions_reserved'],c['physical_transitions_confirmed']),(4*1920+32,4*1920+16))
        self.assertTrue(c['has_uncertain_work']);self.assertEqual(raw['raw_physics_lane_steps_reserved'],4*64+32)
        self.assertEqual(raw['unconfirmed_reserved'],16)

    def test24_host_native_preparation_rebase_and_no_fake_remote_plan(self):
        remote=Path('/data/tianyue/category_theory/mshab_research_20261206')
        for scope in r.TEMPLATE_SHA:
            local=r.engineering_spec_for_root(scope,ROOT);rebased=r.engineering_spec_for_root(scope,remote)
            self.assertTrue(rebased['task_plan_fp'].startswith(str(remote)+'/'))
            for policy in rebased['policies'].values():
                self.assertTrue(policy['checkpoint'].startswith(str(remote)+'/'));self.assertTrue(policy['config'].startswith(str(remote)+'/'))
            self.assertEqual(list(local['policies']),list(rebased['policies']));self.assertEqual(local['combinations'],rebased['combinations'])
            self.assertEqual(r.sha(HERE/'templates'/(scope+'.json')),r.TEMPLATE_SHA[scope])
        with self.assertRaisesRegex(ValueError,'host-native'):r.prepare_engineering('native_open',remote)


    def test25_six_actual_prepared_scopes_full_quality_caps_and_native_host(self):
        index=r.read(HERE/'PREPARED_SCOPES.json');self.assertEqual(index['total_control_cap'],275200)
        self.assertEqual(index['separate_conservative_raw_cap'],27648)
        for scope,item in index['scopes'].items():
            plan,spec=r.verify(ROOT,Path(item['plan']),item['plan_sha256'],admission=False)
            expected=(200,4,25600) if scope.startswith('native_') else ((400,1,12800) if scope=='local' else (5000,1,160000))
            self.assertEqual((spec['horizon'],spec['repeats'],spec['transition_cap']),expected)
            self.assertEqual(plan['max_parent_attempts'],1);self.assertFalse(Path(spec['output_dir']).exists())
            self.assertEqual(plan['fresh_driver_relative'],str((HERE/'run.py').relative_to(ROOT)))
            self.assertEqual(plan['comparison_mode'],'randomized_blocked_distribution')
            self.assertEqual(plan['cases'],r.helper().build_cases(spec))
            self.assertEqual(plan['execution_case_keys'],r.execution_schedule(spec,plan['cases'])['execution_case_keys'])
        with self.assertRaisesRegex(ValueError,'host-native'):r.prepare_engineering('native_open',Path('/data/tianyue/category_theory/mshab_research_20261206'))

    def test26_actual_plan_schedule_mode_deadline_and_tolerance_tamper_refused(self):
        original=r.read(HERE/'engineering/native_open/PLAN.json')
        for field,value,reason in [('execution_case_keys',list(reversed(original['execution_case_keys'])),'order'),('comparison_mode','strict','protocol'),('rtol',.1,'tolerance'),('original_admission_deadline_utc','2099-01-01T00:00:00+00:00','deadline'),('max_parent_attempts',2,'Retries')]:
            p=self.tmp/(field+'.json');changed=__import__('copy').deepcopy(original);changed[field]=value;put(p,changed)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,reason):r.verify(ROOT,p,r.sha(p),admission=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
