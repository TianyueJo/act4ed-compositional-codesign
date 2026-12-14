"""CPU-only integration draft checks; synthetic metadata is not physical evidence."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import signal
import time
import types
import sys
import shutil
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
OLD=HERE.with_name('evaluation_protocol_runtime_candidate_20261206_v5')
ROOT=HERE.parent.parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True));return path

M=load('ev6_draft_main',HERE/'main.py')
R=load('ev6_draft_dispatch',HERE/'raw_evaluate.py')
I=load('ev6_draft_renderer',HERE/'integrated_report.py')
F=load('ev6_draft_finalizer',HERE/'finalizer.py')
A=load('ev6_draft_aux',HERE/'auxiliary.py')

class DraftTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def dependency_fixture(self):
        driver=self.root/M.FRESH_DRIVER_REL;driver.parent.mkdir(parents=True)
        driver.write_text("def build_plan(root,phase,tid,spec_path,main_plan):\n return dict(protocol='ev6',phase=phase,task_id=tid,source_sha256={},comparison_mode='randomized_blocked_distribution')\n")
        pins={M.FRESH_DRIVER_REL:sha(driver)}
        runtime=self.root/'work/fake_main.py'
        runtime.write_text((HERE/'main.py').read_text()+'\nEXTERNAL_DEPENDENCIES='+repr(pins)+'\n')
        return dict(operational_script=str(runtime),operational_sha256=sha(runtime),
                    external_dependency_sha256=pins,fresh_driver_relative=M.FRESH_DRIVER_REL,
                    initialization_comparison_mode=M.COMPARISON_MODE),driver

    def receipts(self,remote=False):
        """One wholly synthetic case for parser/provenance checks, with no rollout or outcomes inference."""
        host=Path('/remote/physical_study') if remote else self.root
        relative=Path('outputs/pipeline/ev6_cal/results/ev6_job')
        output=self.root/relative;physical=host/relative
        cid='original';key=hashlib.sha256(b'original:0').hexdigest()[:20]
        attempt=output/'fresh_cases'/key/'attempt_0001'
        physical_attempt=physical/'fresh_cases'/key/'attempt_0001'
        def phys(path):return str(host/Path(path).relative_to(self.root))
        spec=dict(initialization_comparison_mode=M.COMPARISON_MODE,combinations=[{'combination_id':cid}],repeats=1,seed=100,
                  policies={'one':{'checkpoint':'same.pt','config':'same.yml'}})
        case=dict(key=key,cid=cid,original_repeat=0,combination_index=0)
        child_spec=dict(spec,num_envs=16,fresh_process_case={'original_repeat':0})
        child=put(attempt/'spec.json',child_spec)
        token=hashlib.sha256((cid+':0').encode()).hexdigest()[:24]+'.json'
        commit=put(attempt/'evaluation/episode_commits'/token,dict(combination_id=cid,repeat=0,
                      episodes=[{'episode_id':'100:%s:1:0'%lane} for lane in range(16)],stages=[],handoffs=[]))
        cost=put(attempt/'evaluation/costs.json',dict(status='completed',physical_transitions_reserved=16,
                    physical_transitions_confirmed=16,gradient_updates=0))
        rawchild=put(attempt/'raw_initialization_costs.json',dict(status='completed',raw_physics_lane_steps_reserved=64,
                      raw_physics_lane_steps_confirmed=64))
        phases={p:dict(phase=p,comparison_mode=M.COMPARISON_MODE,
                    check='native_initialization_validity_with_cross_process_diagnostic' if p=='before_policy_load' else 'within_child_policy_load_side_effect_invariance',
                    comparison={'allclose':True},original_repeat=0,effective_seed=100,
                    original_tolerance={'rtol':1e-5,'atol':5e-5}) for p in ('before_policy_load','after_policy_load')}
        phases['before_policy_load'].update(initialization_valid=True,cross_process_allclose=True,
              hard_checks={k:True for k in I.INITIALIZATION_HARD_CHECKS})
        phases['after_policy_load']['unchanged']=True
        for phase,row in phases.items():
            for stem in ('snapshot','counters'):
                binary=attempt/'snapshots'/(phase+'.'+stem+'.pt');binary.parent.mkdir(parents=True,exist_ok=True)
                binary.write_bytes(b'\x80\xff CPU binary metadata fixture, never unpickled')
                row[stem+'_path']=phys(binary);row[stem+'_sha256']=sha(binary)
        before=phases['before_policy_load']
        metadata=put(attempt/'snapshots/scenario_metadata.json',dict(original_repeat=0,effective_seed=100))
        reference=put(output/'references/repeat_0000.json',dict(parent_spec_sha256='parent',
              created_before_any_policy_load_or_action=True,reference_case_key=key,reference_original_repeat=0,
              snapshot_path=before['snapshot_path'],snapshot_sha256=before['snapshot_sha256'],
              counters_path=before['counters_path'],counters_sha256=before['counters_sha256'],
              metadata_path=phys(metadata),metadata_sha256=sha(metadata)))
        before['reference_path']=phys(reference);before['reference_sha256']=sha(reference)
        parent_commit=output/'episode_commits'/token;parent_commit.parent.mkdir(parents=True,exist_ok=True)
        parent_commit.write_bytes(commit.read_bytes())
        hooks=put(attempt/'HOOKS.json',dict(case_key=key,phases=phases))
        lanes=put(attempt/'evaluation/lane_scenarios.json',[{'lane':x} for x in range(16)])
        success=dict(status='completed',case_key=key,cid=cid,original_repeat=0,parent_spec_sha256='parent',
                    child_spec_sha256=sha(child))
        for name,p in [('commit',commit),('costs',cost),('raw',rawchild),('hooks',hooks),('lane_scenarios',lanes)]:
            success[name+'_path']=phys(p);success[name+'_sha256']=sha(p)
        put(attempt/'SUCCESS.json',success)
        paid=dict(path=phys(cost),sha256=sha(cost),reserved=16,confirmed=16,gradient_updates=0)
        merged=dict(cases=1,episodes=16,sources=[dict(cid=cid,original_repeat=0,case_key=key,
                    commit_path=phys(commit),commit_sha256=sha(commit),paid_attempts=[paid])],output_sha256={})
        for name in ('episodes.csv','stages.csv','handoffs.jsonl'):
            p=output/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('synthetic format fixture\n');merged['output_sha256'][name]=sha(p)
        plan=dict(root=str(host),output_dir=str(physical),cases=[case],spec_sha256='parent',
                  comparison_mode=M.COMPARISON_MODE,execution_case_keys=[key],reference_case_by_repeat={'0':key},
                  execution_order_uses_outcomes=False,execution_order_seed=100,
                  execution_order_rule='sha256-seeded-candidate-permutation-with-repeat-block-Latin-rotation-v1')
        done=dict(all_planned_cases=1,merged=merged)
        costs=dict(attempts=[paid],physical_transitions_reserved=16,physical_transitions_confirmed=16)
        raw=dict(attempts=[dict(path=phys(rawchild),sha256=sha(rawchild),reserved=64,confirmed=64)],
                 raw_physics_lane_steps_reserved=64,raw_physics_lane_steps_confirmed=64)
        return plan,spec,done,costs,raw,attempt

    def check_receipts(self,args):
        return I.fresh_receipt_integrity(self.root,I.Inputs(self.root),*args[:5])

    def test01_new_namespace_and_draft_refusal(self):
        self.assertEqual((M.PROTOCOL,M.CONTROL_REL,M.SHARED_REL),('ev6','outputs/evaluation_ev6/main','outputs/evaluation_ev6'))
        self.assertIn('evaluation_statistical_case_candidate',M.EVAL_REL)
        self.assertEqual(M.COMPARISON_MODE,'randomized_blocked_distribution')
        if M.EXTERNAL_DEPENDENCIES:
            self.assertEqual(sha(ROOT/M.FRESH_DRIVER_REL),M.EXTERNAL_DEPENDENCIES[M.FRESH_DRIVER_REL])
        else:
            with self.assertRaisesRegex(RuntimeError,'DRAFT_NOT_ADOPTED'):M.verify_external_dependencies(ROOT)
        with self.assertRaisesRegex(RuntimeError,'NOT_ADOPTED'):M.require_adoption(ROOT)
        self.assertFalse((ROOT/'outputs/evaluation_ev6/ADOPTION.json').exists())

    def test02_exact_dependency_bytes_positive_then_tamper(self):
        context,driver=self.dependency_fixture();pins=context['external_dependency_sha256']
        self.assertEqual(M.verify_external_dependencies(self.root,pins),pins)
        driver.write_text(driver.read_text()+'# changed\n')
        with self.assertRaises(RuntimeError):M.verify_external_dependencies(self.root,pins)

    def test03_unknown_missing_path_and_invalid_digest_refuse(self):
        for pins in [{},{'outside.py':'a'*64},{M.FRESH_DRIVER_REL:'not a digest'},
                     {M.FRESH_DRIVER_REL:'a'*64,'../escape':'b'*64}]:
            with self.assertRaises(RuntimeError):M.verify_external_dependencies(self.root,pins)

    def test04_shim_metadata_delegation_and_dispatch_pin(self):
        context,_=self.dependency_fixture()
        plan=R.build_plan(self.root,'ev6_cal','ev6_job',self.root/'metadata.json',context)
        self.assertEqual(plan['dispatch_driver_sha256'],sha(HERE/'raw_evaluate.py'))
        self.assertEqual(plan['source_sha256'][plan['dispatch_driver_relative']],plan['dispatch_driver_sha256'])
        with self.assertRaises(RuntimeError):R.build_plan(self.root,'old','old',self.root/'metadata.json',context)
        context['external_dependency_sha256']={}
        with self.assertRaises(RuntimeError):R.build_plan(self.root,'ev6_cal','ev6_job',self.root/'metadata.json',context)

    def test05_wrong_execute_pin_never_loads_driver(self):
        p=put(self.root/'plan.json',{})
        with patch.object(R,'load_driver',side_effect=AssertionError('must not import')):
            with self.assertRaises(RuntimeError):R.execute(self.root,p,'a'*64)

    def test06_original_catalog_selector_report_numeric_and_routes_ast_preserved(self):
        old=ast.parse((OLD/'main.py').read_text());new=ast.parse((HERE/'main.py').read_text())
        funcs=('catalog_for','select_one','study_report','numeric_stage_audit')
        a={n.name:ast.dump(n,include_attributes=False) for n in old.body if isinstance(n,ast.FunctionDef)}
        b={n.name:ast.dump(n,include_attributes=False) for n in new.body if isinstance(n,ast.FunctionDef)}
        for name in funcs:self.assertEqual(a[name],b[name],name)

    def test07_original_panels_budget_and_wall_anchors_preserved(self):
        self.assertEqual(M.SEEDS,(7000,7001,7002));self.assertEqual(A.LIMIT,16);self.assertEqual(A.REPEATS,4)
        self.assertEqual(A.AUX_CAP,614400)
        for name in ('fresh_main_state','fresh_aux_state'):
            target=M if name=='fresh_main_state' else A
            source=__import__('inspect').getsource(getattr(target,name))
            self.assertIn("old['started_epoch']",source)
        self.assertTrue(M.self_test()['status']=='passed')

    def test08_native_open_scope_does_not_enable_other_families(self):
        put(self.root/M.SHARED_REL/'EVALUATOR_GATE.json',dict(scope_status={'native_open':'PASS'}))
        with patch.object(M,'require_adoption',return_value={}):
            self.assertTrue(M.gate_supports(self.root,'native_open'))
            self.assertFalse(M.gate_supports(self.root,'local'))
            self.assertFalse(M.gate_supports(self.root,'full'))
            self.assertFalse(M.gate_supports(self.root,'native_pick'))

    def test09_fresh_receipt_chain_positive(self):
        self.assertTrue(self.check_receipts(self.receipts())['complete'])

    def test10_w2_rebased_receipts_read_mirrored_relative_files(self):
        self.assertTrue(self.check_receipts(self.receipts(remote=True))['complete'])

    def test11_missing_actual_success_is_incomplete(self):
        args=self.receipts();(args[5]/'SUCCESS.json').unlink()
        self.assertFalse(self.check_receipts(args)['complete'])

    def test12_actual_hook_tamper_or_nonpass_is_incomplete(self):
        args=self.receipts();p=args[5]/'HOOKS.json';hooks=json.loads(p.read_text())
        hooks['phases']['after_policy_load']['unchanged']=False;put(p,hooks)
        self.assertFalse(self.check_receipts(args)['complete'])
        # Even an updated hash cannot turn a failed comparison into PASS.
        sp=args[5]/'SUCCESS.json';s=json.loads(sp.read_text());s['hooks_sha256']=sha(p);put(sp,s)
        self.assertFalse(self.check_receipts(args)['complete'])

    def test13_partial_planned_case_or_parent_attempt_omission_incomplete(self):
        args=list(self.receipts());args[2]['all_planned_cases']=2
        self.assertFalse(self.check_receipts(args)['complete'])
        args[2]['all_planned_cases']=1;args[3]['attempts']=[]
        self.assertFalse(self.check_receipts(args)['complete'])

    def test14_actual_raw_reservation_not_zero_imputed(self):
        args=self.receipts();(args[5]/'raw_initialization_costs.json').unlink()
        self.assertFalse(self.check_receipts(args)['complete'])

    def test15_case_fingerprint_changes_on_hook_arrival_and_tamper(self):
        phase='ev6_cal';tid='ev6_job'
        put(self.root/'outputs/evaluation_ev6/GLOBAL_RESERVATION.json',{'tasks':{tid:{'phase':phase}}})
        before=F.report_fingerprints(self.root)
        p=self.root/f'outputs/pipeline/{phase}/results/{tid}/fresh_cases/key/attempt_0001/HOOKS.json'
        put(p,{'phase':'new'});after=F.report_fingerprints(self.root)
        self.assertNotEqual(before,after)
        put(p,{'phase':'changed'});self.assertNotEqual(after,F.report_fingerprints(self.root))

    def test16_report_requires_all36_and_scope_results_remain_partial(self):
        check=I.protocol_completion_checks([{'task_id':'open','completed_with_checkpoint':True}],True,{'complete':True})
        self.assertFalse(check['all36_training_arms_completed_with_checkpoint'])
        self.assertFalse(I.assessment_gate({}, {}, {}, {}, {})['terminal_evidence_ready'])

    def test17_report_source_pins_are_current_actual_draft_bytes(self):
        for role,(relative,expected) in F.PINS.items():
            self.assertEqual(sha(ROOT/relative),expected,role)

    def test18_finalizer_existing_cpu_regressions(self):
        self.assertEqual(F.self_test()['status'],'PASS')

    @unittest.skipUnless(bool(M.EVAL_SHA and M.EXTERNAL_DEPENDENCIES),'Statistical driver/evaluator not frozen; draft refuses production')
    def test19_actual_driver_plan_rebase_and_shim_execute_metadata_boundary(self):
        # Real driver builder/verify, copied exact source; only adoption and the
        # physical execute body are replaced. No ADOPTION file or simulator is used.
        actual=ROOT/M.FRESH_DRIVER_REL
        self.assertTrue(actual.is_file(),'Fresh driver source must exist for this integration test')
        driver_module=load('actual_driver_for_metadata',actual)
        w1=self.root/'w1';w2=self.root/'w2';w1.mkdir();w2.mkdir()
        relatives={M.FRESH_DRIVER_REL,str(Path(M.FRESH_DRIVER_REL).with_name('case_helpers.py'))}
        relatives.update(relative for relative,_ in driver_module.PINS.values())
        relatives.update(driver_module.SITES)
        if hasattr(driver_module,'DECISION_REL'):relatives.add(driver_module.DECISION_REL)
        relatives.update(str(p.relative_to(ROOT)) for p in actual.parent.glob('templates/*.json'))
        relatives.add(M.BUNDLE_REL+'/raw_evaluate.py')
        source=ROOT/M.EVAL_REL
        relatives.update(str(p.relative_to(ROOT)) for p in source.rglob('*.py'))
        for relative in relatives:
            target=w1/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
        deps={relative:sha(w1/relative) for relative in relatives if relative.startswith('work/')}
        runtime=w1/'work/fixture_adopted_main.py'
        runtime.write_text((HERE/'main.py').read_text()+'\nEXTERNAL_DEPENDENCIES='+repr(deps)+'\n')
        task='ev6_metadata';phase='ev6_calibration'
        panel=put(w1/'work/fixture_panel.json',{'plans':[{'init_config_name':'train/fixture_'+str(i)} for i in range(16)]})
        cp=w1/'work/fixture_checkpoint.pt';cp.write_bytes(b'CPU metadata checkpoint, never loaded')
        config=w1/'work/fixture_config.yml';config.write_text('fixture_only: true\n')
        spec=dict(initialization_comparison_mode=M.COMPARISON_MODE,mode='chain',env_id='SequentialTask-v0',split='calibration',num_envs=16,seed=100,repeats=1,
                  horizon=10,transition_cap=160,task_plan_fp=str(panel),policies={'original':{'checkpoint':str(cp),'config':str(config)}},
                  combinations=[{'combination_id':'original','choices':{}}],
                  output_dir=str(w1/f'outputs/pipeline/{phase}/results/{task}'))
        sp=put(w1/f'outputs/pipeline/{phase}/specs/{task}.json',spec)
        context=dict(operational_script=str(runtime),operational_sha256=sha(runtime),evaluation_source=str(w1/M.EVAL_REL),
                     external_dependency_sha256=deps,fresh_driver_relative=M.FRESH_DRIVER_REL,
                     initialization_comparison_mode=M.COMPARISON_MODE)
        plan=R.build_plan(w1,phase,task,sp,context)
        self.assertEqual(plan['external_dependency_sha256'],deps)
        self.assertEqual(plan['fresh_driver_relative'],M.FRESH_DRIVER_REL)
        self.assertTrue(plan['source_sha256']);self.assertTrue(all(not Path(k).is_absolute() for k in plan['source_sha256']))
        pp=put(sp.with_name(task+'.raw_plan.json'),plan)
        # W2 mirrors exact source bytes, while only physical specs/plans rebase.
        shutil.copytree(w1,w2,dirs_exist_ok=True)
        def rebase(value):
            if isinstance(value,str):return value.replace(str(w1),str(w2))
            if isinstance(value,list):return [rebase(v) for v in value]
            if isinstance(value,dict):return {k:rebase(v) for k,v in value.items()}
            return value
        remote_spec=rebase(spec);rsp=put(w2/sp.relative_to(w1),remote_spec)
        remote_plan=rebase(plan);remote_plan['spec_sha256']=sha(rsp)
        rpp=put(w2/pp.relative_to(w1),remote_plan)
        remote_driver=load('actual_remote_driver_metadata',w2/M.FRESH_DRIVER_REL)
        checked,_=remote_driver.verify(w2,rpp,sha(rpp),admission=False)
        self.assertEqual(checked['root'],str(w2))
        real_import=R.module
        def metadata_import(name,path):
            value=real_import(name,path)
            if Path(path)==w2/M.FRESH_DRIVER_REL:
                value.execute=lambda root,path,digest:value.verify(root,path,digest,admission=False)
            else:
                value.require_adoption=lambda root:{'main_runtime_sha256':sha(path)}
                value.gate_supports=lambda root,scope:scope=='full'
            return value
        with patch.object(R,'module',side_effect=metadata_import):
            result=R.execute(w2,rpp,sha(rpp))
            self.assertEqual(result[0]['spec_sha256'],sha(rsp))
        cp2=w2/cp.relative_to(w1);cp2.write_bytes(b'tampered')
        with self.assertRaises((RuntimeError,ValueError)):remote_driver.verify(w2,rpp,sha(rpp),admission=False)

    def settle_fixture(self,utilizations,stable=.005,wall=1):
        readings=list(utilizations)
        gpu=dict(uuid='GPU-fixture',processes=[],memory_mib=0,utilization_percent=0)
        class Worker:
            def __init__(self):
                self.started=time.monotonic();self.stop_requested=False
                self.args=types.SimpleNamespace(wall_seconds=wall,stable_seconds=stable,gpu_index=0,production_gate='p',health_gate='h')
            def wait(self,seconds):time.sleep(min(seconds,.003))
        def snapshot(index):
            value=readings.pop(0) if len(readings)>1 else readings[0]
            if isinstance(value,dict):return dict(gpu,**value)
            return dict(gpu,utilization_percent=value)
        old=types.SimpleNamespace(gpu_snapshot=snapshot,gate_ok=lambda *args:(True,'fixture'),
                 idle=lambda value:not value['processes'] and value['memory_mib']<256 and value['utilization_percent']<5)
        return Worker(),old,gpu

    def test20_strict_settle_linger_then_idle_and_foreign_refusal(self):
        w,old,gpu=self.settle_fixture([5,5,0,0])
        passed,detail=M.settle_strict_idle(w,old,gpu,'post',max_seconds=.1)
        self.assertTrue(passed);self.assertGreaterEqual(detail['queries'],4)
        w,old,gpu=self.settle_fixture([{'processes':[{'pid':999,'name':'synthetic foreign'}]}])
        self.assertFalse(M.settle_strict_idle(w,old,gpu,'post',max_seconds=.1)[0])

    def test21_real_alarm_bounds_query_and_restores_remaining_outer_timer(self):
        w,old,gpu=self.settle_fixture([0])
        previous=signal.getsignal(signal.SIGALRM)
        def outer(sig,frame):raise AssertionError('outer should not expire in this fixture')
        signal.signal(signal.SIGALRM,outer);signal.setitimer(signal.ITIMER_REAL,.8)
        try:
            self.assertTrue(M.settle_strict_idle(w,old,gpu,'pre',max_seconds=.1)[0])
            remaining,_=signal.getitimer(signal.ITIMER_REAL)
            self.assertGreater(remaining,.5);self.assertLess(remaining,.8)
            self.assertIs(signal.getsignal(signal.SIGALRM),outer)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)
        old.gpu_snapshot=lambda index:time.sleep(1)
        started=time.monotonic()
        self.assertFalse(M.settle_strict_idle(w,old,gpu,'query',max_seconds=.03)[0])
        self.assertLess(time.monotonic()-started,.2)
        w.started=time.monotonic()-2
        self.assertFalse(M.settle_strict_idle(w,old,gpu,'expired',max_seconds=.1)[0])

    def test22_actual_fair_worker_post_cuda_timeout_never_claims(self):
        queue=self.root/'queue.json';put(queue,{'tasks':[]})
        claims=[];state={'math':False};created=[]
        class Worker:
            def __init__(self,args):
                self.args=args;self.args.stable_seconds=0
                self.started=time.monotonic();self.stop_requested=False;self.queue_sha=sha(queue)
                self.state_root=selfroot/'outputs/queue';self.tasks=[];self.polls=0;created.append(self)
            def all_finished(self):self.polls+=1;return self.polls>1
            def wait(self,seconds=None):time.sleep(.001)
            def event(self,*args,**kwargs):pass
            def cuda_smoke(self,gpu):state['math']=True;return True,{}
            def claim(self,gpu):claims.append('should not claim');return None
            def terminate_child(self,*args):pass
        selfroot=self.root
        old=types.ModuleType('codesign_hab.worker');old.Worker=Worker
        old.gate_ok=lambda *args:(True,'fixture')
        old.gpu_snapshot=lambda index:dict(uuid='GPU-fixture',processes=[],memory_mib=0,utilization_percent=5 if state['math'] else 0)
        old.idle=lambda g:not g['processes'] and g['memory_mib']<256 and g['utilization_percent']<5
        package=types.ModuleType('codesign_hab');package.worker=old
        args=types.SimpleNamespace(root=self.root,queue=queue,gpu_index=0,production_gate=Path('p'),health_gate=Path('h'),max_attempts=2,wall_seconds=1)
        original=M.settle_strict_idle
        def bounded(*a,**k):return original(*a,**k,max_seconds=.025)
        with patch.dict(sys.modules,{'codesign_hab':package,'codesign_hab.worker':old}),patch.object(M,'settle_strict_idle',side_effect=bounded):
            self.assertEqual(M.fair_worker(args),0)
        self.assertTrue(state['math']);self.assertEqual(claims,[])
        import fcntl
        with (self.root/'outputs/queue/gpu_locks/GPU-fixture.lock').open('r+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test23_binary_sources_and_state_use_stream_hash_without_decode(self):
        binary=self.root/'checkpoint.pt';binary.write_bytes(b'\x80\xff'+b'x'*(2*1024*1024))
        expected=sha(binary);inputs=I.Inputs(self.root)
        with patch.object(Path,'read_bytes',side_effect=AssertionError('stream required')):
            self.assertEqual(inputs.hash('checkpoint.pt'),expected)
        self.assertEqual(inputs.errors,[])
        args=self.receipts();inputs=I.Inputs(self.root)
        self.assertTrue(I.fresh_receipt_integrity(self.root,inputs,*args[:5])['complete'])
        self.assertEqual(inputs.errors,[])
        binary=args[5]/'snapshots/before_policy_load.snapshot.pt';binary.write_bytes(b'tampered')
        self.assertFalse(self.check_receipts(args)['complete'])
        binary.unlink();self.assertFalse(self.check_receipts(args)['complete'])

    def test24_parent_atomic_commit_and_hook_label_must_remain_current(self):
        args=self.receipts();source=args[2]['merged']['sources'][0]
        p=Path(args[0]['output_dir'])/'episode_commits'/Path(source['commit_path']).name
        p.unlink();self.assertFalse(self.check_receipts(args)['complete'])
        args=self.receipts();p=args[5]/'HOOKS.json';hooks=json.loads(p.read_text())
        hooks['phases']['before_policy_load']['check']='within_child_policy_load_side_effect_invariance'
        put(p,hooks);sp=args[5]/'SUCCESS.json';success=json.loads(sp.read_text())
        success['hooks_sha256']=sha(p);put(sp,success)
        self.assertFalse(self.check_receipts(args)['complete'])

    def update_hooks(self,args,edit):
        path=args[5]/'HOOKS.json';hooks=json.loads(path.read_text());edit(hooks);put(path,hooks)
        sp=args[5]/'SUCCESS.json';success=json.loads(sp.read_text());success['hooks_sha256']=sha(path);put(sp,success)

    def test25_statistical_before_diagnostic_mismatch_is_preserved_not_false_failure(self):
        args=self.receipts()
        def alter(h):
            row=h['phases']['before_policy_load'];row['cross_process_allclose']=False
            row['comparison']={'allclose':False,'num_different_scalars':35,'max_abs_difference':.0199}
        self.update_hooks(args,alter)
        result=self.check_receipts(args)
        self.assertTrue(result['complete'],result)
        self.assertFalse(result['cross_process_trajectory_pairing'])
        hooks=json.loads((args[5]/'HOOKS.json').read_text())
        self.assertFalse(hooks['phases']['before_policy_load']['comparison']['allclose'])
        self.assertNotIn('unchanged',hooks['phases']['before_policy_load'])

    def test26_hard_native_validity_and_old_strict_receipts_refuse(self):
        for alteration in ('hard_false','hard_missing','legacy_unchanged','wrong_mode','diagnostic_incoherent'):
            args=self.receipts()
            def alter(h):
                row=h['phases']['before_policy_load']
                if alteration=='hard_false':row['hard_checks']['actual_build_task_spawn']=False
                elif alteration=='hard_missing':row['hard_checks'].pop('no_native_goal_outcome_filter')
                elif alteration=='legacy_unchanged':row['unchanged']=True
                elif alteration=='wrong_mode':row['comparison_mode']='strict_fixed_reference'
                else:row['cross_process_allclose']=False
            self.update_hooks(args,alter)
            self.assertFalse(self.check_receipts(args)['complete'],alteration)

    def test27_after_policy_load_remains_strict_even_in_statistical_mode(self):
        for field,value in [('unchanged',False),('comparison',{'allclose':False}),
                            ('original_tolerance',{'rtol':.1,'atol':.1}),('comparison_mode','strict_fixed_reference')]:
            args=self.receipts()
            self.update_hooks(args,lambda h:h['phases']['after_policy_load'].__setitem__(field,value))
            self.assertFalse(self.check_receipts(args)['complete'],field)

    def test28_execution_permutation_reference_and_child_mode_are_mandatory(self):
        for change in ('missing_permutation','duplicate_permutation','wrong_reference','old_plan_mode','old_child_mode'):
            args=self.receipts()
            if change=='missing_permutation':args[0].pop('execution_case_keys')
            elif change=='duplicate_permutation':args[0]['execution_case_keys']*=2
            elif change=='wrong_reference':args[0]['reference_case_by_repeat']['0']='unknown'
            elif change=='old_plan_mode':args[0]['comparison_mode']='strict_fixed_reference'
            else:
                child=args[5]/'spec.json';spec=json.loads(child.read_text());spec.pop('initialization_comparison_mode');put(child,spec)
                sp=args[5]/'SUCCESS.json';success=json.loads(sp.read_text());success['child_spec_sha256']=sha(child);put(sp,success)
            self.assertFalse(self.check_receipts(args)['complete'],change)

    def scope_gate(self):
        gate=dict(scope_status={s:'PASS' for s in M.SCOPES},actual_scoped_engineering={})
        for scope in M.SCOPES:
            path=put(self.root/'engineering'/scope/'OUTCOME.json',dict(status='PASS_ENGINEERING_ONLY',scope=scope,
                initialization_comparison_mode=M.COMPARISON_MODE,performance_result=False,cases=M.ENGINEERING_CASE_COUNTS[scope],
                native_success_count=0,alias_confidence_interval=[-1,1]))
            gate['actual_scoped_engineering'][scope]=dict(path=str(path.relative_to(self.root)),host='wulab2',sha256=sha(path))
        return gate

    def test29_all_six_scope_actual_evidence_before_adoption_independent_of_success_quality(self):
        gate=self.scope_gate();M.validate_scope_gate(self.root,gate)
        gate['scope_status']['native_pick']='WAIT'
        with self.assertRaises(RuntimeError):M.validate_scope_gate(self.root,gate)
        gate['scope_status']['native_pick']='PASS';gate['actual_scoped_engineering'].pop('full')
        with self.assertRaises(RuntimeError):M.validate_scope_gate(self.root,gate)

    def test30_scope_actual_source_tamper_old_mode_and_missing_file_refuse(self):
        for failure in ('tamper','old_mode','missing','incomplete_cases'):
            gate=self.scope_gate();entry=gate['actual_scoped_engineering']['local'];path=self.root/entry['path']
            if failure=='missing':path.unlink()
            elif failure=='tamper':path.write_text('{}')
            else:
                receipt=json.loads(path.read_text());receipt['initialization_comparison_mode']='strict_fixed_reference'
                if failure=='incomplete_cases':
                    receipt['initialization_comparison_mode']=M.COMPARISON_MODE;receipt['cases']=1
                put(path,receipt);entry['sha256']=sha(path)
            with self.assertRaises(RuntimeError):M.validate_scope_gate(self.root,gate)

    def test31_shim_refuses_old_main_mode_before_driver_builder(self):
        context,_=self.dependency_fixture();context.pop('initialization_comparison_mode')
        with self.assertRaisesRegex(RuntimeError,'Undeclared statistical comparison mode'):
            R.build_plan(self.root,'ev6_cal','ev6_job',self.root/'metadata.json',context)

    def test32_scope_evidence_host_relative_paths_work_with_verbatim_mirror(self):
        gate=self.scope_gate();M.validate_scope_gate(self.root,gate)
        mirror=self.root/'second_study_root';mirror.mkdir()
        for entry in gate['actual_scoped_engineering'].values():
            source=self.root/entry['path'];target=mirror/entry['path'];target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(source.read_bytes())
        M.validate_scope_gate(mirror,gate)
        entry=gate['actual_scoped_engineering']['local'];entry['path']=str(self.root/entry['path'])
        with self.assertRaises(RuntimeError):M.validate_scope_gate(self.root,gate)
        gate=self.scope_gate();gate['actual_scoped_engineering']['local'].pop('host')
        with self.assertRaises(RuntimeError):M.validate_scope_gate(self.root,gate)

    def test33_scoring_resource_and_native_metrics_ast_and_raw_helpers_bytes_unchanged(self):
        for filename,names in [('fair_analysis.py',('observation_rows','summarize','complete_panel')),
                               ('auxiliary.py',('metrics','mean'))]:
            def funcs(folder):
                return {node.name:ast.dump(node,include_attributes=False) for node in ast.parse((folder/filename).read_text()).body if isinstance(node,ast.FunctionDef)}
            old,new=funcs(OLD),funcs(HERE)
            for name in names:self.assertEqual(old[name],new[name],filename+':'+name)
        self.assertEqual((HERE/'raw_helpers.py').read_bytes(),(OLD/'raw_helpers.py').read_bytes())

    def test34_explicit_old_spec_mode_refused_before_reservation(self):
        with patch.object(M,'reserve_eval_task',side_effect=AssertionError('must not reserve old mode')):
            with self.assertRaisesRegex(RuntimeError,'old/other initialization comparison mode'):
                M.write_eval(self.root,'ev6_cal','ev6_job',{'initialization_comparison_mode':'strict_fixed_reference'},'w1')

    def test35_outcome_dependent_order_or_missing_repeat_yields_incomplete_not_exception(self):
        for mutation in ('uses_outcomes','wrong_order_seed','missing_repeat'):
            args=self.receipts()
            if mutation=='uses_outcomes':args[0]['execution_order_uses_outcomes']=True
            elif mutation=='wrong_order_seed':args[0]['execution_order_seed']=999
            else:args[0]['cases'][0]['original_repeat']=1
            self.assertFalse(self.check_receipts(args)['complete'],mutation)

    def adoption_fixture(self):
        for relative,digest in M.EXTERNAL_DEPENDENCIES.items():
            target=self.root/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/relative).read_bytes())
            self.assertEqual(sha(target),digest)
        for name in M.BUNDLE_FILES:
            target=self.root/M.BUNDLE_REL/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((HERE/name).read_bytes())
        target=self.root/M.EVAL_REL/'codesign_hab/evaluate.py';target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/M.EVAL_REL/'codesign_hab/evaluate.py').read_bytes())
        gate=self.scope_gate();gate.update(status='ROOT_ADOPTED_PROTOCOL',evaluation_source_sha256=M.EVAL_SHA,
            initialization_comparison_mode=M.COMPARISON_MODE,cross_process_trajectory_pairing=False)
        gp=put(self.root/M.SHARED_REL/'EVALUATOR_GATE.json',gate)
        bp=put(self.root/M.SHARED_REL/'BUDGET_BASE.json',{'protocol':M.PROTOCOL,'synthetic_fixture_only':True})
        adoption=dict(protocol=M.PROTOCOL,main_runtime_sha256=sha(HERE/'main.py'),evaluation_source_sha256=M.EVAL_SHA,
            fresh_process_per_case=True,initialization_comparison_mode=M.COMPARISON_MODE,cross_process_trajectory_pairing=False,
            statistical_protocol_decision_sha256=M.STATISTICAL_DECISION_SHA,per_family_evidence_reviewed_by_root=True,
            original_coordinators_retired=True,production_raw_initialization_accounting_reviewed=True,
            external_dependency_sha256=M.EXTERNAL_DEPENDENCIES,
            runtime_bundle_sha256={n:sha(HERE/n) for n in M.BUNDLE_FILES},gate_sha256=sha(gp),budget_base_sha256=sha(bp))
        ap=put(self.root/M.SHARED_REL/'ADOPTION.json',adoption)
        return ap,adoption,gp,gate

    @unittest.skipUnless(bool(M.EVAL_SHA and M.EXTERNAL_DEPENDENCIES),'Frozen statistical dependency bytes required')
    def test36_actual_require_adoption_checks_statistical_declarations_and_decision(self):
        ap,adoption,_,_=self.adoption_fixture()
        self.assertEqual(M.require_adoption(self.root),adoption)
        for field,value in [('initialization_comparison_mode','strict_fixed_reference'),
                            ('cross_process_trajectory_pairing',True),('statistical_protocol_decision_sha256','0'*64),
                            ('per_family_evidence_reviewed_by_root',False)]:
            wrong=dict(adoption);wrong[field]=value;put(ap,wrong)
            with self.assertRaises(RuntimeError):M.require_adoption(self.root)
        put(ap,adoption);(self.root/M.STATISTICAL_DECISION_REL).write_text('{}')
        with self.assertRaises(RuntimeError):M.require_adoption(self.root)

    @unittest.skipUnless(bool(M.EVAL_SHA and M.EXTERNAL_DEPENDENCIES),'Frozen statistical dependency bytes required')
    def test37_actual_require_adoption_cannot_splice_open_only_or_old_gate(self):
        ap,adoption,gp,gate=self.adoption_fixture()
        for change in ('one_scope_wait','old_mode'):
            wrong=copy.deepcopy(gate)
            if change=='one_scope_wait':wrong['scope_status']['full']='WAIT'
            else:wrong['initialization_comparison_mode']='strict_fixed_reference'
            put(gp,wrong);put(ap,dict(adoption,gate_sha256=sha(gp)))
            with self.assertRaises(RuntimeError):M.require_adoption(self.root)


    def test38_actual_calibration_host_assignment_preserves_specs_and_full_hosts(self):
        captured=[]
        local=types.SimpleNamespace(make_local_panel=lambda *a,**k:None)
        def write(root,phase,tid,spec,host):
            captured.append((spec,host));return {'task_id':tid}
        for family in ('local','full'):
            for seed in M.SEEDS:
                with patch.object(M,'imports',return_value=(None,local)),patch.object(M,'catalog_for',return_value=({},[{'combination_id':'fixture'}],{})),patch.object(M,'write_eval',side_effect=write):
                    item=M.study_calibration(self.root,family,seed,[])
                spec,host=captured[-1]
                expected=('w1' if seed==7000 else 'w2') if family=='local' else ('w1' if seed==7001 else 'w2')
                self.assertEqual(host,expected);self.assertEqual(item['host'],expected)
                self.assertEqual(spec['seed'],88000);self.assertEqual(spec['transition_cap'],500000 if family=='local' else 8000000)
                self.assertEqual(spec['repeats'],4 if family=='local' else 1)
                if family=='local':self.assertEqual(spec['spawn_data_fp'],str(M.open_spawn(self.root,'train')))

    def test39_actual_final_host_assignment_preserves_panels_and_budget(self):
        local=types.SimpleNamespace(make_local_panel=lambda *a,**k:None)
        selection=put(self.root/'fixture_selection.json',dict(queries=[{'selected':{'combination_id':'fixture'}}],baselines={}))
        record=dict(selection=str(selection),selection_sha256=sha(selection))
        captured=[]
        def write(root,phase,tid,spec,host):
            captured.append((spec,host));return {'task_id':tid}
        for family in ('local','full'):
            for seed in M.SEEDS:
                with patch.object(M,'imports',return_value=(None,local)),patch.object(M,'catalog_for',return_value=({},[{'combination_id':'fixture'}],{})),patch.object(M,'write_eval',side_effect=write):
                    _,inventory=M.study_final(self.root,family,seed,[],record)
                rows=captured[-4:]
                self.assertEqual(len(inventory),4)
                for batch,(spec,host) in enumerate(rows):
                    expected=('w1' if seed==7000 else 'w2') if family=='local' else ('w1' if (seed+batch)%2==1 else 'w2')
                    self.assertEqual(host,expected);self.assertEqual(inventory[batch]['host'],expected)
                    self.assertEqual(spec['seed'],99000+1000*batch);self.assertEqual(spec['transition_cap'],125000 if family=='local' else 708333)
                    self.assertEqual(spec['repeats'],1)
                    if family=='local':self.assertEqual(spec['spawn_data_fp'],str(M.open_spawn(self.root,'val')))

    def test40_prepare_uses_pinned_mirror_helper_and_rejects_tamper(self):
        helper=self.root/M.STATUS_REPORT_REL;helper.parent.mkdir(parents=True);helper.write_bytes((ROOT/M.STATUS_REPORT_REL).read_bytes())
        source=self.root/M.EVAL_REL;ep=source/'codesign_hab/evaluate.py';ep.parent.mkdir(parents=True);ep.write_text('# CPU metadata only\n')
        raw=self.root/M.BUNDLE_REL/'raw_evaluate.py';raw.parent.mkdir(parents=True,exist_ok=True);raw.write_bytes((HERE/'raw_evaluate.py').read_bytes())
        original=dict(evaluation_source_hashes={'codesign_hab/evaluate.py':sha(ep)},status_report_module='old_helper.py',status_report_sha256='old',wall_allowance_seconds=604800)
        put(self.root/'outputs/pipeline/PIPELINE_PLAN.json',original)
        put(self.root/M.SHARED_REL/'ADOPTION.json',{'runtime_bundle_sha256':{}})
        with patch.object(M,'require_adoption',return_value={}),patch.object(M,'EVAL_SHA',sha(ep)),patch.object(M,'verify_external_dependencies',return_value={}):
            plan=M.prepare(self.root)
            self.assertEqual(plan['status_report_module'],str(helper));self.assertEqual(plan['status_report_sha256'],M.STATUS_REPORT_SHA)
            self.assertEqual(plan['wall_allowance_seconds'],604800)
            helper.write_text('tampered')
            with self.assertRaisesRegex(RuntimeError,'mirror-aware status helper'):M.prepare(self.root)
        # No other scientific algorithm body changes beyond the two host assignments.
        def functions(folder):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse((folder/'main.py').read_text()).body if isinstance(n,ast.FunctionDef)}
        expected=(OLD/'main.py').read_text()
        expected=expected.replace("host='w1' if family=='local' or seed==7001 else 'w2'", "host=('w1' if seed==7000 else 'w2') if family=='local' else ('w1' if seed==7001 else 'w2')")
        expected=expected.replace("host='w1' if family=='local' or (seed+batch)%2==1 else 'w2'", "host=('w1' if seed==7000 else 'w2') if family=='local' else ('w1' if (seed+batch)%2==1 else 'w2')")
        prior={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(expected).body if isinstance(n,ast.FunctionDef)}
        actual=functions(HERE)
        for name in ('study_calibration','study_final'):self.assertEqual(actual[name],prior[name],name)

if __name__=='__main__':unittest.main(verbosity=2)
