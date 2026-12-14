"""Temporary metadata/source/control-flow tests. No physics, inference or VAL."""
import copy
import csv
import datetime as dt
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
M=module('family_runner_cpu',HERE/'run.py');C=module('family_capture_cpu',HERE/'capture_state.py')
REAL_ROOT=M.ROOT

def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
def status():return {'fresh_complete_inventory':True,'generated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
    'totals':{'engineering_reserved':101089},'cost_sources':[]}

class Checks(unittest.TestCase):
    def test_default_inspects_only_no_simulator_import_or_production_output(self):
        result=subprocess.run([sys.executable,'-B',str(HERE/'run.py')],capture_output=True,text=True,check=True)
        self.assertFalse(json.loads(result.stdout)['production_ready'])
        self.assertFalse((REAL_ROOT/M.OUT/'ADMISSION.json').exists())
        for name in ('torch','mani_skill','sapien'):self.assertNotIn(name,sys.modules)

    def test_actual_frozen_metadata_plan_all_six_scopes_and_exact_site_byte_pins(self):
        plan=M.verify(M.sha(HERE/'PLAN.json'));self.assertEqual(set(plan['entries']),set(M.SCOPES))
        self.assertEqual(sum(e['control_cap'] for e in plan['entries'].values()),173824)
        for rel in plan['raw_initialization_call_sites']:
            self.assertEqual(plan['source_sha256'][str(REAL_ROOT/rel)],M.sha(REAL_ROOT/rel))
        self.assertEqual(plan['entries']['native_place']['control_cap'],256)
        spec=M.read(plan['entries']['native_place']['spec']);self.assertIn('place.pt',spec['spawn_data_fp'])
        self.assertNotIn('ADOPTION',json.dumps(plan));self.assertTrue(plan['no_production_adoption_or_scope_gate_written'])

    def test_actual_stage_audit_source_tamper_or_missing_pin_is_refused(self):
        # Real source bytes in a temporary independent tree; canonical source is untouched.
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/M.BUNDLE/'main.py';path.parent.mkdir(parents=True)
            path.write_bytes((REAL_ROOT/M.BUNDLE/'main.py').read_bytes())
            plan={'source_sha256':{str(path):M.sha(path)}}
            with patch.object(M,'ROOT',root):
                M.verify_source_pins(plan)
                path.write_text(path.read_text()+'\n# metadata-only tamper fixture\n')
                with self.assertRaisesRegex(ValueError,'Pinned engineering source/input changed'):
                    M.verify_source_pins(plan)
                with self.assertRaisesRegex(ValueError,'stage-accounting implementation must be pinned'):
                    M.verify_source_pins({'source_sha256':{}})

    def test_native_wrong_env_parent_horizon_or_split_refused(self):
        plan=M.read(HERE/'PLAN.json');original=M.read(plan['entries']['native_pick']['spec'])
        for fields in ({'env_id':'PlaceSubtaskTrain-v0'},{'horizon':200},{'split':'test'},{'transition_cap':512}):
            with self.assertRaises(ValueError):M.validate_spec('native_pick',dict(original,**fields),REAL_ROOT)
        bad=copy.deepcopy(original);bad['policies'][next(iter(bad['policies']))]['checkpoint']='not released'
        with self.assertRaises(ValueError):M.validate_spec('native_pick',bad,REAL_ROOT)

    def test_full_navigation_semantics_and_original_parent_tuple_are_fixed(self):
        p=M.read(HERE/'PLAN.json');spec=M.read(p['entries']['full']['spec']);M.validate_spec('full',spec,REAL_ROOT)
        bad=copy.deepcopy(spec);bad['env_kwargs']['task_cfgs']['navigate']['ignore_arm_checkers']=False
        with self.assertRaises(ValueError):M.validate_spec('full',bad,REAL_ROOT)
        bad=copy.deepcopy(spec);bad['combinations'][1]['choices']['pick']='trained_policy'
        with self.assertRaises(ValueError):M.validate_spec('full',bad,REAL_ROOT)

    def test_unknown_stale_future_or_remote_costs_and_original_cap_refused(self):
        for fields in ({'generated_utc':None},{'generated_utc':'2000-01-01T00:00:00+00:00'},
                       {'generated_utc':'2099-01-01T00:00:00+00:00'},{'remote_error':'offline'},
                       {'fresh_complete_inventory':False},{'provenance_conflicts':['duplicate']}):
            with self.assertRaises(ValueError):M.reservation_upper(dict(status(),**fields),{'jobs':{}},256)
        with self.assertRaises(ValueError):M.reservation_upper(status(),{'jobs':{}},1000000)

    def test_full_cumulative_reservation_not_extra_cap_after_partial_cost(self):
        ledger={'jobs':{'x':{'provenance_id':'p','cap':256}}};s=status()
        with self.assertRaises(ValueError):M.reservation_upper(s,ledger,256)
        s['cost_sources']=[{'provenance_id':'p','values':{'reserved':128}}]
        s['totals']['engineering_reserved']+=128
        self.assertEqual(M.reservation_upper(s,ledger,256),101089+256+256+2560)

    def test_real_reserve_writes_once_and_does_not_touch_production_adoption(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);specp=root/'spec.json';spec={'output_dir':str(root/M.OUT/'open/evaluation'),'transition_cap':256};put(specp,spec)
            plan={'protocol':'family-engineering-only-v2','entries':{'native_open':{'spec':str(specp)}}}
            put(root/'outputs/STATUS.json',status());put(root/'outputs/cost_provenance.json',{'sources':[]})
            (root/'outputs/cost_provenance.lock').touch()
            with patch.object(M,'ROOT',root):
                out=M.reserve(plan,'native_open',{'fixture':True},{'status':'PASS_SYNTHETIC'})
                with self.assertRaises(ValueError):M.reserve(plan,'native_open',{}, {})
            self.assertEqual(M.read(out/'evaluation/costs.json')['physical_transitions_reserved'],0)
            reg=M.read(root/'outputs/cost_provenance.json')['sources'];self.assertEqual(len(reg),1)
            self.assertEqual(reg[0]['category'],'engineering_evaluation');self.assertEqual(reg[0]['host'],'wulab1')
            self.assertFalse((root/'outputs/evaluation_ev4/ADOPTION.json').exists())
            self.assertTrue(M.read(out/'ADMISSION.json')['production_adoption_created'] is False)

    def test_original_tolerances_shapes_nonfinite_and_controller_history_comparison(self):
        self.assertTrue(C.compare_values({'qpos':[0.,1.]},{'qpos':[0.,1.]})['allclose'])
        self.assertFalse(C.compare_values([0.0001],[0.])['allclose'])
        self.assertFalse(C.compare_values([float('nan')],[0.])['allclose'])
        self.assertFalse(C.compare_values([1],[1,2])['allclose'])
        self.assertFalse(C.compare_values({'history':[1]},{'history':[2]})['allclose'])

    def test_trace_calls_capture_at_exact_initial_line_without_any_step(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'fake_evaluator.py';code='\n'*191+'def run():\n    value=1\n    return value\n'
            path.write_text(code);ns={};exec(compile(code,str(path),'exec'),ns);seen=[]
            raw=SimpleNamespace(global_trace=lambda *args:None);tr=M.InitialTrace(path,raw,lambda f:seen.append(f.f_lineno))
            old=sys.gettrace()
            try:sys.settrace(tr.global_trace);self.assertEqual(ns['run'](),1)
            finally:sys.settrace(old)
            self.assertEqual(seen,[193])

    def test_real_existing_lock_reader_used_before_any_native_import(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);uuid='GPU-CPU-ENGINEERING';lock=root/f'outputs/queue/gpu_locks/{uuid}.lock';lock.parent.mkdir(parents=True);lock.touch()
            for name in ('production','gpu0'):put(root/f'outputs/gates/{name}.json',{'fixture':True})
            H=module('family_cpu_real_lock',REAL_ROOT/M.BUNDLE/'raw_helpers.py')
            W=SimpleNamespace(gate_ok=lambda *a:(True,'fixture'),gpu_snapshot=lambda n:{'uuid':uuid},idle=lambda x:True)
            with lock.open('r+') as f,patch.object(M,'ROOT',root),patch.object(M.socket,'gethostname',return_value='wulab1'),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':uuid}),patch.object(M,'module',side_effect=lambda name,p:H if name=='family_lock_helper' else W):
                fcntl.flock(f,fcntl.LOCK_EX);value=M.admission({},0)
            self.assertEqual(value['gpu_uuid'],uuid)

    def finalize_fixture(self,root,scope='native_open',handoffs=()):
        repeats=4 if scope.startswith('native_') else 1;out=root/'owned';ev=out/'evaluation';ev.mkdir(parents=True)
        spec={'combinations':[{'combination_id':'a'},{'combination_id':'b'}],'repeats':repeats,'output_dir':str(ev)}
        sp=root/'spec.json';put(sp,spec)
        plan={'source':str(REAL_ROOT/'work/evaluator_reconfigure_candidate_20261206_v1/evaluation_source'),
            'entries':{scope:{'spec':str(sp),'control_cap':M.CAPS[scope],'raw_cap':1280}}}
        put(ev/'costs.json',{'status':'completed','physical_transitions_reserved':32,'physical_transitions_confirmed':32,'gradient_updates':0,'finished_combinations':['a','b']})
        put(out/'raw_initialization_costs.json',{'status':'completed','raw_physics_lane_steps_reserved':16,'raw_physics_lane_steps_confirmed':16})
        put(out/'COMPARISONS.json',[{'same_spawn':True,'basic_physics':{'allclose':True},'controller_history_observation':{'allclose':True}} for _ in range(repeats)])
        with (ev/'episodes.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['split','combination_id','episode_id','success','duration_steps','contact_cost']);writer.writeheader()
            for cid in ('a','b'):
                for i in range(16*repeats):writer.writerow(dict(split='engineering',combination_id=cid,episode_id=str(i),success=0,duration_steps=2,contact_cost=0))
        with (ev/'stages.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['split','combination_id','episode_id','stage_id','duration_steps','contact_cost']);writer.writeheader()
            for cid in ('a','b'):
                for i in range(16*repeats):writer.writerow(dict(split='engineering',combination_id=cid,episode_id=str(i),stage_id=0,duration_steps=2,contact_cost=0))
        (ev/'handoffs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in handoffs))
        return plan,out

    def test_actual_stage_audit_and_episode_parser_complete_native_result(self):
        with tempfile.TemporaryDirectory() as td:
            plan,out=self.finalize_fixture(Path(td));result=M.finalize_checks(plan,'native_open')
            self.assertEqual(result['status'],'PASS_ENGINEERING_ONLY');self.assertFalse(result['performance_result'])
            self.assertFalse(result['production_scope_gate_written']);self.assertEqual(result['stage_accounting']['mismatches'],0)
            p=out/'evaluation/stages.csv';p.write_text(p.read_text().replace(',2,0',',3,0',1))
            with self.assertRaises(ValueError):M.finalize_checks(plan,'native_open')

    def test_chain_cannot_pass_without_all_required_actual_handoffs_and_stages(self):
        with tempfile.TemporaryDirectory() as td:
            plan,_=self.finalize_fixture(Path(td),'full')
            with self.assertRaisesRegex(ValueError,'handoff types not observed'):M.finalize_checks(plan,'full')

    def test_chain_dependencies_are_actual_scoped_current_engineering_receipts(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);receipts={}
            for m in ('open','pick'):
                input_path=root/(m+'.json');put(input_path,{'synthetic':True})
                value={'status':'PASS_ENGINEERING_ONLY','scope':'native_'+m,'performance_result':False,
                    'plan_sha256':M.sha(HERE/'PLAN.json'),'input_sha256':{str(input_path):M.sha(input_path)}}
                put(root/M.OUT/m/'RESULT.json',value)
            with patch.object(M,'ROOT',root):
                self.assertEqual(len(M.engineering_dependencies({},'local')),2)
                with self.assertRaises(FileNotFoundError):M.engineering_dependencies({},'full')
                put(root/'open.json',{'changed':True})
                with self.assertRaises(ValueError):M.engineering_dependencies({},'local')

    def test_real_cpu_child_session_is_stopped_on_synthetic_foreign_gpu_notice(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'owned';out.mkdir();(out/'evaluation').mkdir()
            put(out/'evaluation/costs.json',{'physical_transitions_reserved':0})
            owned_python=root/'work/env/bin/python';owned_python.parent.mkdir(parents=True);owned_python.symlink_to(sys.executable)
            real_python=sys.executable;real_popen=subprocess.Popen;children=[]
            def cpu_child(*args,**kwargs):
                child=real_popen([real_python,'-c','import time; time.sleep(60)'],start_new_session=True,
                    stdout=kwargs.get('stdout'),stderr=kwargs.get('stderr'));children.append(child);return child
            worker=SimpleNamespace(gpu_snapshot=lambda i:{'uuid':'GPU-SYNTHETIC','processes':[{'pid':1}]},own_group=lambda *args:False)
            plan={'entries':{'native_open':{'wall_seconds':900,'raw_cap':1280}}}
            receipt={'gpu_uuid':'GPU-SYNTHETIC','uuid_lock':{'inherited_fds':[]}}
            with patch.object(M,'ROOT',root),patch.object(M.sys,'executable',str(owned_python)),                 patch.object(M,'actual_diagnostic_gate',return_value={'fixture':True}),patch.object(M,'admission',return_value=receipt),                 patch.object(M,'reserve',return_value=out),patch.object(M,'module',return_value=worker),                 patch.object(M.subprocess,'Popen',side_effect=cpu_child):
                with self.assertRaisesRegex(ValueError,'Foreign GPU workload'):M.execute(plan,'native_open',0)
            self.assertEqual(len(children),1);self.assertIsNotNone(children[0].poll())
            self.assertEqual(M.read(out/'RESULT.json')['status'],'FAILED_OR_PARTIAL')
            self.assertEqual(M.read(out/'evaluation/costs.json')['physical_transitions_reserved'],0)

    def test_serialized_snapshot_stream_refuses_before_over_cap_and_preserves_partial(self):
        import io
        stream=io.BytesIO();writer=C.BoundedSnapshotWriter(stream,5)
        self.assertEqual(writer.write(b'abc'),3)
        with self.assertRaises(ValueError):writer.write(b'123')
        self.assertEqual(stream.getvalue(),b'abc');self.assertEqual(writer.tell(),3)

    def test_engineering_entry_has_no_production_adoption_dependency(self):
        import ast
        source=(HERE/'run.py').read_text();tree=ast.parse(source)
        calls=[x.func.attr for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)]
        self.assertNotIn('require_adoption',calls);self.assertNotIn('gate_supports',calls)
        self.assertIn('ledger_start',calls);self.assertIn('RawPhysicsCounter',calls)
        self.assertNotIn('torch',sys.modules)

if __name__=='__main__':unittest.main(verbosity=2)
