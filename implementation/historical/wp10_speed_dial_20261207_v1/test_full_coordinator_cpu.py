"""Synthetic metadata/actual pure-join tests. No study outcomes, SSH or Env."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import copy
import importlib.util
import json
import tempfile
import time
import unittest

HERE=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
f=load('wp10_full_cpu',HERE/'full_coordinator.py')
t=load('wp10_pilot_fixtures_for_full',HERE/'test_pilot_integration_cpu.py')
p=t.p
f._PILOT=p


class Tests(unittest.TestCase):
    def fixture(self,root):
        study=t.FakeStudy(root)
        study.prepare()
        for name in('full_coordinator.py','test_full_coordinator_cpu.py','analysis.py','val_panels.py','test_speed_val_panels_cpu.py'):
            (study.here/name).write_text('# synthetic immutable continuation\n')
        t.put(root/f.CHAIN_TEMPLATE_REL,dict(task_plan_fp=str(root/'TRAIN16.json'),spawn_data_fp=str(root/'bank.pt')))
        t.put(root/'outputs/wp10a_pooled_catalogue_20261207_v1/panels/PANELS_MANIFEST.json',dict(synthetic_metadata=True))
        join=root/f.JOIN_REL;join.parent.mkdir(parents=True);join.write_text('# synthetic immutable join\n')
        return study

    def patched(self,study):
        return mock.patch.multiple(f,ROOT=study.root,OUT=study.out,HERE=study.here,
            VAL_TOOL_SHA=p.sha(study.here/'val_panels.py'),JOIN_SHA=p.sha(study.root/f.JOIN_REL))

    def test01_full_prepare_inherits_window_no_physical_tasks_and_needs_admission(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td))
            with s.patched(),self.patched(s),mock.patch.object(f,'analysis',return_value=SimpleNamespace(PINS={})),mock.patch('builtins.print'):
                result=f.prepare();plan=p.read(s.out/'PLAN_FULL.json')
                self.assertEqual(plan['deadline_epoch'],p.read(s.out/'PLAN_P1.json')['deadline_epoch'])
                self.assertEqual((plan['control_cap'],plan['raw_lane_tick_cap']),(755200,107520))
                self.assertFalse((s.root/'outputs/pipeline/ev6_wp10_p2').exists())
                self.assertEqual(p.read(s.out/'STATE.json')['phase'],'PREPARED_NOT_LAUNCHED')
                with self.assertRaises(FileNotFoundError):f.verify('0'*64)
                self.assertEqual(result['status'],'PREPARED_NOT_LAUNCHED')
            for q,before in s.before.items():self.assertEqual(q.read_bytes(),before)

    def test02_actual_P2_factory_all10_new32_and_no_raw_alias_episode(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td));plan=dict(deadline_epoch=time.time()+1000,source_sha256={})
            t.put(s.out/'PLAN_FULL.json',plan)
            with s.patched(),self.patched(s):
                records=[(mid,b,p.native_spec(mid,b,[c for c in p.candidate_configs(mid)if not c.endswith('_raw_control')]))for mid in('open','pick')for b in(2,3)]
                phase,items=f.build_phase(s.main,s.driver,'P2',records,plan)
                self.assertEqual(sum(x['episodes']for x in items),320)
                self.assertEqual(sum(x['cap']for x in items),64000)
                self.assertEqual(sum(x['raw_cap']for x in items),15360)
                for item in items:
                    sp=p.read(s.root/f'outputs/pipeline/{phase}/specs/{item["task_id"]}.json')
                    self.assertEqual(len(sp['policies']),6)
                    self.assertFalse(any(c['candidate_id'].endswith('_raw_control')for c in sp['combinations']))
                    self.assertLessEqual(sp['wall_seconds'],1000)
                ledger=p.read(s.out/'RESERVATIONS.json')
                self.assertEqual(sum(x['control_cap']for x in ledger['phases'].values()),76800+64000)
            for q,before in s.before.items():self.assertEqual(q.read_bytes(),before)

    def test03_chain_full12_library_native_limits_and_new_test_identity(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td))
            with s.patched(),self.patched(s):
                cid='open_original__scale0.8|pick_original__smooth0.5'
                a=f.chain_spec([cid],3);b=f.chain_spec([cid],2,panel='/NEW64/b2.json',spawn='/bank.pt',seed=105000,split='test')
                self.assertEqual(len(a['policies']),12)
                self.assertEqual(list(a['policies']),list(b['policies']))
                self.assertEqual((a['seed'],a['horizon'],a['transition_cap'],a['repeats']),(88003,400,6400,1))
                self.assertEqual((b['seed'],b['split'],b['task_plan_fp']),(105000,'test','/NEW64/b2.json'))
                self.assertEqual(a['combinations'][0]['choices'],dict(open='open_original__scale0.8',pick='pick_original__smooth0.5'))

    def test04_shared_ledger_rejects_any_new_cap_refill(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td))
            with s.patched(),self.patched(s):
                fake=[dict(cap=64001,raw_cap=0,episodes=1)]
                with mock.patch.object(p,'create_task',return_value=({},fake[0])):
                    with self.assertRaises(AssertionError):f.build_phase(s.main,s.driver,'P2',[('open',2,{})],dict(deadline_epoch=time.time()+100))
                self.assertFalse((s.out/'PLAN_P2.json').exists())

    def test05_actual_stage_join_failure_and_zero_action_entry_retained(self):
        cid='open_original__scale1.0|pick_original__scale0.8';seed=88000
        scenarios=[dict(lane=i,build_index=i,task_plan_index=0,build_config_name=f'scene{i%3}',init_config_name=f'init{i}')for i in range(16)]
        eps=[];stages=[];hands=[];diags=[]
        for i in range(16):
            eid=f'{seed}:{i}:{i}:0';opened=i!=0;pick_success=i>1
            ta=3;tb=0 if i<2 else 4;ca=2.;cb=0. if i<2 else 1.
            eps.append(dict(episode_id=eid,combination_id=cid,seed=seed,split='calibration',success=int(pick_success),duration_steps=ta+tb,contact_cost=ca+cb))
            stages.append(dict(episode_id=eid,combination_id=cid,split='calibration',stage_id=0,stage_type='open',completed=opened,duration_steps=ta,contact_cost=ca))
            if opened:
                stages.append(dict(episode_id=eid,combination_id=cid,split='calibration',stage_id=1,stage_type='pick',completed=pick_success,duration_steps=tb,contact_cost=cb))
                hands.append(dict(combination_id=cid,repeat=0,lane=i,stage=0,next_stage=1,stage_type='open',reset_between_skills=False,observation_history_reset=False,total_duration_steps=ta,total_contact_cost=ca))
            diags.append(dict(episode_id=eid,timeout_failure=not pick_success,contact_failure=False))
        commit=dict(combination_id=cid,repeat=0,episodes=eps,stages=stages,handoffs=hands,native_terminal_diagnostics=diags)
        out=f.join_chain_commit(commit,scenarios,dict(seed=seed,split='calibration'),dict(batch=0))
        self.assertEqual(len(out),16)
        self.assertFalse(out[0]['pick_present']);self.assertEqual((out[0]['T'],out[0]['C']),(3,2.))
        self.assertTrue(out[1]['pick_present']);self.assertFalse(out[1]['pick_success']);self.assertEqual(out[1]['pick_T'],0)
        self.assertEqual(out[2]['T'],out[2]['open_T']+out[2]['pick_T'])
        bad=copy.deepcopy(commit);bad['handoffs']=bad['handoffs'][1:]
        with self.assertRaises(Exception):f.join_chain_commit(bad,scenarios,dict(seed=seed,split='calibration'),dict(batch=0))

    def test06_VAL_layout_mismatch_fails_before_join(self):
        scenarios=[dict(lane=i,build_index=i,task_plan_index=0,build_config_name='A',init_config_name=str(i))for i in range(16)]
        wrong=copy.deepcopy(scenarios);wrong[0]['init_config_name']='foreign'
        with self.assertRaises(AssertionError):f.join_chain_commit({},scenarios,dict(seed=1,split='test'),dict(batch=0),wrong)

    def test07_missing_paid_counter_stays_unknown_not_zero(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td))
            with s.patched(),self.patched(s):
                report=f.cost_report()
                self.assertFalse(report['all_counters_present'])
                self.assertIsNone(report['totals']['confirmed'])
                self.assertTrue(all(x['reserved']is None for x in report['sources']))
                self.assertEqual(report['declared_control_reservation'],76800)

    def test08_analysis_normalized_native_merge_no_duplicate_process_blocks(self):
        a={m:{m+'_original__scale1.0':[dict(batch=b,lane=i)for b in(0,1)for i in range(16)]}for m in('open','pick')}
        b={m:{m+'_original__scale1.0':[dict(batch=b,lane=i)for b in(2,3)for i in range(16)]}for m in('open','pick')}
        out=f.merge_native(a,b)
        self.assertEqual(len(out['open']['open_original__scale1.0']),64)
        self.assertEqual(len(a['open']['open_original__scale1.0']),32)
        self.assertEqual({(r['batch'],r['lane'])for r in out['pick']['pick_original__scale1.0']},{(b,i)for b in range(4)for i in range(16)})

    def test09_P4_and_P5_gate_order_actual_source_ast(self):
        import ast
        tree=ast.parse((HERE/'full_coordinator.py').read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='run')
        calls=[n for n in ast.walk(run)if isinstance(n,ast.Call)]
        def lines(part):return [n.lineno for n in calls if part in ast.unparse(n.func)]
        p4=[n.lineno for n in calls if ast.unparse(n.func)=='freeze'and n.args and 'PLAN_P4' in ast.unparse(n.args[0])][0]
        choice=[n.lineno for n in calls if ast.unparse(n.func)=='freeze'and n.args and 'FROZEN_CHOICES' in ast.unparse(n.args[0])][0]
        self.assertLess(p4,lines('freeze_analysis')[0]);self.assertLess(choice,lines('tool.prepare')[0])
        p5=[n.lineno for n in calls if ast.unparse(n.func)=='build_phase'and len(n.args)>2 and ast.literal_eval(n.args[2])=='P5'][0]
        self.assertLess(choice,p5)

    def test10_positive_whole_flow_seals_choices_before_panels_and_scores_same_union(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td));events=[]
            plan=dict(deadline_epoch=time.time()+1000,source_sha256={},p1_plan_sha256='f'*64,
                P4=dict(TRAIN_only=True),P5=dict(wp10a_manifest_path='/synthetic/pooled',wp10a_manifest_sha256='e'*64))
            t.put(s.out/'PLAN_FULL.json',plan);t.put(s.out/'STATE.json',dict(phase='PREPARED_NOT_LAUNCHED'))
            def rows(blocks):return {m:{c:[dict(batch=b,lane=i)for b in blocks for i in range(16)]for c in p.candidate_configs(m)if not c.endswith('_raw_control')}for m in('open','pick')}
            t.put(s.out/'P1_NATIVE_ROWS.json',rows((0,1)))
            cids=['open_original__scale1.0|pick_original__scale1.0','open_original__scale0.8|pick_original__scale0.8']
            def build(main,driver,stage,records,inplan):
                events.append(('build',stage));t.put(s.out/f'PLAN_{stage}.json',dict(synthetic=True));return 'fake_'+stage,[]
            def selected(mid,groups):return dict(selected_candidate_ids=[mid+'_original__scale1.0',mid+'_original__scale0.8'])
            ps=SimpleNamespace(select_library=selected,sparse_graph=lambda *args:dict(status='FIXED_METADATA_DESIGN',edges=[dict(combination_id=c)for c in cids]))
            def freeze_analysis(*args,**kwargs):
                self.assertTrue((s.out/'PLAN_P4.json').exists());events.append(('fit','TRAIN'));return dict(validation_combinations=cids,choices=[dict(fixed=True)])
            a=SimpleNamespace(_native=lambda r:r,validate_bank=lambda rows,n: self.assertEqual(len(rows),n),freeze_analysis=freeze_analysis,
                write_pilot_report=lambda *args:events.append(('publish','P1')),
                write_train_outputs=lambda *args:events.append(('publish','TRAIN')),score_validation=lambda banks,frozen,**kw:dict(protocol='test',subjects=sorted(banks)),render=lambda root:events.append(('render','P6')))
            def panels_prepare(*args,**kwargs):
                self.assertTrue((s.out/'FROZEN_CHOICES.json').exists());events.append(('panels','VAL'))
                doc=dict(batches=[dict(batch=b,local_panel_path=f'/fresh/{b}.json',seed=103000+1000*b,layout=[])for b in range(4)],spawn_bank_path='/bank.pt')
                t.put(s.out/'panels/PANELS_MANIFEST.json',doc);return doc
            tool=SimpleNamespace(prepare=panels_prepare)
            def modules(name,path):return ps if name=='wp10_frozen_library_selection'else tool
            with s.patched(),self.patched(s),mock.patch.object(f,'verify',return_value=plan),mock.patch.object(f,'analysis',return_value=a),\
                 mock.patch.object(f,'wait_p1',return_value=dict(gate=dict(passed=True))),mock.patch.object(p,'dependencies',return_value=(s.main,s.driver)),\
                 mock.patch.object(p,'module',side_effect=modules),mock.patch.object(f,'build_phase',side_effect=build),\
                 mock.patch.object(p,'submit_phase',side_effect=lambda *args:events.append(('submit',args[1]))),mock.patch.object(p,'wait_phase'),\
                 mock.patch.object(p,'collect_phase',return_value=(rows((2,3)),[])),\
                 mock.patch.object(f,'collect_chain',return_value=({c:[dict(synthetic=True)]for c in cids},[])),mock.patch.object(f,'cost_report'):
                f.run('d'*64)
            self.assertEqual(p.read(s.out/'STATE.json')['phase'],'COMPLETE_SCORED')
            self.assertEqual([e for e in events if e[0]=='build'],[('build','P2'),('build','P3'),('build','P5')])
            self.assertLess(events.index(('fit','TRAIN')),events.index(('panels','VAL')))
            self.assertEqual(p.read(s.out/'RESULTS.json')['subjects'],sorted(cids))

    def test11_negative_P1_never_builds_submits_or_prepares_VAL(self):
        with tempfile.TemporaryDirectory()as td:
            s=self.fixture(Path(td));plan=dict(deadline_epoch=time.time()+1000)
            t.put(s.out/'STATE.json',dict(phase='PREPARED_NOT_LAUNCHED'))
            with s.patched(),self.patched(s),mock.patch.object(f,'verify',return_value=plan),mock.patch.object(f,'analysis'),\
                 mock.patch.object(f,'wait_p1',return_value=dict(gate=dict(passed=False,status='PILOT_NEGATIVE'))),\
                 mock.patch.object(p,'dependencies',return_value=(s.main,s.driver)),mock.patch.object(p,'module'),\
                 mock.patch.object(f,'negative_report')as negative,mock.patch.object(f,'build_phase')as build,mock.patch.object(f,'cost_report'):
                f.run('d'*64)
                negative.assert_called_once();build.assert_not_called()


if __name__=='__main__':unittest.main()
