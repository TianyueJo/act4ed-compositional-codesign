"""Synthetic renderer checks; never read actual prospective scores."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

s=importlib.util.spec_from_file_location('prospective_report_test',Path(__file__).with_name('report_outputs.py'))
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def fixture(root, complete=True):
    b=root/m.REL;b.mkdir(parents=True)
    write=lambda p,v:p.write_text(json.dumps(v))
    choices={};results={}
    for seed in(7000,7001):
        n=12 if seed==7000 else 11;ids=[f'O{i//4+1}/P{i%4+1}'for i in range(n)]
        labels=[dict(query_id=f'{p}_{d}_{c}',D=d,C=c,p=p)for p in(.5,.75)for d in(1,2,3)for c in(1,2,3)]
        models=['M0','K1']+(['K3']if seed==7001 else[])+['whole_chain_train_table'];E2=[];rows=[]
        for q in labels:
            for model in models:
                i=len(E2);cid=ids[i%n];choice=dict(model=model,query=q,candidate=None if i<(44 if seed==7000 else 54)else cid,dual_candidate=cid,predicted_q=.5)
                E2.append(choice)
                for field,kind in [('candidate','functionality'),('dual_candidate','dual_max_function')]:
                    c=choice[field];r=dict(choice,candidate=c,status_kind=kind,status='ABSTAIN'if c is None else'SCORED',n=None if c is None else 64,q=None if c is None else 0.)
                    if c is not None:r.update(successes=0,baseline_successes=0,baseline_q=0.,difference=0.,paired_scene_difference95=[0.,0.])
                    rows.append(r)
        for q in labels:rows.append(dict(model='fixed_O1P1',query=q,candidate='O1/P1',status_kind='baseline',status='SCORED',n=64,successes=0,q=0.,baseline_successes=0,baseline_q=0.,difference=0.,paired_scene_difference95=[0.,0.]))
        choices[f'seed{seed}']=dict(E2=E2,E3=[])
        results[seed]=dict(rows=rows,contracts=[],candidate_ids=ids,n_per_candidate=64,old_scores_merged=False,test_reselection=False,refit=False,cluster_count={'scene':21},contract_reliability_secondary=[])
    write(b/'FROZEN_CHOICES.json',choices)
    write(b/'PLAN.json',{'source_sha256':{str(m.HERE/'report_outputs.py'):m.sha(m.__file__)}})
    write(b/'PROSPECTIVE_FREEZE.json',dict(PLAN_sha256=m.sha(b/'PLAN.json'),choices_sha256=m.sha(b/'FROZEN_CHOICES.json'),physical_result_dirs_absent=True,new_outcomes_not_created=True))
    for seed in(7000,7001):
        own=b/f'seed{seed}';own.mkdir();results[seed]['prospective_freeze_sha256']=m.sha(b/'PROSPECTIVE_FREEZE.json');write(own/'RESULTS.json',results[seed])
    write(b/'STATE.json',{'phase':'COMPLETE_SCORED'if complete else'RUNNING'})
    write(b/'ACTUAL_COSTS.json',dict(new_control_confirmed=100,new_control_reserved=100,control_cap=588800,raw_lane_ticks_confirmed=8,raw_lane_ticks_reserved=8))
    return b,choices,results


class Tests(unittest.TestCase):
    def test_1_wait_gate_before_reading_any_results(self):
        with tempfile.TemporaryDirectory()as t:
            r=Path(t);b,_,_=fixture(r,False);original=m.read
            def guarded(p):
                if Path(p).name=='RESULTS.json':raise AssertionError('outcomes opened beforeCOMPLETE')
                return original(p)
            with patch.object(m,'read',side_effect=guarded):
                with self.assertRaises(m.Waiting):m.render(r)
            self.assertFalse((b/'E2_ALL_QUERY_SCORES.csv').exists())

    def test_2_complete_labels_no_reroute_or_imputed_abstain(self):
        with tempfile.TemporaryDirectory()as t:
            r=Path(t);b,ch,result=fixture(r);rows=m._validate(result,ch,m.sha(b/'PROSPECTIVE_FREEZE.json'))
            self.assertEqual(len(rows),288);self.assertEqual(sum(x['status']=='SCORED'for x in rows),190)
            result[7000]['rows'][0]['q']=0.
            with self.assertRaises(ValueError):m._validate(result,ch,m.sha(b/'PROSPECTIVE_FREEZE.json'))

    def test_3_bad_freeze_or_coverage_refuses_before_render(self):
        with tempfile.TemporaryDirectory()as t:
            r=Path(t);b,ch,result=fixture(r);result[7000]['candidate_ids'].pop()
            with self.assertRaises(ValueError):m._validate(result,ch,m.sha(b/'PROSPECTIVE_FREEZE.json'))
            (b/'FROZEN_CHOICES.json').write_text('{}')
            with self.assertRaises(ValueError):m._gate(r)

    def test_4_synthetic_render_and_exclusive_output(self):
        with tempfile.TemporaryDirectory()as t:
            r=Path(t);b,ch,result=fixture(r);manifest=m.render(r)
            self.assertEqual(manifest['active_scored'],190);self.assertEqual(manifest['frozen_abstain'],98)
            self.assertEqual(len(list(b.glob('F*.png'))),4);self.assertEqual(len(list(b.glob('F*.pdf'))),4)
            self.assertTrue((b/'REPORT_ZH.md').is_file());self.assertTrue((b/'REPORT_EN.md').is_file())
            before=m.sha(b/'REPORT_ZH.md')
            with self.assertRaises(ValueError):m.render(r)
            self.assertEqual(before,m.sha(b/'REPORT_ZH.md'))


if __name__=='__main__':unittest.main()
