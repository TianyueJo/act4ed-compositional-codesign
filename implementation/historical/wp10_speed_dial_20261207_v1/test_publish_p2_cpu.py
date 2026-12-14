"""Closed synthetic native64 publication tests; no physical outcomes or Env."""
from pathlib import Path
from unittest import mock
import copy
import importlib.util
import json
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=load('wp10_publish_P2_cpu',HERE/'publish_p2.py')
a=load('wp10_pub_analysis_cpu',HERE/'analysis.py')
phase=load('wp10_pub_phase_cpu',HERE/'phase_analysis.py')

def fixture():
    banks={};lib={}
    for mid in('open','pick'):
        banks[mid]={}
        for k,cid in enumerate(phase.candidate_ids(mid)):
            # Open no15% difference -> singleton; Pick meaningful time variation.
            duration=80 if mid=='open'else [55,65,80,100,120][k]
            rows=[]
            for batch in range(4):
                for lane in range(16):
                    good=lane!=0
                    rows.append(dict(candidate_id=cid,episode_id=f'{88300+batch}:{lane}:{lane}:0',scene=f'scene{lane%5}',init=f'init{lane}',batch=batch,lane=lane,
                        success=int(good),duration_steps=duration,contact_cost=50.,timeout_failure=not good,contact_failure=False,native_fail=not good))
            banks[mid][cid]=rows
        lib[mid]=phase.select_library(mid,banks[mid])
    graph=phase.sparse_graph(lib['open']['selected_candidate_ids'],lib['pick']['selected_candidate_ids'])
    return banks,lib,graph

class Tests(unittest.TestCase):
    def test01_summaries_use_all64_and_copy_selection_not_new_feedback(self):
        banks,lib,graph=fixture()
        with mock.patch.object(phase,'select_library',side_effect=AssertionError('Report must not select')):
            out=p.summary(banks,lib,graph,a,phase)
        self.assertTrue(out['structural_stop']);self.assertEqual(len(out['rows']),10)
        self.assertTrue(all(r['n']==64 and r['successes']==60 and r['timeout_failures']==4 for r in out['rows']))
        self.assertEqual(out['retained'],{m:lib[m]['selected_candidate_ids']for m in('open','pick')})

    def test02_missing_or_tampered_row_rejects_not_zero_imputation(self):
        banks,lib,graph=fixture();bad=copy.deepcopy(banks);bad['open'][phase.candidate_ids('open')[0]].pop()
        with self.assertRaises(Exception):p.summary(bad,lib,graph,a,phase)
        bad=copy.deepcopy(lib);bad['pick']['all_summaries'][phase.candidate_ids('pick')[0]]['mean_t']+=1
        with self.assertRaises(AssertionError):p.summary(banks,bad,graph,a,phase)

    def test03_complete_temp_report_figures_manifest_and_no_overwrite(self):
        banks,lib,graph=fixture()
        with tempfile.TemporaryDirectory()as td:
            out=Path(td)/'outputs/wp10_speed_dial_20261207_v1';out.mkdir(parents=True)
            for name,value in [('PLAN_FULL.json',dict(source_sha256={})),('P2_NATIVE_ROWS.json',banks),('P2_LIBRARY.json',lib),('P3_GRAPH.json',graph)]:
                (out/name).write_text(json.dumps(value))
            with mock.patch.object(p,'OUT',out):
                result=p.publish()
                self.assertTrue(result['structural_stop'])
                manifest=json.loads((out/'P2_reports/REPORT_MANIFEST.json').read_text())
                self.assertEqual(manifest['new_selection'],0)
                for name,digest in manifest['files'].items():self.assertEqual(p.sha(out/'P2_reports'/name),digest)
                self.assertTrue((out/'P2_reports/F1_P2_native_components.png').is_file())
                with self.assertRaises(AssertionError):p.publish()

if __name__=='__main__':unittest.main()
