#!/usr/bin/env python3
"""Synthetic CPU and frozen input-metadata checks; no actual VAL outcomes read."""
import copy,importlib.util,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('wp5_score_tested',HERE/'score.py');m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.cfg,*_=m.dependencies(m.ROOT)
 def layout(self):return [dict(scene=f'scene{i%21}',initial=f'init{i}',block=i//16,lane=i%16,effective_seed=388000+1000*(i//16)) for i in range(64)]
 def forecast(self):
  queries=[dict(query_id=f'p{p}_{j}',D=float(j+1),C=float(j+1),p_min=p) for p in (.5,.75) for j in range(9)]
  rows=[]
  for c in range(16):
   for model in m.MODELS:rows.append(dict(combination_id=f'c{c}',model_label=model,prediction={'probabilities':{q['query_id']:.5 for q in queries}}))
  return dict(queries=queries,predictions=rows)
 def test01_nine_distinct_budgets_not18(self):
  f=self.forecast();q=m.distinct_queries(f);self.assertEqual(len(q),9);self.assertTrue(all(len(x['query_ids'])==2 for x in q))
 def test02_duplicate_threshold_forecasts_must_agree(self):
  f=self.forecast();f['predictions'][0]['prediction']['probabilities']['p0.75_0']=.1
  with self.assertRaises(ValueError):m.forecast_matrix(f,['c0'],m.distinct_queries(f))
 def test03_same_episode_joint_and_failure_denominator(self):
  a=np.array([[[1,1,9],[1,9,1],[0,1,1],[1,2,2]]],float)
  e=m.events_from_joint(a,[dict(D=2,C=2)]);self.assertEqual(e.mean(),.25)
 def test04_one_common_set_across4models9budgets(self):
  f=self.forecast();f['predictions'][7]['prediction']['probabilities']=None
  _,common,reasons=m.forecast_matrix(f,['c0','c1'],m.distinct_queries(f))
  self.assertEqual(common.tolist(),[True,False]);self.assertIn('c1',reasons)
 def test05_primary_cluster_denominator_varies_with_scene_size(self):
  weights,n=m.cluster_weights(self.layout(),100,np.random.default_rng(4),'scene')
  self.assertEqual(n,21);self.assertGreater(len(set(weights.sum(axis=1))),1)
  # A resampled scene assigns identical weight to each of its initializations.
  self.assertTrue(np.array_equal(weights[:,0],weights[:,21]))
 def test06_process_blocks_different16init_fixed64denominator(self):
  w,n=m.cluster_weights(self.layout(),100,np.random.default_rng(4),'process_block')
  self.assertEqual(n,4);self.assertTrue((w.sum(axis=1)==64).all());self.assertTrue(np.array_equal(w[:,0],w[:,15]))
 def test07_identical_fixed_forecasts_paired_delta_zero(self):
  pred=np.full((4,2,9),.6);events=np.zeros((2,64,9));events[:,::2,:]=1
  b=m.bootstrap(pred,events,self.layout(),50,7000,'scene')
  self.assertTrue(all(x['percentile95']==[0.,0.] for x in b['paired_deltas']))
  self.assertFalse(b['TRAIN_forecast_refitted'])
 def test08_all_failures_observed_zero_not_missing(self):
  a=np.zeros((2,64,3));a[...,1:]=1;f=self.forecast();q=m.distinct_queries(f);cfg=copy.deepcopy(self.cfg);cfg['bootstrap']['replicates']=10
  r=m.score_arrays(a,f,q,self.layout(),['c0','c1'],cfg,7000)
  self.assertEqual(r['metrics']['M0']['mae'],.5);self.assertEqual(r['metrics']['M0']['mse'],.25)
  self.assertEqual(r['actual_joint_success_counts']['c0']['failures'],64);self.assertEqual(len(r['cells']),18)
 def test09_no_common_models_keeps_actual_success_counts(self):
  a=np.zeros((1,64,3));f=self.forecast();f['predictions'][3]['prediction']['probabilities']=None;cfg=copy.deepcopy(self.cfg);cfg['bootstrap']['replicates']=10
  r=m.score_arrays(a,f,m.distinct_queries(f),self.layout(),['c0'],cfg,7000)
  self.assertEqual(r['status'],'NO_COMMON_PREDICTION_SUPPORT');self.assertIsNone(r['metrics']);self.assertEqual(r['actual_joint_success_counts']['c0']['failures'],64)
 def test10_episode_mapping_wrong_seed_and_missing_rejected(self):
  layout=self.layout();idx={(r['effective_seed'],r['lane']):(r['lane'],0) for r in layout}
  rows=[dict(split='test',combination_id='c0',episode_id=f"{r['effective_seed']}:{r['lane']}:{r['lane']}:0",seed=r['effective_seed'],success='0',duration_steps='4',contact_cost='3') for r in layout]
  a=m.join_episode_rows(rows,layout,idx,['c0']);self.assertEqual(a.shape,(1,64,3))
  with self.assertRaises(ValueError):m.join_episode_rows(rows[:-1],layout,idx,['c0'])
  rows[0]['episode_id']='1:0:0:0'
  with self.assertRaises(ValueError):m.join_episode_rows(rows,layout,idx,['c0'])
 def test11_merged_rows_tampering_refused(self):
  rows=[dict(a='1'),dict(a='2')];m.require_same_rows(rows,list(reversed(rows)))
  with self.assertRaises(ValueError):m.require_same_rows(rows,[dict(a='1'),dict(a='1')])
 def test12_default_inspection_never_reads_actual_outcomes(self):
  with tempfile.TemporaryDirectory() as d:
   with patch.object(Path,'read_text',side_effect=AssertionError('Default must not read outcome contents')):
    x=m.inspect(Path(d),7000)
   self.assertTrue(x['missing']);self.assertFalse(x['actual_new_VAL_outcomes_read'])
 def test13_actual_frozen_metadata_mapping_only(self):
  layout,source,pins=m.load_layout(m.ROOT,self.cfg)
  self.assertEqual(len(layout),64);self.assertEqual(len({r['scene'] for r in layout}),21);self.assertEqual(len({r['initial'] for r in layout}),64)
  self.assertEqual(set(source),{0,1,2,3});self.assertEqual(len(pins),5)
 def test14_no_old_VAL_evidence_or_simulator_import(self):
  _,reader,*_=m.dependencies(m.ROOT)
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);base=root/'new_result';base.mkdir();evidence=m.scoped(reader,root,base)
   with self.assertRaises(ValueError):evidence.read('old_result/episodes.csv')
  self.assertFalse(any(k in sys.modules for k in ('torch','mani_skill','gymnasium','mshab')))

if __name__=='__main__':unittest.main(verbosity=2)
