#!/usr/bin/env python3
import importlib.util,json,sys,unittest,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('forecast_tested',HERE/'forecast.py');m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)

class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.cfg,cls.wp1,cls.quick,cls.loader,cls.compose=m.dependencies(m.ROOT)
 def bank(self):
  rows=[]
  for i in range(4):
   for j in range(4):
    for lane in range(16):
     rows.append(dict(pair=[i,j],cid=f'{i}|{j}',sample_id=f'{i}|{j}/{lane}',lane=lane,repeat=0,open_ok=True,ta=1.+i,ca=2.+i,h=[float(lane)]*8,downstream=[1,2.+j,3.+j],success=True,total_t=3+i+j,total_c=5+i+j))
  ids={'open':[f'a{i}' for i in range(4)],'pick':[f'b{i}' for i in range(4)]}
  native={mid:{cid:[dict(success=1,total_t=1,total_c=2)]*64 for cid in cids} for mid,cids in ids.items()}
  return rows,native,ids,{(i,j):f'{i}|{j}' for i in range(4) for j in range(4)}
 def queries(self):return [dict(query_id='q',D=100,C=100,p_min=.5)]
 def test01_real_fixed_predictors_and_coverage(self):
  rows,n,ids,mapping=self.bank();x=m.predict_all(self.wp1,self.quick,rows,n,ids,mapping,self.queries())
  self.assertEqual(len(x),64);self.assertEqual({r['prediction']['model'] for r in x},set(self.wp1.MODELS))
  self.assertTrue(all(abs(r['prediction']['probabilities']['q']-1)<1e-12 for r in x))
 def test02_target_own_prefix_excluded(self):
  rows,n,ids,mapping=self.bank();a=m.predict_all(self.wp1,self.quick,rows,n,ids,mapping,self.queries())
  # Alter only target00 full joint/history; its forecast must not change in its fold.
  changed=copy.deepcopy(rows)
  for r in changed:
   if r['pair']==[0,0]:r.update(ta=999,ca=999,h=[999.]*8,open_ok=False,downstream=[0,999,999])
  b=m.predict_all(self.wp1,self.quick,changed,n,ids,mapping,self.queries())
  by=lambda x:{r['model_label']:r['prediction'] for r in x if r['heldout_pair']==[0,0]}
  self.assertEqual(by(a),by(b))
 def test03_m0_joint_not_resource_marginals(self):
  q=[dict(query_id='q',D=3,C=3)]
  a=[dict(success=1,total_t=1,total_c=9),dict(success=1,total_t=9,total_c=1),dict(success=0,total_t=1,total_c=1)]
  p=self.wp1.native_prediction(a,[dict(success=1,total_t=1,total_c=1)],q)
  self.assertEqual(p['probabilities']['q'],0)
 def test04_no_observed_scoring(self):
  rows,n,ids,mp=self.bank();x=m.predict_all(self.wp1,self.quick,rows,n,ids,mp,self.queries())
  self.assertTrue(all('scores' not in r and not r['reference_outcomes_scored'] for r in x))
 def test05_unequal_panels_rejected(self):
  rows,n,ids,mp=self.bank()
  with self.assertRaises(ValueError):m.predict_all(self.wp1,self.quick,rows[:-1],n,ids,mp,self.queries())
 def test06_queries_only_parameters_not_choices(self):
  x=dict(status='FROZEN_TRAIN_ONLY_FUTURE_INDEPENDENT_VAL_REQUIRED',old_queries_and_VAL_unchanged=True,queries=[dict(id=f'{p}_{i}',D=i,C=10,p_min=p,choices={'poison':'never used'}) for p in (.5,.75) for i in range(9)])
  q=m.custom_queries(x);self.assertEqual(len(q),18);self.assertTrue(all('choices' not in row for row in q))
  x['queries'][0]['D']=float('inf')
  with self.assertRaises(ValueError):m.custom_queries(x)
 def test07_abstention_preserved(self):
  rows,n,ids,mp=self.bank()
  for r in rows:r['h']=None
  x=m.predict_all(self.wp1,self.quick,rows,n,ids,mp,self.queries())
  self.assertTrue(all(r['prediction']['probabilities'] is None for r in x if r['model_label']=='M3'))
  self.assertTrue(all(r['prediction']['probabilities'] is not None for r in x if r['model_label']!='M3'))
 def test08_open_failure_denominator(self):
  rows,n,ids,mp=self.bank()
  for r in rows:r['open_ok']=r['lane']<8
  x=m.predict_all(self.wp1,self.quick,rows,n,ids,mp,self.queries())
  self.assertTrue(all(abs(r['prediction']['probabilities']['q']-.5)<1e-12 for r in x if r['model_label']!='M0'))
 def test09_four_disjoint_perfect_matching_folds(self):
  held=[self.quick.fold_pairs(f)[1] for f in range(4)];self.assertEqual(len(set.union(*held)),16)
  self.assertEqual(sum(len(x) for x in held),16)
 def test10_source_and_PLAN_scope(self):
  self.assertEqual(self.cfg['new_physical_interactions'],0)
  self.assertIn('including fold-heldout4',self.cfg['information_limit'])
  self.assertEqual(m.OUTPUT,'outputs/wp5_forecast_freeze_20261207_v1')
  self.assertFalse(any(x in sys.modules for x in ('gymnasium','mani_skill','torch','mshab')))

if __name__=='__main__':unittest.main(verbosity=2)
