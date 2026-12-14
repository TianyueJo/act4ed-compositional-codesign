#!/usr/bin/env python3
"""Small pure-file/CPU checks. No simulator, VAL, current calibration reads."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('wp2_tested',HERE/'analyze.py');m=importlib.util.module_from_spec(sp);sys.modules[sp.name]=m;sp.loader.exec_module(m)

class Tests(unittest.TestCase):
 def test01_joint_not_marginals_and_failure_mass(self):
  a=np.array([[[[1,1,9],[1,9,1],[0,1,1],[1,2,2]]]],float).reshape(1,1,4,3)
  e=m.event_tensor(a,[2],[2]);self.assertEqual(int(e.sum()),1);self.assertEqual(e.mean(),.25)
 def test02_grid_zero_and_equal(self):
  a=np.array([[[[1,3,0],[1,3,9],[0,900,9999]]]],float)
  d,c=m.grid_for(a);self.assertEqual(d.tolist(),[3]);self.assertEqual(c[0],0);self.assertEqual(c[-1],9)
 def test03_grid_no_success(self):
  self.assertIsNone(m.grid_for(np.array([[[[0,3,2]]]],float)))
 def test04_front_minimal_all_incomparables(self):
  f=np.array([[0,0,1,1],[0,1,1,1],[0,1,1,1],[1,1,1,1]],bool)
  got=np.argwhere(m.front_mask(f)).tolist();self.assertEqual(got,[[0,2],[1,1],[3,0]])
 def test05_all_witness_not_argmax(self):
  bc=np.array([[[3],[4]]]*5);d,front,w=m.degeneracy(bc,4,.75,(1,1),['a','b'])
  self.assertTrue(w.all());self.assertEqual(d['fixed_candidate_median_coverage'],{'a':1.,'b':1.})
 def test06_max_median_not_median_max(self):
  bc=np.eye(3,dtype=int)[:,:,None]
  d,_,_=m.degeneracy(bc,1,.75,(1,1),['a','b','c'])
  self.assertEqual(d['max_fixed_candidate_median_coverage'],0)
  self.assertEqual(d['status'],'nondegenerate_at_declared_precision')
 def test07_empty_rate_guard(self):
  bc=np.array([[[1]],[[0]],[[0]],[[0]],[[0]]]);d,_,_=m.degeneracy(bc,1,.75,(1,1),['a'])
  self.assertEqual(d['status'],'uncertain_insufficient_nonempty_fronts');self.assertEqual(d['empty_replicates'],4)
 def test08_exact_80_percent(self):
  d,_,_=m.degeneracy(np.array([[[1]]]*4+[[[0]]]),1,.75,(1,1),['a'])
  self.assertEqual(d['status'],'degenerate_single_fixed_composition')
 def test09_paired_cluster_draws(self):
  e=np.zeros((2,16,4,1),bool);e[:,0,:,0]=True
  b=m.bootstrap_counts(e,200,np.random.default_rng(9),'scenario')
  np.testing.assert_array_equal(b[:,0],b[:,1]);self.assertTrue((b%4==0).all())
 def test10_repeat_block_not_iid64(self):
  e=np.zeros((1,16,4,1),bool);e[:,:,0,0]=True
  b=m.bootstrap_counts(e,200,np.random.default_rng(9),'process_block');self.assertTrue((b%16==0).all())
 def test11_deterministic_seed_separates_panels(self):
  a=m.rng_for(1,7000,'screen','scenario').integers(0,2**30,8)
  np.testing.assert_array_equal(a,m.rng_for(1,7000,'screen','scenario').integers(0,2**30,8))
  self.assertFalse(np.array_equal(a,m.rng_for(1,7000,'refine','scenario').integers(0,2**30,8)))
 def test12_balanced_panel_and_duplicate_refusal(self):
  rows=[dict(cid='a',episode_id=f'{b}:{s}',scenario=f's{s}',block=b,success=True,T=1,C=2) for s in range(16) for b in (88000,88001,88002,88003)]
  a,_,_=m.validate_panel(rows,['a'],[88000,88001,88002,88003]);self.assertEqual(a.shape,(1,16,4,3))
  with self.assertRaises(ValueError):m.validate_panel(rows+rows[:1],['a'],[88000,88001,88002,88003])
 def test13_new_queries_separate_N16_N64(self):
  a=np.array([[[[1,1,1]]]*16,[[[0,1,1]]]*16],float)
  panels={'screen_n16':{'array':a,'cids':['a','b']},'shortlist_n64':{'array':np.repeat(a[:1],4,axis=2),'cids':['a']}}
  q=m.query_freeze(panels);self.assertEqual(len(q['queries']),18)
  for row in q['queries']:
   self.assertEqual(row['choices']['screen_n16']['choice']['n'],16);self.assertEqual(row['choices']['shortlist_n64']['choice']['n'],64)
 def test14_abstention_not_zero(self):
  q=m.query_freeze({'screen_n16':{'array':np.zeros((1,16,1,3)),'cids':['a']}})
  self.assertEqual(q['queries'],[])
 def test15_default_missing_stat_only_no_VAL(self):
  with tempfile.TemporaryDirectory() as t:
   x=m.inspect(Path(t),7000);self.assertTrue(x['missing']);self.assertFalse(x['outcomes_read']);self.assertFalse(x['final_VAL_read'])
   self.assertTrue(all('final' not in p.lower() and 'val' not in Path(p).name.lower() for p in x['missing']))
 def test16_real_revealed_parent_commit_lane_join(self):
  root=m.ROOT;p={'result':root/'outputs/engineering/statistical_driver_local_v1'}
  d=m.read(p['result']/'DRIVER_DONE.json')
  # Real already-revealed original-parent engineering fixture only, not current cal.
  physical=Path(d['merged']['sources'][0]['commit_path'])
  rootstr=str(physical).split('/outputs/engineering/')[0]
  rows,pins=m.commit_records(root,p,{'root':rootstr},d,expected_split='engineering')
  self.assertEqual(len(rows),32);self.assertEqual(len({x['scenario'] for x in rows}),16)
  self.assertEqual(len({x['block'] for x in rows}),1);self.assertTrue(pins)
 def test17_actual_frozen_sources_and_plan(self):
  cfg,*_=m.dependencies(m.ROOT);self.assertEqual(cfg['bootstrap']['replicates'],2000)
  self.assertEqual(cfg['wp3_trigger']['primary_panel'],'seed7000/screen_n16/scenario')
 def test18_failure_descriptive_denominator(self):
  a=np.array([[[[1,1,2],[0,9,8]]]],float);x=m.descriptive(a,['a'])['a']
  self.assertEqual(x['n'],2);self.assertEqual(x['success_rate'],.5);self.assertEqual(x['mean_T_success'],1);self.assertEqual(x['mean_T_all'],5)
 def test19_bootstrap_grid_fixed_and_witnesses(self):
  a=np.zeros((2,16,1,3));a[...,0]=1;a[...,1]=np.arange(16)[None,:,None]+1;a[...,2]=17-a[...,1]
  cfg=m.read(HERE/'PLAN.json');cfg['bootstrap']['replicates']=8
  result=m.analyze_panel(7000,'screen_n16',{'array':a,'cids':['a','b'],'scenarios':list(range(16)),'blocks':[88000]},cfg,lambda *_:None)
  self.assertEqual(result['grid']['shape'],[20,20]);self.assertEqual(result['bootstrap']['scenario']['replicates'],8)
  self.assertTrue(all(set(x['all_witnesses'])=={'a','b'} for x in result['fronts']['0.5']))
 def test20_no_simulator_imports(self):
  self.assertFalse(any(x in sys.modules for x in ('gymnasium','mani_skill','mshab','torch')))

if __name__=='__main__':unittest.main(verbosity=2)
