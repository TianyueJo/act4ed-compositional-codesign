from pathlib import Path
import importlib.util,sys,unittest
from types import SimpleNamespace
import numpy as np
p=Path(__file__).with_name('analyze.py');s=importlib.util.spec_from_file_location('valreport_tested',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)

class Tests(unittest.TestCase):
 def test_joint_event_and_failure_denominator(self):
  eps=[SimpleNamespace(success=1,duration=1,contact=9),SimpleNamespace(success=1,duration=9,contact=1),SimpleNamespace(success=0,duration=1,contact=1)]
  self.assertEqual(sum(m.event(e,5,5) for e in eps),0)
  self.assertEqual(sum(m.event(e,10,10) for e in eps)/len(eps),2/3)
 def test_whole_layout_clusters_and_pairing(self):
  _,w=m.cluster_samples(['A','A','B'],200,np.random.default_rng(123))
  np.testing.assert_equal(w[:,0],w[:,1]);self.assertTrue(np.all(w.sum(axis=1)>0))
  self.assertEqual(m.interval(np.zeros(3),w),[0.,0.])
  self.assertEqual(m.interval(np.ones(3),w),[1.,1.])
 def test_variable_cluster_size_ratio(self):
  w=np.array([[2,2,0],[1,1,1],[0,0,2]])
  a=np.array([1,1,0]);v=w@a/w.sum(axis=1)
  np.testing.assert_allclose(v,[1,2/3,0])
 def test_nominal_mcnemar(self):
  self.assertEqual(m.mcnemar([1]*6,[0]*6)['nominal_exact_two_sided_p'],.03125)
  self.assertEqual(m.mcnemar([0,1],[0,1])['nominal_exact_two_sided_p'],1.)
 def test_nominal_wilson(self):
  lo,hi=m.wilson(0,64);self.assertEqual(lo,0);self.assertTrue(.05<hi<.06)
  lo,hi=m.wilson(32,64);self.assertAlmostEqual(lo+hi,1.)
 def fixtures(self):
  groups={cid:[SimpleNamespace(success=True,duration=1,contact=1) for _ in range(64)] for cid in ['o','c','f','g']}
  selection={'baselines':{k:{'combination_id':v} for k,v in zip(['original','all_continue','all_fast','all_gentle'],groups)},'queries':[{'query':{'query_id':'q','duration_budget':5,'contact_budget':5},'selected':None}]}
  return selection,groups
 def test_abstention_is_not_zero_or_missing(self):
  selection,groups=self.fixtures();x=m.analyze_seed(7000,selection,groups,['A']*32+['B']*32,['0']*16+['1']*16+['2']*16+['3']*16,{'rng_seed':1,'replicates':100})
  r=x['rows'][0];self.assertIsNone(r['q']);self.assertIsNone(r['n']);self.assertEqual(len(x['comparisons']),0)
  self.assertTrue(all(v['q']==1 for v in x['rows'][1:]))
 def test_missing_chosen_candidate_refused(self):
  selection,groups=self.fixtures();selection['queries'][0]['selected']={'combination_id':'missing'}
  with self.assertRaises(ValueError):m.analyze_seed(1,selection,groups,['A']*64,['0']*64,{'rng_seed':1,'replicates':10})
 def test_foreign_namespace_refused_before_read(self):
  r=Path('/root1');physical=Path('/root2/outputs/pipeline/new_WP5_final/results/a')
  with self.assertRaises(ValueError):m.physical_local(r,physical,Path('/root2'),'ev6_localquick_s7000_final')
  self.assertFalse(any(x in sys.modules for x in ['torch','gymnasium','mani_skill','mshab']))

if __name__=='__main__':unittest.main(verbosity=2)
