from pathlib import Path
import importlib.util,sys,copy,unittest
import numpy as np
HERE=Path(__file__).resolve().parent
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
m=load('routeC_tested',HERE/'report.py');stats=load('oldroute_stats',m.ROOT/m.STATS)

def fixture():
 cids=['open_original|pick_original','open_control_s7000|pick_control_s7000','open_fast_s7000|pick_fast_s7000','open_gentle_s7000|pick_gentle_s7000']
 arr=np.ones((4,64,3));arr[1,32:,0]=0;arr[2,:,0]=0;arr[3,-1,0]=0
 budgets=[dict(D=i+1,C=100)for i in range(9)]
 queries=[dict(query=dict(query_id=f'p{p}_b{i}',duration_budget=b['D'],contact_budget=b['C'],pmin=p),selected=dict(combination_id=cids[2 if p==.5 else 0]),shortlist64_sensitivity=None if i==0 else dict(combination_id=cids[1])) for p in [.5,.75] for i,b in enumerate(budgets)]
 sel=dict(baselines={cid:{}for cid in cids},queries=queries)
 layout=[dict(scene=f's{i%21}',block=i//16)for i in range(64)]
 return arr,budgets,layout,cids,sel

class CPU(unittest.TestCase):
 def calculate(self,fixturedata=None):
  a,b,l,c,s=fixturedata or fixture();return m.route_statistics(7000,a,b,l,c,s,stats,50)
 def test01_all18_conversion_and_sharedq_differentroutes(self):
  x=self.calculate();self.assertEqual(len(x['rows']),108)
  by={(r['query_id'],r['method']):r for r in x['rows']}
  self.assertEqual(by['p0.5_b1','primary']['q'],0)
  self.assertEqual(by['p0.75_b1','primary']['q'],1)
  for method in ['original','control','fast','gentle']:
   self.assertEqual(by['p0.5_b1',method]['q'],by['p0.75_b1',method]['q'])
 def test02_abstention_null_notzero(self):
  x=self.calculate();a=next(r for r in x['rows']if r['method']=='sensitivity64'and r['query_id']=='p0.5_b0')
  self.assertIsNone(a['q']);self.assertIsNone(a['n']);self.assertIsNone(a['successes'])
  self.assertFalse(any(r['route']=='sensitivity64'and r['query_id']=='p0.5_b0'for r in x['paired_differences']))
 def test03_missing_route_refuses_no_fallback(self):
  data=fixture();data[-1]['queries'][0]['selected']={'combination_id':'unmeasured'}
  with self.assertRaises(ValueError):self.calculate(data)
 def test04_jointfailure_denominator_and_pair_selfzero(self):
  data=fixture();data[0][1,0,2]=999;x=self.calculate(data)
  row=next(r for r in x['rows']if r['query_id']=='p0.75_b1'and r['method']=='control')
  self.assertEqual(row['successes'],31);self.assertEqual(row['n'],64)
  z=next(r for r in x['paired_differences']if r['query_id']=='p0.75_b1'and r['route']=='primary'and r['baseline']=='original')
  self.assertEqual(z['delta_q'],0);self.assertEqual(z['scene_cluster_difference95'],[0,0])
 def test05_fourhomogeneous_include_original_and_no_test_reselection(self):
  data=fixture();before=copy.deepcopy(data[-1]);self.calculate(data)
  self.assertEqual(before,data[-1]);self.assertEqual(set(m.baseline_ids(data[-1])),{'original','control','fast','gentle'})
  self.assertFalse(any(x in sys.modules for x in ['torch','gymnasium','mani_skill','mshab']))

if __name__=='__main__':unittest.main(verbosity=2)
