"""WP10 P3/P4/P6 synthetic-only checks; no physical data/VAL reads."""
from pathlib import Path
from unittest import TestCase,main
import copy
import importlib.util
import json
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('wp10_analysis_test',HERE/'analysis.py')
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
sp=importlib.util.spec_from_file_location('wp10_phase_test',HERE/'phase_analysis.py')
phase=importlib.util.module_from_spec(sp);sp.loader.exec_module(phase)


def fixture(n=3):
 ids={mid:[f'{mid}_original__{s}'for s in('scale1.0','scale0.6','smooth0.5','scale0.8')[:n]]for mid in('open','pick')}
 library={};native={}
 for mid in ids:
  groups={}
  for j,cid in enumerate(ids[mid]):
   groups[cid]=[dict(cid=cid,scene=f'scene{i%5}',init=f'init{i%16}',batch=i//16,lane=i%16,
      success=bool(i%8),total_t=10+j*8+i%3,total_c=100+10*j+i%4,
      timeout_failure=False,contact_failure=False)for i in range(64)]
  native[mid]=groups
  library[mid]=dict(selected_candidate_ids=ids[mid],baseline_candidate_id=ids[mid][0],
      all_summaries={c:dict(success_rate=sum(r['success']for r in rs)/64,mean_t=float(np.mean([r['total_t']for r in rs])),mean_c=float(np.mean([r['total_c']for r in rs])))for c,rs in groups.items()})
 graph=phase.sparse_graph(ids['open'],ids['pick']);banks={}
 for e in graph['edges']:
  a,b=e['pair'];cid=e['combination_id'];rs=[]
  for i in range(64):
   op=bool(i%8);pk=bool(i%5)and op;ta=10+a*8+i%3;ca=100+10*a+i%4;tb=20+b*7+i%2 if op else 0;cb=150+20*b+i%3 if op else 0
   rs.append(dict(cid=cid,open_cid=ids['open'][a],pick_cid=ids['pick'][b],scene=f'scene{i%5}',init=f'init{i%16}',batch=i//16,lane=i%16,
      success=op and pk,total_t=ta+tb,total_c=ca+cb,open_ok=op,open_T=ta,open_C=ca,pick_present=op,pick_success=pk,pick_T=tb,pick_C=cb,
      timeout_failure=False,contact_failure=False))
  banks[cid]=rs
 return native,library,graph,banks


def full_fixture(n=3):
 native,lib,g,b=fixture(n);f=m.train_freeze_payload(b,native,lib,graph=g);f.update(plan_sha256='synthetic-plan',frozen_utc='synthetic-freeze')
 ids=m._library(lib)['modules'];val={}
 for cid in f['validation_combinations']:
  a,bid=cid.split('|');ai=ids['open']['candidate_ids'].index(a);bi=ids['pick']['candidate_ids'].index(bid)
  template=copy.deepcopy(next(iter(b.values())))
  for k,r in enumerate(template):
   r.update(cid=cid,open_cid=a,pick_cid=bid,init=f'newinit{k}')
  val[cid]=template
 return native,lib,g,b,f,val


class CPU(TestCase):
 def test01_author_phase_library_and_graph_are_used_without_reselection(self):
  native,lib,g,b=fixture();v=m.fit_components(b,native,lib)
  self.assertEqual(v['open_ids'],lib['open']['selected_candidate_ids']);self.assertEqual(len(v['measured_pairs']),6)
  self.assertEqual(sum(v['support']['upstream'].values()),384)
  self.assertEqual(sum(v['support']['downstream'].values()),336)

 def test02_failed_prefix_absorbing_and_costs_preserved(self):
  native,lib,g,b=fixture();r=next(iter(b.values()))[0];self.assertFalse(r['open_ok']);self.assertGreater(r['total_t'],0)
  m.fit_components(b,native,lib)
  r['pick_T']=1
  with self.assertRaisesRegex(ValueError,'T_total'):m.fit_components(b,native,lib)

 def test03_native_independent_vs_chain_joint_sum_and_unlimited(self):
  models=dict(open_ids=['o'],pick_ids=['p'],unlimited_model_C=1000,
       kernels={'K1':dict(A={'o':[(True,2,8,0),(False,1,2,None)]},B={'p':[(True,3,4),(False,2,1)]}),
                'M0':dict(A={'o':[(True,2,8,0)]},B={'p':[(True,3,4)]})})
  v=m.predict_components(models,[dict(D=5,C=12),dict(D=5,C=11),dict(D=5,C=None)])
  np.testing.assert_equal(v['probabilities']['K1']['o|p'],[.25,0,.25]);np.testing.assert_equal(v['probabilities']['M0']['o|p'],[1,0,1])
  models['kernels']['K1']['B']['p']=[]
  self.assertIsNone(m.predict_components(models,[dict(D=5,C=None)])['probabilities']['K1']['o|p'])

 def test04_queries_train_only_four_baselines_and_cap16(self):
  *_,f,val=full_fixture();self.assertEqual(len(f['queries']['resources']),9);self.assertEqual(len(f['choices']),72)
  self.assertEqual(len(f['baselines']),4);self.assertTrue(len(f['validation_combinations'])<=16)
  self.assertEqual(len(f['random_unselected_unmeasured']),2);self.assertEqual(f['primary_statistics']['max_directional_hypotheses'],20)
  self.assertTrue(all(c in val for c in f['baselines'].values()))

 def test05_different_p_at_identical_resources_cannot_be_switch(self):
  predictions=dict(resources=[dict(resource_id='r',D=10,C=100)],probabilities={'K1':{'a':[.8],'b':[.7]}})
  choices=[dict(model='K1',candidate='a',query=dict(resource_id='r',query_id='q1',D=10,C=100,p=.5)),
           dict(model='K1',candidate='b',query=dict(resource_id='r',query_id='q2',D=10,C=100,p=.75))]
  self.assertEqual(m.select_switch_pairs(choices,predictions),[])

 def test06_two_resource_crossing_is_frozen_and_capped(self):
  pred=dict(resources=[dict(resource_id='r1',D=10,C=100),dict(resource_id='r2',D=20,C=50)],probabilities={'K1':{'a':[.8,.2],'b':[.3,.7]}})
  rows=[dict(model='K1',candidate=c,query=dict(resource_id='r'+str(i+1),query_id='q'+str(i),D=d,C=cc,p=.5))for i,(c,d,cc)in enumerate([('a',10,100),('b',20,50)])]
  out=m.select_switch_pairs(rows,pred);self.assertEqual(len(out),1);self.assertTrue(out[0]['both_TRAIN_margins_positive']);self.assertTrue(out[0]['opposed_resource_order'])

 def test07_centered_one_sided_direction_holm_and_no_nonsig_noninferiority(self):
  w=np.ones((2000,64));pos=m.one_sided_cluster_test(np.ones(64),w);neg=m.one_sided_cluster_test(-np.ones(64),w)
  self.assertEqual(pos['p_one_sided_centered_bootstrap'],1/2001);self.assertEqual(neg['p_one_sided_centered_bootstrap'],1)
  self.assertEqual(m.holm([.01,.04,.2])['adjusted'],[.03,.08,.2]);self.assertEqual(m.holm([])['family_size'],0)

 def test08_prospective_full64_all_labels_failure_denominator_and_frozen_routes(self):
  *_,f,val=full_fixture();original=copy.deepcopy(f);r=m.score_validation(val,f)
  self.assertEqual(f,original);self.assertEqual(len(r['all_query_scores']),72);self.assertTrue(r['all_failures_in_denominator'])
  self.assertFalse(r['not_worse_claim']);self.assertFalse(r['VAL_rerouting']);self.assertLessEqual(r['Holm']['family_size'],20)
  self.assertEqual(r['unmeasured_component_prediction']['status'],'COMMON_COVERAGE')

 def test09_no_unmeasured_subject_when_degree_two_graph_is_complete(self):
  *_,f,val=full_fixture(2);self.assertEqual(len(f['measured_combinations']),4);self.assertEqual(f['random_unselected_unmeasured'],[])
  r=m.score_validation(val,f);self.assertEqual(r['unmeasured_component_prediction']['status'],'NO_TRAIN_UNMEASURED_P5_SUBJECTS')
  self.assertIsNone(r['unmeasured_component_prediction']['MAE'])

 def test10_extra_subject_pairing_failure_and_unfrozen_val_are_refused(self):
  *_,f,val=full_fixture();f.pop('frozen_utc')
  with self.assertRaisesRegex(ValueError,'freeze receipt'):m.score_validation(val,f)
  *_,f,val=full_fixture();next(iter(val.values()))[0]['init']='different'
  with self.assertRaisesRegex(ValueError,'Unpaired'):m.score_validation(val,f)
  native,lib,g,b=fixture();g['edges']=g['edges'][:-1]
  with self.assertRaisesRegex(ValueError,'frozen graph'):m.train_freeze_payload(b,native,lib,graph=g)

 def test11_output_wrappers_render_existing_results_only_and_exclusive(self):
  *_,f,val=full_fixture();result=m.score_validation(val,f)
  with tempfile.TemporaryDirectory()as td:
   root=Path(td);base=root/m.OUT;base.mkdir(parents=True)
   for name,value in [('STATE.json',{'phase':'RUNNING'}),('FROZEN_CHOICES.json',f),('RESULTS.json',result)]:
    (base/name).write_text(json.dumps(value))
   with self.assertRaisesRegex(ValueError,'WAIT'):m.render(root)
   (base/'STATE.json').write_text('{"phase":"COMPLETE_SCORED"}')
   self.assertEqual(m.render(root)['status'],'P6_REPORTS_WRITTEN')
   with self.assertRaisesRegex(ValueError,'Exclusive'):m.render(root)
   self.assertEqual(m.write_train_outputs(root,f)['status'],'P4_TRAIN_CONTENT_WRITTEN_NOT_FROZEN')

 def test12_pilot_negative_publisher_retains32_failures_all10dials(self):
  native,_,_,_=fixture();rows={}
  for mid in('open','pick'):
   source=next(iter(native[mid].values()))[:32];rows[mid]={}
   for cid in phase.candidate_ids(mid):
    rs=copy.deepcopy(source)
    for r in rs:r['cid']=cid
    rows[mid][cid]=rs
  with tempfile.TemporaryDirectory()as td:
   r=m.write_pilot_report(Path(td),{'status':'PILOT_NEGATIVE','passed':False},rows)
   self.assertEqual(r['gate_status'],'PILOT_NEGATIVE')
   base=Path(td)/m.OUT/'P1_reports'
   self.assertEqual(len((base/'P1_NATIVE_ALL_DIALS.csv').read_text().splitlines()),11)
   self.assertIn('不能将停止解释成已经验证没有任何trade-off',(base/'REPORT_ZH.md').read_text())

 def test13_smoke_runtime_stop_is_partial_not_scientific_negative(self):
  native,_,_,_=fixture();rows={'open':{},'pick':{}}
  cid=next(iter(native['open']));rows['open'][cid]=copy.deepcopy(native['open'][cid][:16])
  with tempfile.TemporaryDirectory()as td:
   result=m.write_pilot_report(Path(td),{'status':'STOP_SMOKE_IMPLEMENTATION'},rows)
   self.assertFalse(result['complete_native_10x32'])
   text=(Path(td)/m.OUT/'P1_reports/REPORT_ZH.md').read_text()
   self.assertIn('不是PILOT_NEGATIVE的科学阴性',text);self.assertIn('/16',text)


if __name__=='__main__':main()
