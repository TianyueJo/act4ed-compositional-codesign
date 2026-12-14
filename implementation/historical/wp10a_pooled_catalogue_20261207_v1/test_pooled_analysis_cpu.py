"""Synthetic-only tests. No existing TRAIN/VAL outcomes are read."""
from pathlib import Path
from unittest import TestCase, main
import copy
import importlib.util
import json
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pooled_under_test',HERE/'pooled_analysis.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def row(i,j,r,lane,raw=False):
 eid=f'{88000+r}:{lane}:{lane}:0';a=bool(lane%5);b=bool(lane%4)
 record=dict(pair=[i,j],cid=m.pair_id(i,j),sample_id=(f'raw{i}_{j}/'if raw else m.pair_id(i,j)+'/')+eid,
   lane=lane,repeat=r,block=dict(build=f's{lane%4}',init=f'i{lane}',repeat=r),open_ok=a,ta=20+i,ca=100+i,
   downstream=[b,30+j,200+j]if a else None,success=a and b,total_t=20+i+(30+j if a else 0),
   total_c=100+i+(200+j if a else 0))
 if not raw:record['episode_id']=eid
 return record


def fixture():
 bundles={};extras={};mapping={mid:{f'{mid[0].upper()}{i+1}':f'{mid}_raw{i}'for i in range(7)}for mid in('open','pick')}
 for seed,nref in((7000,5),(7001,6)):
  native={}
  for mid in('open','pick'):
   native[mid]={f'{mid[0].upper()}{i+1}':[dict(cid=f'{mid[0].upper()}{i+1}',sample_id=f'{mid[0].upper()}{i+1}/{88000+r}:{l}:{l}:0',
      lane=l,repeat=r,block=dict(build=f's{l%4}',init=f'i{l}'),success=bool(l%4),total_t=20+i,total_c=100+i)
       for r in range(4)for l in range(16)]for i in range(4)}
  bundles[seed]=dict(records=[row(i,j,0,l)for i in range(4)for j in range(4)for l in range(16)],native=native)
  pairs=[(0,0),(0,1),(1,0),(1,1),(2,2),(3,3)][:nref]
  extras[seed]=[row(i,j,r,l,True)for i,j in pairs for r in(1,2,3)for l in range(16)]
 pooled=m.pool_inputs(bundles,extras,mapping)
 pooled['resources']=[dict(resource_id=f'B{i+1}',D=float(35+5*(i//3)),C=float(200+100*(i%3)))for i in range(9)]
 return bundles,extras,mapping,pooled


def frozen_fixture():
 cids=['O1/P1','O1/P2','O2/P5','O5/P2']
 resources=[dict(resource_id=f'B{i+1}',D=float(50+i),C=float(300+10*i))for i in range(9)]
 choices=[]
 for model in('K1','M0'):
  for q in resources:
   for p in(.5,.75,None):
    choices.append(dict(model=model,query=dict(q,p=p,query_id=q['resource_id']+('_dual'if p is None else f'_p{p}')),
        candidate=None if p==.75 else'O2/P5',predicted_q=.5,ties=['O2/P5']))
 return dict(protocol='wp10a-frozen-component-choices-v1',plan_sha256=m.PLAN_SHA,frozen_utc='synthetic',queries=resources,choices=choices,
   validation_candidates=cids,measured_combinations=['O1/P1','O1/P2'],predictions={z:{c:[.25 if z=='K1'else .5]*9 for c in cids}for z in('K1','M0')},
   fixed_controls=dict(original='O1/P1',best_measured_fixed='O1/P2'))


def val_fixture():
 f=frozen_fixture();a=np.ones((4,64,3));a[:,:,1]=45;a[:,:,2]=100;a[0,:32,0]=0;a[2,:48,0]=0
 layout=[dict(scene=f's{i%4}',initial=f'i{i}',block=i//16,lane=i%16)for i in range(64)]
 return a,layout,f['validation_candidates'],f


class SyntheticCPU(TestCase):
 def test01_source_episode_slashes_and_original_two_runs(self):
  b,e,mapping,p=fixture();self.assertEqual(p['audit']['chain_episodes'],1040);self.assertEqual(p['audit']['source_rows'],{'7000':496,'7001':544})
  self.assertEqual(p['audit']['Original_chain_n'],128);self.assertEqual(p['audit']['Original_native_n'],{'open':128,'pick':128})
  self.assertEqual(len({r['sample_id']for r in p['records']}),1040);self.assertEqual(m.episode_id(b[7000]['records'][0]),'88000:0:0:0')
  self.assertEqual(m.episode_id(e[7000][0]),'88001:0:0:0')

 def test02_repeat_duplication_and_panel_mismatch_refused(self):
  b,e,mp,_=fixture();e[7000].append(copy.deepcopy(b[7000]['records'][0]))
  with self.assertRaisesRegex(ValueError,'duplicated'):m.pool_inputs(b,e,mp)
  b,e,mp,_=fixture();b[7001]['records'][0]['block']['init']='bad'
  with self.assertRaisesRegex(ValueError,'panels differ'):m.pool_inputs(b,e,mp)

 def test03_mapping_31_measured_and18_cross_unmeasured(self):
  _,_,_,p=fixture();self.assertEqual(sum(r['measured']for r in p['coverage']),31);self.assertEqual(sum(r['cross_seed']for r in p['coverage']),18)
  self.assertEqual(m.global_index(7001,1),4);self.assertEqual(m.global_index(7001,0),0)
  self.assertTrue(all(not r['measured']for r in p['coverage']if r['cross_seed']))

 def test04_joint_sum_law_keeps_both_failure_denominators(self):
  q=m.module('num').exact_cdf_convolution([(True,2,8,0),(False,1,2,None)],{0:[(True,3,4),(False,2,1)]},[(5,12),(5,11)])
  np.testing.assert_equal(q,[.25,0.])
  q=m.module('num').exact_cdf_convolution([(True,2,8,0)],{0:[]},[(5,12)])
  self.assertTrue(np.isnan(q[0]))

 def test05_eight_slot_cap_keeps_controls_cross_and_M0(self):
  # 4K1+2cross+M0+2fixed=9. Exactly one optional K1 is removed.
  choices=[dict(model='K1',candidate=c)for c in['O2/P2','O2/P3','O3/P2','O3/P3']]+[dict(model='M0',candidate='O6/P6')]
  pred={'K1':{'O2/P5':[.6]*9,'O5/P2':[.5]*9},'M0':{}}
  s=m.cap_validation(choices,pred,{'O2/P2','O2/P3','O3/P2','O3/P3'},'O7/P7')
  self.assertEqual(len(s['candidates']),8);self.assertEqual(s['removed_optional_K1'],['O3/P3'])
  self.assertTrue({'O1/P1','O7/P7','O2/P5','O5/P2','O6/P6'}<=set(s['candidates']))
  self.assertEqual(choices[-2]['candidate'],'O3/P3')

 def test06_train_solver_49_forecasts_all54labels_and_front_argmax(self):
  *_,p=fixture();v=m.solve_train(p);f=v['freeze_payload']
  self.assertEqual(len(f['predictions']['K1']),49);self.assertEqual(len(f['choices']),54)
  self.assertEqual(f['mapping'],p['mapping']);self.assertTrue(len(v['validation_candidates'])<=8)
  self.assertEqual(len(f['crossseed_unmeasured_candidates']),2)
  for model,ps in f['predicted_fronts'].items():
   for pts in ps.values():
    for r in pts:self.assertEqual(r['canonical_argmax_witness'],min(r['argmax_witnesses']))

 def test07_all64_joint_counts_forecasts_and_pairing(self):
  a,l,c,f=val_fixture();r=m.score_validation(a,l,c,f)
  x=next(x for x in r['query_scores']if x['status']=='SCORED');self.assertEqual((x['hits'],x['n'],x['q_observed']),(16,64,.25))
  self.assertEqual(x['difference'],-.25);self.assertEqual(len(r['query_scores']),54)
  self.assertEqual(r['crossseed_prediction'][0]['MAE'],{'K1':0.,'M0':.25});self.assertEqual(r['bootstrap_B'],2000)
  self.assertFalse(r['reroute']);self.assertFalse(r['refit'])

 def test08_missing_routes_not_zero_or_available_only_average(self):
  a,l,c,f=val_fixture();f['choices'][2]['candidate']='O7/P7';r=m.score_validation(a,l,c,f)
  self.assertEqual(r['query_scores'][2]['status'],'UNSCORABLE');self.assertIsNone(r['query_scores'][2]['q_observed'])
  self.assertEqual(r['adaptive_vs_fixed_secondary'][0]['status'],'UNDEFINED_FULL_QUERY_COVERAGE_NOT_MEASURED')
  self.assertIsNone(r['adaptive_vs_fixed_secondary'][0]['difference'])

 def test09_pairing_horizon_and_missing_scenario_refused(self):
  a,l,c,f=val_fixture();l[0]['initial']=l[4]['initial']
  with self.assertRaisesRegex(ValueError,'unique initial'):m.score_validation(a,l,c,f)
  a,l,c,f=val_fixture();a[0,0,1]=401
  with self.assertRaisesRegex(ValueError,'horizon'):m.score_validation(a,l,c,f)

 def test10_plan_required_before_real_loader(self):
  with tempfile.TemporaryDirectory()as td:
   with self.assertRaisesRegex(ValueError,'Bind root PLAN'):m.load_pooled_train(Path(td))

 def test11_render_waits_and_never_overwrites(self):
  with tempfile.TemporaryDirectory()as td:
   b=Path(td)/m.OUT;b.mkdir(parents=True);(b/'STATE.json').write_text('{"phase":"RUNNING"}')
   with self.assertRaisesRegex(ValueError,'WAIT'):m.render(Path(td))
   self.assertFalse((b/'reports').exists())

 def test12_synthetic_complete_render_retains_null_and_source_pins(self):
  with tempfile.TemporaryDirectory()as td:
   root=Path(td);b=root/m.OUT;b.mkdir(parents=True)
   (b/'PLAN.json').write_bytes((m.ROOT/m.OUT/'PLAN.json').read_bytes())
   a,l,c,f=val_fixture();r=m.score_validation(a,l,c,f)
   for name,value in [('STATE.json',{'phase':'COMPLETE_SCORED'}),('FROZEN_CHOICES.json',f),('RESULTS.json',r)]:
    (b/name).write_text(json.dumps(value))
   result=m.render(root);self.assertEqual(result['status'],'REPORTS_WRITTEN')
   manifest=json.loads((b/'reports/REPORT_MANIFEST.json').read_text());self.assertFalse(manifest['bootstrap_recomputed'])
   self.assertIn('ALL_QUERY_SCORES.csv',manifest['files']);self.assertIn('ABSTAIN',(b/'reports/ALL_QUERY_SCORES.csv').read_text())
   with self.assertRaisesRegex(ValueError,'Exclusive'):m.render(root)


if __name__=='__main__':main()
