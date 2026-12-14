"""Synthetic pure-CPU scoring tests. No real prospective results are read."""
import copy
import importlib.util
from pathlib import Path
import unittest
import numpy as np

s = importlib.util.spec_from_file_location('prospective_scoring_test', Path(__file__).with_name('scoring.py'))
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)


def fixture():
    labels = [dict(query_id=f'p{p}_d{d}_c{c}', D=d, C=c, p=p)
              for p in (.5,.75) for d in (2,4,8) for c in (3,6,9)]
    E2 = []
    for q in labels:
        for model in ('M0','K1','whole_chain_train_table'):
            E2.append(dict(query=q, model=model, candidate=None if model=='M0' else 'O2/P1',
                           dual_candidate='O2/P1', predicted_q=.5))
    E3 = [dict(model=k,mode=mode,query=q,candidate='O4/P4' if mode=='point' else None)
          for q in labels for k in ('K1','K3','K6') for mode in ('point','lower')]
    choices={'seed7000':dict(E2=E2,E3=E3,best_K=1)}
    layout=[dict(scene='scene'+str(i%8),initial='init'+str(i),block=i//16,lane=i%16)for i in range(64)]
    arr=np.zeros((2,64,3));arr[:,:,1]=2;arr[:,:,2]=3;arr[0,::4,0]=1;arr[1,::2,0]=1
    return arr,layout,['O1/P1','O2/P1'],choices


class Tests(unittest.TestCase):
    def test_1_joint_failure_denominator_and_same_panel_difference(self):
        arr,layout,cids,ch=fixture();r=m.score_bundle(7000,arr,layout,cids,ch)
        q=next(x for x in r['rows']if x['model']=='K1')
        self.assertEqual((q['successes'],q['n'],q['q']),(32,64,.5))
        self.assertEqual((q['baseline_successes'],q['difference']),(16,.25))
        self.assertEqual(r['native_success_counts'],{'O1/P1':16,'O2/P1':32})
        self.assertEqual(len(r['rows']),126);self.assertEqual(r['status_counts']['ABSTAIN'],18)
        self.assertFalse(r['old_scores_merged']);self.assertFalse(r['test_reselection'])

    def test_2_all23_scope_means_no_missing_extra_or_duplicate_subject(self):
        arr,l,c,ch=fixture()
        for names,a in [(['O1/P1'],arr[:1]),(c+['O3/P3'],np.zeros((3,64,3))),([c[0],c[0]],arr)]:
            with self.assertRaises(ValueError):m.score_bundle(7000,a,l,names,ch)

    def test_3_complete64_scenario_metadata_not_pixel_pairing(self):
        arr,l,c,ch=fixture();l[1]=copy.deepcopy(l[0])
        with self.assertRaises(ValueError):m.score_bundle(7000,arr,l,c,ch)
        arr,l,c,ch=fixture();l[0]['batch']=3
        with self.assertRaises(ValueError):m.score_bundle(7000,arr,l,c,ch)
        arr,l,c,ch=fixture()
        for r in l:r['batch']=r.pop('block');r['init']=r.pop('initial')
        self.assertEqual(m.score_bundle(7000,arr,l,c,ch)['cluster_count']['process_block'],4)

    def test_4_invalid_finite_success_integer_resources_rejected(self):
        for field,value in [(0,.3),(1,-1),(1,2.5),(2,float('nan'))]:
            arr,l,c,ch=fixture();arr[0,0,field]=value
            with self.assertRaises(ValueError):m.score_bundle(7000,arr,l,c,ch)

    def test_5_uncovered_contracts_not_zero_or_perfect_reliability(self):
        arr,l,c,ch=fixture();r=m.score_bundle(7000,arr,l,c,ch)
        self.assertEqual({x['status']for x in r['contracts']},{'ABSTAIN','UNSCORABLE'})
        self.assertTrue(all(x['q']is None and x['n']is None for x in r['contracts']))
        self.assertTrue(all(x['descriptive_reliability']is None for x in r['contract_reliability_secondary']))

    def test_6_repeatability_no_mutation_and_unchanged_choice_even_when_bad(self):
        arr,l,c,ch=fixture();before=copy.deepcopy(ch);a=m.score_bundle(7000,arr,l,c,ch)
        arr[1,:,0]=0;b=m.score_bundle(7000,arr,l,c,ch)
        self.assertEqual(ch,before);self.assertEqual([x['candidate']for x in a['rows']],[x['candidate']for x in b['rows']])
        self.assertEqual(b,m.score_bundle(7000,arr,l,c,ch))

    def test_7_original_identical_route_has_zero_paired_interval(self):
        arr,l,c,ch=fixture()
        for row in ch['seed7000']['E2']:row['candidate']=row['dual_candidate']='O1/P1'
        r=m.score_bundle(7000,arr[:1],l,c[:1],ch)
        self.assertTrue(all(x['paired_scene_difference95']==[0.,0.]for x in r['rows']))

    def test_8_predeclared_statistics_and_forecast_identity(self):
        arr,l,c,ch=fixture()
        with self.assertRaises(ValueError):m.score_bundle(7000,arr,l,c,ch,B=1)
        with self.assertRaises(ValueError):m.score_bundle(7000,arr,l,c,ch,forecasts={'seed':7001})


if __name__=='__main__':unittest.main()
