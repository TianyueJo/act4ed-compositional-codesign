"""Synthetic only: no real VAL result, simulator, torch or checkpoint read."""
from pathlib import Path
import json
import math
import tempfile
import unittest

import numpy as np
import analysis as a


def fixture():
    layout = [dict(scene=f's{i%21:02d}',init=f'init{i:03d}',batch=i//16,lane=i%16) for i in range(128)]
    arr = np.zeros((2,128,3)); arr[:,:,1]=100;arr[:,:,2]=6000
    plan = dict(analysis=dict(bootstrap_replicates=20000,bootstrap_seed=2026120711,alpha=.05),
                combinations={'A':{'id':'O6/P3'},'B':{'id':'O4/P7'}})
    return arr,layout,['O6/P3','O4/P7'],plan


class CPU(unittest.TestCase):
    def test01_joint_boundary_and_failed_denominator(self):
        arr,layout,cids,plan=fixture();arr[:,:,0]=1
        arr[0,0]=[0,1,1];arr[0,1]=[1,93,a.C_VALUES[1]];arr[0,2]=[1,94,1]
        y=a.joint_events(arr,93,a.C_VALUES[1]);self.assertEqual(y.shape,(2,128))
        self.assertEqual(y[0,:3].tolist(),[0,1,0]);self.assertEqual(y[0].mean(),1/128)

    def test02_variable_cluster_ratio_not_cluster_mean(self):
        v=np.array([[1.],[0.],[0.],[0.]]);g=['small','large','large','large'];B=50;seed=710
        got,meta=a.cluster_replicates(v,g,B=B,seed=seed)
        # Sorted clusters are large(n3,sum0),small(n1,sum1).
        w=np.random.default_rng(seed).multinomial(2,[.5,.5],size=B)
        expected=w[:,1]/(3*w[:,0]+w[:,1])
        np.testing.assert_array_equal(got[:,0],expected)
        self.assertEqual(meta['cluster_sizes'],[3,1]);self.assertTrue(np.any(abs(expected-(w[:,1]/2))>0))

    def test03_paired_weights_and_seed_repeatability(self):
        x=np.arange(20,dtype=float);values=np.column_stack([x,x+1])
        d,m=a.cluster_replicates(values,[i%3 for i in range(20)],B=100,seed=81)
        np.testing.assert_allclose(d[:,1]-d[:,0],1)
        np.testing.assert_array_equal(d,a.cluster_replicates(values,[i%3 for i in range(20)],B=100,seed=81)[0])

    def test04_holm_exact_two_and_strict_threshold(self):
        self.assertEqual(a.holm_adjust([.01,.04]),[.02,.04])
        self.assertEqual(a.holm_adjust([.04,.01]),[.04,.02])
        self.assertEqual(a.holm_adjust([.025,.025]),[.05,.05])
        with self.assertRaises(ValueError):a.holm_adjust([.01,.02,.03])

    def test05_exact_mcnemar_tail_and_ties(self):
        m=a.exact_mcnemar_one_sided([1,1,1,0],[0,0,0,1])
        self.assertEqual(m['preferred_only'],3);self.assertEqual(m['other_only'],1)
        self.assertEqual(m['p_one_sided'],5/16)
        self.assertEqual(a.exact_mcnemar_one_sided([0,1],[0,1])['p_one_sided'],1)

    def test06_both_directions_and_no_centered_substitution(self):
        arr,layout,cids,plan=fixture();arr[0,:64]=[1,90,6000];arr[0,64:]=[0,400,6000];arr[1]=[1,100,6000]
        r=a.score_bundle(arr,layout,cids,plan)
        self.assertTrue(r['crossing_confirmed']);self.assertEqual(r['decision'],'BOTH_DIRECTIONS_CONFIRMED')
        self.assertEqual([t['observed_difference'] for t in r['primary_tests']],[.5,.5])
        self.assertEqual([t['scene']['p_bootstrap_tail'] for t in r['primary_tests']],[0,0])
        self.assertEqual(r['overall'][0]['failures'],64);self.assertEqual(r['overall'][0]['mean_T_all_episodes'],245)

    def test07_single_direction_not_crossing(self):
        arr,layout,cids,plan=fixture();arr[0]=[1,90,6000];arr[1]=[1,100,6000]
        r=a.score_bundle(arr,layout,cids,plan)
        self.assertFalse(r['crossing_confirmed']);self.assertEqual(r['decision'],'ONE_DIRECTION_CONFIRMED')
        self.assertFalse(r['primary_tests'][1]['confirmed']);self.assertEqual(r['primary_tests'][1]['scene']['p_bootstrap_tail'],1)

    def test08_all_failures_are_not_missing_or_confirmed(self):
        arr,layout,cids,plan=fixture();r=a.score_bundle(arr,layout,cids,plan)
        self.assertEqual(r['decision'],'NEITHER_DIRECTION_CONFIRMED')
        self.assertEqual([x['counts'] for x in r['descriptive_grid']],[[0,0]]*9)
        self.assertTrue(all(t['holm_adjusted_p']==1 for t in r['primary_tests']))

    def test09_strict_shape_identity_finite_and_grid(self):
        arr,layout,cids,plan=fixture()
        with self.assertRaises(ValueError):a.validate_inputs(arr[:,:64],layout[:64],cids)
        bad=[dict(r) for r in layout];bad[1]['init']=bad[0]['init'];bad[1]['scene']=bad[0]['scene']
        with self.assertRaises(ValueError):a.validate_inputs(arr,bad,cids)
        badarr=arr.copy();badarr[0,0,2]=np.nan
        with self.assertRaises(ValueError):a.validate_inputs(badarr,layout,cids)
        with self.assertRaises(ValueError):a.score_bundle(arr,layout,cids[::-1],plan)
        plan['analysis']['contact_budgets']=[1,2,3]
        with self.assertRaises(ValueError):a.score_bundle(arr,layout,cids,plan)

    def test10_stage_additivity_native_horizons(self):
        arr,layout,cids,plan=fixture();stages=np.zeros((2,128,2,2));stages[:,:,:,0]=50;stages[:,:,:,1]=3000
        a.validate_inputs(arr,layout,cids,stage_arr=stages)
        stages[0,0,0,0]=51
        with self.assertRaises(ValueError):a.validate_inputs(arr,layout,cids,stage_arr=stages)
        stages[0,0,0,0]=50;stages[0,0,0,1]+=1
        with self.assertRaises(ValueError):a.validate_inputs(arr,layout,cids,stage_arr=stages)

    def test11_complete_gate_plan_sha_exclusive_render_and_no_rebootstrap(self):
        arr,layout,cids,plan=fixture();r=a.score_bundle(arr,layout,cids,plan)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/a.OUT_REL;out.mkdir(parents=True)
            a.exclusive(out/'PLAN.json',plan);r['plan_sha256']=a.sha(out/'PLAN.json');a.exclusive(out/'RESULTS.json',r)
            a.exclusive(out/'ACTUAL_COSTS.json',{'confirmed':0,'synthetic':True});a.exclusive(out/'OBSERVED_ARRAY.json',arr.tolist())
            gate=out/'SYNTHETIC_COMPLETION.json';a.exclusive(gate,{'phase':'RUNNING'})
            with self.assertRaises(ValueError):a.render(root,completion_receipt=gate)
            gate.write_text(json.dumps({'phase':'COMPLETE_SCORED','results_sha256':a.sha(out/'RESULTS.json')}))
            original=a.cluster_replicates
            try:
                a.cluster_replicates=lambda *args,**kwargs:(_ for _ in()).throw(AssertionError('Renderer recomputed bootstrap'))
                m=a.render(root,outdir=out,plan_path=out/'PLAN.json',observed_path=out/'OBSERVED_ARRAY.json',completion_receipt=gate)
            finally:a.cluster_replicates=original
            self.assertEqual(len(m['artifacts']),5);self.assertTrue((out/'F1_crossing.png').stat().st_size>1000)
            for p,h in m['artifacts'].items():self.assertEqual(a.sha(out/p),h)
            self.assertIn('没有得到确认',(out/'REPORT_ZH.md').read_text())
            self.assertIn('not confirmed',(out/'REPORT_EN.md').read_text())
            with self.assertRaises(ValueError):a.render(root,completion_receipt=gate)

    def test12_real_coordinator_plan_fields_and_outdir_call(self):
        arr,layout,cids,plan=fixture()
        plan['combinations']=[dict(label='A',cid=cids[0]),dict(label='B',cid=cids[1])]
        plan['hypotheses']=[dict(id='H-tight',D=93,C=a.C_VALUES[1],positive='A',negative='B'),dict(id='H-loose',D=106,C=a.C_VALUES[1],positive='B',negative='A')]
        plan['descriptive']=dict(D=list(a.D_VALUES),C=list(a.C_VALUES))
        r=a.score_bundle(arr,layout,cids,plan)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/a.OUT_REL;out.mkdir(parents=True)
            a.exclusive(out/'PLAN.json',plan);r['plan_sha256']=a.sha(out/'PLAN.json');a.exclusive(out/'RESULTS.json',r)
            a.exclusive(out/'STATE.json',{'phase':'COMPLETE_SCORED'});a.exclusive(out/'ACTUAL_COSTS.json',{'synthetic':True})
            a.exclusive(out/'OBSERVED_ARRAY.json',{'array':arr.tolist(),'layout':layout,'cids':cids})
            m=a.render(out)
            self.assertIn(str(a.OUT_REL/'OBSERVED_ARRAY.json'),m['inputs'])
        plan['hypotheses'][1]['positive']='A'
        with self.assertRaises(ValueError):a.score_bundle(arr,layout,cids,plan)


if __name__=='__main__':unittest.main(verbosity=2)
