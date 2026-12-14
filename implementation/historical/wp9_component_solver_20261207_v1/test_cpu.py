#!/usr/bin/env python3
"""WP9 E0 synthetic CPU checks. No experiment files or simulator imports."""
from pathlib import Path
import hashlib,importlib.util,json,sys,time,unittest
import numpy as np
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('wp9_solver_core',HERE/'solver_core.py')
s=importlib.util.module_from_spec(spec);sys.modules[spec.name]=s;spec.loader.exec_module(s)

def brute(upstream,bins,queries):
    answer=[]
    for d,c in queries:
        v=0.
        for a in upstream:
            if not a.success:continue
            b=bins[a.k]
            v+=sum(r.success and a.t+r.t<=d and a.c+r.c<=c for r in b)/(len(upstream)*len(b))
        answer.append(v)
    return np.array(answer)

class E0(unittest.TestCase):
    def test_01_two_state_one_zero_native_half(self):
        a0=[s.OpenRow(True,1,1,0)]*8;a1=[s.OpenRow(True,1,1,1)]*8
        bins={0:[s.PickRow(True,1,1)]*8,1:[s.PickRow(False,1,1)]*8}
        self.assertEqual(s.convolve(a0,bins,[(2,2)])['q'][0],1.)
        self.assertEqual(s.convolve(a1,bins,[(2,2)])['q'][0],0.)
        pooled=bins[0]+bins[1]
        for a in (a0,a1):
            native=[s.OpenRow(r.success,r.t,r.c,'one')for r in a]
            self.assertEqual(s.convolve(native,{'one':pooled},[(2,2)])['q'][0],.5)

    def test_02_vectorized_exact_empirical_vs_brute_3x3x3(self):
        rng=np.random.default_rng(9100)
        self.grid=[(float(t),float(c))for t in range(0,61,10)for c in range(0,91,15)]
        for oi in range(3):
            a=[]
            for _ in range(150):
                ok=bool(rng.random()<.8);a.append(s.OpenRow(ok,int(rng.integers(0,20)),int(rng.integers(0,30)),int(rng.integers(0,3))if ok else None))
            for pi in range(3):
                bins={k:[s.PickRow(bool(rng.random()<.75),int(rng.integers(0,30)),int(rng.integers(0,40)))for _ in range(45)]for k in range(3)}
                value=s.convolve(a,bins,self.grid,chunk_size=5)['q']
                np.testing.assert_allclose(value,brute(a,bins,self.grid),atol=1e-14,rtol=1e-14)
                q=value.reshape(7,7)
                self.assertTrue(np.all(np.diff(q,axis=0)>=-1e-14));self.assertTrue(np.all(np.diff(q,axis=1)>=-1e-14))

    def test_03_failures_absorbing_and_joint_not_marginal(self):
        a=[s.OpenRow(True,1,1,0),s.OpenRow(False,99,99,None)]
        b={0:[s.PickRow(True,1,9),s.PickRow(True,9,1)]}
        v=s.convolve(a,b,[(5,5),(10,10)],n_min=1)['q']
        np.testing.assert_array_equal(v,[0,.5])
        self.assertEqual(s.convolve([s.OpenRow(False,3,7,None)],{},[(0,0)])['q'][0],0.)
        self.assertEqual(s.empirical_cdf([s.PickRow(True,1,1),s.PickRow(False,100,100)],[(2,2)])[0],.5)

    def test_04_whole_candidate_fallback_and_missing(self):
        bins={0:[s.PickRow(True,1,1)]*8,1:[s.PickRow(False,1,1)]}
        a=[s.OpenRow(True,0,0,0)]*8
        v=s.convolve(a,bins,[(2,2)])
        self.assertEqual(v['fallback_trigger_classes'],[1]);self.assertEqual(v['fallback_classes'],[0,1])
        self.assertTrue(v['whole_candidate_fallback']);self.assertAlmostEqual(v['q'][0],8/9)
        missing=s.convolve(a,{0:[],1:[]},[(2,2)])
        self.assertEqual(missing['status'],'UNSUPPORTED');self.assertTrue(np.isnan(missing['q']).all())
        with self.assertRaises(ValueError):s.convolve([],bins,[(2,2)])
        with self.assertRaises(ValueError):s.envelope({'O1/P1':missing['q']})
        with self.assertRaises(ValueError):s.convolve([(False,1,1,0)],bins,[(2,2)])

    def test_05_coarse_grid_pruning_counterexample(self):
        early_half=[s.PickRow(True,1,1),s.PickRow(False,0,0)]
        late_full=[s.PickRow(True,9,1)]*2
        coarse=[(0,0),(10,10)]
        self.assertTrue(np.all(s.empirical_cdf(late_full,coarse)>=s.empirical_cdf(early_half,coarse)))
        self.assertTrue(np.any(s.empirical_cdf(late_full,coarse)>s.empirical_cdf(early_half,coarse)))
        self.assertFalse(s.cdf_dominance(late_full,early_half)['weak'])
        a=[s.OpenRow(True,5,0,0)]*8
        self.assertEqual(s.convolve(a,{0:early_half},[(10,10)],n_min=1)['q'][0],.5)
        self.assertEqual(s.convolve(a,{0:late_full},[(10,10)],n_min=1)['q'][0],0.)

    def test_06_full_cdf_pruning_envelope_front_and_tie_recovery(self):
        good=[s.PickRow(True,1,1)]*8;bad=[s.PickRow(True,2,2)]*8
        kernels={'P1':{0:good,1:good},'P2':{0:bad,1:bad},'P3':{0:list(good),1:list(good)}}
        pruned=s.prune_last_stage(kernels,[0,1]);self.assertEqual(pruned['retained'],['P1','P3'])
        self.assertIn(('P1','P3'),pruned['equivalent_pairs'])
        grid=[(t,c)for t in range(4)for c in range(4)]
        a=[s.OpenRow(True,0,0,0)]*8
        allq={p:s.convolve(a,b,grid)['q']for p,b in kernels.items()}
        full=s.envelope(allq);after=s.envelope({p:allq[p]for p in pruned['retained']})
        np.testing.assert_array_equal(full['q'],after['q'])
        for p in (.5,.75,.9):self.assertEqual(s.surface_front(grid,full['q'],p),s.surface_front(grid,after['q'],p))
        self.assertIn('P2',full['argmax'][0]);self.assertNotIn('P2',after['argmax'][0])
        self.assertEqual(s.recover_argmax(allq,after)['argmax'],full['argmax'])

    def test_07_front_incomparables_and_hausdorff_empty(self):
        x=[(1,3),(2,2),(3,1),(3,3),(0,0)];q=[.5,.5,.5,1,0]
        self.assertEqual(s.surface_front(x,q,.5),[0,1,2])
        self.assertEqual(s.normalized_hausdorff([],[],[3,3])['status'],'BOTH_EMPTY')
        self.assertIsNone(s.normalized_hausdorff([],[(1,1)],[3,3])['distance'])
        self.assertAlmostEqual(s.normalized_hausdorff([(0,0)],[(3,4)],[3,4])['distance'],2**.5)

    def test_08_cp_edges_and_contract_batch(self):
        self.assertIsNone(s.binomial_bound(0,0));self.assertEqual(s.binomial_bound(0,8),0.)
        self.assertAlmostEqual(s.binomial_bound(8,8),.05**(1/8))
        self.assertAlmostEqual(s.binomial_bound(0,1,side='upper'),.95)
        a=[s.OpenRow(True,1,1,0)]*8;b={0:[s.PickRow(True,1,1)]*8}
        point=s.contract_values(a,b,[(2,2),(1,1)],[[(1,1)],[(1,1)]],lower=False)
        np.testing.assert_array_equal(point['values'],[1,0])
        lower=s.contract_values(a,b,[(2,2)],[[(1,1)]],lower=True)
        self.assertAlmostEqual(lower['values'][0],.05**.25)
        self.assertFalse(lower['results'][0]['statistical_guarantee'])
        self.assertEqual(lower['results'][0]['best']['interface'],(0,))
        self.assertFalse(s.solve_contract(a,b,(.5,2,2),[(1,1)],lower=True)['feasible'])
        missing=s.contract_values(a,{0:[]},[(2,2)],[[(1,1)]])
        self.assertEqual(missing['values'][0],0.);self.assertFalse(missing['has_evidence'][0])
        self.assertTrue(np.isnan(s.contract_values(a,{0:[]},[(2,2)],[[(1,1)]],lower=False)['values'][0]))

if __name__=='__main__':
    receipt=None
    if '--receipt'in sys.argv:
        i=sys.argv.index('--receipt');receipt=Path(sys.argv[i+1]);del sys.argv[i:i+2]
    start=time.monotonic();program=unittest.main(exit=False)
    if receipt:
        value=dict(status='PASS_SYNTHETIC_CPU_ONLY'if program.result.wasSuccessful()else'FAIL',
                   tests_run=program.result.testsRun,failures=len(program.result.failures),errors=len(program.result.errors),
                   elapsed_seconds=time.monotonic()-start,source_sha256=hashlib.sha256((HERE/'solver_core.py').read_bytes()).hexdigest(),
                   test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),real_data_loaded=False,new_environment_steps=0,GPU_calls=0)
        with receipt.open('x')as f:json.dump(value,f,indent=2);f.write('\n')
    raise SystemExit(not program.result.wasSuccessful())
