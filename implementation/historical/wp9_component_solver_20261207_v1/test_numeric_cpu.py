import unittest
import numpy as np
import numeric_experiments as num
import solver_core as core


class NumericTests(unittest.TestCase):
    def test_cdf_matches_direct_empirical_convolution(self):
        rng=np.random.default_rng(1919)
        a=[(int(rng.random()<.8),float(rng.integers(0,8)),float(rng.random()*10),i%3) for i in range(48)]
        a=[(s,t,c,k if s else None) for s,t,c,k in a]
        bins={k:[(int(rng.random()<.7),float(rng.integers(0,8)),float(rng.random()*10)) for j in range(16)] for k in range(3)}
        totals=[(x[1]+y[1],x[2]+y[2]) for x in a if x[0] for y in bins[x[3]]]
        queries=np.asarray(totals[::5]+[(0.,0.),(100.,100.),(-1.,-1.)])
        fast=num.exact_cdf_convolution(a,bins,queries)
        reference=core.convolve(a,bins,queries,nominal_classes=range(3))['q']
        np.testing.assert_allclose(fast,reference,atol=1e-12,rtol=0)

    def test_failed_upstream_and_unobserved_downstream(self):
        np.testing.assert_array_equal(num.exact_cdf_convolution([(False,1.,3.,None)],{},[(100.,100.)]),[0.])
        self.assertTrue(np.isnan(num.exact_cdf_convolution([(True,1.,3.,0)],{0:[]},[(100.,100.)])[0]))

    def test_whole_candidate_fallback_and_fit_exclusion(self):
        rows=[]
        for i,j in num.PAIRS:
            for lane in range(16):
                rows.append(dict(pair=[i,j],open_ok=True,ta=1.,ca=2.,downstream=(True,2.,3.),
                    opening_fraction=float(i+lane/100),tcp_object_distance=float(lane),success=True,total_t=3.,total_c=5.,lane=lane,repeat=1))
        fit={(i,(i+1)%4) for i in range(4)}
        q,meta=num.predict(rows,{},[(3.,5.)],6,fit,num.PAIRS)
        self.assertEqual(set(map(tuple,meta['fit_pairs'])),fit)
        self.assertTrue(all(x['fallback'] for x in meta['fallback'].values()))
        np.testing.assert_allclose(q,1.,atol=1e-12,rtol=0)

    def test_metrics_identity_and_empty_front(self):
        a=np.zeros((16,13));m=num.metrics(a,a,np.array([1.,2.]),np.array([1.,2.]),4)
        self.assertEqual(m['regret'],0.)
        self.assertEqual(m['fronts']['0.5']['hausdorff'],0.)
        self.assertIsNone(m['front_support'])


if __name__=='__main__':unittest.main()
