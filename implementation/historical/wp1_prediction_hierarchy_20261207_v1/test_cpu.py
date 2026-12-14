"""Small synthetic CPU-only tests; no actual experiment outcome reads."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('wp1_candidate',HERE/'analyze.py')
M=importlib.util.module_from_spec(spec);sys.modules[spec.name]=M;spec.loader.exec_module(M)
Q=M.dependency(M.ROOT,'quick')

def fixture():
    records=[]
    ids={m:[m+str(i) for i in range(4)] for m in ('open','pick')}
    for i in range(4):
        for j in range(4):
            for lane in range(16):
                ok=lane!=0
                records.append(dict(sample_id=f'{i}:{j}:{lane}',cid=f'{i}|{j}',pair=[i,j],
                    repeat=0,lane=lane,open_ok=ok,ta=30.+lane,ca=100.+lane,
                    h=[.99,0.,.1,.2,.3,0.,0.,1.],feature_error=None,
                    downstream=[int(lane%3!=0),20.+j,50.+lane] if ok else None,
                    success=int(ok and lane%3!=0),total_t=50.+lane+j if ok else 30.+lane,
                    total_c=150.+2*lane if ok else 100.+lane,
                    block=dict(build='scene'+str(lane),init='train'+str(lane),repeat=0)))
    native={m:{} for m in ('open','pick')}
    for mid in native:
        for cid in ids[mid]:
            native[mid][cid]=[dict(cid=cid,sample_id=f'{cid}:{rep}:{lane}',lane=lane,repeat=rep,
                success=int(lane!=0),total_t=25.+lane,total_c=50.+lane,
                block=dict(build='scene'+str(lane),init='train'+str(lane)))
                for rep in range(4) for lane in range(16)]
    return records,native,ids

class Tests(unittest.TestCase):
    def test_01_joint_convolution_cannot_replace_by_means(self):
        a=[dict(success=1,total_t=0,total_c=0)]
        b=[dict(success=1,total_t=1,total_c=10),dict(success=1,total_t=10,total_c=1)]
        p=M.native_prediction(a,b,[dict(query_id='q',D=6,C=6)])
        self.assertEqual(p['probabilities']['q'],0.)

    def test_02_failure_mass_is_not_renormalized(self):
        bank=[dict(success=1,total_t=1,total_c=1),dict(success=0,total_t=3,total_c=3)]
        p=M.native_prediction(bank,bank,[dict(query_id='success',D=None,C=None)])
        self.assertEqual(p['probabilities']['success'],.25)

    def test_03_plugin_boundary_degeneracy_is_explicit(self):
        for p in (0,1):
            r=M.binomial_reference(16,p);self.assertTrue(r['degenerate_boundary']);self.assertEqual(r['plugin_mae'],0)
        self.assertAlmostEqual(M.binomial_reference(16,.5)['plugin_mse'],.25/16)
        self.assertGreater(M.binomial_reference(16,.5)['plugin_mae'],0)

    def test_04_cluster_draws_pair_bank_candidates_not_iid_rows(self):
        _,native,ids=fixture();bank=[r for g in native['open'].values() for r in g]
        draw=M.resample_bank(bank,np.random.default_rng(17),True)
        self.assertEqual(len(draw),256)
        groups=M.split_native(draw)
        reference=[(r['lane'],r['repeat']) for r in groups[ids['open'][0]]]
        for rows in groups.values():
            self.assertEqual(len(rows),64);self.assertEqual(reference,[(r['lane'],r['repeat']) for r in rows])
        self.assertLess(len(set(reference)),64)

    def test_05_existing_models_and_folds_are_exactly_reused(self):
        records,native,ids=fixture();old=Q.analyze_records(records);new,queries=M.evaluate(Q,records,native,ids)
        self.assertEqual(new[:len(old['rows'])],old['rows']);self.assertEqual(len(new),64)
        self.assertEqual(queries,old['fixed_queries'])

    def test_06_heldout_outcomes_do_not_fit_own_fold(self):
        records,native,ids=fixture();a,_=M.evaluate(Q,records,native,ids)
        changed=copy.deepcopy(records)
        for row in changed:
            if row['pair']==[0,0]:
                row.update(success=1,total_t=999,total_c=999,ta=999,ca=999)
        b,_=M.evaluate(Q,changed,native,ids)
        for model in M.MODELS:
            self.assertEqual(M.indexed(a)[((0,0),model)]['prediction'],M.indexed(b)[((0,0),model)]['prediction'])

    def test_07_common_coverage_never_imputes_missing_as_zero(self):
        records,native,ids=fixture();rows,queries=M.evaluate(Q,records,native,ids)
        r=M.indexed(rows)[((0,0),M.MODELS[-1])];r['prediction']['probabilities']=None
        r['scores']=Q.score_prediction(r['prediction'],[x for x in records if x['pair']==[0,0]],queries)
        common=M.common_cells(rows,queries)
        self.assertEqual(len(common['success']),15)
        self.assertTrue(all(x['fixed_common_cells']==15 for x in M.summarize(rows,queries)))

    def test_08_bootstrap_refits_and_preserves_conditional_scope(self):
        records,native,ids=fixture();rows,queries=M.evaluate(Q,records,native,ids);common=M.common_cells(rows,queries)
        class Count:
            calls=0
            def __getattr__(self,name):return getattr(Q,name)
            def analyze_records(self,*a,**kw):self.calls+=1;return Q.analyze_records(*a,**kw)
        proxy=Count();out=M.bootstrap(proxy,records,native,ids,queries,common,2,17,60)
        self.assertEqual(proxy.calls,2);self.assertEqual(out['completed'],2)
        self.assertEqual(len(out['delta_intervals']),120)
        self.assertTrue(all(r['valid_replicates']==2 for r in out['delta_intervals']))

    def test_09_cpu_time_cap_cannot_fake_complete(self):
        records,native,ids=fixture();rows,queries=M.evaluate(Q,records,native,ids)
        out=M.bootstrap(Q,records,native,ids,queries,M.common_cells(rows,queries),2,17,0)
        self.assertEqual(out['completed'],0);self.assertFalse(out['complete'])
        self.assertTrue(all(x['percentile95'] is None for x in out['delta_intervals']))

    def test_10_n64_scores_frozen_predictions_without_refitting(self):
        records,native,ids=fixture();rows,queries=M.evaluate(Q,records,native,ids)
        class Episode:
            success=True;duration=1.;contact=1.
        class NativeLoader:
            @staticmethod
            def optional_refinement(*a):return {'0|0':[Episode() for _ in range(48)]},{'0|0'},'OBSERVED',{}
        result=M.supplemental64(None,7000,NativeLoader,Q,None,records,rows,queries)
        self.assertFalse(result['predictions_refitted']);self.assertFalse(result['independent_confirmation'])
        self.assertEqual(result['candidates'],1)
        self.assertTrue(all(r['total_n']==64 for r in result['rows']))

if __name__=='__main__':unittest.main(verbosity=2)
