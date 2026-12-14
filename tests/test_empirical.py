"""Synthetic CPU tests of the portable, sealed-algorithm adaptation."""
import copy
import math
import unittest

from skill_codesign.empirical import (
    Sample, OpenSample, Query, joint_success_probability, convolve, fit_k1,
    crossfit_k1, crossfit_fourfold_k1, fourfold_pairs, select_candidates, minimal_front,
)


def bank():
    result = []
    for i in range(4):
        for j in range(4):
            for repeat in range(2):
                result.append(dict(pair=[i,j],sample_id=f'{i}:{j}:{repeat}',
                    open_ok=bool(repeat),ta=1,ca=2,
                    downstream=[j % 2 == 0,3,4] if repeat else None,
                    success=bool(repeat) and j % 2 == 0,
                    total_t=4 if repeat else 1,total_c=6 if repeat else 2))
    return result


class EmpiricalTests(unittest.TestCase):
    def test_joint_event_keeps_failed_denominator_and_boundaries(self):
        rows=[Sample(True,3,4),Sample(False,0,0),Sample(True,3,5)]
        self.assertEqual(joint_success_probability(rows,Query(3,4)),1/3)
        self.assertEqual(joint_success_probability(rows,(3,None)),2/3)
        with self.assertRaises(ValueError):joint_success_probability([],Query(3,4))
        with self.assertRaises(ValueError):Sample(True,float('nan'),0)

    def test_exact_convolution_joint_cost_not_mean_product(self):
        aa=[OpenSample(True,1,8,0),OpenSample(True,8,1,0),OpenSample(False,9,9,None)]
        bb=[Sample(True,1,8),Sample(True,8,1),Sample(False,1,1)]
        r=convolve(aa,{0:bb},[Query(9,9),Query(2,16),Query(16,16)],min_count=1)
        self.assertEqual(r.status,'COMPLETE')
        self.assertEqual(r.probabilities,(2/9,1/9,4/9))
        self.assertEqual(r.q,r.values)
        self.assertEqual(r.prefix_count,3)

    def test_different_classes_use_their_own_denominators(self):
        aa=[OpenSample(True,1,1,'x'),OpenSample(True,1,1,'y')]
        bb={'x':[Sample(True,1,1)],'y':[Sample(True,1,1),Sample(False,1,1)]}
        r=convolve(aa,bb,[(2,2)],min_count=1)
        self.assertEqual(r.q,(.75,))

    def test_whole_candidate_fallback_includes_empty_nominal_class(self):
        aa=[OpenSample(True,1,1,0),OpenSample(True,1,1,1)]
        good=[Sample(True,1,1)]*8;bad=[Sample(False,1,1)]*8
        r=convolve(aa,{0:good,1:bad},[(2,2)],min_count=8,nominal_interfaces=[0,1,2])
        self.assertTrue(r.whole_candidate_fallback)
        self.assertEqual(r.fallback_trigger_interfaces,(2,));self.assertEqual(r.downstream_counts[2],0)
        self.assertEqual(r.q,(.5,));self.assertEqual(r.pooled_count,16)

    def test_missing_downstream_is_none_but_all_failed_prefix_is_zero(self):
        r=convolve([OpenSample(True,1,1,0)],{0:[]},[(9,9)])
        self.assertEqual(r.status,'UNSUPPORTED');self.assertEqual(r.q,(None,))
        all_failed=convolve([OpenSample(False,7,8,None)],{0:[]},[(9,9)],nominal_interfaces=[0])
        self.assertEqual(all_failed.status,'COMPLETE');self.assertEqual(all_failed.q,(0.,))
        with self.assertRaises(ValueError):convolve([],{0:[]},[(9,9)])

    def test_direct_float_addition_boundary(self):
        aa=[OpenSample(True,.1,0,0)];bb=[Sample(True,.2,0)]
        r=convolve(aa,{0:bb},[(.3,0),(.1+.2,0)],min_count=1)
        self.assertEqual(r.q,(0.,1.))

    def test_held_pair_outcomes_never_enter_either_bank(self):
        rows=bank();held=[(0,0),(1,1),(2,2),(3,3)]
        baseline=crossfit_k1(rows,held,[(4,6)])
        poison=copy.deepcopy(rows)
        for r in poison:
            if tuple(r['pair']) in held:
                r['ta']=float('nan');r['downstream']=['poison'];r['success']='poison'
        changed=crossfit_k1(poison,held,[(4,6)])
        self.assertEqual(baseline.as_dict(),changed.as_dict())
        self.assertEqual(baseline.fit_row_count,24);self.assertEqual(baseline.held_out_row_count,8)
        self.assertFalse(set(baseline.fit_pairs)&set(held))
        self.assertEqual(baseline.predictions[(0,0)].q,(.5,))

    def test_native_public_stage_schema_and_additivity(self):
        r=dict(pair=['a','b'],open_success=False,open_T=5,open_C=7,
               pick_present=False,pick_success=False,pick_T=0,pick_C=0,total_t=5,total_c=7)
        m=fit_k1([r]);self.assertEqual(m.predict(('a','b'),[(9,9)]).q,(0.,))
        r['pick_T']=1
        with self.assertRaises(ValueError):fit_k1([r])
        old=bank()[1];old['total_c']+=1
        with self.assertRaises(ValueError):fit_k1([old])

    def test_duplicate_source_identity_refused_and_no_prefix_evidence_missing(self):
        rows=bank()
        with self.assertRaises(ValueError):fit_k1(rows+[rows[0]])
        m=fit_k1(rows,excluded_pairs=[(i,j) for i in range(1,4) for j in range(4)])
        self.assertEqual(m.predict((9,0),[(9,9)]).q,(None,))

    def test_fourfold_is_exact_sealed_twelve_fit_four_held_design(self):
        folds=crossfit_fourfold_k1(bank(),[(4,6)])
        self.assertEqual(len(folds),4)
        self.assertEqual(set(p for f in folds for p in f.held_out_pairs),{(i,j)for i in range(4)for j in range(4)})
        for f in folds:
            self.assertEqual(len(f.fit_pairs),12);self.assertEqual(len(f.held_out_pairs),4)
        self.assertEqual(fourfold_pairs(range(4),range(4),1),((0,1),(1,2),(2,3),(3,0)))
        with self.assertRaises(ValueError):crossfit_fourfold_k1(bank()[:-2],[(4,6)])

    def test_selection_preserves_ties_abstention_and_missing(self):
        r=select_candidates({'a':[.5,.7,None],'b':[.5,.6,.9]},p_min=.6)
        self.assertEqual(r[0]['status'],'ABSTAIN');self.assertEqual(r[0]['ties'],['a','b'])
        self.assertEqual(r[1]['selected'],'a')
        self.assertEqual(r[2]['status'],'INCOMPLETE_CATALOGUE');self.assertIsNone(r[2]['q'])

    def test_front_uses_joint_surface_and_rejects_missing(self):
        queries=[(1,3),(2,2),(3,1),(3,3)]
        self.assertEqual(minimal_front(queries,[.5,.5,.5,.9],.5),[0,1,2])
        with self.assertRaises(ValueError):minimal_front(queries,[None,.5,.5,.9],.5)


if __name__=='__main__':unittest.main(verbosity=2)
