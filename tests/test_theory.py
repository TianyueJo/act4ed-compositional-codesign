"""Exact finite WP8-style examples; no robot, data or model dependencies."""
from fractions import Fraction as F
import unittest

from skill_codesign.theory import (
    Outcome, law, unit, bind, compose, success_probability, mixture,
    boolean_information_loss_example, conditional_contract_example, run_checks,
)


class TheoryTests(unittest.TestCase):
    def test_mass_and_exact_inputs(self):
        a=law([((1,0,0),F(1,3)),((1,0,0),F(2,3))])
        self.assertEqual(a,{Outcome(1,0,0):F(1)})
        with self.assertRaises(ValueError):law([((1,0,0),F(1,2))])
        with self.assertRaises(ValueError):law([((1,0,0),.5),((1,0,1),.5)])
        with self.assertRaises(ValueError):Outcome(-1,0,0)

    def test_failure_is_absorbing_and_resources_are_kept(self):
        aa=law([((2,3,None),F(1,4)),((1,1,0),F(3,4))])
        calls=[]
        def b(state):
            calls.append(state);return law([((4,5,None),1)])
        out=bind(aa,b)
        self.assertEqual(calls,[0])
        self.assertEqual(out[Outcome(2,3,None)],F(1,4))
        self.assertEqual(out[Outcome(5,6,None)],F(3,4))
        self.assertEqual(success_probability(out),0)

    def test_independent_profiles_lose_handoff_distribution(self):
        x=boolean_information_loss_example()
        self.assertEqual(x['native_A0_success'],x['native_A1_success'])
        self.assertEqual(x['native_B_uniform_success'],'1/2')
        self.assertEqual(x['true_A0_then_B'],'1');self.assertEqual(x['true_A1_then_B'],'0')
        self.assertTrue(all(r['same']for r in x['native_profile_equal_checks']))

    def test_conditional_contract_not_native_average_product(self):
        x=conditional_contract_example()
        self.assertEqual(x['product_lower_bound'],'3/8')
        self.assertEqual(x['actual_budget_success'],'1/2')
        self.assertEqual(x['incorrect_native_reference_product'],'9/16')
        self.assertFalse(x['independence_assumed'])

    def test_general_finite_unit_and_associativity(self):
        a=lambda s:law([((1,2,s),F(1,3)),((3,1,1-s),F(1,3)),((4,5,None),F(1,3))])
        b=lambda s:law([((2,0,1-s),F(1,2)),((7,8,None),F(1,2))])
        c=lambda s:law([((0,3,s),F(2,3)),((2,2,None),F(1,3))])
        for s in (0,1):
            self.assertEqual(compose(unit,a)(s),a(s))
            self.assertEqual(compose(a,unit)(s),a(s))
            self.assertEqual(compose(compose(a,b),c)(s),compose(a,compose(b,c))(s))
        self.assertEqual(compose(a,b)(0)[Outcome(4,5,None)],F(1,3))

    def test_budget_event_and_run_checks_are_json_friendly(self):
        import json
        dist=law([((2,3,0),F(1,2)),((0,0,None),F(1,2))])
        self.assertEqual(success_probability(dist,(2,3)),F(1,2))
        self.assertEqual(success_probability(dist,(1,3)),0)
        result=run_checks();json.dumps(result,allow_nan=False)
        self.assertEqual(result['status'],'PASS_EXACT_FINITE_EXAMPLES')
        self.assertTrue(result['conditional_product']['associativity_exact'])


if __name__=='__main__':unittest.main(verbosity=2)
