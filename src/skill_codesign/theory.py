"""Exact finite resource/failure Kleisli examples from the project's WP8 toy.

Adapted from the sealed wp8_exact_toy_20261207_v1/run_v2.py. This is a finite
illustration of standard probability composition, not a new theorem or robotic
validation. None denotes absorbing failure. Its resources are never discarded.
All probabilities and resources use Fraction, so the checks are exact.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Hashable, Mapping
from fractions import Fraction


def _fraction(value):
    if isinstance(value, (float, bool)):
        raise ValueError("use an integer, decimal/rational string or Fraction for exact arithmetic")
    return Fraction(value)


@dataclass(frozen=True)
class Outcome:
    T: Fraction
    C: Fraction
    state: Hashable | None

    def __post_init__(self):
        t, c = _fraction(self.T), _fraction(self.C)
        if t < 0 or c < 0:
            raise ValueError("resources must be nonnegative")
        hash(self.state)
        object.__setattr__(self, "T", t); object.__setattr__(self, "C", c)


def law(rows):
    """Validate a normalized finite law; merge equal outcome support elements.

    Accept Mapping[Outcome,probability] or iterable(Outcome,probability) pairs.
    An outcome may alternatively be a (T,C,state) tuple.
    """
    result = {}
    for outcome, probability in (rows.items() if isinstance(rows, Mapping) else rows):
        out = outcome if isinstance(outcome, Outcome) else Outcome(*outcome)
        p = _fraction(probability)
        if p < 0:
            raise ValueError("negative probability")
        if p:
            result[out] = result.get(out, Fraction(0)) + p
    if sum(result.values(), Fraction(0)) != 1:
        raise ValueError("a finite law must have total mass exactly one")
    return result


def unit(state):
    return law([(Outcome(0, 0, state), 1)])


def bind(distribution, kernel):
    """Sequential composition with additive cost and absorbing paid failure."""
    result = {}
    for a, pa in law(distribution).items():
        if a.state is None:
            result[a] = result.get(a, Fraction(0)) + pa
            continue
        for b, pb in law(kernel(a.state)).items():
            out = Outcome(a.T+b.T, a.C+b.C, b.state)
            result[out] = result.get(out, Fraction(0)) + pa*pb
    return law(result)


def compose(upstream, downstream):
    return lambda state: bind(upstream(state), downstream)


def success_probability(distribution, budget=None):
    if budget is not None:
        D, C = map(_fraction, budget)
        if D < 0 or C < 0:
            raise ValueError("budget must be nonnegative")
    return sum((p for out, p in law(distribution).items() if out.state is not None and
                (budget is None or (out.T <= D and out.C <= C))), Fraction(0))


def mixture(initial, kernel):
    if sum((_fraction(p) for p in initial.values()), Fraction(0)) != 1 or any(_fraction(p) < 0 for p in initial.values()):
        raise ValueError("initial state distribution must be normalized")
    result = {}
    for state, probability in initial.items():
        p = _fraction(probability)
        for out, q in law(kernel(state)).items():
            result[out] = result.get(out, Fraction(0)) + p*q
    return law(result)


def serialize(distribution):
    return [dict(T=str(o.T), C=str(o.C), state=o.state, probability=str(p))
            for o, p in sorted(law(distribution).items(), key=lambda row: (row[0].T, row[0].C, repr(row[0].state)))]


def boolean_information_loss_example():
    """Equal fixed-reference component profiles do not identify the composition.

    A0/A1 both succeed with resource(1,0), but emit different handoff states.
    B succeeds only at state0. Under its separate uniform native input law,
    B's marginal profile is the same1/2 for either proposed system.
    """
    A0 = lambda _: law([((1, 0, 0), 1)])
    A1 = lambda _: law([((1, 0, 1), 1)])
    B = lambda state: law([((1, 0, 0 if state == 0 else None), 1)])
    reference = {0: Fraction(1,2), 1: Fraction(1,2)}
    native_b = mixture(reference, B)
    profile_checks = []
    for D in (0, 1, 2, 3):
        for C in (0, 1):
            qa, qb = success_probability(A0(0), (D,C)), success_probability(A1(0), (D,C))
            if qa != qb:
                raise AssertionError("component profiles must coincide")
            for p_min in (Fraction(0), Fraction(1,4), Fraction(1,2), Fraction(3,4), Fraction(1)):
                if (qa >= p_min) != (qb >= p_min):
                    raise AssertionError("Boolean summaries differ")
                profile_checks.append(dict(D=D,C=C,p_min=str(p_min),same=True))
    q0 = success_probability(compose(A0,B)(0), (2,0))
    q1 = success_probability(compose(A1,B)(0), (2,0))
    if (q0,q1) != (Fraction(1),Fraction(0)):
        raise AssertionError("nonidentifiability example changed")
    return dict(native_A0_success=str(success_probability(A0(0))),
                native_A1_success=str(success_probability(A1(0))),
                native_B_uniform_success=str(success_probability(native_b)),
                true_A0_then_B=str(q0), true_A1_then_B=str(q1),
                independent_native_product_both=str(success_probability(A0(0))*success_probability(native_b)),
                native_profile_equal_checks=profile_checks,
                scope="Fixed-reference average profiles lose interface information; this does not refute all Boolean co-design.")


def conditional_contract_example():
    """Uniform conditional success/resource bounds imply a conservative product.

    No independence assumption is used: integrate the per-handoff conditional
    bound over upstream successful mass. This finite example verifies its
    numbers only; a general mathematical proof belongs in the accompanying text.
    """
    A = lambda _: law([((1,1,0),Fraction(1,4)), ((1,1,1),Fraction(1,2)), ((2,3,None),Fraction(1,4))])
    B = lambda state: (law([((1,1,0),1)]) if state == 0 else
                       law([((1,1,1),Fraction(1,2)), ((3,4,None),Fraction(1,2))]))
    C = lambda state: law([((1,0,state),Fraction(1,2)), ((1,0,None),Fraction(1,2))])
    pa = success_probability(A(0),(1,1))
    conditional = {state:success_probability(B(state),(1,1)) for state in (0,1)}
    pb = min(conditional.values())
    ab = compose(A,B)(0)
    actual = success_probability(ab,(2,2))
    product = pa*pb
    wrong_reference_product = pa*success_probability(mixture({0:Fraction(1,2),1:Fraction(1,2)},B),(1,1))
    assert actual == Fraction(1,2) >= product == Fraction(3,8)
    assert wrong_reference_product == Fraction(9,16) > actual
    assert ab[Outcome(2,3,None)] == Fraction(1,4)
    assert ab[Outcome(4,5,None)] == Fraction(1,4)
    identities = []
    for name, kernel in [('A',A),('B',B),('C',C)]:
        for state in (0,1):
            assert compose(unit,kernel)(state) == kernel(state)
            assert compose(kernel,unit)(state) == kernel(state)
            identities.append(dict(kernel=name,state=state,left=True,right=True))
    left, right = compose(compose(A,B),C)(0), compose(A,compose(B,C))(0)
    assert left == right
    assert success_probability(left) == Fraction(1,4)
    return dict(p_A=str(pa), p_B_uniform_conditional_lower=str(pb),
                B_by_handoff={str(k):str(v) for k,v in conditional.items()},
                product_lower_bound=str(product), actual_budget_success=str(actual),
                incorrect_native_reference_product=str(wrong_reference_product),
                resource_budget_A=[1,1],resource_budget_B=[1,1],resource_budget_sum=[2,2],
                failure_resource_law=serialize(ab), unit_checks=identities,
                associativity_exact=left == right, three_stage_law=serialize(left),
                three_stage_success=str(success_probability(left)), independence_assumed=False)


def run_checks():
    """Run the exact finite toy only; JSON-friendly return, no file writes."""
    return dict(status="PASS_EXACT_FINITE_EXAMPLES", counterexample=boolean_information_loss_example(),
                conditional_product=conditional_contract_example(),
                limitations=["Finite examples are not ManiSkill evidence or a new theorem.",
                             "Uniform conditional contracts require justification over all allowed handoffs.",
                             "Class-average empirical Bernoulli bounds are not state-uniform contracts."])
