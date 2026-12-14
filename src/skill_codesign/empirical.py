"""Portable empirical joint resource laws and pair-held-out K1 composition.

Adapted for the submission from the project's sealed WP9 solver_core.py and
numeric_experiments.py (2026-12-07). This is the same finite empirical product
model: add T/C on the same paired support element before checking the query;
retain upstream failures and downstream failures in their denominators.
No historical directories, policy weights, simulator or outcome loaders are used.

K1 pools downstream measurements across measured predecessor policies. Its
exchangeability/compatibility assumption is empirical, not a Markov-sufficiency
proof. Reusing an existing measured bank does not erase its collection cost.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Hashable, Mapping, Sequence
import math
import numpy as np


def _binary(value):
    if value not in (False, True, 0, 1):
        raise ValueError("success must be binary")
    return bool(value)


def _resource(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("sample resources must be finite and nonnegative")
    return number


@dataclass(frozen=True)
class Sample:
    success: bool
    T: float
    C: float

    def __post_init__(self):
        object.__setattr__(self, "success", _binary(self.success))
        object.__setattr__(self, "T", _resource(self.T))
        object.__setattr__(self, "C", _resource(self.C))


@dataclass(frozen=True)
class OpenSample(Sample):
    interface: Hashable | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.success and self.interface is None:
            raise ValueError("a successful prefix needs an interface class")
        if not self.success and self.interface is not None:
            raise ValueError("a failed prefix has absorbing interface None")
        if self.success:
            hash(self.interface)


@dataclass(frozen=True)
class Query:
    D: float
    C: float | None

    def __post_init__(self):
        object.__setattr__(self, "D", _resource(self.D))
        if self.C is not None:
            object.__setattr__(self, "C", _resource(self.C))

    @property
    def contact_limit(self):
        return math.inf if self.C is None else self.C


def _sample(row):
    if isinstance(row, Sample):
        return Sample(row.success, row.T, row.C)
    if isinstance(row, Mapping):
        return Sample(row["success"], row.get("T", row.get("t")), row.get("C", row.get("c")))
    return Sample(*row)


def _open(row):
    if isinstance(row, OpenSample):
        return row
    if isinstance(row, Mapping):
        return OpenSample(row["success"], row.get("T", row.get("t")), row.get("C", row.get("c")),
                          row.get("interface", row.get("k")))
    return OpenSample(*row)


def _query(row):
    if isinstance(row, Query):
        return row
    if isinstance(row, Mapping):
        return Query(row["D"], row["C"])
    return Query(*row)


def joint_success_probability(samples, query):
    """Pr(native success AND T<=D AND C<=Cmax); failures retain denominator mass."""
    bank = [_sample(row) for row in samples]
    if not bank:
        raise ValueError("an empty bank is missing evidence, not probability zero")
    q = _query(query)
    return sum(r.success and r.T <= q.D and r.C <= q.contact_limit for r in bank) / len(bank)


@dataclass(frozen=True)
class Prediction:
    probabilities: tuple[float | None, ...]
    status: str
    prefix_count: int
    downstream_counts: dict
    whole_candidate_fallback: bool = False
    pooled_count: int = 0
    fallback_trigger_interfaces: tuple = ()
    unsupported_interfaces: tuple = ()

    @property
    def q(self):
        return self.probabilities

    @property
    def values(self):
        return self.probabilities

    def as_dict(self):
        return dict(q=list(self.q), status=self.status, prefix_count=self.prefix_count,
                    downstream_counts={str(k): v for k, v in self.downstream_counts.items()},
                    whole_candidate_fallback=self.whole_candidate_fallback,
                    pooled_count=self.pooled_count,
                    fallback_trigger_interfaces=list(self.fallback_trigger_interfaces),
                    unsupported_interfaces=list(self.unsupported_interfaces),
                    exact_empirical_with_float_resources=True,
                    failure_denominators_retained=True,
                    missing_is_not_zero=True)


def convolve(open_samples, downstream_by_interface, queries, *, pooled=None,
             min_count=8, nominal_interfaces=None):
    """Exact empirical two-stage sum law, evaluated at all requested budgets.

    As in sealed WP9, any nominal class below min_count switches the WHOLE
    downstream candidate to its pooled K1 bank. Empty required evidence gives
    None for the surface, never an imputed zero. Supply explicit pooled data if
    class banks already alias the same pooled bank; do not concatenate copies.
    """
    prefix = [_open(r) for r in open_samples]
    if not prefix:
        raise ValueError("an empty upstream bank is missing evidence")
    if type(min_count) is not int or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    qq = [_query(q) for q in queries]
    banks = {k: [_sample(r) for r in rs] for k, rs in downstream_by_interface.items()}
    classes = list(dict.fromkeys(r.interface for r in prefix if r.success))
    nominal = list(dict.fromkeys(list(banks) + classes)) if nominal_interfaces is None else list(dict.fromkeys(nominal_interfaces))
    if any(k not in nominal for k in classes):
        raise ValueError("emitted interface outside declared nominal classes")
    pool = [_sample(r) for r in pooled] if pooled is not None else [r for rs in banks.values() for r in rs]
    triggers = tuple(k for k in nominal if len(banks.get(k, [])) < min_count)
    effective = {k: pool if triggers else banks.get(k, []) for k in nominal}
    unsupported = tuple(k for k in classes if not effective[k])
    counts = {k: len(banks.get(k, [])) for k in nominal}
    if unsupported:
        return Prediction((None,) * len(qq), "UNSUPPORTED", len(prefix), counts,
                          bool(triggers), len(pool), triggers, unsupported)
    answer = np.zeros(len(qq), dtype=float)
    for k in classes:
        aa = [r for r in prefix if r.success and r.interface == k]
        bb = effective[k]
        successes = [r for r in bb if r.success]
        if not successes:
            continue
        # Direct addition is deliberate: residual-budget subtraction may change
        # a comparison at a floating-point empirical support boundary.
        total_T = np.array([r.T for r in aa])[:, None] + np.array([r.T for r in successes])[None, :]
        total_C = np.array([r.C for r in aa])[:, None] + np.array([r.C for r in successes])[None, :]
        for j, q in enumerate(qq):
            answer[j] += np.count_nonzero((total_T <= q.D) & (total_C <= q.contact_limit)) / (len(prefix) * len(bb))
    return Prediction(tuple(float(v) for v in answer), "COMPLETE", len(prefix), counts,
                      bool(triggers), len(pool), triggers, ())


def _pair(record):
    pair = tuple(record["pair"])
    if len(pair) != 2:
        raise ValueError("pair must contain an upstream and downstream candidate ID")
    for value in pair:
        hash(value)
    return pair


def _chain(record):
    """Accept public normalized stage fields or the original WP9 JSON record."""
    if "open_success" in record:
        ok = _binary(record["open_success"])
        a = OpenSample(ok, record["open_T"], record["open_C"], 0 if ok else None)
        present = _binary(record["pick_present"])
        b = Sample(record["pick_success"], record["pick_T"], record["pick_C"])
        if present != ok or (not present and (b.success or b.T != 0 or b.C != 0)):
            raise ValueError("failed prefix must have absent/zero-cost downstream")
        b = b if present else None
    else:
        ok = _binary(record["open_ok"])
        a = OpenSample(ok, record["ta"], record["ca"], 0 if ok else None)
        b = _sample(record["downstream"]) if record["downstream"] is not None else None
        if ok != (b is not None):
            raise ValueError("prefix success and downstream presence disagree")
    if "success" in record and _binary(record["success"]) and not (a.success and b is not None and b.success):
        raise ValueError("chain success requires both native stages")
    t = a.T + (b.T if b else 0)
    c = a.C + (b.C if b else 0)
    if "total_t" in record and _resource(record["total_t"]) != t:
        raise ValueError("total time is not the exact stage sum")
    if "total_c" in record and not math.isclose(_resource(record["total_c"]), c, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("total contact is not the stage sum")
    return a, b


@dataclass(frozen=True)
class ComponentModel:
    upstream: dict
    downstream: dict
    fit_pairs: tuple
    excluded_pairs: tuple
    fit_row_count: int

    def predict(self, pair, queries, *, min_count=8):
        pair = tuple(pair); qq = [_query(q) for q in queries]
        aa = self.upstream.get(pair[0], ()); bb = self.downstream.get(pair[1], ())
        if not aa:
            return Prediction((None,) * len(qq), "UNSUPPORTED", 0, {0: len(bb)}, pooled_count=len(bb))
        return convolve(aa, {0: bb}, qq, pooled=bb, min_count=min_count, nominal_interfaces=[0])


def fit_k1(records, *, excluded_pairs=()):
    """Pool component banks after excluding entire pair records, before outcomes.

    Successful and failed prefix rows remain in upstream banks. Only actual
    downstream entries populate Pick banks, whose own failures remain included.
    """
    excluded = {tuple(p) for p in excluded_pairs}
    upstream, downstream, pairs, seen = {}, {}, set(), set()
    count = 0
    for record in records:
        pair = _pair(record)
        if pair in excluded:
            continue  # No held-pair outcome, feature or failure field is read.
        sample_id = record.get("sample_id")
        if sample_id is not None:
            key = (pair, sample_id)
            if key in seen:
                raise ValueError("duplicate physical sample ID within one pair")
            seen.add(key)
        a, b = _chain(record)
        upstream.setdefault(pair[0], []).append(a)
        downstream.setdefault(pair[1], [])
        if b is not None:
            downstream[pair[1]].append(b)
        pairs.add(pair); count += 1
    if not count:
        raise ValueError("no training records remain after pair exclusion")
    return ComponentModel({k: tuple(v) for k, v in upstream.items()},
                          {k: tuple(v) for k, v in downstream.items()},
                          tuple(sorted(pairs, key=repr)), tuple(sorted(excluded, key=repr)), count)


@dataclass(frozen=True)
class CrossfitResult:
    predictions: dict
    fit_pairs: tuple
    held_out_pairs: tuple
    fit_row_count: int
    held_out_row_count: int

    def as_dict(self):
        return dict(predictions=[dict(pair=list(p), **v.as_dict()) for p, v in self.predictions.items()],
                    fit_pairs=[list(p) for p in self.fit_pairs],
                    held_out_pairs=[list(p) for p in self.held_out_pairs],
                    fit_row_count=self.fit_row_count, held_out_row_count=self.held_out_row_count,
                    held_pair_outcomes_excluded_from_both_component_banks=True)


def crossfit_k1(records, held_out_pairs, queries, *, min_count=8):
    records = list(records); held = tuple(dict.fromkeys(tuple(p) for p in held_out_pairs))
    if not held or not set(held) <= {_pair(r) for r in records}:
        raise ValueError("held-out pairs must be nonempty measured pairs")
    model = fit_k1(records, excluded_pairs=held)
    qq = [_query(q) for q in queries]
    predictions = {p: model.predict(p, qq, min_count=min_count) for p in held}
    return CrossfitResult(predictions, model.fit_pairs, held, model.fit_row_count,
                          sum(_pair(r) in held for r in records))


def fourfold_pairs(open_ids, pick_ids, fold):
    """The fixed WP9 12-fit/4-held Latin matching: j=(i+fold) mod4."""
    if len(open_ids) != 4 or len(pick_ids) != 4 or len(set(open_ids)) != 4 or len(set(pick_ids)) != 4 or type(fold) is not int or fold not in range(4):
        raise ValueError("WP9 fourfold design requires four distinct IDs per stage and fold0..3")
    return tuple((open_ids[i], pick_ids[(i+fold) % 4]) for i in range(4))


def crossfit_fourfold_k1(records, queries, *, open_ids=None, pick_ids=None, min_count=8):
    records = list(records); pairs = {_pair(r) for r in records}
    aa = sorted({p[0] for p in pairs}, key=repr) if open_ids is None else list(open_ids)
    bb = sorted({p[1] for p in pairs}, key=repr) if pick_ids is None else list(pick_ids)
    if pairs != {(i, j) for i in aa for j in bb}:
        raise ValueError("fourfold crossfit requires the complete measured4x4 pair bank")
    qq = [_query(q) for q in queries]
    return tuple(crossfit_k1(records, fourfold_pairs(aa, bb, f), qq, min_count=min_count) for f in range(4))


def select_candidates(predictions, *, p_min=None, tolerance=1e-12):
    """Querywise empirical max/ties; never silently optimize an available subset."""
    if not predictions:
        raise ValueError("empty candidate catalogue")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tie tolerance")
    if p_min is not None and not 0 <= p_min <= 1:
        raise ValueError("p_min must be in[0,1]")
    values = {cid: tuple(v.q if isinstance(v, Prediction) else v) for cid, v in predictions.items()}
    lengths = {len(v) for v in values.values()}
    if len(lengths) != 1:
        raise ValueError("query lengths differ")
    result = []
    for j in range(next(iter(lengths))):
        if any(v[j] is None for v in values.values()):
            result.append(dict(status="INCOMPLETE_CATALOGUE", selected=None, ties=[], q=None)); continue
        vv = {cid: float(v[j]) for cid, v in values.items()}
        if any(not math.isfinite(v) or not 0 <= v <= 1+tolerance for v in vv.values()):
            raise ValueError("invalid probability")
        best = max(vv.values()); ties = sorted((cid for cid, v in vv.items() if abs(v-best) <= tolerance), key=repr)
        selected = ties[0] if p_min is None or best >= p_min else None
        result.append(dict(status="SELECTED" if selected is not None else "ABSTAIN", selected=selected, ties=ties, q=best))
    return result


def minimal_front(queries, probabilities, p_min):
    """Indices of minimal feasible budgets on a complete finite query grid."""
    qq = [_query(q) for q in queries]; pp = list(probabilities)
    if len(qq) != len(pp) or not 0 <= p_min <= 1:
        raise ValueError("invalid aligned query surface/p_min")
    if any(v is None or not math.isfinite(v) or not 0 <= v <= 1+1e-12 for v in pp):
        raise ValueError("frontier requires a complete probability surface")
    feasible = [i for i, v in enumerate(pp) if v >= p_min]
    return [i for i in feasible if not any(qq[j].D <= qq[i].D and qq[j].contact_limit <= qq[i].contact_limit and
            (qq[j].D < qq[i].D or qq[j].contact_limit < qq[i].contact_limit) for j in feasible)]
