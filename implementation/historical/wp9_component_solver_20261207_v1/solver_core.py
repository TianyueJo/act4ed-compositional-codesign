"""Anonymous finite empirical component solver; CPU only, no data loading.

CDF pruning is checked at EVERY empirical support breakpoint in every class.
A coarse resource grid is insufficient after residual-budget shifts. Pruning
preserves the numerical envelope; full argmax labels require tie recovery,
because a strictly dominated candidate can still tie at individual queries.

Clopper--Pearson bounds here concern class-average Bernoulli frequencies under
an IID approximation. They are NOT state-uniform contracts, and enumerating
interfaces/allocations/candidates is not multiplicity-corrected. Pooled fallback
additionally assumes within-candidate class exchangeability.
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import combinations
from functools import lru_cache
from typing import Hashable, Mapping, Sequence
import math
import numpy as np

PROB_ATOL=1e-12

@dataclass(frozen=True)
class OpenRow:
    success: bool
    t: float
    c: float
    k: Hashable | None

@dataclass(frozen=True)
class PickRow:
    success: bool
    t: float
    c: float


def _bool(value):
    if value not in (False,True,0,1):raise ValueError('Success must be binary')
    return bool(value)

def _resource(value):
    value=float(value)
    if not math.isfinite(value) or value<0:raise ValueError('Resource must be finite and nonnegative')
    return value

def _open(rows):
    answer=[]
    for r in rows:
        if isinstance(r,OpenRow):v=r
        elif isinstance(r,Mapping):v=OpenRow(r['success'],r['t'],r['c'],r['k'])
        else:v=OpenRow(*r)
        s=_bool(v.success);t=_resource(v.t);c=_resource(v.c)
        if s and v.k is None:raise ValueError('Successful upstream row needs an interface class')
        if not s and v.k is not None:raise ValueError('Upstream failure must have absorbing class None')
        if s:hash(v.k)
        answer.append(OpenRow(s,t,c,v.k))
    if not answer:raise ValueError('Empty upstream bank is missing, not probability zero')
    return answer

def _pick(rows,allow_empty=False):
    answer=[]
    for r in rows:
        if isinstance(r,PickRow):v=r
        elif isinstance(r,Mapping):v=PickRow(r['success'],r['t'],r['c'])
        else:v=PickRow(*r)
        answer.append(PickRow(_bool(v.success),_resource(v.t),_resource(v.c)))
    if not answer and not allow_empty:raise ValueError('Empty downstream bank is missing, not probability zero')
    return answer

def _queries(queries):
    q=np.asarray(queries,dtype=float)
    if q.size==0:return np.empty((0,2),dtype=float)
    if q.ndim!=2 or q.shape[1]!=2 or not np.isfinite(q).all():raise ValueError('Queries must be finite (D,C) rows')
    return q

def resolve_bins(pick_bins,classes,pooled=None,n_min=8):
    """Any small nominal class -> whole candidate uses the pooled K=1 bank.

    The pooled fallback may itself have fewer than n_min observations: it is
    reported explicitly, never inflated into n_min observations or certainty.
    """
    if type(n_min)is not int or n_min<1:raise ValueError('n_min must be a positive integer')
    banks={k:_pick(v,allow_empty=True)for k,v in pick_bins.items()}
    pool=_pick(pooled,allow_empty=True)if pooled is not None else [r for v in banks.values()for r in v]
    classes=list(dict.fromkeys(classes))
    triggers=[k for k in classes if len(banks.get(k,[]))<n_min]
    effective={};fallback=[];unsupported=[];small_pool=[]
    for k in classes:
        bank=banks.get(k,[])
        if triggers:
            fallback.append(k);bank=pool
            if len(pool)<n_min:small_pool.append(k)
        if bank:effective[k]=bank
        else:unsupported.append(k)
    return dict(banks=effective,fallback_classes=fallback,unsupported_classes=unsupported,
                fallback_pool_n=len(pool),small_fallback_classes=small_pool,
                fallback_trigger_classes=triggers,whole_candidate_fallback=bool(triggers),
                fallback_exchangeability_assumed=bool(fallback))


def empirical_cdf(rows,queries):
    """Joint success/resource CDF; all failures remain in its denominator."""
    bank=_pick(rows);q=_queries(queries)
    success=np.array([r.success for r in bank],dtype=bool)
    t=np.array([r.t for r in bank]);c=np.array([r.c for r in bank])
    return ((success[None,:]&(t[None,:]<=q[:,0,None])&(c[None,:]<=q[:,1,None])).sum(axis=1)/len(bank))


def convolve(open_rows,pick_bins,queries,pooled=None,n_min=8,chunk_size=64,nominal_classes=None):
    """Exact finite empirical product law (not Monte Carlo), within float arithmetic.

    Each class uses its own downstream denominator. Pair costs are ADDED
    directly, matching the stated event at floating-point support boundaries;
    subtracting prefix costs from a query can change a boundary comparison.
    """
    upstream=_open(open_rows);q=_queries(queries)
    if type(chunk_size)is not int or chunk_size<1:raise ValueError('Invalid query chunk size')
    classes=list(dict.fromkeys(r.k for r in upstream if r.success))
    nominal=list(dict.fromkeys(list(pick_bins)+classes))if nominal_classes is None else list(nominal_classes)
    if any(k not in nominal for k in classes):raise ValueError('Emitted class outside nominal class set')
    resolved=resolve_bins(pick_bins,nominal,pooled,n_min)
    out=dict(resolved,open_n=len(upstream),open_successes=sum(r.success for r in upstream),
             status='COMPLETE',q=np.zeros(len(q),dtype=float),exact_empirical=True)
    if any(k in resolved['unsupported_classes']for k in classes):
        out.update(status='UNSUPPORTED',q=np.full(len(q),np.nan));return out
    for k in classes:
        a=[r for r in upstream if r.success and r.k==k]
        b=resolved['banks'][k];good=[r for r in b if r.success]
        if not good:continue
        total_t=np.array([r.t for r in a])[:,None]+np.array([r.t for r in good])[None,:]
        total_c=np.array([r.c for r in a])[:,None]+np.array([r.c for r in good])[None,:]
        for start in range(0,len(q),chunk_size):
            x=q[start:start+chunk_size]
            hit=(total_t[None,:,:]<=x[:,0,None,None])&(total_c[None,:,:]<=x[:,1,None,None])
            out['q'][start:start+len(x)]+=hit.sum(axis=(1,2))/(len(upstream)*len(b))
    return out


def _cdf_counts(bank,queries):
    q=_queries(queries);good=[r for r in bank if r.success]
    if not good:return np.zeros(len(q),dtype=np.int64)
    t=np.array([r.t for r in good]);c=np.array([r.c for r in good])
    return ((t[None,:]<=q[:,0,None])&(c[None,:]<=q[:,1,None])).sum(axis=1)


def cdf_dominance(dominator,dominated):
    """Exact integer cross-products on union of all empirical jump locations."""
    a=_pick(dominator);b=_pick(dominated)
    good=[r for r in a+b if r.success]
    if not good:return dict(weak=True,strict=False,equivalent=True,support_points=0)
    ts=sorted({r.t for r in good});cs=sorted({r.c for r in good})
    grid=np.array([(t,c)for t in ts for c in cs],dtype=float)
    left=_cdf_counts(a,grid)*len(b);right=_cdf_counts(b,grid)*len(a)
    weak=bool(np.all(left>=right));strict=weak and bool(np.any(left>right))
    return dict(weak=weak,strict=strict,equivalent=bool(np.array_equal(left,right)),support_points=len(grid))


def prune_last_stage(kernels,classes,pools=None,n_min=8):
    """Return envelope-safe survivors plus all dominance/equivalence evidence.

    Classes must cover every class that any considered upstream can emit.
    Unsupported candidates are retained, not guessed dominated. Equivalence
    alone never removes a candidate. Locally tied dominated labels can be
    recovered with recover_argmax; survivors alone need not preserve labels.
    """
    keys=list(kernels);classes=list(dict.fromkeys(classes));pools=pools or {}
    effective={cid:resolve_bins(kernels[cid],classes,pools.get(cid),n_min)for cid in keys}
    dominance={cid:[]for cid in keys};equivalent=[];proof={}
    for a,b in combinations(keys,2):
        if effective[a]['unsupported_classes']or effective[b]['unsupported_classes']:continue
        per=[(k,cdf_dominance(effective[a]['banks'][k],effective[b]['banks'][k]))for k in classes]
        reverse=[(k,cdf_dominance(effective[b]['banks'][k],effective[a]['banks'][k]))for k in classes]
        ab=all(x['weak']for _,x in per)and any(x['strict']for _,x in per)
        ba=all(x['weak']for _,x in reverse)and any(x['strict']for _,x in reverse)
        if ab:dominance[b].append(a)
        if ba:dominance[a].append(b)
        if all(x['equivalent']for _,x in per):equivalent.append((a,b))
        proof[(a,b)]=dict(a_over_b=per,b_over_a=reverse)
    retained=[cid for cid in keys if not dominance[cid]]
    return dict(retained=retained,removed=[cid for cid in keys if dominance[cid]],dominated_by=dominance,
                equivalent_pairs=equivalent,proof=proof,effective=effective,
                numeric_envelope_preserved=True,all_argmax_labels_require_recovery=True,
                comparison='Every class and all union empirical CDF support breakpoints; not a coarse query grid.')


def envelope(surfaces,atol=PROB_ATOL):
    """Return all tied maximizers; unsupported/NaN surfaces are never imputed."""
    keys=list(surfaces)
    if not keys:raise ValueError('Empty catalogue has no envelope')
    bank=np.asarray([surfaces[k]for k in keys],dtype=float)
    if bank.ndim!=2 or not np.isfinite(bank).all() or np.any(bank<0)or np.any(bank>1+atol):
        raise ValueError('Catalogue surfaces must be complete finite probabilities')
    maximum=bank.max(axis=0)
    return dict(q=maximum,argmax=[tuple(k for k,v in zip(keys,bank[:,i])if abs(v-maximum[i])<=atol)
                                  for i in range(bank.shape[1])])


def recover_argmax(full_surfaces,pruned_envelope,atol=PROB_ATOL):
    """Explicit tie recovery; evaluated full surfaces are not a speedup claim."""
    full=envelope(full_surfaces,atol)
    if not np.allclose(full['q'],pruned_envelope['q'],rtol=0,atol=atol):
        raise ValueError('Pruning changed the numerical envelope')
    return dict(full,tie_recovery_evaluated_full_catalogue=True)


def surface_front(queries,q,p):
    """Indices of the componentwise minimal feasible budgets (all ties retained)."""
    x=_queries(queries);v=np.asarray(q,dtype=float)
    if v.shape!=(len(x),)or not np.isfinite(v).all():raise ValueError('Missing or misaligned surface')
    if not 0<=p<=1:raise ValueError('Invalid functionality probability')
    feasible=np.flatnonzero(v>=p);answer=[]
    for i in feasible:
        if not any(np.all(x[j]<=x[i])and np.any(x[j]<x[i])for j in feasible):answer.append(int(i))
    return answer


def normalized_hausdorff(a,b,ranges,metric='euclidean'):
    """Empty-front cases are explicit. One empty front is undefined, not zero."""
    a=_queries(a);b=_queries(b);scale=np.asarray(ranges,dtype=float)
    if scale.shape!=(2,)or not np.isfinite(scale).all()or np.any(scale<0):raise ValueError('Invalid axis ranges')
    constant=np.flatnonzero(scale==0).tolist();scale=np.where(scale>0,scale,1.)
    if not len(a)or not len(b):
        return dict(status='BOTH_EMPTY'if not len(a)and not len(b)else'ONE_EMPTY',
                    distance=0. if not len(a)and not len(b)else None,constant_axes=constant,metric=metric)
    delta=np.abs(a[:,None,:]-b[None,:,:])/scale
    if metric=='euclidean':distance=np.sqrt((delta*delta).sum(axis=2))
    elif metric=='chebyshev':distance=delta.max(axis=2)
    else:raise ValueError('Unsupported distance metric')
    return dict(status='DEFINED',distance=float(max(distance.min(axis=1).max(),distance.min(axis=0).max())),
                constant_axes=constant,metric=metric)


@lru_cache(maxsize=8192)
def binomial_bound(hits,n,alpha=.05,side='lower'):
    """One-sided CP class-average/IID approximation; no simultaneous coverage."""
    if type(hits)is not int or type(n)is not int or n<0 or not 0<=hits<=n or not 0<alpha<1:
        raise ValueError('Invalid binomial counts or alpha')
    if side not in ('lower','upper'):raise ValueError('Unknown CP bound side')
    if n==0:return None
    from scipy.stats import beta
    if side=='lower':return 0. if hits==0 else float(beta.ppf(alpha,hits,n-hits+1))
    return 1. if hits==n else float(beta.ppf(1-alpha,hits+1,n-hits))


def solve_contract(open_rows,pick_bins,query,allocations,pooled=None,n_min=8,lower=True,alpha=.05,nominal_classes=None):
    """Enumerate nonempty interfaces and budget allocations for ONE anonymous pair.

    query=(p,D,C), allocations=[(D_A,C_A),...]. An unsupported class may be
    excluded from an interface; its upstream mass is then excluded too. All
    upstream failures stay in n_O. The result is an approximate class-average
    model certificate, NEVER state-uniform or simultaneous confidence evidence.
    """
    upstream=_open(open_rows)
    if len(query)!=3:raise ValueError('Contract query must be (p,D,C)')
    p,D,C=map(float,query)
    if not 0<=p<=1:raise ValueError('Invalid target probability')
    D=_resource(D);C=_resource(C);alloc=_queries(allocations)
    classes=list(dict.fromkeys(r.k for r in upstream if r.success))
    nominal=list(dict.fromkeys(list(pick_bins)+classes))if nominal_classes is None else list(nominal_classes)
    if any(k not in nominal for k in classes):raise ValueError('Emitted class outside nominal class set')
    resolved=resolve_bins(pick_bins,nominal,pooled,n_min)
    available=[k for k in nominal if k in resolved['banks']]
    def estimate(hits,n):return binomial_bound(int(hits),int(n),alpha)if lower else hits/n
    subsets=[s for size in range(1,len(available)+1)for s in combinations(range(len(available)),size)]
    membership=np.zeros((len(subsets),len(available)),dtype=bool)
    for i,subset in enumerate(subsets):membership[i,list(subset)]=True
    best=None;examined=0;valid_allocations=0
    for da,ca in alloc:
        if da<0 or ca<0 or da>D or ca>C:continue
        valid_allocations+=1;db=D-da;cb=C-ca
        if not subsets:continue
        open_hits={k:sum(r.success and r.k==k and r.t<=da and r.c<=ca for r in upstream)for k in available}
        downstream={k:dict(hits=sum(r.success and r.t<=db and r.c<=cb for r in resolved['banks'][k]),n=len(resolved['banks'][k]))for k in available}
        pick_value={k:estimate(v['hits'],v['n'])for k,v in downstream.items()}
        hits=membership@np.array([open_hits[k]for k in available],dtype=np.int64)
        a=np.array([estimate(h,len(upstream))for h in hits])
        b=np.where(membership,np.array([pick_value[k]for k in available])[None,:],np.inf).min(axis=1)
        values=a*b;idx=int(np.argmax(values));examined+=len(subsets)
        if best is None or values[idx]>best['value']:
            subset=tuple(available[j]for j in subsets[idx])
            best=dict(value=float(values[idx]),interface=subset,allocation=(float(da),float(ca)),
                residual=(float(db),float(cb)),open_hits=int(hits[idx]),open_n=len(upstream),open_value=float(a[idx]),
                pick_min_value=float(b[idx]),pick_counts={k:downstream[k]for k in subset},
                fallback_classes=[k for k in subset if k in resolved['fallback_classes']])
    return dict(status='COMPLETE'if best is not None else'NO_SUPPORTED_INTERFACE_OR_ALLOCATION',
                feasible=best is not None and best['value']>=p,best=best,target=p,lower_bound_mode=bool(lower),
                interfaces_examined=examined,valid_allocations=valid_allocations,
                unsupported_classes=resolved['unsupported_classes'],fallback_classes=resolved['fallback_classes'],
                interpretation='Class-average empirical model / IID binomial approximation; no state-uniform certification or multiplicity correction.',
                statistical_guarantee=False)


def solve_contracts(open_rows,pick_bins,queries,allocations_by_query,pooled=None,n_min=8,lower=True,alpha=.05,nominal_classes=None):
    """Batch ONE pair's queries; cached CP endpoints shared across all queries.

    queries is [(p,D,C),...]; allocations_by_query has one [(D_A,C_A),...]
    list per query (usually the frozen 10x10 clipped quantile construction).
    Both point and nominal lower-bound modes use the same finite enumeration.
    """
    queries=list(queries);allocations_by_query=list(allocations_by_query)
    if len(queries)!=len(allocations_by_query):raise ValueError('Contract allocation/query count mismatch')
    upstream=_open(open_rows)
    return [solve_contract(upstream,pick_bins,q,a,pooled,n_min,lower,alpha,nominal_classes)
            for q,a in zip(queries,allocations_by_query)]


def contract_values(open_rows,pick_bins,query_resources,allocations_perquery,lower=True,pooled=None,n_min=8,alpha=.05,nominal_classes=None):
    """Compute maximal contract value once per resource query, shared by all p.

    Missing evidence has lower-bound value0 with has_evidence=False; in point
    mode it is NaN. Neither is a measured empirical probability for empty bins.
    """
    resources=_queries(query_resources)
    results=solve_contracts(open_rows,pick_bins,[(0.,d,c)for d,c in resources],allocations_perquery,
                            pooled,n_min,lower,alpha,nominal_classes)
    evidence=np.array([r['best']is not None for r in results],dtype=bool)
    values=np.array([r['best']['value']if r['best']is not None else(0. if lower else np.nan)for r in results])
    return dict(values=values,has_evidence=evidence,results=results,
                interpretation='Shared maximal nominal contract value; threshold by p without repeating resource search.')
