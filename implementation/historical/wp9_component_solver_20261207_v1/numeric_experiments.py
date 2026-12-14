"""Anonymous, CPU-only WP9 numerical experiments. No file or VAL loaders."""
import itertools
import time
import numpy as np
import solver_core as core

MODELS = ('M0', 'K1', 'K3', 'K6')
PAIRS = list(itertools.product(range(4), repeat=2))
PS = (.5, .75, .9)


def cuts_for(records, K):
    successful = [r for r in records if r['open_ok']]
    if K == 1:
        return dict(K=1, opening=[], distance=[])
    if not successful:
        return dict(K=K, opening=None, distance=None)
    opening = np.asarray([r['opening_fraction'] for r in successful])
    distance = np.asarray([r['tcp_object_distance'] for r in successful])
    if not np.isfinite(opening).all() or not np.isfinite(distance).all():
        raise ValueError('Nonfinite required TRAIN successful handoff')
    return dict(K=K, opening=np.quantile(opening, [1/3, 2/3]).tolist(),
                distance=[float(np.median(distance))] if K == 6 else [])


def classify(r, cuts):
    if not r['open_ok']:
        return None
    if cuts['K'] == 1:
        return 0
    if cuts['opening'] is None:
        raise ValueError('Missing fitted handoff thresholds')
    opening = int(np.searchsorted(cuts['opening'], r['opening_fraction'], side='right'))
    return opening if cuts['K'] == 3 else 2*opening + int(r['tcp_object_distance'] >= cuts['distance'][0])


def build_kernels(records, K):
    cuts = cuts_for(records, K)
    upstream = {i: [] for i in range(4)}
    downstream = {j: {k: [] for k in range(K)} for j in range(4)}
    pools = {j: [] for j in range(4)}
    for r in records:
        i, j = map(int, r['pair'])
        k = classify(r, cuts)
        upstream[i].append((bool(r['open_ok']), float(r['ta']), float(r['ca']), k))
        if r['open_ok']:
            row = tuple(r['downstream'])
            downstream[j][k].append(row)
            pools[j].append(row)
    fallback = {}
    for j in range(4):
        counts = [len(downstream[j][k]) for k in range(K)]
        use_pool = any(n < 8 for n in counts)
        fallback[str(j)] = dict(nominal_counts=counts, pooled_n=len(pools[j]),
                                fallback=use_pool, effective_K=1 if use_pool else K)
        if use_pool:
            downstream[j] = {k: pools[j] for k in range(K)}
    return dict(upstream=upstream, downstream=downstream, pools=pools, cuts=cuts, fallback=fallback)


def exact_cdf_convolution(upstream, bins, queries):
    """Exact empirical sum law via a joint CDF histogram, no sampling.

    Pair costs are added before locating their first containing query budget;
    failures stay in both denominators. This avoids huge query×pair tensors.
    """
    query = np.asarray(queries, float)
    D = np.unique(query[:, 0]); C = np.unique(query[:, 1])
    table = np.zeros((len(D), len(C)))
    for k in sorted({r[3] for r in upstream if r[0]}):
        a = np.asarray([[r[1], r[2]] for r in upstream if r[0] and r[3] == k], float)
        pool = bins.get(k, [])
        if not pool:
            return np.full(len(query), np.nan)
        b = np.asarray([[r[1], r[2]] for r in pool if r[0]], float)
        if not len(b):
            continue
        totals = (a[:, None, :] + b[None, :, :]).reshape(-1, 2)
        di = np.searchsorted(D, totals[:, 0], side='left')
        ci = np.searchsorted(C, totals[:, 1], side='left')
        valid = (di < len(D)) & (ci < len(C))
        counts = np.bincount(di[valid]*len(C)+ci[valid], minlength=len(D)*len(C)).reshape(len(D), len(C))
        table += counts/(len(upstream)*len(pool))
    cdf = table.cumsum(axis=0).cumsum(axis=1)
    return cdf[np.searchsorted(D, query[:, 0]), np.searchsorted(C, query[:, 1])]


def native_kernels(native):
    upstream = {}; bins = {}
    for i in range(4):
        upstream[i] = [(bool(r['success']), float(r['total_t']), float(r['total_c']),
                        0 if r['success'] else None) for r in native['open'][f'O{i+1}']]
        bins[i] = {0: [(bool(r['success']), float(r['total_t']), float(r['total_c']))
                       for r in native['pick'][f'P{i+1}']]}
    return upstream, bins


def predict(records, native, queries, K, fit_pairs=None, target_pairs=PAIRS):
    output = np.full((16, len(queries)), np.nan)
    if K == 0:
        upstream, bins = native_kernels(native)
        for i, j in target_pairs:
            output[4*i+j] = exact_cdf_convolution(upstream[i], bins[j], queries)
        return output, dict(native=True, cuts=None, fallback=None)
    fit = [r for r in records if fit_pairs is None or tuple(r['pair']) in fit_pairs]
    kernels = build_kernels(fit, K)
    for i, j in target_pairs:
        if not kernels['upstream'][i]:
            continue
        output[4*i+j] = exact_cdf_convolution(kernels['upstream'][i], kernels['downstream'][j], queries)
    return output, dict(cuts=kernels['cuts'], fallback=kernels['fallback'],
                        fit_pairs=sorted(set(tuple(r['pair']) for r in fit)))


def crossfit(records, native, queries):
    out = {'M0': predict(records, native, queries, 0)[0]}
    metadata = {}
    for K in (1, 3, 6):
        pred = np.full((16, len(queries)), np.nan); metadata[f'K{K}'] = []
        for fold in range(4):
            held = {(i, (i+fold) % 4) for i in range(4)}
            fit = set(PAIRS) - held
            q, meta = predict(records, native, queries, K, fit, sorted(held))
            for i, j in held:
                pred[4*i+j] = q[4*i+j]
            meta.update(fold=fold, held_pairs=sorted(held), fit_pairs=sorted(fit))
            assert set(map(tuple, meta['fit_pairs'])).isdisjoint(held)
            metadata[f'K{K}'].append(meta)
        out[f'K{K}'] = pred
    return out, metadata


def measured(records, queries):
    query = np.asarray(queries, float)
    output = np.full((16, len(queries)), np.nan)
    for i, j in PAIRS:
        rows = [r for r in records if tuple(r['pair']) == (i, j)]
        if rows:
            a = np.asarray([[r['success'], r['total_t'], r['total_c']] for r in rows], float)
            output[4*i+j] = ((a[:, 0, None] == 1) & (a[:, 1, None] <= query[None, :, 0]) &
                            (a[:, 2, None] <= query[None, :, 1])).mean(axis=0)
    return output


def front_mask(surface):
    feasible = np.asarray(surface, bool)
    nC = feasible.shape[1]
    first = np.where(feasible.any(axis=1), feasible.argmax(axis=1), nC)
    prior = np.minimum.accumulate(np.r_[nC, first[:-1]])
    return (np.arange(nC) == first[:, None]) & (first < prior)[:, None]


def metrics(pred, observed, D, C, ngrid, active=None):
    indices = list(range(16)) if active is None else list(active)
    pred = pred[indices]; observed = observed[indices]
    valid = np.isfinite(pred).all(axis=1) & np.isfinite(observed).all(axis=1)
    p = pred[valid]; o = observed[valid]
    result = dict(available_candidates=int(valid.sum()), requested_candidates=len(indices))
    if not len(p):
        return dict(result, grid_mae=None, query_mae=None, regret=None, front_support=None, fronts={})
    result.update(grid_mae=float(np.abs(p[:, :ngrid]-o[:, :ngrid]).mean()),
                  query_mae=float(np.abs(p[:, ngrid:]-o[:, ngrid:]).mean()))
    choice = (p[:, ngrid:] >= p[:, ngrid:].max(axis=0)[None, :]-1e-12).argmax(axis=0)
    result['regret'] = float((o[:, ngrid:].max(axis=0)-o[choice, ngrid+np.arange(p.shape[1]-ngrid)]).mean())
    penv = p[:, :ngrid].max(axis=0).reshape(len(D), len(C))
    oenv = o[:, :ngrid].max(axis=0).reshape(len(D), len(C))
    coords = np.asarray([(d, c) for d in D for c in C])
    scale = np.maximum([np.ptp(D), np.ptp(C)], 1e-12)
    all_support = []
    result['fronts'] = {}
    for threshold in PS:
        pf = front_mask(penv >= threshold).ravel(); of = front_mask(oenv >= threshold).ravel()
        a = coords[pf]/scale; b = coords[of]/scale
        distance = (0. if not len(a) and not len(b) else None)
        if len(a) and len(b):
            distances = np.sqrt(((a[:, None, :]-b[None, :, :])**2).sum(axis=2))
            distance = float(max(distances.min(axis=0).max(), distances.min(axis=1).max()))
        shared = pf & of
        union = pf | of
        support = []
        for qindex in np.flatnonzero(shared):
            winner = int(np.flatnonzero(p[:, qindex] >= p[:, qindex].max()-1e-12)[0])
            support.append(bool(o[winner, qindex] >= o[:, qindex].max()-1e-12))
        all_support.extend(support)
        result['fronts'][str(threshold)] = dict(hausdorff=distance,
            empty_status='both_empty' if not len(a) and not len(b) else 'one_empty' if not len(a) or not len(b) else 'both_nonempty',
            predicted_points=int(pf.sum()), measured_points=int(of.sum()), shared_points=int(shared.sum()),
            union_points=int(union.sum()), shared_over_union=float(shared.sum()/union.sum()) if union.any() else None,
            support_agreement=float(np.mean(support)) if support else None)
    result['front_support'] = float(np.mean(all_support)) if all_support else None
    return result


def common_metrics(predictions, observed, D, C, ngrid, active=None):
    candidates=list(range(16)) if active is None else list(active)
    common=[i for i in candidates if np.isfinite(observed[i]).all() and
            all(np.isfinite(p[i]).all() for p in predictions.values())]
    result={m:metrics(p,observed,D,C,ngrid,common) for m,p in predictions.items()}
    for value in result.values():
        value['requested_candidates']=len(candidates)
        value['common_candidates']=common
    return result


def resample_records(records, rng, blocks=False):
    lanes = sorted({r['lane'] for r in records})
    repetitions = sorted({r['repeat'] for r in records})
    assert lanes == list(range(16))
    ld = rng.choice(lanes, len(lanes), replace=True)
    rd = rng.choice(repetitions, len(repetitions), replace=True) if blocks else repetitions
    by = {}
    for r in records:
        by.setdefault((r['lane'], r['repeat']), []).append(r)
    return [dict(r) for repeat in rd for lane in ld for r in by[(int(lane), int(repeat))]]


def resample_native(native, rng):
    output = {}
    for module, prefix in [('open', 'O'), ('pick', 'P')]:
        flat = [r for rows in native[module].values() for r in rows]
        draw = resample_records(flat, rng, blocks=True)
        output[module] = {f'{prefix}{i+1}': [r for r in draw if r['cid'] == f'{prefix}{i+1}'] for i in range(4)}
    return output


def bootstrap(records, native, queries, D, C, seed, seconds=1200, B=1000):
    started = time.monotonic(); rng = np.random.default_rng(91007000+seed)
    ngrid = len(D)*len(C); results = []; noise = []
    for iteration in range(B):
        if time.monotonic()-started >= seconds:
            break
        boot = resample_records(records, rng)
        bank = resample_native(native, rng)
        preds, _ = crossfit(boot, bank, queries)
        actual = measured(boot, queries)
        result=common_metrics(preds, actual, D, C, ngrid)
        results.append(result)
        # Two independent configuration-cluster draws, shared across candidates.
        a = measured(resample_records(records, rng), queries)
        b = measured(resample_records(records, rng), queries)
        noise.append(metrics(a, b, D, C, ngrid,result[MODELS[0]]['common_candidates']))
    completed = len(results)
    retained = next((n for n in (1000, 500, 200) if completed >= n), completed)
    results = results[:retained]; noise = noise[:retained]
    contrasts = []
    for left, right in itertools.combinations(MODELS, 2):
        for metric in ('grid_mae', 'query_mae', 'regret', 'front_support'):
            values = [x[left][metric]-x[right][metric] for x in results
                      if x[left][metric] is not None and x[right][metric] is not None]
            contrasts.append(dict(left=left, right=right, metric=metric, n=len(values),
                                  percentile95=np.quantile(values, [.025, .975]).tolist() if values else None))
    noise_summary = {}
    for metric in ('grid_mae', 'query_mae', 'regret', 'front_support'):
        values = [n[metric] for n in noise if n[metric] is not None]
        noise_summary[metric] = dict(n=len(values), mean=float(np.mean(values)) if values else None,
            percentile95=np.quantile(values, [.025, .975]).tolist() if values else None)
    return dict(requested=B, completed=completed, retained=retained, partial=completed < 200,
                seconds=time.monotonic()-started, seconds_cap=seconds,
                contrasts=contrasts, noise_sampling_reference=noise_summary, replicates=results)


def learning_curve(records, native, queries, D, C, seed):
    actual = measured(records, queries); rows = []; ngrid = len(D)*len(C)
    for m in (4, 6, 8, 12):
        rng = np.random.default_rng(91050000+seed+1000*m)
        noise_rng = np.random.default_rng(91050000+seed+1000*m+20000)
        for repetition in range(50):
            for tries in range(100000):
                chosen = rng.choice(16, m, replace=False).tolist()
                pairs = {PAIRS[i] for i in chosen}
                if len({i for i, j in pairs}) == len({j for i, j in pairs}) == 4:
                    break
            else:
                raise ValueError('Could not sample a covering subset')
            held = sorted(set(PAIRS)-pairs); active = [4*i+j for i, j in held]
            predictions={};metadata={}
            for model, K in zip(MODELS, (0, 1, 3, 6)):
                q, meta = predict(records, native, queries, K, pairs, held)
                predictions[model]=q;metadata[model]=meta
            scores=common_metrics(predictions,actual,D,C,ngrid,active)
            na=measured(resample_records(records,noise_rng),queries)
            nb=measured(resample_records(records,noise_rng),queries)
            common=scores[MODELS[0]]['common_candidates']
            noise_score=metrics(na,nb,D,C,ngrid,common)
            for model in MODELS:
                meta=metadata[model];score=scores[model]
                rows.append(dict(m=m, repetition=repetition, model=model,
                    fit_pairs=sorted(pairs), held_pairs=held, rejections=tries, **score,
                    noise_grid_mae=noise_score['grid_mae'],noise_query_mae=noise_score['query_mae'],
                    noise_regret=noise_score['regret'],noise_front_support=noise_score['front_support'],
                    cuts=meta.get('cuts'), fallback=meta.get('fallback')))
    return rows
