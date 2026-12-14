"""Pure scoring for fresh WP9 validation; the coordinator owns collection gates.

No environment, policy, checkpoint, physical-result loader or training import.
The parent must verify PROSPECTIVE_FREEZE before reading its new physical bank.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import copy
import hashlib
import importlib.util
import math
import sys

import numpy as np

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
STATS_REL = 'work/localquick_original_val_report_20261207_v1/analyze.py'
STATS_SHA = '9ed92b0581db67a05038677ec7f14b7c5c6a88bfa1666aa7ed41ef4e0fd17494'
_STATS = None


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _stats():
    global _STATS
    p = ROOT / STATS_REL
    require(hashlib.sha256(p.read_bytes()).hexdigest() == STATS_SHA, 'Reviewed cluster statistics changed')
    if _STATS is None:
        spec = importlib.util.spec_from_file_location('wp9_prospective_reviewed_stats', p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m
        spec.loader.exec_module(m)
        _STATS = m
    return _STATS


def expected_candidates(seed, choices):
    """Only the immutable E2 selections, both objectives, plus Original."""
    require(seed in (7000, 7001), 'Unknown study seed')
    rows = choices[f'seed{seed}']['E2']
    result = {'O1/P1'}
    for row in rows:
        result.update(c for c in (row['candidate'], row['dual_candidate']) if c is not None)
    return sorted(result)


def _query(q):
    require(set(('query_id', 'D', 'C', 'p')) <= set(q), 'Incomplete frozen query')
    require(math.isfinite(q['D']) and math.isfinite(q['C']) and q['D'] >= 0 and q['C'] >= 0,
            'Invalid frozen resource query')
    require(q['p'] in (.5, .75), 'Changed frozen probability threshold')
    return (q['query_id'], float(q['D']), float(q['C']), float(q['p']))


def _layout(layout):
    require(len(layout) == 64, 'Require complete common64 layout')
    out = []
    for old in layout:
        def value(*keys):
            values = [old[k] for k in keys if k in old]
            require(values and all(v == values[0] for v in values), 'Missing/inconsistent layout aliases')
            return values[0]
        out.append(dict(scene=value('scene', 'build_config_name'),
                        initial=value('initial', 'init', 'init_config_name'),
                        block=int(value('block', 'batch')), lane=int(value('lane'))))
    require({(x['block'], x['lane']) for x in out} == {(b, l) for b in range(4) for l in range(16)},
            'Duplicate/missing batch-lane configuration')
    require(len({(x['scene'], x['initial']) for x in out}) == 64, 'Repeated initial configuration')
    require(len({x['scene'] for x in out}) >= 2, 'Scene-cluster uncertainty unavailable')
    return out


def _verify_forecasts(seed, seed_choices, forecasts):
    """Identity check only. No refitting, argmax, cutpoint or route recomputation."""
    if forecasts is None:
        return 'Not supplied to pure scorer; coordinator must pin original forecasts'
    require(forecasts['seed'] == seed, 'Forecast seed differs')
    resources = list(map(tuple, forecasts['queries']))
    for row in seed_choices['E2']:
        dual = row['dual_candidate']
        if dual is None:
            require(row['predicted_q'] is None, 'Missing forecast was imputed')
            continue
        i, j = [int(x[1:]) - 1 for x in dual.split('/')]
        qi = resources.index((row['query']['D'], row['query']['C']))
        surface = forecasts['measured'] if row['model'] == 'whole_chain_train_table' else forecasts['predictions'][row['model']]
        require(math.isclose(float(surface[4*i+j][qi]), row['predicted_q'], abs_tol=1e-12, rel_tol=0),
                'Frozen selected-route forecast differs')
    return 'Original selected-route forecast values verified without refitting'


def score_bundle(seed, arr, layout, cids, choices, *, B=2000, rng_seed=91092700, forecasts=None):
    """Score one fresh common panel after the parent's prospective freeze gate.

    arr: candidate x64 x(success,T,C), including every native failure.
    cids: anonymous IDs with exactly the frozen E2 subject set (12 or11).
    layout: same ordered configuration metadata for every candidate; physical
    evidence for this correspondence is checked by the parent's frozen loader.
    choices: the complete immutable WP9 FROZEN_CHOICES JSON, never new scores.
    """
    require(B == 2000, 'Frozen bootstrap count must remain2000')
    seed_choices = choices[f'seed{seed}']
    expected = expected_candidates(seed, choices)
    require(len(cids) == len(set(cids)) and set(cids) == set(expected), 'Missing/extra/duplicate E2 subjects')
    x = np.asarray(arr, dtype=float)
    require(x.shape == (len(cids), 64, 3) and np.isfinite(x).all(), 'Incomplete/nonfinite joint observations')
    require(np.isin(x[:, :, 0], [0, 1]).all() and (x[:, :, 1:] >= 0).all(), 'Invalid native success/resources')
    require((x[:, :, 1] == np.floor(x[:, :, 1])).all(), 'T must be executed control steps')
    ctx = _layout(layout)
    labels = list(dict.fromkeys(_query(r['query']) for r in seed_choices['E2']))
    require(len(labels) == 18 and len({(q[1], q[2]) for q in labels}) == 9, 'Changed18-label/9-budget query family')
    models = {'M0', 'K1', 'whole_chain_train_table'} | ({'K3'} if seed_choices['best_K'] == 3 else set()) | ({'K6'} if seed_choices['best_K'] == 6 else set())
    require({r['model'] for r in seed_choices['E2']} == models, 'Changed model roles')
    require(len(seed_choices['E2']) == 18*len(models), 'Incomplete model-query choices')
    require(len({(r['model'], _query(r['query'])) for r in seed_choices['E2']}) == len(seed_choices['E2']),
            'Duplicate model-query choice')
    forecast_check = _verify_forecasts(seed, seed_choices, forecasts)
    stats = _stats()
    rng = np.random.default_rng(rng_seed + seed)
    scenes, sw = stats.cluster_samples([r['scene'] for r in ctx], B, rng)
    blocks, bw = stats.cluster_samples([str(r['block']) for r in ctx], B, rng)
    require(len(blocks) == 4, 'Incomplete process blocks')
    event_cache = {}; interval_cache = {}

    def event(candidate, q):
        key = (candidate, q['D'], q['C'])
        if key not in event_cache:
            data = x[cids.index(candidate)]
            event_cache[key] = (data[:, 0] == 1) & (data[:, 1] <= q['D']) & (data[:, 2] <= q['C'])
        return event_cache[key]

    def score(row, candidate, kind):
        record = dict(copy.deepcopy(row), candidate=candidate, status_kind=kind)
        if candidate is None:
            return dict(record, status='ABSTAIN', n=None, successes=None, q=None, difference=None)
        if candidate not in cids:
            require(kind == 'nominal_contract_secondary', 'Frozen primary candidate not physically measured')
            return dict(record, status='UNSCORABLE', n=None, successes=None, q=None, difference=None)
        q = row['query']; v = event(candidate, q); original = event('O1/P1', q)
        cachekey = (candidate, q['D'], q['C'])
        if cachekey not in interval_cache:
            delta = v.astype(float) - original.astype(float)
            interval_cache[cachekey] = dict(scene_cluster_interval95=stats.interval(v, sw),
                four_batch_sensitivity95=stats.interval(v, bw),
                paired_scene_difference95=stats.interval(delta, sw),
                paired_four_batch_difference95=stats.interval(delta, bw))
        k = int(v.sum()); b = int(original.sum())
        return dict(record, status='SCORED', cohort='WP9_PROSPECTIVE_COMMON64', n=64,
            successes=k, q=k/64, observed_meets_p=k/64 >= q['p'],
            baseline_candidate='O1/P1', baseline_successes=b, baseline_q=b/64,
            difference=(k-b)/64, **interval_cache[cachekey])

    rows = []
    for row in seed_choices['E2']:
        rows.append(score(row, row['candidate'], 'functionality'))
        rows.append(score(row, row['dual_candidate'], 'dual_max_function'))
    for qid, D, C, p in labels:
        rows.append(score(dict(model='fixed_O1P1', query=dict(query_id=qid, D=D, C=C, p=p)), 'O1/P1', 'baseline'))
    contracts = [score(r, r['candidate'], 'nominal_contract_secondary') for r in seed_choices['E3']]
    require(len(rows) == 36*len(models)+18, 'Dropped E2 labels')
    require(sum(r['status'] == 'ABSTAIN' for r in rows) == sum(r['candidate'] is None for r in seed_choices['E2']),
            'Frozen abstention count changed')
    reliability = []
    for model in ('K1', 'K3', 'K6'):
        for mode in ('point', 'lower'):
            group = [r for r in contracts if r['model'] == model and r['mode'] == mode]
            observed = [r for r in group if r['status'] == 'SCORED']
            hit = sum(r['observed_meets_p'] for r in observed)
            reliability.append(dict(model=model, mode=mode, selected_query_labels=sum(r['candidate'] is not None for r in group),
                scored_query_labels=len(observed), observed_meets_p=hit,
                descriptive_reliability=hit/len(observed) if observed else None))
    return dict(protocol='wp9-prospective-fixed-route-score-v1', seed=seed, rows=rows, contracts=contracts,
        contract_reliability_secondary=reliability, candidate_ids=list(cids), expected_candidates=expected,
        status_counts=dict(Counter(r['status'] for r in rows)), n_per_candidate=64,
        native_success_counts={cid:int(x[i,:,0].sum()) for i,cid in enumerate(cids)},
        cluster_count=dict(scene=len(scenes), process_block=4), bootstrap_replicates=B,
        bootstrap_seed=rng_seed+seed, forecast_check=forecast_check,
        pairing='Frozen scene/start/spawn/seed metadata correspondence, not bitwise GPU trajectories',
        interval_scope='Pointwise paired scene-cluster percentile95;4-block sensitivity separately. Not simultaneous certification.',
        old_scores_merged=False, test_reselection=False, refit=False,
        collection_gate='Verified by parent coordinator before outcome loading; not asserted by this pure-array function',
        new_environment_interactions_by_scorer=0, new_policy_inference_by_scorer=0,
        statistics_source=dict(path=STATS_REL, sha256=STATS_SHA))
