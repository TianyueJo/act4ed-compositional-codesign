"""Reproduce stored project results from measured samples, without simulation.

Point predictions/counts/choices are recomputed. Historical uncertainty estimates
are read as evidence; this command never reselects queries or reruns tests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .empirical import OpenSample, Sample, Query, convolve

ROOT = Path(__file__).resolve().parents[2]
NAMES = {'C1': 'Original', 'C2': 'Continue', 'C3': 'Fast', 'C4': 'Gentle'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def check_sources(data):
    manifest = read(data / 'SOURCES.json')
    root = data.parent.resolve()
    for name, record in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Source manifest path escapes the repository')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != record['export_sha256']:
            raise ValueError(f'Changed evidence file: {name}')
    return len(manifest['files'])


def event_rates(array, queries):
    """Array axes: candidate, episode, (native success, control steps, contact)."""
    a = np.asarray(array, dtype=float)
    if a.ndim != 3 or a.shape[-1] != 3 or not np.isfinite(a).all():
        raise ValueError('Invalid measured trajectory array')
    if not np.isin(a[..., 0], [0, 1]).all() or (a[..., 1:] < 0).any():
        raise ValueError('Invalid success or resource values')
    return np.asarray([((a[..., 0] == 1) & (a[..., 1] <= q[0]) &
                        (a[..., 2] <= (np.inf if q[1] is None else q[1]))).mean(axis=1)
                       for q in queries]).T


def empirical_pairs(records, native, queries, size=4):
    """M0 and four-fold K1; held-out pairs contribute neither stage to the fit."""
    m0 = np.zeros((size * size, len(queries)))
    k1 = np.zeros_like(m0)
    measured = np.zeros_like(m0)
    for i in range(size):
        aa = [OpenSample(bool(r['success']), r['total_t'], r['total_c'],
                         0 if r['success'] else None) for r in native['open'][f'O{i+1}']]
        for j in range(size):
            bb = [Sample(bool(r['success']), r['total_t'], r['total_c'])
                  for r in native['pick'][f'P{j+1}']]
            m0[size * i + j] = convolve(aa, {0: bb}, queries).probabilities
            rr = [r for r in records if tuple(r['pair']) == (i, j)]
            arr = [[[r['success'], r['total_t'], r['total_c']] for r in rr]]
            measured[size * i + j] = event_rates(arr, queries)[0]
    for fold in range(size):
        held = {(i, (i + fold) % size) for i in range(size)}
        fit = [r for r in records if tuple(r['pair']) not in held]
        assert all(tuple(r['pair']) not in held for r in fit)
        for i, j in held:
            aa = [OpenSample(r['open_ok'], r['ta'], r['ca'], 0 if r['open_ok'] else None)
                  for r in fit if r['pair'][0] == i]
            bb = [Sample(*r['downstream']) for r in fit
                  if r['pair'][1] == j and r['downstream'] is not None]
            values = convolve(aa, {0: bb}, queries).probabilities
            if any(v is None for v in values):
                raise ValueError('Unexpected missing K1 evidence in the released screen')
            k1[size * i + j] = values
    return {'M0': m0, 'K1': k1}, measured


def reproduce_e1(data):
    output = []
    for seed in (7000, 7001):
        bank = read(data / f'wp9_seed{seed}.json')
        stored = read(data / f'wp9_e1_seed{seed}.json')
        predictions, measured = empirical_pairs(bank['records'], bank['native'], stored['queries'])
        np.testing.assert_allclose(measured, stored['measured'], rtol=0, atol=1e-12)
        ngrid = len(stored['D']) * len(stored['C'])
        uncertainty = read(data / f'wp9_e1_uncertainty_seed{seed}.json')
        for model, values in predictions.items():
            np.testing.assert_allclose(values, stored['predictions'][model], rtol=0, atol=1e-12)
            mae = float(np.abs(values[:, :ngrid] - measured[:, :ngrid]).mean())
            query_mae = float(np.abs(values[:, ngrid:] - measured[:, ngrid:]).mean())
            np.testing.assert_allclose(mae, stored['point_metrics'][model]['grid_mae'], atol=1e-12)
            output.append(dict(seed=seed, model=model, grid_mae=mae, query_mae=query_mae,
                               grid_points=ngrid, separate_queries=len(stored['queries']) - ngrid,
                               all_16_combinations_previously_measured=True))
        contrast = next(x for x in uncertainty['contrasts']
                        if x['left'] == 'M0' and x['right'] == 'K1' and x['metric'] == 'grid_mae')
        output[-1]['stored_paired_difference_95'] = contrast['percentile95']
    return output


def reproduce_close(data):
    bank = read(data / 'wp9_close.json')
    train = read(data / 'wp9_close_train_results.json')
    val = read(data / 'wp9_close_val_results.json')
    queries = [(q['duration_budget'], q['contact_budget']) for q in train['queries']]
    aa = [OpenSample(r['reach'], r['prefix_t'], r['prefix_c'], 0 if r['reach'] else None)
          for r in bank['prefix_rows']]
    output = []
    for model in ('nativeK1', 'chainK1'):
        pred = {}
        for cid in sorted(bank['chain_rows']):
            rows = (bank['native_rows'][cid] if model == 'nativeK1'
                    else [r for r in bank['chain_rows'][cid] if r['reach']])
            bb = [Sample(r['success'], r['close_t'], r['close_c']) for r in rows]
            pred[cid] = np.asarray(convolve(aa, {0: bb}, queries).probabilities, float)
            np.testing.assert_allclose(pred[cid], train['predictions'][model][cid]['q'], atol=1e-12)
        for qi, query in enumerate(train['queries']):
            best = max(float(x[qi]) for x in pred.values())
            chosen = sorted(c for c in pred if abs(pred[c][qi] - best) <= 1e-12)[0]
            frozen = next(x for x in train['choices'] if x['model'] == model and x['query_id'] == query['query_id'])
            assert chosen == frozen['candidate'], 'Close choice changed'
            score = next(x for x in val['scores'] if x['model'] == model and x['query_id'] == query['query_id'])
            actual = val['actual_VAL_q_by_candidate']
            validation_best = max(float(x[qi]) for x in actual.values())
            output.append(dict(model=model, query_id=query['query_id'],
                               D=query['duration_budget'], C=query['contact_budget'],
                               candidate=chosen, label=NAMES[chosen], predicted_q=float(pred[chosen][qi]),
                               hits=score['VAL_count'], n=score['VAL_n'],
                               matches_validation_best=abs(actual[chosen][qi] - validation_best) < 1e-12,
                               regret=validation_best - actual[chosen][qi], retrospective=True))
    return output


def reproduce_pooled(data):
    """Verify frozen 49 predictions, and re-fit the same TRAIN pools if exported."""
    frozen = read(data / 'wp10a_frozen_choices.json')
    observed = read(data / 'wp10a_observed_array.json')
    queries = [(r['D'], r['C']) for r in frozen['queries']]
    actual = event_rates(observed['array'], queries)
    result = read(data / 'wp10a_results.json')
    for score in result['query_scores']:
        if score['status'] == 'SCORED':
            qi = next(i for i, q in enumerate(queries)
                      if q == (score['query']['D'], score['query']['C']))
            ci = observed['cids'].index(score['candidate'])
            np.testing.assert_allclose(actual[ci, qi], score['q_observed'], atol=1e-12)
    bankpath = data / 'wp10a_train_bank.json'
    recomputed = False
    verified_choices = 0
    if bankpath.exists():
        bank = read(bankpath)
        for model in ('K1', 'M0'):
            surfaces = {}
            for i in range(7):
                if model == 'K1':
                    aa = [OpenSample(r['open_ok'], r['ta'], r['ca'], 0 if r['open_ok'] else None)
                          for r in bank['records'] if r['pair'][0] == i]
                else:
                    aa = [OpenSample(r['success'], r['total_t'], r['total_c'], 0 if r['success'] else None)
                          for r in bank['native']['open'][f'O{i+1}']]
                for j in range(7):
                    if model == 'K1':
                        bb = [Sample(*r['downstream']) for r in bank['records']
                              if r['pair'][1] == j and r['downstream'] is not None]
                    else:
                        bb = [Sample(r['success'], r['total_t'], r['total_c'])
                              for r in bank['native']['pick'][f'P{j+1}']]
                    values = convolve(aa, {0: bb}, queries).probabilities
                    np.testing.assert_allclose(values, frozen['predictions'][model][f'O{i+1}/P{j+1}'], atol=1e-12)
                    surfaces[f'O{i+1}/P{j+1}'] = values
            for row in frozen['choices']:
                if row['model'] != model:
                    continue
                qi = queries.index((row['query']['D'], row['query']['C']))
                scores = {cid: vv[qi] for cid, vv in surfaces.items() if vv[qi] is not None}
                if not scores:
                    raise ValueError('Unexpected missing support for pooled selection')
                maximum = max(scores.values())
                ties = sorted(cid for cid, score in scores.items() if abs(score - maximum) <= 1e-12)
                p = row['query']['p']
                chosen = ties[0] if p is None or maximum >= p else None
                assert chosen == row['candidate'], 'Pooled argmax/abstention changed'
                np.testing.assert_allclose(maximum, row['predicted_q'], atol=1e-12)
                verified_choices += 1
        recomputed = True
    return dict(predicted_combinations=49, measured_TRAIN_combinations=len(frozen['measured_combinations']),
                validation_combinations=len(observed['cids']), n_per_validation_combination=64,
                refitted_same_empirical_TRAIN_pools=recomputed,
                recomputed_argmax_or_abstention_labels=verified_choices,
                stored_unmeasured_pair_mae_contrast=result['primary_pooled_MAE_contrast'],
                status_counts={s: sum(r['status'] == s for r in result['query_scores'])
                               for s in ('SCORED', 'ABSTAIN', 'UNSCORABLE')})


def verify_prospective(data):
    output = {}
    for seed in (7000, 7001):
        obs = read(data / f'wp9_prospective_observed_seed{seed}.json')
        results = read(data / f'wp9_prospective_results_seed{seed}.json')
        good = [r for r in results['rows'] if r['status'] == 'SCORED']
        for row in good:
            qi = (row['query']['D'], row['query']['C'])
            ci = obs['cids'].index(row['candidate'])
            q = event_rates([obs['array'][ci]], [qi])[0, 0]
            np.testing.assert_allclose(q, row['q'], atol=1e-12)
        output[str(seed)] = dict(subjects=len(obs['cids']), episodes_per_subject=64,
                                 label_counts=results['status_counts'])
    with (data / 'wp9_prospective_e2_all_queries.csv').open(newline='') as stream:
        assert len(list(csv.DictReader(stream))) == 288
    return output


def verify_confirmation(data):
    obs = read(data / 'wp11_observed_array.json')
    result = read(data / 'wp11_results.json')
    for row in result['descriptive_grid']:
        q = event_rates(obs['array'], [(row['D'], row['C'])])[:, 0]
        np.testing.assert_allclose(q, row['q'], atol=1e-12)
        assert np.array_equal(np.rint(q * 128).astype(int), row['counts'])
    return dict(episodes_per_combination=128, crossing_confirmed=result['crossing_confirmed'],
                primary=[dict(D=r['D'], C=r['C'], preferred_count=r['preferred_count'],
                              other_count=r['other_count'], difference=r['observed_difference'],
                              stored_Holm_p=r['holm_adjusted_p']) for r in result['primary_tests']],
                note='Counts recomputed; hypothesis choices and stored cluster statistics are unchanged.')


def figures(data, out, e1, close):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 180, 'figure.facecolor': 'white'})
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(out / (name + '.png'), bbox_inches='tight')
        fig.savefig(out / (name + '.pdf'), bbox_inches='tight')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for mi, (method, color) in enumerate([('M0', '#98A3B3'), ('K1', '#087F78')]):
        vals = [next(r['grid_mae'] for r in e1 if r['seed'] == s and r['model'] == method) for s in (7000, 7001)]
        bars = ax.bar(np.arange(2) + (mi - .5) * .32, vals, .3, label=method, color=color)
        ax.bar_label(bars, fmt='%.3f', padding=4)
    ax.set(xticks=[0, 1], xticklabels=['Seed 7000', 'Seed 7001'], ylim=(0, .125),
           ylabel='Budget-success prediction MAE', title='Q1: pair-held-out prediction (12 fit / 4 held out)')
    ax.legend(frameon=False)
    fig.text(.5, -.03, '400 budget-grid points; 9 separate queries excluded from these bars. Offline cross-validation.', ha='center', fontsize=8)
    save(fig, 'prediction_mae')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    vals = np.asarray([[r['hits'] for r in close if r['model'] == m] for m in ('nativeK1', 'chainK1')])
    for ax, model, title in zip(axes, ('nativeK1', 'chainK1'), ('Native component models', 'In-system component models')):
        rows = [r for r in close if r['model'] == model]
        order = [3, 4, 5, 0, 1, 2]
        z = np.asarray([rows[i]['hits'] for i in order]).reshape(2, 3)
        im = ax.imshow(z, vmin=0, vmax=20, cmap='BuGn', aspect='auto')
        for pos, i in enumerate(order):
            y, x = divmod(pos, 3)
            r = rows[i]
            ax.text(x, y, f"{r['label']}\n{r['hits']}/64", ha='center', va='center',
                    color='white' if r['hits'] >= 16 else '#15243A', fontsize=12)
            if not r['matches_validation_best']:
                ax.add_patch(Rectangle((x - .49, y - .49), .98, .98, fill=False, edgecolor='#B55E22', linewidth=3))
        ax.set(xticks=range(3), xticklabels=['9.6k', '14.8k', '17.1k'], yticks=[0, 1],
               yticklabels=['D = 5000', 'D = 548'], xlabel='Contact budget', title=title)
    fig.suptitle('Q3: fixed-prefix Close selection (retrospective validation)')
    fig.text(.5, -.02, 'Numbers are whole-chain successes within both budgets. Orange: missed empirical best. All four candidates were measured.', ha='center', fontsize=8)
    save(fig, 'close_selection')

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, stem, n, title in zip(axes, ('wp10a', 'wp11'), (64, 128), ('Exploratory panel', 'New confirmation panel')):
        obs = read(data / f'{stem}_observed_array.json')
        q = event_rates(obs['array'], [(d, 6040.713852596283) for d in (93, 97, 106)])
        for cid, label, color in [('O6/P3', 'A: Fast → Fast', '#147BB9'), ('O4/P7', 'B: Gentle → Gentle', '#087F78')]:
            ax.plot([93, 97, 106], q[obs['cids'].index(cid)] * 100, 'o-', label=label, color=color)
        ax.set(xlabel='Time budget (control steps)', xticks=[93, 97, 106], title=f'{title}: {n} starts per design', ylim=(0, 65))
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Budget-success frequency (%)')
    fig.suptitle('Q2: same directional crossing; confirmation remains inconclusive')
    fig.text(.5, -.025, 'Contact cap = 6040.71. Prespecified confirmation: Holm p = 0.1467 for each direction. No new significance tests.', ha='center', fontsize=8)
    save(fig, 'budget_tradeoff')

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharey=True)
    for ax, seed in zip(axes, (7000, 7001)):
        res = read(data / f'wp9_prospective_results_seed{seed}.json')
        rr = [r for r in res['rows'] if r['status_kind'] == 'dual_max_function' and r['query']['p'] == .5]
        budgets = sorted({(r['query']['D'], r['query']['C']) for r in rr})
        for mi, (model, color) in enumerate([('M0', '#98A3B3'), ('K1', '#087F78')]):
            rows = [next(r for r in rr if r['model'] == model and (r['query']['D'], r['query']['C']) == b) for b in budgets]
            yy = np.asarray([r['difference'] for r in rows]) * 100
            ci = np.asarray([r['paired_scene_difference95'] for r in rows]) * 100
            xx = np.arange(len(budgets)) + (mi - .5) * .24
            ax.errorbar(xx, yy, yerr=[np.maximum(yy-ci[:, 0], 0), np.maximum(ci[:, 1]-yy, 0)],
                        fmt='o', capsize=2, color=color, label=model)
        ax.axhline(0, color='black', linewidth=.7)
        ax.set(xticks=range(len(budgets)), xticklabels=[f'{d:g}\n{c/1000:.1f}k' for d,c in budgets],
               ylabel='Difference vs Original (pp)', title=f'Fine-tuning seed {seed}')
        ax.legend(frameon=False, loc='upper left', ncol=2)
    axes[-1].set_xlabel('Frozen resource query: time / contact')
    fig.suptitle('Prospective frozen routing: gains and losses across all nine budgets')
    fig.tight_layout()
    fig.text(.5, -.025, 'Stored pointwise paired scene-cluster intervals; correlated queries, not simultaneous confidence. All 288 labels retained in data.', ha='center', fontsize=8)
    save(fig, 'prospective_routing')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'build/reproduced')
    parser.add_argument('--verify-only', action='store_true', help='Run numerical checks without figures or writing result files')
    args = parser.parse_args(argv)
    count = check_sources(args.data_dir)
    e1 = reproduce_e1(args.data_dir)
    close = reproduce_close(args.data_dir)
    from .theory import run_checks
    summary = dict(schema='act4ed-offline-reproduction-v1', verified_evidence_files=count,
                   e1=e1, close=close, pooled=reproduce_pooled(args.data_dir),
                   prospective=verify_prospective(args.data_dir), confirmation=verify_confirmation(args.data_dir),
                   theory=run_checks(), simulation_transitions=0, optimizer_updates=0,
                   uncertainty='Historical frozen statistics are copied, not refitted or re-tested.')
    if not args.verify_only:
        write(args.output_dir / 'summary.json', summary)
        figures(args.data_dir, args.output_dir / 'figures', e1, close)
    print(json.dumps(dict(status='PASS', verified_evidence_files=count,
                          point_predictions_and_choices_match_saved_results=True,
                          new_simulation_transitions=0,
                          output=None if args.verify_only else str(args.output_dir)), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
