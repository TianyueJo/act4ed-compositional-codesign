"""WP11 pure, predeclared paired confirmation statistics and read-only reporting.

No environment, checkpoint or earlier WP9/WP10 outcome loaders are imported.
arr[candidate, episode, metric] has metrics [native_success, T, C]. Both
candidates use the same ordered 128-row layout. Physical reader/stage closure
belongs to the coordinator; the optional stage_arr permits an additional exact
T / tolerant C check here. Reports never fit, select, bootstrap or change routes.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

import numpy as np

OUT_REL = Path('outputs/wp11_tradeoff_confirmation_20261207_v1')
D_VALUES = (93.0, 97.0, 106.0)
C_VALUES = (4511.794372558594, 6040.713852596283, 8352.916269746423)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def exclusive(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def analysis_config(plan):
    """Narrow PLAN contract; the parent writes this before creating VAL tasks."""
    cfg = plan['analysis']
    require(cfg['bootstrap_replicates'] == 20000, 'WP11 requires B=20000')
    require(isinstance(cfg['bootstrap_seed'], int) and not isinstance(cfg['bootstrap_seed'], bool), 'Freeze an integer bootstrap seed')
    require(cfg.get('alpha', .05) == .05, 'Changed .05 decision threshold')
    require(cfg.get('p_method', 'bootstrap_tail_le_zero') == 'bootstrap_tail_le_zero', 'Changed predeclared uncentered tail method')
    require(tuple(cfg.get('time_budgets', D_VALUES)) == D_VALUES, 'Changed prespecified time grid')
    require(tuple(cfg.get('contact_budgets', C_VALUES)) == C_VALUES, 'Changed exact contact grid')
    if 'descriptive' in plan:
        require(tuple(plan['descriptive']['D']) == D_VALUES and tuple(plan['descriptive']['C']) == C_VALUES, 'Frozen PLAN descriptive grid differs')
    if 'hypotheses' in plan:
        expected = [('H-tight',93.0,C_VALUES[1],'A','B'), ('H-loose',106.0,C_VALUES[1],'B','A')]
        actual = [(h['id'],h['D'],h['C'],h['positive'],h['negative']) for h in plan['hypotheses']]
        require(actual == expected, 'Changed two fixed PLAN directional hypotheses')
    return dict(B=20000, seed=cfg['bootstrap_seed'], alpha=.05,
                p_method='bootstrap_tail_le_zero', quantile_method='linear')


def validate_inputs(arr, layout, cids, *, stage_arr=None):
    x = np.asarray(arr, dtype=np.float64)
    require(x.shape == (2, 128, 3), 'Require two combinations x128 episodes x[success,T,C]')
    require(len(cids) == 2 and len(set(cids)) == 2, 'Two fixed distinct candidates required')
    require(np.isfinite(x).all() and (x >= 0).all(), 'Nonfinite/negative outcome or resource')
    require(np.isin(x[:, :, 0], [0, 1]).all(), 'Native success is binary')
    require((x[:, :, 1] <= 400).all() and (x[:, :, 1] == np.floor(x[:, :, 1])).all(), 'Changed 400-control-step chain horizon')
    require(len(layout) == 128, 'Require128 shared panel rows')
    keys = []
    for r in layout:
        require(isinstance(r['scene'], str) and r['scene'] and isinstance(r['init'], str) and r['init'], 'Missing scene/init identity')
        require(type(r['batch']) is int and type(r['lane']) is int, 'Batch/lane must be plain integers')
        keys.append((r['scene'], r['init']))
    require(len(set(keys)) == 128, 'Initial states are not128 distinct scene/init identities')
    require(Counter(r['batch'] for r in layout) == {b: 16 for b in range(8)}, 'Require8 process batches x16 lanes')
    require(all({r['lane'] for r in layout if r['batch'] == b} == set(range(16)) for b in range(8)), 'Incomplete/duplicate lane coverage')
    require(len({r['scene'] for r in layout}) >= 2, 'Scene bootstrap requires at least2 observed scene clusters')
    if stage_arr is not None:
        stages = np.asarray(stage_arr, dtype=np.float64)
        require(stages.shape == (2, 128, 2, 2), 'stage_arr shape=[candidate,episode,Open/Pick,T/C]')
        require(np.isfinite(stages).all() and (stages >= 0).all(), 'Invalid stage resources')
        require((stages[:, :, :, 0] <= 200).all() and (stages[:, :, :, 0] == np.floor(stages[:, :, :, 0])).all(), 'Changed200-step stage horizon')
        require(np.array_equal(x[:, :, 1], stages[:, :, :, 0].sum(axis=2)), 'T_total differs from stage sum')
        require(np.allclose(x[:, :, 2], stages[:, :, :, 1].sum(axis=2), rtol=1e-6, atol=1e-5), 'C_total differs from stage sum')
    return x


def joint_events(arr, D, C):
    return ((arr[:, :, 0] == 1) & (arr[:, :, 1] <= D) & (arr[:, :, 2] <= C)).astype(np.int64)


def cluster_replicates(values, groups, *, B, seed):
    """Paired cluster resampling, with original episode-weighted ratio target.

    values=(episodes,endpoints); unequal cluster sizes retain their actual n.
    The same multinomial cluster multiplicities apply to every endpoint.
    """
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 2 and values.shape[0] == len(groups), 'Endpoint/group shape differs')
    require(np.isfinite(values).all(), 'Nonfinite endpoint')
    names = sorted(set(map(str, groups)))
    require(len(names) >= 2 and type(B) is int and B > 0, 'Invalid cluster bootstrap')
    index = {name: i for i, name in enumerate(names)}
    sums = np.zeros((len(names), values.shape[1]))
    sizes = np.zeros(len(names), dtype=np.int64)
    for r, g in zip(values, groups):
        i = index[str(g)]; sums[i] += r; sizes[i] += 1
    weights = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=B)
    draws = (weights @ sums) / (weights @ sizes)[:, None]
    return draws, dict(cluster_names=names, cluster_sizes=sizes.tolist(), clusters=len(names),
                       episodes=int(sizes.sum()), seed=int(seed), B=B,
                       estimator='sum(resampled_cluster_endpoint_sums)/sum(resampled_cluster_episode_counts)')


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=np.float64)
    require(p.shape == (2,) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), 'Holm family must contain the two fixed tests')
    order = np.argsort(p, kind='stable'); result = np.empty(2); previous = 0.0
    for rank, i in enumerate(order):
        previous = max(previous, min(1.0, (2-rank)*float(p[i])))
        result[i] = previous
    return result.tolist()


def exact_mcnemar_one_sided(preferred, other):
    a = np.asarray(preferred); b = np.asarray(other)
    require(a.shape == b.shape and np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all(), 'McNemar inputs must be paired binary vectors')
    wins = int(((a == 1) & (b == 0)).sum()); losses = int(((a == 0) & (b == 1)).sum())
    discordant = wins + losses
    p = sum(math.comb(discordant, k) for k in range(wins, discordant+1)) / (2**discordant) if discordant else 1.0
    return dict(preferred_only=wins, other_only=losses, discordant=discordant, p_one_sided=float(p),
                assumption='Nominal sensitivity:128 initial-state pairs are exchangeable independent pairs; ignores scene/process clustering')


def _interval(draws, level=.95):
    return np.quantile(draws, [(1-level)/2, 1-(1-level)/2], method='linear').tolist()


def _effect_summary(draws):
    tail = int((draws <= 0).sum())
    return dict(p_bootstrap_tail=tail / len(draws), nonpositive_replicates=tail,
                B=len(draws), lower_one_sided_95=float(np.quantile(draws, .05, method='linear')),
                two_sided_95=_interval(draws), pointwise_not_simultaneous=True)


def score_bundle(arr, layout, cids, plan, *, stage_arr=None, plan_sha256=None, closure=None):
    """Pure analysis; caller verifies physical commits, stages, costs and freeze.

    cids order is A then B. plan.analysis defines B/seed/alpha; optional
    plan.combinations {'A':{'id':'O6/P3'},'B':{'id':'O4/P7'}} is checked when present.
    """
    cfg = analysis_config(plan); x = validate_inputs(arr, layout, cids, stage_arr=stage_arr)
    identities = plan.get('combinations')
    if isinstance(identities, list):
        require(len(identities) == 2 and [r['label'] for r in identities] == ['A','B'], 'PLAN combination labels/order differ')
        require([r['cid'] for r in identities] == list(cids), 'Array candidate order differs from frozen PLAN list')
    if isinstance(identities, dict) and all(k in identities for k in ('A', 'B')):
        for label, cid in zip(('A', 'B'), cids):
            expected = identities[label]
            expected = expected.get('id', expected.get('combination_id')) if isinstance(expected, dict) else expected
            require(expected == cid, 'Array candidate order differs from frozen PLAN A/B')
    grid = [(D, C) for D in D_VALUES for C in C_VALUES]
    events = np.stack([joint_events(x, D, C) for D, C in grid], axis=2)  # [2,N,9]
    endpoints = events.transpose(1, 0, 2).reshape(128, 18)
    scene_draws, scene_info = cluster_replicates(endpoints, [r['scene'] for r in layout], B=cfg['B'], seed=cfg['seed'])
    batch_draws, batch_info = cluster_replicates(endpoints, [r['batch'] for r in layout], B=cfg['B'], seed=cfg['seed']+1)
    scene_draws = scene_draws.reshape(cfg['B'], 2, 9)
    batch_draws = batch_draws.reshape(cfg['B'], 2, 9)
    rows = []
    for j, (D, C) in enumerate(grid):
        rows.append(dict(query_id=f'D{D:g}_C{C:.15g}', D=D, C=C,
                         counts=events[:, :, j].sum(axis=1).astype(int).tolist(), denominator=128,
                         q=events[:, :, j].mean(axis=1).tolist(),
                         q_scene_two_sided_95=[_interval(scene_draws[:, i, j]) for i in range(2)],
                         difference_A_minus_B=float((events[0, :, j]-events[1, :, j]).mean()),
                         difference_scene_two_sided_95=_interval(scene_draws[:, 0, j]-scene_draws[:, 1, j]),
                         descriptive_only=C != C_VALUES[1] or D == D_VALUES[1]))
    primary = []
    for label, D, preferred in [('H-tight', 93.0, 0), ('H-loose', 106.0, 1)]:
        j = grid.index((D, C_VALUES[1])); other = 1-preferred
        sd = scene_draws[:, preferred, j]-scene_draws[:, other, j]
        bd = batch_draws[:, preferred, j]-batch_draws[:, other, j]
        a = events[preferred, :, j]; b = events[other, :, j]
        primary.append(dict(hypothesis=label, D=D, C=C_VALUES[1], preferred_label=('A','B')[preferred],
                            preferred_cid=cids[preferred], other_cid=cids[other],
                            preferred_count=int(a.sum()), other_count=int(b.sum()), denominator=128,
                            observed_difference=float((a-b).mean()), scene=_effect_summary(sd),
                            batch_sensitivity=_effect_summary(bd), exact_mcnemar_sensitivity=exact_mcnemar_one_sided(a,b)))
    adjusted = holm_adjust([r['scene']['p_bootstrap_tail'] for r in primary])
    for r, p in zip(primary, adjusted):
        r['holm_adjusted_p'] = p
        r['confirmed'] = bool(r['observed_difference'] > 0 and p < cfg['alpha'])
    confirmed = sum(r['confirmed'] for r in primary)
    decision = ('BOTH_DIRECTIONS_CONFIRMED' if confirmed == 2 else 'ONE_DIRECTION_CONFIRMED' if confirmed else 'NEITHER_DIRECTION_CONFIRMED')
    overall = []
    for i, cid in enumerate(cids):
        overall.append(dict(label=('A','B')[i], combination_id=cid, episodes=128,
                            native_successes=int(x[i,:,0].sum()), failures=int((x[i,:,0] == 0).sum()),
                            native_success_rate=float(x[i,:,0].mean()),
                            mean_T_all_episodes=float(x[i,:,1].mean()), mean_C_all_episodes=float(x[i,:,2].mean()),
                            T_sum_all_episodes=float(x[i,:,1].sum()), C_sum_all_episodes=float(x[i,:,2].sum())))
    return dict(schema='WP11_CONFIRMATION_RESULTS_V1', plan_sha256=plan_sha256,
                decision=decision, crossing_confirmed=confirmed == 2,
                candidates=list(cids), primary_tests=primary, descriptive_grid=rows, overall=overall,
                analysis=cfg, cluster_design={'scene_primary':scene_info, 'batch_sensitivity':batch_info},
                input_scope={'episodes_per_combination':128, 'total_episodes':256,
                             'shared_context_pairs':128, 'familiar_scene_families_not_OOD':True,
                             'stage_additivity_rechecked_here':stage_arr is not None,
                             'physical_closure_receipt':closure, 'failure_denominator_retained':True,
                             'paired_contexts_not_bitwise_trajectories':True},
                limitations=['The two combinations were selected after WP10A; this newly frozen confirmation concerns that pair, not solver selection.',
                             'Bootstrap tail P*(difference<=0) is the specified approximate primary calculation, not an exact calibrated finite-sample p-value.',
                             'Pointwise percentile intervals and tail probabilities can degenerate; zero tail frequency is not proof of zero type-I error.',
                             'Scene and process-batch bootstraps are separate sensitivity views, not independent policy-training seeds.',
                             'The nine resource queries and two hypotheses are correlated; only the two specified directional tests form the Holm family.',
                             'No old WP9/WP10A validation outcomes are loaded, merged or used to change this design.'])


def _f(x):
    return f'{x:.6g}'


def _decision(result, lang):
    n = sum(t['confirmed'] for t in result['primary_tests'])
    if lang == 'ZH':
        if n == 2:
            return '这一对组合的预算取舍交叉在预先固定的确认实验中得到确认：紧时间预算下 A 优于 B，宽时间预算下 B 优于 A。'
        if n == 1:
            which = next(t['hypothesis'] for t in result['primary_tests'] if t['confirmed'])
            return f'仅 {which} 方向得到确认，另一方向没有确认，因而本次没有确认双方向取舍交叉。'
        return 'WP10A 观察到的这一对组合交叉，在本次新初始状态上没有得到确认。'
    if n == 2:
        return 'The prespecified crossing was confirmed for this pair: A outperformed B at the tight deadline and B outperformed A at the loose deadline.'
    if n == 1:
        return 'Only one prespecified direction was confirmed; the bidirectional trade-off crossing was not confirmed.'
    return 'The crossing observed for this pair in WP10A was not confirmed on the new initial states.'


def _report(result, lang):
    zh = lang == 'ZH'; lines = [_decision(result, lang), '']
    lines += [('A：Open Fast(seed7001) → Pick Fast(seed7000)；B：Open Gentle(seed7000) → Pick Gentle(seed7001)。' if zh else
               'A: Open Fast(seed7001) → Pick Fast(seed7000); B: Open Gentle(seed7000) → Pick Gentle(seed7001).'), '',
              ('每组合128回合；所有失败保留在分母。T 为控制步，C 为原生累计 robot-force sum，并非能耗。配对指相同场景/初态/批次，而非完全一致的物理轨迹。' if zh else
               'Each combination has128 episodes, with all failures retained. T is control steps; C is the native cumulative robot-force sum, not energy. Pairing concerns scene/initial state/process block, not bitwise trajectories.'), '',
              ('## 预定主检验' if zh else '## Prespecified primary tests'), '',
              '| Direction | Preferred hits/128 | Other hits/128 | Difference | Scene one-sided95% lower | Bootstrap-tail p | Holm p | Confirmed |',
              '|---|---:|---:|---:|---:|---:|---:|---|']
    for t in result['primary_tests']:
        lines.append(f"| {t['hypothesis']} ({t['preferred_label']}) | {t['preferred_count']} | {t['other_count']} | {_f(t['observed_difference'])} | {_f(t['scene']['lower_one_sided_95'])} | {_f(t['scene']['p_bootstrap_tail'])} | {_f(t['holm_adjusted_p'])} | {t['confirmed']} |")
    lines += ['', ('两个方向都必须差值>0且Holm p<.05，才确认交叉。主检验按场景配对重抽20000次，使用episode加权ratio；p严格按预定P*(d*≤0)，不是中心化检验。逐点单侧下界不是同时置信界；有限场景下的近似bootstrap并非准确度保证，尾频率0也不是绝对证据。' if zh else
                  'Both differences must be positive with Holm p<.05 to confirm the crossing. The20000 paired scene-cluster resamples use an episode-weighted ratio. The prespecified p is P*(d*<=0), not a null-centered test. One-sided bounds are pointwise, not simultaneous. This approximate finite-cluster bootstrap is not an exact calibration guarantee; zero tail frequency is not certainty.'), '',
              ('## 全部九个固定预算' if zh else '## All nine fixed resource budgets'), '',
              '| D (control steps) | C (native force-sum units) | A hits/128 | B hits/128 | A−B |', '|---:|---:|---:|---:|---:|']
    for q in result['descriptive_grid']:
        lines.append(f"| {q['D']:g} | {q['C']:.12g} | {q['counts'][0]} | {q['counts'][1]} | {_f(q['difference_A_minus_B'])} |")
    lines += ['', ('## 敏感性与全回合资源' if zh else '## Sensitivity analyses and resources over all episodes'), '',
              '| Direction | Batch95% interval | Batch-tail p | Exact one-sided McNemar p | Discordant preferred/other |', '|---|---|---:|---:|---|']
    for t in result['primary_tests']:
        b = t['batch_sensitivity']; m = t['exact_mcnemar_sensitivity']
        lines.append(f"| {t['hypothesis']} | [{_f(b['two_sided_95'][0])}, {_f(b['two_sided_95'][1])}] | {_f(b['p_bootstrap_tail'])} | {_f(m['p_one_sided'])} | {m['preferred_only']}/{m['other_only']} |")
    lines += ['', ('批次bootstrap和把128对视为可交换独立对的McNemar仅作敏感性，不改变主判定；另外两个C上限只作描述，不是新增确认检验。' if zh else
                  'Batch bootstrap and nominal McNemar (treating128 pairs as exchangeable independent pairs) are sensitivity analyses only and do not alter the primary decision. The other two C limits are descriptive, not added confirmatory tests.'), '',
              '| Combination | Native success/128 | Mean T, all episodes | Mean C, all episodes |', '|---|---:|---:|---:|']
    for r in result['overall']:
        lines.append(f"| {r['label']} | {r['native_successes']} | {_f(r['mean_T_all_episodes'])} | {_f(r['mean_C_all_episodes'])} |")
    info = result['cluster_design']
    lines += ['', ('## 范围与限制' if zh else '## Scope and limitations'), '',
              (f"实际场景簇{info['scene_primary']['clusters']}个，过程批次{info['batch_sensitivity']['clusters']}个；簇大小可变并按回合重加权。" if zh else
               f"There are{info['scene_primary']['clusters']} observed scene clusters and{info['batch_sensitivity']['clusters']} process blocks; variable cluster sizes retain episode weighting."), '',
              ('两个组合是在WP10A后事先选定的；本次检验这一对组合的交叉，不验证求解器的选择能力，不证明整库全局最优。128个新初态来自熟悉的21个场景家族，不是新场景泛化；bootstrap不是独立RL训练种子。未显著不等于等价、不劣或没有作用。旧验证成绩没有合并进本报告。' if zh else
               'The pair was selected after WP10A and fixed before this collection. This tests that pair, not solver selection or global optimality over the catalogue. The128 new initial states come from the familiar21 scene families, not new-scene generalization; bootstrap replicates are not independent RL training seeds. Nonsignificance does not establish equivalence, noninferiority or absence of an effect. Earlier validation outcomes are not merged.'), '',
              '[RESULTS.json](RESULTS.json) · [PLAN.json](PLAN.json) · [ACTUAL_COSTS.json](ACTUAL_COSTS.json) · [F1](F1_crossing.png)', '']
    return '\n'.join(lines)


def render(root, *, outdir=None, plan_path=None, observed_path=None, completion_receipt=None):
    """Once-only renderer of closed RESULTS; never recomputes statistics."""
    root = Path(root)
    if outdir is None and root.name == OUT_REL.name and root.parent.name == 'outputs':
        out = root; root = out.parents[1]
    else:out = Path(outdir) if outdir is not None else root / OUT_REL
    state_path = Path(completion_receipt) if completion_receipt is not None else out/'STATE.json'
    state = read(state_path)
    require(state.get('phase', state.get('status')) == 'COMPLETE_SCORED', 'WAIT: actual COMPLETE_SCORED gate required')
    result_path = out/'RESULTS.json'; plan_path = Path(plan_path) if plan_path is not None else out/'PLAN.json'
    cost_path = out/'ACTUAL_COSTS.json'
    result = read(result_path)
    require(result['schema'] == 'WP11_CONFIRMATION_RESULTS_V1', 'Unexpected result schema')
    require(result['plan_sha256'] == sha(plan_path), 'RESULTS does not pin actual immutable PLAN')
    if 'results_sha256' in state:require(state['results_sha256'] == sha(result_path), 'Completion receipt result SHA differs')
    paths = [state_path,result_path,plan_path,cost_path,Path(__file__)]
    if observed_path is None and (out/'OBSERVED_ARRAY.json').is_file():observed_path = out/'OBSERVED_ARRAY.json'
    if observed_path is not None:paths.append(Path(observed_path))
    def pin_name(p):
        try:return str(p.relative_to(root))
        except ValueError:return str(p.absolute())
    inputs = {pin_name(p): sha(p) for p in paths}
    names = ['REPORT_ZH.md','REPORT_EN.md','NINE_BUDGET_COUNTS.csv','F1_crossing.png','F1_crossing.pdf','REPORT_MANIFEST.json']
    require(not any((out/name).exists() for name in names), 'Refuse overwrite existing report output')
    for lang in ('ZH','EN'):
        with (out/f'REPORT_{lang}.md').open('x') as f: f.write(_report(result, lang))
    with (out/'NINE_BUDGET_COUNTS.csv').open('x', newline='') as f:
        w = csv.writer(f); w.writerow(['D_control_steps','C_native_robot_force_sum','A_successes','B_successes','denominator_each','A_minus_B'])
        for q in result['descriptive_grid']:w.writerow([q['D'],q['C'],*q['counts'],128,q['difference_A_minus_B']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.8,5.8))
    qs = [q for q in result['descriptive_grid'] if q['C'] == C_VALUES[1]]
    for i, (label, color) in enumerate([('A: Fast7001 → Fast7000','#1466a3'),('B: Gentle7000 → Gentle7001','#b95625')]):
        y = [q['q'][i] for q in qs]; lo = [q['q_scene_two_sided_95'][i][0] for q in qs]; hi = [q['q_scene_two_sided_95'][i][1] for q in qs]
        ax.plot(D_VALUES,y,'o-',color=color,label=label);ax.fill_between(D_VALUES,lo,hi,color=color,alpha=.15)
    ax.set(xlabel='Time budget D (control steps)',ylabel='Within-budget native success probability',
           title=f'Fixed pair; C ≤ {C_VALUES[1]:.3f} (native robot-force sum)',xticks=D_VALUES,ylim=(-.025,1.025))
    ax.grid(alpha=.2);ax.legend(loc='best',fontsize=9)
    tests = result['primary_tests']
    annotation = ' | '.join(f"{t['hypothesis']}: Δ={t['observed_difference']:+.3f}, Holm p={t['holm_adjusted_p']:.4g}" for t in tests)
    fig.text(.5,.055,annotation,ha='center',fontsize=9)
    fig.text(.5,.018,'Bands: pointwise paired scene-cluster percentile95% intervals;128 new initial states per combination.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.10,1,1))
    for ext in ('png','pdf'):fig.savefig(out/f'F1_crossing.{ext}',dpi=180)
    plt.close(fig)
    require(all(sha(root/p) == v for p,v in inputs.items()), 'Input changed during render')
    manifest = dict(schema='WP11_REPORT_MANIFEST_V1', created_utc=datetime.now(timezone.utc).isoformat(),
                    inputs=inputs, artifacts={name:sha(out/name) for name in names[:-1]},
                    no_refit=True,no_bootstrap_recomputed=True,no_new_environment_interactions=True)
    exclusive(out/'REPORT_MANIFEST.json',manifest)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--render',action='store_true')
    args=p.parse_args()
    if args.render:render(args.root)
    else:print('SOURCE_ONLY_NO_OUTCOMES_LOADED')
