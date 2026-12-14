#!/usr/bin/env python3
"""WP1: file-only native/chain empirical composition hierarchy and uncertainty."""
from __future__ import annotations
import argparse
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = HERE / 'PLAN.json'
MODELS = ('native_independent_joint', 'pooled_pick_joint',
          'prefix_resources_knn', 'prefix_resources_plus_interface_knn')
LABELS = ('M0 native', 'M1 pooled', 'M2 resources', 'M3 interface')
PINS = {
 'quick': ('work/offline_composition_quick_v1/analyze.py', 'f5887297a32023095eb1137bbfb78d991198909109ad6214380ffd19f842f6a6'),
 'native': ('work/offline_local_greedy_quick_v1/analyze.py', '780f3cb330871e5e388b86fc25f5d851441c2b01fbde575c068cb3866945d61e'),
 'compose': ('work/source_v1/codesign_hab/compose.py', 'ef70e5e5a023702d770efb1b90ea53a9fa6373bd1c360c794be389bf14fa0e48'),
}

def require(ok, text):
    if not ok:
        raise ValueError(text)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def dependency(root, name):
    relative, expected = PINS[name]
    p = Path(root) / relative
    require(sha(p) == expected, 'Changed pinned input source: ' + relative)
    spec = importlib.util.spec_from_file_location('wp1_pinned_' + name, p)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = obj
    spec.loader.exec_module(obj)
    return obj

def verified_plan():
    value = read(PLAN)
    require(value['protocol'] == 'WP1-offline-hierarchy-v1', 'Wrong WP1 PLAN')
    require(value['dependencies'] == {k: dict(path=v[0], sha256=v[1]) for k, v in PINS.items()},
            'WP1 dependencies differ')
    return value

def native_prediction(a, b, queries):
    """Product of empirical JOINT triples, including all failure denominators."""
    require(a and b, 'Incomplete native component bank is not probability zero')
    aa = np.array([[r['success'], r['total_t'], r['total_c']] for r in a], float)
    bb = np.array([[r['success'], r['total_t'], r['total_c']] for r in b], float)
    require(np.isfinite(aa).all() and np.isfinite(bb).all(), 'Nonfinite native law')
    good = (aa[:, 0, None] == 1) & (bb[None, :, 0] == 1)
    t = aa[:, 1, None] + bb[None, :, 1]
    c = aa[:, 2, None] + bb[None, :, 2]
    probabilities = {}
    for q in queries:
        event = good if q['D'] is None else good & (t <= q['D']) & (c <= q['C'])
        probabilities[q['query_id']] = float(np.mean(event))
    return dict(model=MODELS[0], status='PREDICTED_NATIVE_JOINT_PRODUCT', probabilities=probabilities,
                native_open_samples=len(a), native_pick_samples=len(b),
                open_success_mass=float(np.mean(aa[:, 0])),
                pick_success_mass=float(np.mean(bb[:, 0])))

def evaluate(quick, records, native, ids):
    # Invoke the exact existing predictors/folds; no changed k, support or scaler.
    original = quick.analyze_records(records, k=8, min_prefix=8, min_downstream=8)
    queries = original['fixed_queries']
    rows = list(original['rows'])
    for fold in range(4):
        _, held = quick.fold_pairs(fold)
        for i, j in sorted(held):
            target = [r for r in records if tuple(r['pair']) == (i, j)]
            pred = native_prediction(native['open'][ids['open'][i]], native['pick'][ids['pick'][j]], queries)
            rows.append(dict(fold=fold, heldout_pair=[i, j], fit_combinations=0,
                             heldout_combinations=4, native_chain_feedback_used=False,
                             prediction=pred, scores=quick.score_prediction(pred, target, queries)))
    return rows, queries

def indexed(rows):
    return {(tuple(r['heldout_pair']), r['prediction']['model']): r for r in rows}

def common_cells(rows, queries):
    ix = indexed(rows)
    result = {}
    for q in queries:
        result[q['query_id']] = sorted(pair for pair in itertools.product(range(4), repeat=2)
            if all(ix[(pair, m)]['prediction']['probabilities'] is not None for m in MODELS))
    return result

def metric(row, qid):
    return next(x for x in row['scores'] if x['query_id'] == qid)

def summarize(rows, queries, fixed_common=None):
    ix = indexed(rows)
    common = common_cells(rows, queries) if fixed_common is None else fixed_common
    out = []
    for q in queries:
        qid = q['query_id']
        for m in MODELS:
            available = [pair for pair in itertools.product(range(4), repeat=2)
                         if ix[(pair, m)]['prediction']['probabilities'] is not None]
            keys = [tuple(x) for x in common[qid]]
            complete = all(pair in available for pair in keys)
            scores = [metric(ix[(pair, m)], qid) for pair in keys] if complete else []
            out.append(dict(query_id=qid, model=m, available_cells=len(available),
                fixed_common_cells=len(keys), fixed_common_covered=complete,
                mae=float(np.mean([s['absolute_probability_error'] for s in scores])) if scores else None,
                mse=float(np.mean([s['squared_probability_error'] for s in scores])) if scores else None,
                brier=float(np.mean([s['episode_brier_score'] for s in scores])) if scores else None))
    return out

def binomial_reference(n, probability):
    """Exact plug-in reference, not a model-error bound or an independent oracle."""
    require(n > 0 and 0 <= probability <= 1, 'Invalid binomial reference')
    mae = sum(math.comb(n, k) * probability**k * (1-probability)**(n-k)
              * abs(k/n-probability) for k in range(n+1))
    return dict(n=n, qhat=probability, plugin_mae=mae,
                plugin_mse=probability*(1-probability)/n,
                same_sample_bernoulli_brier=probability*(1-probability),
                degenerate_boundary=probability in (0, 1))

def noise_reference(records, queries, common):
    rows = []
    for q in queries:
        values = []
        for pair in common[q['query_id']]:
            held = [r for r in records if tuple(r['pair']) == tuple(pair)]
            event = [bool(r['success']) and (q['D'] is None or
                     (r['total_t'] <= q['D'] and r['total_c'] <= q['C'])) for r in held]
            values.append(dict(pair=list(pair), **binomial_reference(len(held), float(np.mean(event)))))
        rows.append(dict(query_id=q['query_id'], common_cells=len(values), cells=values,
            mean_plugin_mae=float(np.mean([x['plugin_mae'] for x in values])) if values else None,
            mean_plugin_mse=float(np.mean([x['plugin_mse'] for x in values])) if values else None,
            mean_same_sample_bernoulli_brier=float(np.mean([x['same_sample_bernoulli_brier'] for x in values])) if values else None,
            degenerate_qhat0_cells=sum(x['qhat'] == 0 for x in values),
            degenerate_qhat1_cells=sum(x['qhat'] == 1 for x in values)))
    return rows

def resample_bank(rows, rng, repeat_blocks):
    """One scenario draw paired across bank candidates, independent across banks."""
    layouts = sorted({r['lane'] for r in rows})
    repeats = sorted({r['repeat'] for r in rows})
    require(layouts == list(range(16)), 'Only the frozen16-scenario panel is supported')
    lane_draw = rng.choice(layouts, size=16, replace=True).tolist()
    block_draw = rng.choice(repeats, size=len(repeats), replace=True).tolist() if repeat_blocks else repeats
    by = {}
    for r in rows:
        by.setdefault((r['lane'], r['repeat']), []).append(r)
    output = []
    for bi, block in enumerate(block_draw):
        for li, lane in enumerate(lane_draw):
            for r in by[(lane, block)]:
                value = dict(r)
                value['sample_id'] = r['sample_id'] + '/replica_' + str(bi) + '_' + str(li)
                output.append(value)
    return output

def split_native(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r['cid'], []).append(r)
    return groups

def bootstrap(quick, records, native, ids, queries, common, replicates, rng_seed, max_seconds):
    rng = np.random.default_rng(rng_seed)
    started = time.monotonic()
    results, coverage = [], []
    for iteration in range(replicates):
        if time.monotonic()-started >= max_seconds:
            break
        # Native preparations and chain handoffs are not identical initial states.
        # Independent bank draws avoid asserting a cross-bank physical pairing.
        chain = resample_bank(records, rng, False)
        draws = {m: split_native(resample_bank([r for g in native[m].values() for r in g], rng, True))
                 for m in ('open', 'pick')}
        rows, _ = evaluate(quick, chain, draws, ids)
        results.append(summarize(rows, queries, common))
        coverage.append({q: len(v) for q, v in common_cells(rows, queries).items()})
    intervals = []
    for q in queries:
        for left, right in itertools.combinations(MODELS, 2):
            for score in ('mae', 'brier'):
                deltas = []
                for replicate in results:
                    row = {(x['query_id'], x['model']): x for x in replicate}
                    a, b = row[(q['query_id'], left)][score], row[(q['query_id'], right)][score]
                    if a is not None and b is not None:
                        deltas.append(a-b)
                intervals.append(dict(query_id=q['query_id'], metric='delta_'+score,
                    left=left, right=right, sign='left minus right; negative favors left',
                    fixed_common_cells=len(common[q['query_id']]), valid_replicates=len(deltas),
                    requested_replicates=replicates,
                    percentile95=np.quantile(deltas, [.025, .975]).tolist() if deltas else None,
                    median=float(np.median(deltas)) if deltas else None))
    return dict(requested=replicates, completed=len(results), wall_seconds=time.monotonic()-started,
                time_cap_seconds=max_seconds, complete=len(results)==replicates,
                per_replicate_common_cell_coverage=coverage, delta_intervals=intervals,
                interpretation='Conditional finite-panel cluster bootstrap; no process-variance identification from one screen block and no independent64-context claim.')

def load_native_rows(root, seed, mid, native_loader, catalogue, compose):
    groups, provenance = native_loader.load_native(root, seed, mid, catalogue, compose)
    p = native_loader.paths_for(root, seed, mid)
    done = read(p['result']/'DRIVER_DONE.json')
    physical = Path(provenance['actual_physical_root'])
    rows, descriptors = [], {}
    def local(value):
        target = Path(root)/Path(value).relative_to(physical)
        native_loader.no_redirect(root, target)
        require(p['result'] in target.parents, 'Native evidence escaped fixed TRAIN phase')
        return target
    for source in done['merged']['sources']:
        cp = local(source['commit_path'])
        commit = read(cp)
        scenarios = read(cp.parents[1]/'lane_scenarios.json')
        lanes = {int(x['lane']): x for x in scenarios}
        require(set(lanes) == set(range(16)), 'Native scene panel is incomplete')
        for e in commit['episodes']:
            lane = int(e['episode_id'].split(':')[1])
            scenario = lanes[lane]
            desc = (scenario['build_config_name'], scenario['init_config_name'])
            require(lane not in descriptors or descriptors[lane] == desc,
                    'Native candidates do not share the declared scene panel')
            descriptors[lane] = desc
            rows.append(dict(cid=source['cid'], sample_id=source['cid']+'/'+e['episode_id'],
                lane=lane, repeat=source['original_repeat'], success=int(e['success']),
                total_t=float(e['duration_steps']), total_c=float(e['contact_cost']),
                block=dict(build=desc[0], init=desc[1])))
    require(len(rows)==256 and {len(x) for x in groups.values()}=={64}, 'Native64 completeness differs')
    require(len({r['sample_id'] for r in rows})==256, 'Duplicate native episode')
    return split_native(rows), provenance, descriptors

def supplemental64(root, seed, native_loader, quick, compose, records, point_rows, queries):
    groups, membership, state, provenance = native_loader.optional_refinement(root, seed, compose)
    if groups is None:
        return dict(status=state, scores=None, predictions_refitted=False, independent_confirmation=False)
    pair_by_cid = {r['cid']: tuple(r['pair']) for r in records}
    ix = indexed(point_rows)
    rows = []
    for cid in sorted(membership):
        held = [r for r in records if r['cid']==cid]
        extras = [dict(success=int(e.success), total_t=e.duration, total_c=e.contact) for e in groups[cid]]
        require(len(held)==16 and len(extras)==48, 'Selected64 target incomplete')
        pair = pair_by_cid[cid]
        for model in MODELS:
            pred = ix[(pair, model)]['prediction']
            rows.append(dict(combination_id=cid, heldout_pair=list(pair), model=model,
                screen_n=16, refinement_n=48, total_n=64,
                scores=quick.score_prediction(pred, held+extras, queries)))
    return dict(status='SELECTED_SHARED_CANDIDATES64_ONLY', candidates=len(membership),
        rows=rows, predictions_refitted=False, independent_confirmation=False,
        target_selection='Adaptive shortlist selected from this same screen; no full16x64 bank or independent confirmation',
        provenance=provenance)

def support_report(rows):
    return [dict(fold=r['fold'], pair=r['heldout_pair'], model=r['prediction']['model'],
                 status=r['prediction']['status'], support=r['prediction'].get('support'))
            for r in rows if r['prediction']['model'] != MODELS[0]]

def analyze(root, seed, cfg):
    quick = dependency(root, 'quick'); loader = dependency(root, 'native'); compose = dependency(root, 'compose')
    records, provenance = quick.load_calibration(root, seed)
    catalogue_path = Path(root)/f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json'
    catalogue = read(catalogue_path)
    ids, _ = quick._ordered_catalogue(catalogue)
    native, native_provenance, panels = {}, {}, {}
    for mid in ('open', 'pick'):
        native[mid], native_provenance[mid], panels[mid] = load_native_rows(root, seed, mid, loader, catalogue, compose)
    chain_panel = {}
    for r in records:
        descriptor = (r['block']['build'], r['block']['init'])
        require(r['lane'] not in chain_panel or chain_panel[r['lane']]==descriptor, 'Chain panel differs across candidates')
        chain_panel[r['lane']] = descriptor
    rows, queries = evaluate(quick, records, native, ids)
    common = common_cells(rows, queries)
    scores = summarize(rows, queries)
    noise = noise_reference(records, queries, common)
    nr = {r['query_id']: r for r in noise}
    for row in scores:
        row['mae_minus_plugin_reference_not_lower_bound'] = (row['mae']-nr[row['query_id']]['mean_plugin_mae']) if row['mae'] is not None else None
    boot = bootstrap(quick, records, native, ids, queries, common,
                     cfg['bootstrap_replicates'], cfg['bootstrap_seed']+seed, cfg['bootstrap_max_seconds_per_seed'])
    by_score = {(r['query_id'],r['model']):r for r in scores}
    for row in boot['delta_intervals']:
        field = row['metric'].removeprefix('delta_')
        left = by_score[(row['query_id'],row['left'])][field]
        right = by_score[(row['query_id'],row['right'])][field]
        row['observed_delta'] = left-right if left is not None and right is not None else None
    more = supplemental64(root, seed, loader, quick, compose, records, rows, queries)
    return dict(protocol=cfg['protocol'], seed=seed, created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        status='COMPLETE_DESCRIPTIVE_OFFLINE_ANALYSIS' if boot['complete'] else 'PARTIAL_BOOTSTRAP_TIME_CAP',
        queries=queries, models=list(MODELS), candidate_ids=ids, common_cells={k:[list(p) for p in v] for k,v in common.items()},
        scores=scores, plugin_reference=noise, predictions=rows, support_distance_diagnostics=support_report(rows),
        bootstrap=boot, selected64_supplement=more,
        scenario_identity=dict(chain_lane_build_init=chain_panel, native_lane_build_init=panels,
            declared_scene_descriptor_matches={m:chain_panel==panels[m] for m in ('open','pick')},
            actual_physical_initial_states_paired_across_banks=False,
            bootstrap='Three independent bank scenario draws: chain/nativeOpen/nativePick; withinbank all candidates paired. Native repeat blocks resampled jointly withinbank; screen repeats=1 cannot identify process variance.'),
        screen_provenance=provenance, native_provenance=native_provenance,
        actual_costs=dict(shared_screen_paid=provenance['actual_paid_confirmed'],
            native_open_paid=native_provenance['open']['actual_paid_confirmed'], native_pick_paid=native_provenance['pick']['actual_paid_confirmed'],
            new_environment_steps=0, new_updates=0, new_inference=0,
            note='Shared measured banks all paid once; fit12 is an information restriction, not12 physical measurements. Native banks also have acquisition cost.'),
        source_pins={k:dict(path=str(Path(root)/p),sha256=s) for k,(p,s) in PINS.items()},
        plan_sha256=sha(PLAN), analysis_sha256=sha(__file__), VAL_read=False,
        limitations=cfg['interpretation_limits'])

def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('x', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def render(directory, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    focus=('success','D100_C5000','D100_C20000','D200_C5000')
    score={(x['query_id'],x['model']):x for x in result['scores']}
    noise={x['query_id']:x for x in result['plugin_reference']}
    fig,axes=plt.subplots(1,4,figsize=(15,3.6),sharey=False)
    for ax,q in zip(axes,focus):
        values=[score[(q,m)]['mae'] for m in MODELS]
        ax.plot(range(4),[np.nan if v is None else v for v in values],marker='o')
        ref=noise[q]['mean_plugin_mae']
        if ref is not None:
            ax.axhline(ref,color='gray',linestyle='--',label='Plug-in reference (not a bound)')
        ax.set_xticks(range(4),['M0','M1','M2','M3']);ax.set_title(q);ax.set_ylabel('Common-cell probability MAE');ax.grid(alpha=.2)
    axes[-1].legend(fontsize=6)
    fig.suptitle(f'Seed{result["seed"]}: descriptive TRAIN screen16; plug-in reference can degenerate')
    fig.tight_layout();fig.savefig(directory/'B1.png',dpi=180);fig.savefig(directory/'B1.pdf');plt.close(fig)

def report(directory, result):
    lines=['# WP1：原生独立与链内组合预测（TRAIN离线诊断）','',
      '四模型使用相同十个诊断目标；M1–M3复用原四折预测器，M0卷积原生Open/Pick联合样本，失败质量保留。模型差异不是因果误差分解。','',
      '| 目标 | 模型 | 共同覆盖/16 | MAE | Brier |','|---|---|---:|---:|---:|']
    for row in result['scores']:
        if row['query_id'] in ('success','D100_C5000','D100_C20000','D200_C5000'):
            fmt=lambda x:'缺失' if x is None else f'{x:.4f}'
            lines.append(f'| {row["query_id"]} | {LABELS[MODELS.index(row["model"])]} | {row["fixed_common_cells"]} | {fmt(row["mae"])} | {fmt(row["brier"])} |')
    lines+=['','二项参照是把本批q̂代入Bin(n,q̂)得到的抽样扰动；不是不可突破下限，q̂=0或1会退化成零。MAE减去参照仅是描述差值，不是模型不可约误差。',
      '',f'自助重拟合完成{result["bootstrap"]["completed"]}/{result["bootstrap"]["requested"]}次。同一chain场景抽样用于所有模型及留出目标；native两个银行独立分层抽样。native每银行16场景×4进程重复，screen每组合仅一个进程块。因此95%百分位区间是有限面板条件下的探索性区间，不能识别screen进程间变异或当作64个独立初态。',
      '', '距离超支持质量原样记录，不因为离群就删除或重归一化。共同覆盖不足保留缺失，不补零。',
      '', '64回合补充表只对已选共享候选重新评分原screen折的固定预测，不重新拟合，不是独立确认，也不代表16组合各64回合。',
      '', '真实采样成本见RESULTS.json：全部16组合、失败、补齐和native银行均已付费；这项离线计算不建立采样节省。没有读取VAL、运行策略或改变路线。']
    (directory/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--seed',type=int,choices=(7000,7001),required=True);p.add_argument('--analyze',action='store_true')
    args=p.parse_args();root=args.root.resolve();cfg=verified_plan()
    quick=dependency(root,'quick');loader=dependency(root,'native')
    status=[quick.input_status(root,args.seed),loader.inspect(root,args.seed)]
    if any(x['missing'] for x in status):
        print(json.dumps(dict(status='WAIT_COMPLETE_FIXED_TRAIN_BANKS',inputs=status)));return 75
    if not args.analyze:
        print(json.dumps(dict(status='INPUTS_PRESENT_NOT_ANALYZED',inputs=status)));return 0
    output=root/f'outputs/wp1_prediction_hierarchy_20261207_v1/seed{args.seed}'
    require(output.resolve()==output and not output.exists(),'Exclusive NEW output required; existing result is never overwritten')
    result=analyze(root,args.seed,cfg);output.mkdir(parents=True,exist_ok=False)
    write(output/'RESULTS.json',result);csv_write(output/'B1_SCORES.csv',result['scores'])
    csv_write(output/'DELTA_INTERVALS.csv',[dict(r,percentile95=json.dumps(r['percentile95'])) for r in result['bootstrap']['delta_intervals']])
    supplemental=[]
    for row in result['selected64_supplement'].get('rows',[]):
        for score in row['scores']:
            supplemental.append(dict(combination_id=row['combination_id'],model=row['model'],
                target_source='adaptive_selected_TRAIN64_not_independent_confirmation',
                predictions_refitted=False,**score))
    csv_write(output/'SELECTED64_SCORES.csv',supplemental)
    render(output,result);report(output,result)
    write(output/'MANIFEST.json',dict(analysis_sha256=sha(__file__),plan_sha256=sha(PLAN),
        files={f.name:sha(f) for f in output.iterdir() if f.is_file()},status=result['status']))
    print(json.dumps(dict(status=result['status'],output=str(output),bootstrap=result['bootstrap']['completed'])));return 0 if result['bootstrap']['complete'] else 2

if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,KeyError,OSError,TypeError) as error:
        print(json.dumps(dict(status='BLOCKED_INVALID_TRAIN_EVIDENCE',error=str(error))));raise SystemExit(2)
