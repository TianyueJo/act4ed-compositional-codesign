#!/usr/bin/env python3
"""Analysis-only supplement for frozen ManiSkill-HAB composition results.

Never imports a simulator, trains, selects a policy, reads remote hosts, or edits
the operational pipeline. Inputs are already-frozen routes and committed local
report files. Unknown observations are never replaced with zero. Run --self-test
for synthetic in-memory checks; run without it only after reviewing these rules.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics

DEFAULT_ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
FIXED_METHODS = ('original', 'all_continue', 'all_fast', 'all_gentle', 'scalarized_fixed')
RULES = {
    'version': 'fair_query_analysis_v1',
    'scope': 'analysis only; no route, reward, candidate, or runtime changes',
    'primary': 'per-query constrained success on exactly 64 actual final episodes',
    'common_query_mean': 'same frozen queries, same declared methods, same complete episode IDs; excludes abstention and unknown observations',
    'common_query_limit': 'conditional on queries all compared methods attempted; does not establish performance over all requests',
    'service_utility': 'optional all-query request utility: observed constrained success rate, or exactly zero for codesign no-feasible-choice abstention only',
    'unknown_rule': 'missing, incomplete, invalid, unverified, and unavailable baselines are not zero and make all-query utility unknown',
    'seed_rule': 'report each study/seed separately; calibrated budgets differ across seeds, and descendants share public parents',
    'compatibility_rule': 'calibration prefix-conditional empirical rates, not standalone skill rates or universal contracts',
    'available_only_means': 'not computed or plotted',
    'inference_limit': 'queries reuse the same episodes and are correlated; query means are descriptive, not independent replicates or significance tests',
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path, provenance):
    path = Path(path)
    raw = path.read_bytes()
    provenance[str(path)] = digest(raw)
    return json.loads(raw)


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def boolean(value):
    if str(value).strip().lower() in ('1', 'true'):
        return True
    if str(value).strip().lower() in ('0', 'false'):
        return False
    raise ValueError(f'Invalid measured success value: {value!r}')


def episodes_from_csv(raw):
    groups, invalid = {}, {}
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode())):
        if row.get('split') != 'test':
            continue
        cid, eid = row.get('combination_id', ''), row.get('episode_id', '')
        try:
            if not cid or not eid or (cid, eid) in seen:
                raise ValueError('Missing or duplicate episode identity')
            seen.add((cid, eid))
            t, c = float(row['duration_steps']), float(row['contact_cost'])
            if min(t, c) < 0 or not all(math.isfinite(x) for x in (t, c)):
                raise ValueError('Invalid measured resource use')
            episode = {'episode_id': eid, 'success': boolean(row['success']),
                       'duration': t, 'contact': c}
            groups.setdefault(cid, []).append(episode)
        except (ValueError, KeyError, TypeError) as error:
            invalid.setdefault(cid, []).append(str(error))
    for cid in invalid:
        groups.pop(cid, None)
    return groups, invalid


def measured_metrics(episodes, query):
    n = len(episodes)
    k = sum(e['success'] and e['duration'] <= query['duration_budget']
            and e['contact'] <= query['contact_budget'] for e in episodes)
    return {'n': n, 'constrained_successes': k,
            'constrained_success_rate': k / n if n else None,
            'success_rate': sum(e['success'] for e in episodes) / n if n else None}


def complete_panel(episodes, expected_n, final_seed_base):
    if len(episodes) != expected_n:
        return False, f'actual_n={len(episodes)}; required_n={expected_n}'
    ids = [e['episode_id'] for e in episodes]
    if len(set(ids)) != expected_n:
        return False, 'duplicate actual episode identity'
    if expected_n != 64:
        return True, None  # Synthetic tests may use a deliberately smaller panel.
    lanes = collections.defaultdict(set)
    try:
        for eid in ids:
            tokens = eid.split(':')
            if len(tokens) != 4:
                raise ValueError('Expected native seed:lane:build:plan episode identity')
            seed, lane = int(tokens[0]), int(tokens[1])
            if lane in lanes[seed]:
                raise ValueError('Repeated lane in one final RNG batch')
            lanes[seed].add(lane)
    except (ValueError, IndexError) as error:
        return False, str(error)
    expected_seeds = {final_seed_base + 1000 * b for b in range(4)}
    if set(lanes) != expected_seeds or any(v != set(range(16)) for v in lanes.values()):
        return False, 'Final episodes do not cover all four declared 16-lane RNG batches'
    return True, None


def observation_rows(selection, report, groups, invalid_groups, expected_n=64,
                     final_seed_base=99000):
    """Classify from frozen choices, never use final outcomes to change a choice."""
    report_rows = {(r['query_id'], r['method']): r for r in (report or {}).get('rows', [])}
    audit = (report or {}).get('actual_stage_accounting_audit')
    accounting_ok = audit is not None and audit.get('mismatches') == 0 and audit.get('missing') == 0
    rows = []
    for q in selection['queries']:
        query = q['query']
        choices = {'codesign': q['selected']['combination_id'] if q['selected'] else None}
        choices.update({name: b.get('combination_id') for name, b in selection.get('baselines', {}).items()})
        for method, cid in choices.items():
            row = dict(query_id=query['query_id'], method=method, combination_id=cid,
                       duration_budget=query['duration_budget'], contact_budget=query['contact_budget'],
                       pmin=query['pmin'], status=None, reason=None, metrics=None,
                       actual_n=0, complete_episode_ids=None, service_value=None)
            if cid is None:
                if method == 'codesign':
                    row.update(status='abstained_no_feasible_calibration_choice', service_value=0.0,
                               reason='Frozen calibration selector returned no feasible implementation')
                else:
                    row.update(status='baseline_unavailable',
                               reason=selection['baselines'][method].get('status', 'No frozen baseline choice'))
                rows.append(row)
                continue
            eps = groups.get(cid, [])
            row['actual_n'] = len(eps)
            if cid in invalid_groups:
                row.update(status='invalid_final_observations', reason=invalid_groups[cid])
            elif not eps:
                row.update(status='missing_final_observations', reason='No actual final episode group')
            else:
                metrics = measured_metrics(eps, query)
                row['metrics'] = metrics
                panel_ok, reason = complete_panel(eps, expected_n, final_seed_base)
                previous = report_rows.get((query['query_id'], method))
                pm = (previous or {}).get('metrics')
                agrees = (previous is not None and previous.get('combination_id') == cid
                          and pm is not None and pm.get('n') == metrics['n']
                          and pm.get('constrained_successes') == metrics['constrained_successes']
                          and pm.get('constrained_success_rate') is not None
                          and math.isclose(float(pm['constrained_success_rate']), metrics['constrained_success_rate'],
                                           abs_tol=1e-12, rel_tol=1e-12))
                if not panel_ok:
                    row.update(status='incomplete_or_wrong_final_panel', reason=reason)
                elif not accounting_ok:
                    row.update(status='unverified_final_accounting', reason='Missing or failed final stage resource audit')
                elif not agrees:
                    row.update(status='unverified_final_report', reason='Frozen-choice report absent or disagrees with raw measured group')
                else:
                    row.update(status='observed_complete', complete_episode_ids=sorted(e['episode_id'] for e in eps),
                               service_value=metrics['constrained_success_rate'])
            rows.append(row)
    return rows


def summarize(rows, fixed_methods):
    query_ids = list(dict.fromkeys(r['query_id'] for r in rows))
    by_key = {(r['query_id'], r['method']): r for r in rows}
    methods_present = set(r['method'] for r in rows)
    # A baseline absent from the candidate library is explicitly unavailable.
    # A configured baseline with missing final observations stays in the group,
    # and therefore prevents an unfair common-query aggregate.
    configured = [m for m in fixed_methods if m in methods_present and
                  any(by_key[(q, m)]['combination_id'] is not None for q in query_ids)]
    unavailable = [m for m in fixed_methods if m not in configured]
    comparisons = []
    comparison_groups = [('all_configured_fixed_methods', ['codesign', *configured])]
    comparison_groups += [(f'codesign_vs_{m}', ['codesign', m]) for m in configured]
    for label, methods in comparison_groups:
        accepted, excluded = [], []
        for q in query_ids:
            cells = [by_key.get((q, m)) for m in methods]
            if not all(c is not None and c['status'] == 'observed_complete' for c in cells):
                excluded.append({'query_id': q, 'reason': {m: (by_key.get((q, m)) or {}).get('status', 'method_absent')
                                                          for m in methods}})
                continue
            if len({tuple(c['complete_episode_ids']) for c in cells}) != 1:
                excluded.append({'query_id': q, 'reason': 'actual episode IDs differ between methods'})
                continue
            accepted.append(q)
        means = {m: statistics.fmean(by_key[(q, m)]['metrics']['constrained_success_rate']
                                     for q in accepted) if accepted else None for m in methods}
        comparisons.append({'comparison': label, 'methods': methods,
                            'common_query_ids': accepted, 'n_common_queries': len(accepted),
                            'n_frozen_queries': len(query_ids), 'means': means,
                            'codesign_minus_fixed': {m: means['codesign'] - means[m] if accepted else None
                                                      for m in methods if m != 'codesign'},
                            'excluded_queries': excluded})
    utility, coverage = [], []
    for method in dict.fromkeys(['codesign', *fixed_methods, *sorted(methods_present)]):
        cells = [by_key.get((q, method)) for q in query_ids]
        counts = collections.Counter(c['status'] if c else 'method_absent' for c in cells)
        known = [c['service_value'] for c in cells if c is not None and c['service_value'] is not None]
        utility.append({'method': method, 'denominator_all_frozen_queries': len(query_ids),
                        'known_query_count': len(known), 'unknown_query_count': len(query_ids) - len(known),
                        'abstention_count': counts['abstained_no_feasible_calibration_choice'],
                        'known_utility_sum': sum(known),
                        'all_query_service_utility': sum(known) / len(query_ids)
                          if query_ids and len(known) == len(query_ids) else None,
                        'zero_assignment': 'only codesign frozen no-feasible-choice abstention'})
        coverage.append({'method': method, 'n_frozen_queries': len(query_ids), 'status_counts': dict(counts)})
    return {'configured_fixed_methods': configured, 'requested_but_unavailable_methods': unavailable,
            'common_query_comparisons': comparisons, 'all_query_service_utility': utility, 'coverage': coverage}


def analyze_study(root, sid, fixed_methods, provenance, expected_n, final_seed_base):
    base = root / 'outputs/evaluation_ev6/main'
    selection_dir = base / 'selection' / sid
    barrier_path = selection_dir / 'SELECTION_BARRIER.json'
    if not barrier_path.exists():
        return {'study_id': sid, 'status': 'pending_frozen_selection'}
    barrier = read_json(barrier_path, provenance)
    path = selection_dir / 'FROZEN_SELECTION.json'
    selection = read_json(path, provenance)
    if provenance[str(path)] != barrier['selection_sha256'] or barrier.get('final_outcomes_used') is not False:
        return {'study_id': sid, 'status': 'invalid_selection_barrier'}
    cat = base / 'catalogues' / f'{sid}.json'
    catalogue = read_json(cat, provenance)
    if provenance[str(cat)] != barrier['catalog_sha256']:
        return {'study_id': sid, 'status': 'invalid_catalogue_barrier'}
    report_dir = base / 'reports' / sid
    report = read_json(report_dir / 'RESULTS.json', provenance) if (report_dir / 'RESULTS.json').exists() else {}
    if report and report.get('selection_sha256') != barrier['selection_sha256']:
        return {'study_id': sid, 'status': 'invalid_report_selection_hash'}
    csv_path = report_dir / 'episodes.csv'
    if csv_path.exists():
        raw = csv_path.read_bytes(); provenance[str(csv_path)] = digest(raw)
        groups, invalid = episodes_from_csv(raw)
    else:
        groups, invalid = {}, {}
    rows = observation_rows(selection, report, groups, invalid, expected_n, final_seed_base)
    summary = summarize(rows, fixed_methods)
    routes = [{'query_id': q['query']['query_id'], **q['query'],
               'combination_id': q['selected']['combination_id'] if q['selected'] else None}
              for q in selection['queries']]
    combos = {c['combination_id']: c['choices'] for c in catalogue['combinations']}
    for route in routes:
        route['choices'] = combos.get(route['combination_id'])
    diagnostic_path = report_dir / 'CALIBRATION_DIAGNOSTICS.json'
    diagnostic = read_json(diagnostic_path, provenance) if diagnostic_path.exists() else {}
    return {'study_id': sid, 'family': barrier['family'], 'seed': barrier['seed'],
            'status': 'analysis_available' if report else 'pending_final_report',
            'query_catalog': selection.get('query_catalog'), 'rows': rows, 'summary': summary,
            'frozen_routes': routes, 'invalid_final_groups': invalid,
            'calibration_compatibility': diagnostic.get('compatibility_table', []),
            'single_module_chain_impacts': diagnostic.get('single_module_chain_impacts', []),
            'limits': RULES}


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def plot_queries(destination, studies, fixed_methods):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return {'status': 'unavailable', 'reason': 'matplotlib not installed'}
    written = []
    for study in studies:
        rows = study.get('rows', [])
        if not any(r['status'] == 'observed_complete' for r in rows):
            continue
        qs = list(dict.fromkeys(r['query_id'] for r in rows))
        methods = ['codesign', *fixed_methods]
        lookup = {(r['query_id'], r['method']): r for r in rows}
        values = [[lookup[(q, m)]['metrics']['constrained_success_rate']
                   if (q, m) in lookup and lookup[(q, m)]['status'] == 'observed_complete'
                   else float('nan') for q in qs] for m in methods]
        fig, ax = plt.subplots(figsize=(max(10, len(qs) * 1.1), max(4.5, len(methods) * .7)))
        cmap = plt.get_cmap('Blues').copy(); cmap.set_bad('#e5e7eb')
        img = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect='auto')
        for y, method in enumerate(methods):
            for x, q in enumerate(qs):
                r = lookup.get((q, method), {})
                status = r.get('status')
                if status == 'observed_complete':
                    text = f"{r['metrics']['constrained_successes']}/{r['metrics']['n']}"
                    color = 'white' if values[y][x] > .65 else '#111827'
                else:
                    text = 'A' if status == 'abstained_no_feasible_calibration_choice' else (
                           'U' if status == 'baseline_unavailable' or not r else '—')
                    color = '#111827'
                ax.text(x, y, text, ha='center', va='center', color=color, fontsize=9)
        ax.set_xticks(range(len(qs)), qs); ax.set_yticks(range(len(methods)), methods)
        ax.set_title(study['study_id'] + ' | frozen queries; measured 64-episode outcomes')
        ax.set_xlabel('A: no feasible calibration choice; U: unavailable baseline; —: unknown/incomplete/invalid')
        fig.colorbar(img, ax=ax, label='Measured constrained success rate')
        fig.tight_layout(); path = destination / (study['study_id'] + '_per_query.png')
        fig.savefig(path, dpi=160); plt.close(fig); written.append(str(path))
    return {'status': 'written' if written else 'no_complete_actual_results_to_plot', 'files': written}


def require_protocol(root):
    import importlib.util
    path=Path(root)/'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
    spec=importlib.util.spec_from_file_location('report_adopted_ev6_main',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    obj.require_adoption(root)
    return obj


def make_analysis(root, output, fixed_methods=FIXED_METHODS, expected_n=64, plots=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    require_protocol(root)
    allowed = root / 'outputs/evaluation_ev6/main/analysis'
    if output != allowed and allowed not in output.parents:
        raise ValueError('Analysis outputs must remain under owned outputs/evaluation_ev6/main/analysis/')
    provenance = {}
    plan = read_json(root / 'outputs/evaluation_ev6/main/PIPELINE_PLAN.json', provenance)
    selection_root = root / 'outputs/evaluation_ev6/main/selection'
    studies = [analyze_study(root, sid, fixed_methods, provenance, expected_n,
                            int(plan['final_seed_base']))
               for sid in (f'{f}_s{s}' for f in ('local', 'full') for s in (7000, 7001, 7002))]
    if not any(s.get('rows') for s in studies):
        raise RuntimeError('No frozen selections exist; no experimental analysis outputs written')
    data = {'initialization_comparison_mode':'randomized_blocked_distribution',
            'cross_process_trajectory_pairing':False,
            'matched_episode_identifier_semantics':'Matched declared scene/repeat blocks; not exact physical trajectories',
            'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'script_sha256': digest(Path(__file__).read_bytes()), 'rules': RULES,
            'fixed_methods_requested': list(fixed_methods), 'expected_actual_final_episodes': expected_n,
            'physical_transitions_added': 0, 'selection_or_runtime_modified': False,
            'source_sha256': provenance, 'studies': studies}
    output.mkdir(parents=True, exist_ok=True)
    flat = lambda field: [dict(study_id=s['study_id'], **r) for s in studies for r in s.get(field, [])]
    per_query = []
    for row in flat('rows'):
        row.pop('complete_episode_ids', None)
        per_query.append(row)
    write_csv(output / 'per_query.csv', per_query)
    write_csv(output / 'frozen_routes.csv', flat('frozen_routes'))
    write_csv(output / 'calibration_compatibility.csv', flat('calibration_compatibility'))
    write_csv(output / 'single_module_chain_impacts.csv', flat('single_module_chain_impacts'))
    for field in ('common_query_comparisons', 'all_query_service_utility', 'coverage'):
        write_csv(output / (field + '.csv'), [dict(study_id=s['study_id'], **r) for s in studies
                                             for r in s.get('summary', {}).get(field, [])])
    data['plots'] = plot_queries(output, studies, fixed_methods) if plots else {'status': 'not_requested'}
    atomic(output / 'ANALYSIS.json', data)
    lines = ['# 公平查询对比：独立分析补充', '',
             '冻结运行时的 available-query 均值图不能用于方法优劣比较；它会忽略 co-design 未选择方案的查询。',
             '本补充不改变任何训练、候选策略或查询选择。',
             '统计单位按声明的场景/重复区组匹配；跨进程完整状态差异保留为诊断，不声称逐轨迹配对。','',
             '每个查询分别报告完整 64 次真实最终评估；A 表示校准后没有可行方案，U 表示基线不可用，— 表示结果未知、无效或未完成。',
             '共同查询均值要求所有比较方法完成同一批 64 个任务，只能解释这些共同尝试的查询。',
             '服务效用采用全部冻结查询作为分母，仅把 co-design 明确的无可行方案弃权记为 0；未知数据不填 0，存在未知项时不报告该均值。',
             '不同 seed 的资源查询由各自校准产生，不直接合并成一个跨 seed 的总体均值。', '',
             '|实验|共同查询数/全部查询|Co-design|固定方法|', '|---|---:|---:|---|']
    for s in studies:
        common = next(iter(s.get('summary', {}).get('common_query_comparisons', [])), None)
        if common is None:
            lines.append(f"|{s['study_id']}|—|—|{s['status']}|"); continue
        fmt = lambda value: f'{value:.1%}' if value is not None else '未知/无共同查询'
        other = '; '.join(f'{k}: {fmt(v)}' for k, v in common['means'].items() if k != 'codesign')
        lines.append(f"|{s['study_id']}|{common['n_common_queries']}/{common['n_frozen_queries']}|{fmt(common['means']['codesign'])}|{other}|")
    lines += ['', '全部逐查询结果、弃权与未知数量、全部查询服务效用及校准连接诊断见同目录 CSV/JSON。',
              '这些是完整链条的经验结果，不是独立技能成功率、形式化接口证明或新的选择反馈。']
    (output / 'README_ZH.md').write_text('\n'.join(lines) + '\n')
    return data


def self_test():
    query = lambda q: {'query_id': q, 'duration_budget': 10, 'contact_budget': 10, 'pmin': .5}
    selection = {'queries': [{'query': query('q0'), 'selected': None},
                             {'query': query('q1'), 'selected': {'combination_id': 'c'}}],
                 'baselines': {'original': {'combination_id': 'b', 'status': 'selected'},
                               'fastest_local': {'combination_id': None, 'status': 'unavailable'}}}
    episodes = lambda k: [{'episode_id': str(i), 'success': i < k, 'duration': 1, 'contact': 1} for i in range(4)]
    groups = {'c': episodes(4), 'b': episodes(3)}
    report = {'rows': [], 'actual_stage_accounting_audit': {'mismatches': 0, 'missing': 0}}
    for q in ('q0', 'q1'):
        report['rows'].append({'query_id': q, 'method': 'original', 'combination_id': 'b',
                               'metrics': measured_metrics(groups['b'], query(q))})
    report['rows'].append({'query_id': 'q1', 'method': 'codesign', 'combination_id': 'c',
                           'metrics': measured_metrics(groups['c'], query('q1'))})
    rows = observation_rows(selection, report, groups, {}, expected_n=4)
    result = summarize(rows, ('original',))
    common = result['common_query_comparisons'][0]
    assert common['common_query_ids'] == ['q1'] and common['means'] == {'codesign': 1., 'original': .75}
    utility = {r['method']: r for r in result['all_query_service_utility']}
    assert utility['codesign']['all_query_service_utility'] == .5  # Two requests; one abstention.
    assert utility['original']['all_query_service_utility'] == .75
    assert utility['fastest_local']['all_query_service_utility'] is None
    missing = observation_rows(selection, report, {'b': groups['b']}, {}, expected_n=4)
    missing_u = summarize(missing, ('original',))['all_query_service_utility'][0]
    assert missing_u['all_query_service_utility'] is None and missing_u['unknown_query_count'] == 1
    partial = observation_rows(selection, report, {'c': groups['c'][:3], 'b': groups['b']}, {}, expected_n=4)
    assert summarize(partial, ('original',))['common_query_comparisons'][0]['n_common_queries'] == 0
    missing_fixed = observation_rows(selection, report, {'c': groups['c']}, {}, expected_n=4)
    missing_fixed_summary = summarize(missing_fixed, ('original',))
    assert missing_fixed_summary['configured_fixed_methods'] == ['original']
    assert missing_fixed_summary['common_query_comparisons'][0]['n_common_queries'] == 0
    wrong_ids = {'c': [dict(e, episode_id='x' + e['episode_id']) for e in groups['c']], 'b': groups['b']}
    mismatch = observation_rows(selection, report, wrong_ids, {}, expected_n=4)
    assert summarize(mismatch, ('original',))['common_query_comparisons'][0]['n_common_queries'] == 0
    bad_audit = dict(report, actual_stage_accounting_audit={'mismatches': 1, 'missing': 0})
    assert all(r['status'] != 'observed_complete' for r in observation_rows(selection, bad_audit, groups, {}, 4))
    raw = b'split,combination_id,episode_id,success,duration_steps,contact_cost\ntest,c,0,1,1,2\ntest,c,1,0,nan,2\n'
    parsed, invalid = episodes_from_csv(raw)
    assert not parsed and 'c' in invalid
    real = [{'episode_id': f'{99000 + 1000 * b}:{i}:0:0'} for b in range(4) for i in range(16)]
    assert complete_panel(real, 64, 99000)[0]
    assert not complete_panel([dict(e, episode_id=e['episode_id'].replace('100000:', '99000:')) for e in real], 64, 99000)[0]
    return {'status': 'PASS', 'synthetic_only': True, 'physical_transitions': 0,
            'checks': ['abstention distinct from missing', 'common-query equal denominator',
                       'all-query utility counts only explicit abstention as zero',
                       'unavailable baseline never zero', 'partial panels excluded',
                       'configured missing baseline cannot be dropped from comparison',
                       'paired episode identities required', 'resource audit required',
                       'invalid failure rows exclude whole group', 'four complete final RNG batches']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--output', type=Path)
    p.add_argument('--fixed-methods', nargs='+', default=list(FIXED_METHODS))
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return
    output = args.output or args.root / 'outputs/evaluation_ev6/main/analysis/fair_query_v1'
    result = make_analysis(args.root, output, tuple(args.fixed_methods), plots=not args.no_plots)
    print(json.dumps({'output': str(output), 'study_statuses': {s['study_id']: s['status'] for s in result['studies']},
                      'physical_transitions_added': 0}, indent=2))


if __name__ == '__main__':
    main()
