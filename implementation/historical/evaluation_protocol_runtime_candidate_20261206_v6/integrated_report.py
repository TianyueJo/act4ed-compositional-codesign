#!/usr/bin/env python3
"""File-only Chinese research report; never runs environments or controls jobs.

Reads existing canonical status snapshots and frozen outcome reports. Writes only
INTEGRATED_RESEARCH_REPORT_ZH.md and INTEGRATED_RESEARCH_REPORT.json. Incomplete
observations, selector abstention, unavailable candidates, and measured failures
remain distinct. This renderer cannot mark an agent goal complete.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
TERMINAL_PHASES = {'COMPLETE', 'REPORTED_PARTIAL', 'STOPPED_PARTIAL'}
FIXED = ('original', 'all_continue', 'all_fast', 'all_gentle', 'scalarized_fixed')
OBJECTIVES = (
    '弄清已有策略如何连接', '选择合适的研究任务', '明确 co-design 的功能、资源与接口',
    '检验奖励微调能否产生不同策略及资源取舍', '检验微调策略能否真实连接',
    '检验组合策略能否适应不同任务资源要求',
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


COMPARISON_MODE='randomized_blocked_distribution'
INITIALIZATION_HARD_CHECKS={'scenario_seed_library','actual_build_task_spawn','full_snapshot_finite',
    'native_counters_finite_and_source_legal','no_native_goal_outcome_filter'}

class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.hashes, self.missing, self.errors = {}, [], []
        self._binary_cache={}

    def read(self, relative, text=False):
        path = self.root / relative
        if not path.is_file():
            self.missing.append(str(relative)); return '' if text else {}
        try:
            raw = path.read_bytes(); self.hashes[str(path)] = digest(raw)
            return raw.decode() if text else json.loads(raw)
        except (OSError, ValueError, UnicodeError) as error:
            self.errors.append({'path': str(relative), 'error': repr(error)})
            return '' if text else {}

    def hash(self, relative):
        """Hash arbitrary checkpoint/state bytes without decoding or unpickling."""
        path=self.root/relative
        if not path.is_file():
            self.missing.append(str(relative));return None
        try:
            before=path.stat()
            signature=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
            cached=self._binary_cache.get(str(path))
            if cached and cached[0]==signature:return cached[1]
            value=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
            after=path.stat()
            if signature!=(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns):
                raise OSError('Evidence changed during streaming hash')
            self.hashes[str(path)]=value.hexdigest()
            self._binary_cache[str(path)]=(signature,value.hexdigest())
            return self.hashes[str(path)]
        except OSError as error:
            self.errors.append({'path':str(relative),'error':repr(error)});return None


def snapshot_age(stamp, current=None):
    try:
        now = current or dt.datetime.now(dt.timezone.utc)
        parsed = dt.datetime.fromisoformat(stamp)
        if parsed.tzinfo is None:
            return None
        return max(0.0, (now - parsed).total_seconds())
    except (TypeError, ValueError):
        return None


def cost_summary(status, max_age=900):
    age = snapshot_age(status.get('generated_utc'))
    valid = (status.get('fresh_complete_inventory') is True and age is not None
             and age <= max_age and not status.get('provenance_conflicts'))
    observed = status.get('totals', {})
    return {
        'snapshot_utc': status.get('generated_utc'), 'snapshot_age_seconds': age,
        'fresh_for_this_report': valid, 'freshness_limit_seconds': max_age,
        'confirmed_total': observed.get('confirmed') if valid else None,
        'reserved_total': observed.get('reserved') if valid else None,
        'last_observed_totals': observed,
        'last_observed_meaning': 'canonical snapshot, not a new inventory; stale/unavailable totals are not current exact totals',
        'categories': observed.get('categories', {}),
        'engineering_already_included_in_total': True,
        'invalid_label_interactions_still_paid': observed.get('invalid_label_runs_confirmed_still_paid'),
        'provenance_conflicts': status.get('provenance_conflicts', []),
        'remote_error': status.get('remote_error'),
    }


def fair_current(analysis, root, expected_studies):
    reasons = []
    if not analysis:
        return {'current': False, 'complete_expected_studies': False,
                'reasons': ['公平查询分析尚未生成']}
    if analysis.get('rules', {}).get('version') != 'fair_query_analysis_v1':
        reasons.append('公平分析规则版本不匹配')
    source_hashes = analysis.get('source_sha256', {})
    if not source_hashes:
        reasons.append('公平分析缺少输入哈希')
    for name, expected in source_hashes.items():
        path = Path(name)
        if root != path.resolve() and root not in path.resolve().parents:
            reasons.append(f'分析输入不在本研究目录：{name}'); continue
        try:
            if digest(path.read_bytes()) != expected:
                reasons.append(f'公平分析输入已经改变：{name}')
        except OSError:
            reasons.append(f'公平分析输入不可读：{name}')
    studies = {s.get('study_id'): s for s in analysis.get('studies', [])}
    available, pending = [], []
    for sid in expected_studies:
        if studies.get(sid, {}).get('status') != 'analysis_available':
            pending.append(sid)
            if (root / f'outputs/evaluation_ev6/main/reports/{sid}/RESULTS.json').is_file():
                reasons.append(f'{sid} 已有正式结果，但公平分析尚未更新')
        else:
            available.append(sid)
    script = root / 'work/evaluation_protocol_runtime_candidate_20261206_v6/fair_analysis.py'
    if script.is_file() and analysis.get('script_sha256') != digest(script.read_bytes()):
        reasons.append('公平分析脚本版本已改变，需重新生成分析')
    return {'current': not reasons, 'complete_expected_studies': not pending,
            'available_study_ids': available, 'pending_study_ids': pending,
            'generated_utc': analysis.get('generated_utc'), 'reasons': reasons}


def assessment_gate(main_state, main_report, aux_state, aux_report, fair):
    """No scientific endpoint is assessed merely because a script is ready."""
    checks = {
        'main_terminal_state': main_state.get('phase') in TERMINAL_PHASES,
        'main_actual_terminal_report': bool(main_report) and bool(main_report.get('results')),
        'aux_terminal_state': aux_state.get('phase') in TERMINAL_PHASES,
        'aux_actual_terminal_report': bool(aux_report) and bool(aux_report.get('rows')),
        'fair_analysis_current': (fair.get('current') is True and
                                  fair.get('complete_expected_studies', True) is True),
    }
    ready = all(checks.values())
    measured_complete = (ready and main_report.get('completion') == 'complete_measured_final_panels'
                         and aux_report.get('completion') == 'complete_available_candidate_panels')
    return {'terminal_evidence_ready': ready, 'complete_measured_available_panels': measured_complete,
            'checks': checks, 'missing_requirements': [k for k, v in checks.items() if not v],
            'policy': 'objectives4–6 remain pending or partial until actual main+aux terminal outputs and current fair analysis exist; neither ready scripts nor running jobs satisfy this gate'}


def native_rows(aux):
    audits = {x.get('task_id'): x.get('accounting', {}) for x in aux.get('stage_accounting_audits', [])}
    rows = []
    for item in aux.get('rows', []):
        row = dict(item)
        aid = f"ev6_aux_standalone_{row['module_id']}_s{row['seed']}"
        audit = audits.get(aid)
        row['accounting_valid'] = (audit is not None and audit.get('missing') == 0 and audit.get('mismatches') == 0)
        row['complete_actual64'] = (row.get('status') == 'observed' and (row.get('metrics') or {}).get('n') == 64
                                    and row['accounting_valid'])
        change = row.get('paired_vs_original', {}).get('native_completion_rate_change')
        row['descriptive_negative_completion_change'] = (change is not None and change < 0)
        rows.append(row)
    return rows


def query_rows_from_analysis(analysis, current):
    rows, common, utilities, coverage = [], [], [], []
    if not current:
        return rows, common, utilities, coverage
    for study in analysis.get('studies', []):
        sid = study['study_id']
        for r in study.get('rows', []):
            rows.append(dict(study_id=sid, **{k: v for k, v in r.items() if k != 'complete_episode_ids'}))
        summary = study.get('summary', {})
        for field, destination in [('common_query_comparisons', common),
                                   ('all_query_service_utility', utilities), ('coverage', coverage)]:
            destination.extend(dict(study_id=sid, **r) for r in summary.get(field, []))
    return rows, common, utilities, coverage


def require_protocol(root):
    import importlib.util
    path=Path(root)/'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
    spec=importlib.util.spec_from_file_location('report_adopted_ev6_main',path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj)
    obj.require_adoption(root)
    return obj


def fresh_receipt_integrity(root, inputs, plan, physical_spec, done, costs, raw):
    """Read only the actual fresh-case completion chain; no simulator or inference."""
    reasons=[];case_rows=[];paid={}
    def need(ok,message):
        if not ok:raise ValueError(message)
    def local_relative(value):
        relative=Path(value).relative_to(Path(plan['root']))
        path=(root/relative).resolve()
        need(root.resolve() in path.parents,'Fresh receipt path escapes its physical study')
        return str(relative)
    def evidence(path,expected):
        relative=local_relative(path);value=inputs.read(relative)
        need(inputs.hashes.get(str(root/relative))==expected,'Fresh evidence hash differs: '+relative)
        return value
    def binary_evidence(path,expected):
        relative=local_relative(path)
        need(inputs.hash(relative)==expected,'Fresh binary state/source hash differs: '+relative)
    try:
        expected=[(c['combination_id'],r) for c in physical_spec['combinations']
                  for r in range(physical_spec['repeats'])]
        need(plan.get('comparison_mode')==COMPARISON_MODE
             and physical_spec.get('initialization_comparison_mode')==COMPARISON_MODE,
             'Old/undeclared initialization comparison mode')
        planned=plan['cases'];merged=done['merged'];sources=merged['sources']
        need(plan.get('execution_order_uses_outcomes') is False
             and plan.get('execution_order_seed')==physical_spec['seed']
             and plan.get('execution_order_rule')=='sha256-seeded-candidate-permutation-with-repeat-block-Latin-rotation-v1',
             'Prospective repeat-block execution rule is not frozen')
        keys=[c['key'] for c in planned];execution=plan.get('execution_case_keys')
        need(isinstance(execution,list) and len(execution)==len(keys)==len(set(execution))
             and set(execution)==set(keys),'Frozen randomized execution permutation differs')
        by_key={c['key']:c for c in planned}
        executed_repeats=[by_key[k]['original_repeat'] for k in execution]
        need(executed_repeats==sorted(executed_repeats),'Execution does not preserve repeat blocks')
        references={str(r):next(k for k in execution if by_key[k]['original_repeat']==r)
                    for r in range(physical_spec['repeats'])}
        need(plan.get('reference_case_by_repeat')==references,'Frozen first-case reference by repeat differs')
        need([(c['cid'],c['original_repeat']) for c in planned]==expected,'Original case order/repeats differ')
        need(done.get('all_planned_cases')==len(expected)==merged.get('cases')==len(sources),
             'Incomplete fresh case catalogue')
        need(merged.get('episodes')==16*len(expected),'Incomplete original sixteen-lane panels')
        need([(s['cid'],s['original_repeat']) for s in sources]==expected,'Merged case identities differ')
        for case,source in zip(planned,sources):
            cid,repeat=case['cid'],case['original_repeat']
            key=hashlib.sha256((cid+':'+str(repeat)).encode()).hexdigest()[:20]
            need(case['key']==source['case_key']==key,'Fresh case key differs')
            commit=evidence(source['commit_path'],source['commit_sha256'])
            token=hashlib.sha256((cid+':'+str(repeat)).encode()).hexdigest()[:24]+'.json'
            need(Path(source['commit_path']).name==token,'Original atomic commit identity differs')
            evidence(str(Path(plan['output_dir'])/'episode_commits'/token),source['commit_sha256'])
            attempt=Path(source['commit_path']).parents[2]
            success_rel=local_relative(attempt/'SUCCESS.json');success=inputs.read(success_rel)
            need(success.get('status')=='completed' and success.get('case_key')==key
                 and success.get('cid')==cid and success.get('original_repeat')==repeat
                 and success.get('parent_spec_sha256')==plan['spec_sha256'], 'Fresh SUCCESS lineage differs')
            for stem in ('commit','costs','raw','hooks','lane_scenarios'):
                evidence(success[stem+'_path'],success[stem+'_sha256'])
            need(success['commit_path']==source['commit_path'] and success['commit_sha256']==source['commit_sha256'],
                 'Merged commit differs from actual child SUCCESS')
            child_spec=evidence(str(attempt/'spec.json'),success['child_spec_sha256'])
            need(child_spec.get('num_envs')==16 and child_spec.get('repeats')==1
                 and child_spec.get('seed')==physical_spec['seed']
                 and child_spec.get('initialization_comparison_mode')==COMPARISON_MODE
                 and child_spec.get('fresh_process_case',{}).get('original_repeat')==repeat
                 and child_spec.get('combinations')==[physical_spec['combinations'][case['combination_index']]]
                 and child_spec.get('policies')==physical_spec['policies']
                 and list(child_spec.get('policies',{}))==list(physical_spec['policies']), 'Child physical spec differs')
            hooks=inputs.read(local_relative(success['hooks_path']))
            need(hooks.get('case_key')==key and set(hooks.get('phases',{}))=={'before_policy_load','after_policy_load'},
                 'Both actual policy-load physics hooks are required')
            for phase,row in hooks['phases'].items():
                check=('native_initialization_validity_with_cross_process_diagnostic' if phase=='before_policy_load'
                       else 'within_child_policy_load_side_effect_invariance')
                need(row.get('phase')==phase and row.get('check')==check
                     and row.get('comparison_mode')==COMPARISON_MODE
                     and row.get('original_repeat')==repeat and row.get('effective_seed')==physical_spec['seed']+repeat
                     and row.get('original_tolerance')=={'rtol':1e-5,'atol':5e-5}, 'Physical hook identity/mode differs')
                if phase=='before_policy_load':
                    hard=row.get('hard_checks',{})
                    need(row.get('initialization_valid') is True
                         and set(hard)==INITIALIZATION_HARD_CHECKS and all(v is True for v in hard.values())
                         and 'unchanged' not in row
                         and type(row.get('cross_process_allclose')) is bool
                         and row.get('comparison',{}).get('allclose') is row['cross_process_allclose'],
                         'Initial native validity/diagnostic evidence incomplete; strict pairing cannot be spliced')
                else:
                    need(row.get('unchanged') is True and row.get('comparison',{}).get('allclose') is True,
                         'Within-child policy-load state/counter invariance is not strict PASS')
                for stem in ('snapshot','counters'):
                    binary_evidence(row[stem+'_path'],row[stem+'_sha256'])
                if phase=='before_policy_load':
                    reference=evidence(row['reference_path'],row['reference_sha256'])
                    need(reference.get('parent_spec_sha256')==plan['spec_sha256']
                         and reference.get('created_before_any_policy_load_or_action') is True
                         and reference.get('reference_case_key')==references[str(repeat)]
                         and reference.get('reference_original_repeat')==repeat,
                         'Fixed physical reference lineage differs')
                    for stem in ('snapshot','counters'):
                        binary_evidence(reference[stem+'_path'],reference[stem+'_sha256'])
                    metadata=evidence(reference['metadata_path'],reference['metadata_sha256'])
                    need(metadata.get('original_repeat')==repeat
                         and metadata.get('effective_seed')==physical_spec['seed']+repeat,
                         'Fixed reference scenario metadata differs')
            need(commit.get('combination_id')==cid and commit.get('repeat')==repeat
                 and len(commit.get('episodes',[]))==16
                 and len({e['episode_id'] for e in commit['episodes']})==16,'Child atomic episode commit differs')
            for item in source['paid_attempts']:
                path=local_relative(item['path']);need(path not in paid,'Physical attempt counted twice')
                paid[path]=item;value=evidence(item['path'],item['sha256'])
                need(value.get('physical_transitions_reserved')==item['reserved']
                     and value.get('physical_transitions_confirmed')==item['confirmed'], 'Paid failed-attempt evidence differs')
            case_rows.append({'case_key':key,'cid':cid,'original_repeat':repeat,'current':True,
                              'success_relative_path':success_rel})
        need({local_relative(x['path']) for x in costs['attempts']}==set(paid)
             and len(costs['attempts'])==len(paid),'Parent canonical cost omits/adds a child attempt')
        for item in costs['attempts']:
            original=paid[local_relative(item['path'])]
            need(all(item.get(k)==original.get(k) for k in ('sha256','reserved','confirmed','gradient_updates')),
                 'Canonical parent attempt differs from actual paid case history')
        need(sum(x['reserved'] for x in costs['attempts'])==costs['physical_transitions_reserved']
             and sum(x['confirmed'] for x in costs['attempts'])==costs['physical_transitions_confirmed'],
             'Parent canonical cost is not the all-attempt sum')
        for item in raw['attempts']:
            value=evidence(item['path'],item['sha256'])
            need(value.get('raw_physics_lane_steps_reserved')==item['reserved']
                 and value.get('raw_physics_lane_steps_confirmed')==item['confirmed'],
                 'Canonical raw attempt differs from its actual ledger')
        need(len(raw['attempts'])==len(paid) and len({x['path'] for x in raw['attempts']})==len(paid),
             'Raw attempts do not cover every physical child attempt')
        need({local_relative(x['path']) for x in raw['attempts']}==
             {str(Path(p).parents[1]/'raw_initialization_costs.json') for p in paid},
             'Raw and environment ledgers belong to different child attempts')
        need(sum(x['reserved'] for x in raw['attempts'])==raw['raw_physics_lane_steps_reserved']
             and sum(x['confirmed'] for x in raw['attempts'])==raw['raw_physics_lane_steps_confirmed'],
             'Raw parent is not the all-attempt sum')
        base=Path(plan['output_dir'])
        for name,expected_sha in merged['output_sha256'].items():
            need(name in {'episodes.csv','stages.csv','handoffs.jsonl'},'Unexpected merged table')
            relative=local_relative(base/name);inputs.read(relative,text=True)
            need(inputs.hashes.get(str(root/relative))==expected_sha,'Merged original outcome table differs')
        need(set(merged['output_sha256'])=={'episodes.csv','stages.csv','handoffs.jsonl'},'Missing merged tables')
    except (KeyError,ValueError,TypeError,OSError,IndexError,StopIteration) as error:
        reasons.append(str(error))
    return {'complete':not reasons,'cases':case_rows,'reasons':reasons,
            'initialization_comparison_mode':COMPARISON_MODE,'cross_process_trajectory_pairing':False,
            'scope':'Current completion/source/accounting and native-validity/strict within-load receipts; cross-process allclose remains diagnostic, not paired trajectories.'}


def raw_integrity(root, inputs):
    ledger=inputs.read('outputs/evaluation_ev6/GLOBAL_RESERVATION.json')
    rows=[]
    for tid,item in sorted(ledger.get('tasks',{}).items()):
        if not tid.startswith('ev6_') or not item.get('phase','').startswith('ev6_'):
            raise RuntimeError('Old task in NEW protocol reservation ledger')
        base=f"outputs/pipeline/{item['phase']}/results/{tid}"
        # W2's authoritative submitted bytes are rebased remote_specs, never the
        # W1 staging spec/raw plan that necessarily has another root and SHA.
        spec_dir='specs' if item['host']=='w1' else 'remote_specs' if item['host']=='w2' else None
        if spec_dir is None:raise RuntimeError('Unknown canonical evaluation host')
        spec_rel=f"outputs/pipeline/{item['phase']}/{spec_dir}/{tid}.json"
        raw_plan_rel=f"outputs/pipeline/{item['phase']}/{spec_dir}/{tid}.raw_plan.json"
        physical_spec=inputs.read(spec_rel)
        raw_plan=inputs.read(raw_plan_rel)
        raw=inputs.read(base+'/raw_initialization_costs.json')
        done=inputs.read(base+'/DRIVER_DONE.json')
        costs=inputs.read(base+'/costs.json')
        source_checks=[]
        for rel,expected in sorted(raw_plan.get('source_sha256',{}).items()):
            path=(root/rel).resolve()
            owned=(root.resolve() in path.parents)
            if owned:inputs.hash(rel)
            source_checks.append({'path':rel,'current':owned and inputs.hashes.get(str(path))==expected})
        current_spec_sha=inputs.hashes.get(str(root/spec_rel))
        current_plan_sha=inputs.hashes.get(str(root/raw_plan_rel))
        driver_rel=raw_plan.get('fresh_driver_relative','')
        driver_path=Path(driver_rel)
        if driver_path.is_absolute() or '..' in driver_path.parts:driver_rel=''
        inputs.hash(driver_rel)
        dispatch_rel='work/evaluation_protocol_runtime_candidate_20261206_v6/raw_evaluate.py'
        inputs.hash(dispatch_rel)
        runtime_current=False
        try:
            runtime_rel=str(Path(raw_plan['main_runtime']).relative_to(raw_plan['root']))
            inputs.hash(runtime_rel)
            runtime_current=inputs.hashes.get(str(root/runtime_rel))==raw_plan['main_runtime_sha256']
        except (KeyError,ValueError,TypeError):pass
        sources_current=(bool(source_checks) and all(x['current'] for x in source_checks)
            and bool(driver_rel) and inputs.hashes.get(str(root/driver_rel))==raw_plan.get('driver_sha256')
            and raw_plan.get('dispatch_driver_relative')==dispatch_rel
            and inputs.hashes.get(str(root/dispatch_rel))==raw_plan.get('dispatch_driver_sha256') and runtime_current)
        fresh=fresh_receipt_integrity(root,inputs,raw_plan,physical_spec,done,costs,raw)
        valid=(bool(physical_spec) and done.get('status')=='completed' and raw.get('status')=='completed'
            and raw.get('raw_physics_lane_steps_confirmed',0)>0
            and raw.get('raw_physics_lane_steps_confirmed')==raw.get('raw_physics_lane_steps_reserved')
            and done.get('raw_sha256')==inputs.hashes.get(str(root/(base+'/raw_initialization_costs.json')))
            and done.get('costs_sha256')==inputs.hashes.get(str(root/(base+'/costs.json')))
            and costs.get('status')=='completed'
            and costs.get('gradient_updates')==0
            and 0<=costs.get('physical_transitions_confirmed',-1)==costs.get('physical_transitions_reserved',-2)
                <=raw_plan.get('env_step_transition_cap',-3)
            and raw.get('raw_cap')==raw_plan.get('raw_initialization_lane_step_cap')
            and raw.get('raw_physics_lane_steps_reserved',-1)<=raw_plan.get('raw_initialization_lane_step_cap',-2)
            and done.get('plan_sha256')==current_plan_sha
            and raw.get('plan_sha256')==current_plan_sha
            and raw.get('spec_sha256')==raw_plan.get('spec_sha256')==current_spec_sha
            and raw_plan.get('task_id')==tid and sources_current and fresh['complete'])
        rows.append({'task_id':tid,'host':item['host'],'current_locally_synced_integrity':valid,
            'current_host_submitted_spec_sha256':current_spec_sha,'source_pins_current':sources_current,
            'source_checks':source_checks,
            'fresh_case_receipt_integrity':fresh,
            'raw_initialization_lane_ticks_confirmed':raw.get('raw_physics_lane_steps_confirmed'),
            'raw_initialization_lane_ticks_reserved':raw.get('raw_physics_lane_steps_reserved'),
            'not_added_to_environment_transition_total':True})
    return {'complete':bool(rows) and all(x['current_locally_synced_integrity'] for x in rows),
        'rows':rows,'canonical_env_costs_remain_in_global_STATUS':True,
        'scope':'Current locally synced submitted host-spec/source/ledger evidence; W2 canonical remote inventory remains required through global STATUS; unknown raw ticks are never imputed zero.'}


def protocol_completion_checks(tasks, required_current, raw_audit):
    return {'all36_training_arms_completed_with_checkpoint':len(tasks)==36 and
            len({x.get('task_id') for x in tasks})==36 and
            all(x.get('completed_with_checkpoint') is True for x in tasks),
            'all_required_current_sources_costs_and_fair_analysis':required_current is True,
            'all_admitted_evaluations_have_current_raw_driver_receipts':raw_audit.get('complete') is True}


def build(root=ROOT, max_status_age=900):
    root = Path(root).resolve(); require_protocol(root); inputs = Inputs(root)
    status = inputs.read('outputs/STATUS.json')
    main_plan = inputs.read('outputs/evaluation_ev6/main/PIPELINE_PLAN.json')
    aux_plan = inputs.read('outputs/evaluation_ev6/aux/PLAN.json')
    main_state = inputs.read('outputs/evaluation_ev6/main/STATE.json')
    aux_state = inputs.read('outputs/evaluation_ev6/aux/STATE.json')
    main_report = inputs.read('outputs/evaluation_ev6/main/REPORT.json')
    aux_report = inputs.read('outputs/evaluation_ev6/aux/REPORT.json')
    fair_analysis = inputs.read('outputs/evaluation_ev6/main/analysis/fair_query_v1/ANALYSIS.json')
    model_text = inputs.read('model_notes.md', text=True)
    plan_text = inputs.read('outputs/PLAN.md', text=True)
    force = inputs.read('outputs/FORCE_SCALES.json')
    engineering_gate = inputs.read('outputs/evaluation_ev6/EVALUATOR_GATE.json')
    studies_expected = [f'{f}_s{s}' for f in ('local', 'full') for s in (7000, 7001, 7002)]
    fair = fair_current(fair_analysis, root, studies_expected)
    gate = assessment_gate(main_state, main_report, aux_state, aux_report, fair)
    per_seed, compatibility, impacts, selections = [], [], [], []
    for sid in studies_expected:
        per_seed.append({'study_id': sid,
                         'results': inputs.read(f'outputs/evaluation_ev6/main/reports/{sid}/RESULTS.json')})
        diagnostic = inputs.read(f'outputs/evaluation_ev6/main/reports/{sid}/CALIBRATION_DIAGNOSTICS.json')
        compatibility.extend(dict(study_id=sid, **r) for r in diagnostic.get('compatibility_table', []))
        impacts.extend(dict(study_id=sid, **r) for r in diagnostic.get('single_module_chain_impacts', []))
        selections.append({'study_id': sid,
                           'barrier': inputs.read(f'outputs/evaluation_ev6/main/selection/{sid}/SELECTION_BARRIER.json')})
    qrows, common, utilities, coverage = query_rows_from_analysis(fair_analysis, fair.get('current'))
    native = native_rows(aux_report)
    tasks = [dict(host=host, **t) for host, h in status.get('hosts', {}).items() for t in h.get('tasks', [])]
    failures = [t for t in tasks if t.get('queue_status') in {'failed_exhausted', 'blocked_budget', 'invalid'}]
    current_costs = cost_summary(status, max_status_age)
    required_current = bool(current_costs['fresh_for_this_report'] and fair.get('current')
                            and model_text and plan_text and main_plan and aux_plan
                            and main_report and aux_report and not inputs.errors)
    raw_audit = raw_integrity(root, inputs)
    protocol_checks=protocol_completion_checks(tasks,required_current,raw_audit)
    training_complete=protocol_checks['all36_training_arms_completed_with_checkpoint']
    gate['protocol_completion_checks']=protocol_checks
    gate['complete_measured_available_panels']=bool(gate['complete_measured_available_panels'] and all(protocol_checks.values()))
    work_complete = bool(gate['complete_measured_available_panels'] and required_current and training_complete and raw_audit['complete'])
    report_state = ('complete_measurements_ready_for_review' if work_complete else
                    'terminal_partial' if main_state.get('phase') in TERMINAL_PHASES and
                    aux_state.get('phase') in TERMINAL_PHASES else 'partial_waiting_for_actual_results')
    objectives = []
    for index, title in enumerate(OBJECTIVES, 1):
        if index <= 3:
            defined = bool(model_text and plan_text and main_plan)
            outcome = 'implementation_documented' if defined else 'missing_definition_inputs'
            conclusion = ['已明确原生策略调用、连续物理状态及观测历史连接规则；正式兼容性结果单列。',
                          '已选 Open→Pick 抽屉取碗为主任务；完整八阶段摆碗为次任务。',
                          '已定义功能概率要求、总步数/接触预算和实际物理接口；尚不等于形式化通用契约证明。'][index - 1]
        else:
            evidence = [bool(native), bool(compatibility), bool(qrows)][index - 4]
            outcome = ('assessed_available_panels' if gate['complete_measured_available_panels'] else
                       'partial_evidence' if evidence else 'pending_actual_experiment')
            conclusion = ['能否形成更快/更低接触且维持完成率的候选策略，须由完整原生单技能和真实链条结果共同判断。',
                          '使用真实前置策略终态和未重置观测历史测量条件完成率；不能用单技能成功率乘积替代。',
                          '只比较冻结资源查询及相同完整任务面板；弃权、不可用与未知分别报告。'][index - 4]
        objectives.append({'objective': index, 'title': title, 'status': outcome, 'conclusion': conclusion})
    definitions = {
        'primary': 'LocalDrawerRetrieval-v0：从原生Open初始化一次，OpenDrawer→PickBowl；技能交接不重置、不传送、不清除观测历史',
        'secondary': 'Navigate→OpenDrawer→Navigate→PickBowl→Navigate→PlaceBowl→Navigate→CloseDrawer；固定发布的学习导航',
        'benchmark_scope': 'SetTable抽屉/碗切片，不是完整含苹果/冰箱的原始SetTable',
        'functionality': '在原生物理成功条件下完成指定任务，并满足概率要求p',
        'resources': 'D=允许总控制步数；C=允许总接触负担；二者按实际整条轨迹累加',
        'contact_limit': '接触负担为逐控制步robot_force之和，排除手指；不是能耗、物理损伤或安全认证',
        'interface': '原生技能成功后的实际机器人/物体/抽屉状态，加上不中断的观测历史；不是单个抽屉开度数值的全序',
        'design_relation': 'd((G,p),(D,C)) ⇔ ∃Π：Pr[物理完成且终态∈G且TΠ≤D且CΠ≤C]≥p',
        'empirical_score': 'p_hat(Π,q)=(1/n)∑1[success_j and T_j≤D and C_j≤C_budget]',
        'resource_composition': 'TΠ=Σ技能及导航/交接的控制步数，CΠ=Σ实际相同步骤的接触负担',
        'posets': '提高所需p/收紧终态集合会增加功能要求；放宽D、C会增加允许资源。有限候选诱导单调可行关系。',
        'solver_scope': '执行完整候选组合后形成经验资源表并选择/Pareto筛选；不声称仅凭局部均值实现模块化DP、减少仿真标定成本或提供形式化通用保证',
        'native_standalone_scope': '16个TRAIN任务×4次原生spawn；200步上限；与实际前置策略生成的输入分布不同',
        'close_condition': '独立Close按原生任务移除同一个碗，完整链保留已摆放的碗；不能据此直接推出Close链条兼容性',
        'navigation_caveat': '全链采用发布导航约定：horizon1000、ignore_arm_checkers=True；该代码分支也跳过携带抓握检查，不能解释为无掉落保证',
        'training': '四个操纵模块，每个control/fast/gentle×7000/7001/7002；保留发布父策略，三seed是共享父策略的微调随机性',
        'reward_control': '原生密集奖励继续训练；与fast/gentle采用相同原生连续训练语义',
        'reward_fast': 'r_fast=r_native−0.05×1[本回合尚未首次成功，且本步未成功]',
        'reward_gentle': 'r_gentle=r_native−0.20×clip(robot_force/s_module,0,5)×1[本步之前尚未首次成功]',
        'warm_start': '恢复发布网络与优化器；SAC无发布replay，使用新replay和20k warmup；不是精确完整训练状态续接',
    }
    main_cap = sum(main_plan.get('per_study_calibration_caps', {}).values()) * 3 if main_plan else None
    aux_cap = aux_plan.get('maximum_additional_calibration_transitions')
    data = {
        'generated_utc': utc(), 'script_sha256': digest(Path(__file__).read_bytes()),
        'report_state': report_state, 'experimental_work_complete': work_complete,
        'required_inputs_current': required_current,
        'overall_status': 'terminal_results_ready_for_review' if gate['complete_measured_available_panels'] else 'in_progress_or_partial',
        'agent_goal_status_unchanged': True, 'physical_transitions_added': 0, 'evaluation_protocol':'ev6',
        'initialization_comparison_mode':COMPARISON_MODE,'cross_process_trajectory_pairing':False,
        'objectives': objectives, 'assessment_gate': gate, 'definitions': definitions,
        'costs': current_costs,
        'allocations_not_actual_costs': {'initial_paid_training_cap': main_plan.get('initial_training_only_cap'),
            'main_calibration_allocation': main_cap, 'standalone_aux_calibration_allocation': aux_cap,
            'combined_calibration_allocation': main_cap + aux_cap if main_cap is not None and aux_cap is not None else None,
            'global_calibration_cap': main_plan.get('calibration_cap'), 'global_final_cap': main_plan.get('final_cap'),
            'engineering_cap': main_plan.get('engineering_cap'), 'training_extensions_admitted': main_plan.get('training_extensions_admitted')},
        'main_progress': {'phase': main_state.get('phase'), 'report_completion': main_report.get('completion'),
                          'engineering': main_state.get('engineering'), 'engineering_gate': engineering_gate,
                          'studies': main_state.get('studies', {})},
        'aux_progress': {'phase': aux_state.get('phase'), 'report_completion': aux_report.get('completion'),
                         'studies': aux_state.get('studies', {})},
        'raw_initialization_accounting': raw_audit, 'training_tasks': tasks, 'training_failures_or_blocked': failures,
        'native_single_skill_metrics': native, 'chain_compatibility': compatibility,
        'single_module_chain_impacts': impacts, 'per_seed_chain_results': per_seed,
        'fair_analysis': fair, 'per_query_outcomes': qrows, 'common_query_comparisons': common,
        'all_query_service_utility': utilities, 'query_coverage': coverage,
        'frozen_selection_barriers': selections, 'force_scales': force,
        'interpretation_controls': [
            '不使用主运行时available-query均值图证明优势；只用当前公平分析中同seed、同查询支持的比较。',
            '服务效用仅给明确弃权赋0；缺失/无效/未完成/不可用数据不填0。',
            '不同seed具有各自校准资源查询，不直接合并为跨seed均值；共享父策略不是独立预训练重复。',
            '若观察到完成率下降，则保留为负面结果；训练/评估失败、缺失、无可行选择分别列出。',
            '双方均成功时的时间/接触差异有条件筛选，必须同时看全部任务完成率。',
            '文件/工具就绪不是实验完成；本工具不会更改任何goal、服务、队列或策略选择。',
        ],
        'input_sha256': inputs.hashes, 'missing_inputs': sorted(set(inputs.missing)), 'input_errors': inputs.errors,
    }
    return data


def number(value, digits=2):
    if value is None:
        return '未知/待完成'
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, float) and not math.isfinite(value):
        return '无效'
    return f'{value:,.{digits}f}' if isinstance(value, float) else f'{value:,}' if isinstance(value, int) else str(value)


def rate(value):
    return f'{value:.1%}' if value is not None else '未知/待完成'


def cell(row):
    if not row:
        return '未知'
    if row.get('status') == 'observed_complete':
        m = row['metrics']; return f"{m['constrained_successes']}/{m['n']} ({rate(m['constrained_success_rate'])})"
    return {'abstained_no_feasible_calibration_choice': '弃权：无校准可行方案',
            'baseline_unavailable': '基线不可用', 'missing_final_observations': '缺失/待评估',
            'incomplete_or_wrong_final_panel': f"未完整(n={row.get('actual_n',0)})"}.get(row.get('status'), row.get('status', '未知'))


def markdown(data):
    d, costs, gate = data['definitions'], data['costs'], data['assessment_gate']
    lines = ['# ManiSkill-HAB 组件微调与 co-design：综合研究报告', '',
             f"生成时间：{data['generated_utc']}。状态：**{data['report_state']}**。", '',
             f"完整实验测量是否完成：**{number(data['experimental_work_complete'])}**；所需输入是否齐全且仍对应当前文件：**{number(data['required_inputs_current'])}**。", '',
             '初始化比较采用随机化重复区组的分布估计；完整跨进程状态差异仅为诊断，同进程策略加载前后仍使用原严格容差。不声称逐轨迹配对。','',
             '**本报告区分已实现的方案、正在执行的任务和已经测得的结果。未完成项不视为实验成功，工具不会将项目目标标记为完成。**', '',
             '## 六个用户目标的进度', '', '|目标|当前状态|已有结论或所需证据|', '|---|---|---|']
    for item in data['objectives']:
        lines.append(f"|{item['objective']}. {item['title']}|{item['status']}|{item['conclusion']}|")
    lines += ['', f"目标4–6的综合评估屏障：{'已满足' if gate['terminal_evidence_ready'] else '尚未满足'}；尚缺：{', '.join(gate['missing_requirements']) or '无'}。", '',
              '## 任务、方法及 co-design 模型', '',
              f"主任务：{d['primary']}。", '', f"次任务：{d['secondary']}。", '',
              f"{d['benchmark_scope']}。{d['navigation_caveat']}。", '',
              '|概念|定义|', '|---|---|']
    for key in ('functionality', 'resources', 'interface', 'posets', 'resource_composition', 'solver_scope'):
        lines.append(f'|{key}|{d[key]}|')
    lines += ['', '系统可行关系与经验估计：', '', f"```text\n{d['design_relation']}\n{d['empirical_score']}\n```", '',
              f"{d['contact_limit']}。", '', '候选策略及微调：', '',
              f"- {d['training']}。", f"- {d['reward_control']}。", f"- {d['reward_fast']}。", f"- {d['reward_gentle']}。",
              f"- {d['warm_start']}。", '',
              '所有奖励变种保留同样的原生物理成功/失败条件；力尺度在TRAIN父策略轨迹上冻结。原生独立任务与前缀条件链条结果分别报告。', '',
              '## 真实开销与执行状态', '',
              f"状态快照：{costs.get('snapshot_utc') or '缺失'}；距报告生成约{number(costs.get('snapshot_age_seconds'))}秒。", '',
              f"当前可信总量：确认 **{number(costs['confirmed_total'])}**，预留 **{number(costs['reserved_total'])}**。", '',
              f"最近一次观测总量：确认 {number(costs['last_observed_totals'].get('confirmed'))}，预留 {number(costs['last_observed_totals'].get('reserved'))}；{'快照完整且在时效内' if costs['fresh_for_this_report'] else '快照过期、不完整或不可达；不能冒充当前精确开销'}。", '',
              '|类别|已确认|已预留|优化器step|', '|---|---:|---:|---|']
    for name, values in costs['categories'].items():
        lines.append(f"|{name}|{number(values.get('confirmed'))}|{number(values.get('reserved'))}|{values.get('optimizer_steps',{})}|")
    lines += ['', f"工程交互已经包含在总量中，不能再次相加。无效成功标签运行仍收费：{number(costs['invalid_label_interactions_still_paid'])}。", '',
              '|预算/分配项（不是实际花费）|交互数|', '|---|---:|']
    for key, value in data['allocations_not_actual_costs'].items():
        lines.append(f'|{key}|{number(value)}|')
    totals = costs['last_observed_totals']
    lines += ['', f"训练保留完整checkpoint：{number(totals.get('completed_with_checkpoint'))}/{number(totals.get('training_task_count'))}；状态计数：{totals.get('queue_status_counts',{})}。", '',
              f"主流水线：{data['main_progress'].get('phase') or '无状态'}；正式报告：{data['main_progress'].get('report_completion') or '尚未生成'}。", '',
              f"独立技能流水线：{data['aux_progress'].get('phase') or '无状态'}；正式报告：{data['aux_progress'].get('report_completion') or '尚未生成'}。", '',
              'checkpoint保存时付费计数只是审计标记，不能当作故障恢复后实际保留的学习步数。', '',
              '|主/次任务seed|阶段|', '|---|---|']
    for sid, study in data['main_progress']['studies'].items():
        lines.append(f"|{sid}|{study.get('phase','未知')}|")
    lines += ['', '## 奖励变种的原生单技能质量', '',
              f"{d['native_standalone_scope']}。**{d['close_condition']}。**", '',
              '|模块|seed|变种|实际完成/样本|完成率|全样本平均步数/接触|成功样本平均步数/接触|质量标记|',
              '|---|---:|---|---:|---:|---|---|---|']
    for row in data['native_single_skill_metrics']:
        m = row.get('metrics') or {}
        lines.append(f"|{row['module_id']}|{row['seed']}|{row['variant']}|{number(m.get('native_completions'))}/{number(m.get('n'))}|{rate(m.get('native_completion_rate'))}|{number(m.get('all_episode_mean_steps'))} / {number(m.get('all_episode_mean_contact'))}|{number(m.get('successful_episode_mean_steps'))} / {number(m.get('successful_episode_mean_contact'))}|{'完整64且资源核对通过' if row['complete_actual64'] else '缺失、部分或尚未核验'}|")
    if not data['native_single_skill_metrics']:
        lines.append('|—|—|—|—|—|—|—|尚无正式原生单技能结果|')
    lines += ['', '成功样本资源均值有条件筛选；较短时间也可能来自更多失败，不能只据此宣称快速策略有效。', '',
              '## 真实链条的连接与取舍', '',
              '以下是实际前缀执行后继续运行下游策略的条件完成次数，不能替代整条链成功率，也不是普遍输入集合包含证明。完整记录保存在本报告JSON。', '',
              '|任务seed|上游→下游候选|物理连接|上游完成|随后下游完成|条件完成率|', '|---|---|---|---:|---:|---:|']
    for row in data['chain_compatibility'][:60]:
        lines.append(f"|{row['study_id']}|{row['upstream_candidate']}→{row['downstream_candidate']}|{row['physical_edge']}|{row['upstream_completions']}|{row['downstream_completions_after_upstream']}|{rate(row.get('conditional_completion_rate'))}|")
    if not data['chain_compatibility']:
        lines.append('|—|—|—|—|—|正式真实链条校准尚未生成|')
    elif len(data['chain_compatibility']) > 60:
        lines += ['', '上表按原始诊断顺序展示前60条，不按性能筛选；全部连接数据见JSON。']
    lines += ['', '## 资源查询结果与公平比较', '',
              f"公平分析是否仍对应当前结果文件：**{data['fair_analysis'].get('current',False)}**。", '',
              '不使用“只平均已有结果”的主运行时柱状图；共同查询均值要求同seed下各比较方法都具备同一批64个实际任务。不同seed的资源预算由各自校准产生，不合并均值。', '',
              '|任务seed|共同查询/全部查询|Co-design|固定方法|', '|---|---:|---:|---|']
    for item in data['common_query_comparisons']:
        if item['comparison'] != 'all_configured_fixed_methods':
            continue
        means = item['means']; other = '; '.join(f'{k}: {rate(v)}' for k, v in means.items() if k != 'codesign')
        lines.append(f"|{item['study_id']}|{item['n_common_queries']}/{item['n_frozen_queries']}|{rate(means.get('codesign'))}|{other}|")
    if not data['common_query_comparisons']:
        lines.append('|—|—|—|尚无当前且完整的公平查询分析|')
    by_study = collections.defaultdict(dict)
    for row in data['per_query_outcomes']:
        by_study[row['study_id']][(row['query_id'], row['method'])] = row
    for sid, lookup in by_study.items():
        lines += ['', f'### {sid}：逐查询', '', '|查询|D / C / p|Co-design|Original|Continue|Fast|Gentle|Scalarized|',
                  '|---|---|---|---|---|---|---|---|']
        for q in dict.fromkeys(k[0] for k in lookup):
            c = lookup.get((q, 'codesign'), {})
            budget = f"{number(c.get('duration_budget'))} / {number(c.get('contact_budget'))} / {rate(c.get('pmin'))}"
            values = [cell(lookup.get((q, m))) for m in ('codesign', *FIXED)]
            lines.append('|'+q+'|'+budget+'|'+'|'.join(values)+'|')
    lines += ['', '全部查询服务效用（明确弃权记0；未知项不填0）：', '',
              '|任务seed|方法|已知查询/总查询|弃权数|全部查询效用|', '|---|---|---:|---:|---:|']
    for row in data['all_query_service_utility']:
        if row['method'] not in ('codesign', *FIXED):
            continue
        lines.append(f"|{row['study_id']}|{row['method']}|{row['known_query_count']}/{row['denominator_all_frozen_queries']}|{row['abstention_count']}|{rate(row.get('all_query_service_utility'))}|")
    if not data['all_query_service_utility']:
        lines.append('|—|—|—|—|尚不能评估|')
    lines += ['', '## 负面结果、缺失与当前可下的结论', '']
    negatives = [r for r in data['native_single_skill_metrics'] if r['descriptive_negative_completion_change']]
    for row in negatives:
        p = row['paired_vs_original']
        lines.append(f"- {row['module_id']}/seed{row['seed']}/{row['variant']}：同声明场景/重复区组{p['paired_episodes']}任务，完成率变化{p['native_completion_rate_change']:+.1%}；这是描述性下降，不代表统计显著性。")
    for row in data['training_failures_or_blocked']:
        lines.append(f"- 训练臂{row['task_id']}：{row.get('queue_status')}；不能作为成功训练的候选策略。")
    if not negatives and not data['training_failures_or_blocked']:
        lines.append('- 目前没有本工具可核验的正式负面变种结果；这不等于证明全部变种有效。')
    missing_queries = collections.Counter(r['status'] for r in data['per_query_outcomes'] if r['status'] != 'observed_complete')
    lines.append(f'- 查询非完整观测状态：{dict(missing_queries)}。弃权是明确的部署选择，缺失/未完成是未知，不互相替代。')
    if not gate['complete_measured_available_panels']:
        lines.append('- 当前仅能确认定义、实现与运行进度；尚不能宣称奖励取舍成立、微调后兼容性保持或co-design优于固定组合。')
    else:
        lines.append('- 可依据以上已完成测量逐项评估，但不预设存在优势；完整与负面结果均保留。')
    lines += ['', '解释边界：'] + ['- ' + x for x in data['interpretation_controls']]
    lines += ['', '## 来源与可追溯性', '',
              '成本唯一来源：outputs/STATUS.json 的 canonical host/provenance 快照；报告和镜像文件不再次加总。',
              '模型：model_notes.md；当前采用的设定：outputs/PLAN.md 和冻结主/辅助计划。早期模型建议与后来的冻结实现可能不同，以当前冻结计划和实际报告为准。',
              '完整输入SHA256、原始逐seed结果、全部连接、缺失文件与错误见同名JSON。',
              f"缺失输入数：{len(data['missing_inputs'])}；读取错误数：{len(data['input_errors'])}。"]
    return '\n'.join(lines) + '\n'


def self_test():
    now = utc()
    status = {'generated_utc': now, 'fresh_complete_inventory': True, 'totals': {'confirmed': 100, 'reserved': 105}}
    assert cost_summary(status)['confirmed_total'] == 100
    stale = dict(status, generated_utc='2000-01-01T00:00:00+00:00')
    assert cost_summary(stale)['confirmed_total'] is None and cost_summary(stale)['last_observed_totals']['confirmed'] == 100
    fair = {'current': True}
    ms = {'phase': 'COMPLETE'}; mr = {'results': [{}], 'completion': 'complete_measured_final_panels'}
    ax = {'phase': 'COMPLETE'}; ar = {'rows': [{}], 'completion': 'complete_available_candidate_panels'}
    assert assessment_gate(ms, mr, ax, ar, fair)['complete_measured_available_panels']
    assert not assessment_gate({'phase': 'STREAM_STUDIES'}, mr, ax, ar, fair)['terminal_evidence_ready']
    assert not assessment_gate(ms, mr, ax, ar, {'current': False})['terminal_evidence_ready']
    assert not assessment_gate(ms, mr, ax, {}, fair)['terminal_evidence_ready']
    assert cell({'status': 'abstained_no_feasible_calibration_choice'}) != cell({'status': 'missing_final_observations'})
    assert cell({'status': 'baseline_unavailable'}) == '基线不可用'
    assert rate(None) == '未知/待完成'
    nr = native_rows({'rows': [{'module_id': 'close', 'seed': 7000, 'status': 'observed', 'metrics': {'n': 64},
                               'paired_vs_original': {'native_completion_rate_change': -.1}}]})[0]
    assert not nr['complete_actual64'] and nr['descriptive_negative_completion_change']
    return {'status': 'PASS', 'checks': ['stale costs remain unknown', 'last observations preserved',
            'objectives4–6 require actual terminal main and aux reports', 'current fair analysis required',
            'abstention/missing/unavailable distinct', 'stage audit required for native complete64',
            'descriptive negative results preserved'], 'environments': 0, 'physical_transitions': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--max-status-age', type=float, default=900)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.max_status_age <= 0:
        parser.error('--max-status-age must be positive')
    if args.self_test:
        print(json.dumps(self_test(), indent=2)); return
    data = build(args.root, args.max_status_age)
    out = args.root.resolve() / 'outputs/evaluation_ev6/reports'
    atomic(out / 'INTEGRATED_RESEARCH_REPORT.json', data)
    path = out / 'INTEGRATED_RESEARCH_REPORT_ZH.md'
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(markdown(data)); temporary.replace(path)
    print(json.dumps({'overall_status': data['overall_status'], 'report': str(path),
                      'report_state': data['report_state'], 'experimental_work_complete': data['experimental_work_complete'],
                      'required_inputs_current': data['required_inputs_current'],
                      'script_sha256': data['script_sha256'], 'physical_transitions_added': 0,
                      'assessment_gate': data['assessment_gate']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
