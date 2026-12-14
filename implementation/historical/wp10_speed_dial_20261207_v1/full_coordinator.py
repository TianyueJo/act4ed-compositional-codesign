"""Finite conditional WP10 P1→P6 continuation. Default inspection is read-only.

The frozen P1 coordinator, evaluator, driver and original workers are imported,
never edited. Root alone creates the external admission and starts this process.
"""
from pathlib import Path
import argparse
import copy
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT = ROOT / 'outputs/wp10_speed_dial_20261207_v1'
PILOT_SHA = '934d8b42e8a87699a72f3c8c53d17c5903a190a80a67baacec141cdddaf914f6'
ANALYSIS_SHA = '9769bb57192c6b33f795ebb015bb429008a060268324f41998bc6a9d439b2333'
VAL_TOOL_SHA = '47e534dde3aeafd95fb8192cd4cc73a96eab841ff24eb287bebfaaacefaa1c44'
JOIN_REL = 'work/offline_composition_quick_v1/analyze.py'
JOIN_SHA = 'f5887297a32023095eb1137bbfb78d991198909109ad6214380ffd19f842f6a6'
CHAIN_TEMPLATE_REL = 'outputs/pipeline/ev6_localquick_s7000_screen_calibration/specs/ev6_cal_localquick_s7000_screen.json'
PHASE_CAPS = {'P1': 76800, 'P2': 64000, 'P3': 204800, 'P5': 409600}
RAW_CAPS = {'P1': 18432, 'P2': 15360, 'P3': 24576, 'P5': 49152}
_PILOT = None


def pilot():
    global _PILOT
    if _PILOT is None:
        import importlib.util
        p = HERE / 'pilot_coordinator.py'
        import hashlib
        assert hashlib.sha256(p.read_bytes()).hexdigest() == PILOT_SHA
        s = importlib.util.spec_from_file_location('wp10_frozen_pilot_continuation', p)
        _PILOT = importlib.util.module_from_spec(s); sys.modules[s.name] = _PILOT; s.loader.exec_module(_PILOT)
    return _PILOT


def read(p): return pilot().read(p)
def sha(p): return pilot().sha(p)
def freeze(p, value): return pilot().freeze(p, value)
def atomic(p, value): return pilot().atomic(p, value)
def now(): return pilot().now()


def analysis():
    assert sha(HERE / 'analysis.py') == ANALYSIS_SHA, 'Unfrozen/changed analysis source'
    return pilot().module('wp10_full_frozen_analysis', HERE / 'analysis.py')


def source_files():
    files = [HERE / x for x in ('full_coordinator.py', 'test_full_coordinator_cpu.py', 'analysis.py',
        'val_panels.py', 'test_speed_val_panels_cpu.py')]
    return {str(p): sha(p) for p in files}


def prepare():
    """Metadata only; conditional stages have no tasks before their TRAIN gates."""
    assert not (OUT / 'PLAN_FULL.json').exists(), 'Full plan already frozen'
    p1 = pilot().verify(); analysis()
    assert sha(HERE / 'val_panels.py') == VAL_TOOL_SHA
    assert sha(ROOT / JOIN_REL) == JOIN_SHA
    pooled = ROOT / 'outputs/wp10a_pooled_catalogue_20261207_v1/panels/PANELS_MANIFEST.json'
    inputs = {str(OUT / 'PLAN_P1.json'): sha(OUT / 'PLAN_P1.json'),
        str(ROOT / CHAIN_TEMPLATE_REL): sha(ROOT / CHAIN_TEMPLATE_REL), str(pooled): sha(pooled)}
    pins = dict(p1['source_sha256']); pins.update(source_files()); pins[str(ROOT / JOIN_REL)] = JOIN_SHA
    a = analysis()
    for rel, digest in a.PINS.values():
        assert sha(ROOT / rel) == digest; pins[str(ROOT / rel)] = digest
    # The same user window is inherited exactly, including time already spent.
    plan = dict(protocol='wp10-conditional-full-continuation-v1', created_utc=now(),
        deadline_epoch=p1['deadline_epoch'], source_sha256=pins, input_sha256=inputs,
        p1_plan_sha256=inputs[str(OUT / 'PLAN_P1.json')], allowed_gpus=[0,1,3],
        control_cap=755200, raw_lane_tick_cap=107520, phase_control_caps=PHASE_CAPS,
        phase_raw_caps=RAW_CAPS, worker_max_attempts=1, num_envs=16,
        P2=dict(new_native_batches=[2,3], five_dials_each_module=True, new_episodes=320,
            complete_library_includes_raw_alias_but_no_raw_alias_episodes=True),
        P3=dict(panel_source=CHAIN_TEMPLATE_REL, seeds=[88000,88001,88002,88003],
            graph='Frozen phase_analysis.sparse_graph; degree two; at most eight edges',
            singleton='STRUCTURAL_STOP, never lower degree', all_twelve_policies_loaded_same_order=True),
        P4=dict(TRAIN_only=True, rules='Frozen analysis.freeze_analysis', threshold_levels=[.5,.75,.9],
            query_resources='Successful TRAIN chains: duration quantiles .2/.5/.8; contact .5/.9/unlimited',
            max_switch_pairs=10, bootstrap_B=2000, Holm_directional_family_max=20,
            freeze_before_any_VAL_panel_or_task=True),
        P5=dict(max_combinations=16, independent_configs=64, batches=4, horizon=400,
            excludes_prior_192_plus_WP9_64_plus_WP10A_64=True,
            wp10a_manifest_path=str(pooled), wp10a_manifest_sha256=sha(pooled)),
        no_training=True, no_old_budget_mutation=True, automatic_retry=False,
        old_native_success_and_physical_chaining_unchanged=True)
    freeze(OUT / 'PLAN_FULL.json', plan)
    atomic(OUT / 'STATE.json', dict(phase='PREPARED_NOT_LAUNCHED', plan_sha256=sha(OUT/'PLAN_FULL.json')))
    return dict(status='PREPARED_NOT_LAUNCHED', plan_sha256=sha(OUT/'PLAN_FULL.json'), deadline_epoch=plan['deadline_epoch'])


def verify(admission_sha=None):
    plan = read(OUT/'PLAN_FULL.json')
    assert time.time() < plan['deadline_epoch'], 'Shared user run window exhausted'
    for path,digest in {**plan['source_sha256'], **plan['input_sha256']}.items():
        assert sha(path)==digest, 'Changed full continuation source/input: '+path
    assert plan['control_cap']==755200 and plan['raw_lane_tick_cap']==107520
    if admission_sha is not None:
        path=OUT/'FULL_ROOT_ADMISSION.json'; assert sha(path)==admission_sha
        doc=read(path)
        assert doc['status']=='APPROVED_FOR_CONDITIONAL_FULL_CONTINUATION'
        assert doc['plan_full_sha256']==sha(OUT/'PLAN_FULL.json')
        assert doc['coordinator_sha256']==sha(__file__)
        assert doc['source_sha256']==plan['source_sha256']
        assert doc['control_cap']==755200 and doc['raw_lane_tick_cap']==107520
    return plan


def state(phase, **kwargs):
    atomic(OUT/'STATE.json', dict(phase=phase, updated_utc=now(), **kwargs))


def wait_p1(plan):
    while time.time()<plan['deadline_epoch']:
        if (OUT/'P1_ERROR.json').exists():
            return dict(status='P1_IMPLEMENTATION_OR_RUNTIME_FAILURE', error=read(OUT/'P1_ERROR.json'))
        current=read(OUT/'STATE_P1.json')
        if current['phase']=='P1_COMPLETE':
            result=read(OUT/'P1_RESULTS.json')
            assert sha(OUT/'P1_RESULTS.json')==current['result_sha256']
            assert current['plan_sha256']==plan['p1_plan_sha256']
            result['native_rows_sha256']=sha(OUT/'P1_NATIVE_ROWS.json')
            return result
        state('WAIT_P1', actual_P1_phase=current['phase']); time.sleep(15)
    raise TimeoutError('P1 wait reached unchanged shared deadline')


def merge_native(a,b):
    result=copy.deepcopy(a)
    for skill,groups in b.items():
        for cid,rows in groups.items(): result.setdefault(skill,{}).setdefault(cid,[]).extend(rows)
    return result


def build_phase(main,driver,stage,spec_records,plan):
    """Seal rule/subjects before submission; the original shared ledger bounds all phases."""
    phase='ev6_wp10_'+stage.lower(); tasks=[];items=[]
    assert stage in ('P2','P3','P5')
    for skill,batch,spec in spec_records:
        spec=copy.deepcopy(spec); spec['wall_seconds']=min(5400,int(plan['deadline_epoch']-time.time()))
        assert spec['wall_seconds']>0
        tid=f'{phase}_{skill}_b{batch}'
        task,item=pilot().create_task(main,driver,phase,tid,spec,stage=stage,skill=skill,batch=batch)
        tasks.append(task);items.append(item)
    assert items and sum(x['cap']for x in items)<=PHASE_CAPS[stage]
    assert sum(x['raw_cap']for x in items)<=RAW_CAPS[stage]
    pilot().register_phase(phase,stage,tasks,items)
    freeze(OUT/f'PLAN_{stage}.json',dict(protocol='wp10-frozen-phase-subjects-v1',stage=stage,
        created_utc=now(),items=items,phase=phase,full_plan_sha256=sha(OUT/'PLAN_FULL.json'),
        source_sha256=plan['source_sha256'],all_twelve_chain_policies=True if stage in('P3','P5')else None,
        before_any_phase_physical_data=True))
    return phase,items


def chain_library():
    policies={}
    for skill in ('open','pick'):
        policies.update(pilot().native_spec(skill,0,[])['policies'])
    assert len(policies)==12
    return policies


def chain_spec(cids,batch,*,panel=None,spawn=None,seed=None,split='calibration'):
    old=read(ROOT/CHAIN_TEMPLATE_REL)
    assert cids and len(cids)==len(set(cids)) and len(cids)<=16
    policies=chain_library(); combos=[]
    for cid in cids:
        a,b=cid.split('|'); assert a in policies and b in policies and a.startswith('open_') and b.startswith('pick_')
        combos.append(dict(combination_id=cid,choices=dict(open=a,pick=b)))
    return dict(mode='chain',env_id='LocalDrawerRetrieval-v0',split=split,
        task_plan_fp=panel or old['task_plan_fp'],spawn_data_fp=spawn or old['spawn_data_fp'],
        policies=policies,combinations=combos,num_envs=16,horizon=400,repeats=1,
        seed=88000+batch if seed is None else seed,transition_cap=len(cids)*16*400,
        wall_seconds=5400,initialization_comparison_mode='randomized_blocked_distribution')


def local_path(value,physical_root):
    p=Path(value); rel=p.relative_to(physical_root)
    assert '..'not in rel.parts
    return ROOT/rel


def join_chain_commit(commit,scenarios,spec,item,expected_layout=None):
    """Use the reviewed exact stage0/handoff/stage1 join, including zero-action entry."""
    assert sha(ROOT/JOIN_REL)==JOIN_SHA
    join=pilot().module('wp10_exact_chain_join',ROOT/JOIN_REL)
    if expected_layout is not None:
        expected={int(r['lane']):r for r in expected_layout}
        assert len(expected)==16
        for r in scenarios:
            e=expected[int(r['lane'])]
            for k in('build_config_name','init_config_name','build_index','task_plan_index'):
                assert r[k]==e[k], 'Fresh VAL scenario differs from frozen new panel'
    records=join.records_from_commit(commit,scenarios,spec['seed'],pair=(0,0),expected_split=spec['split'])
    diag={d['episode_id']:d for d in commit['native_terminal_diagnostics']}
    assert len(diag)==16
    result=[]
    for r in records:
        eid=f"{spec['seed']}:{r['lane']}:{r['block']['build_index']}:{r['block']['task_plan_index']}"
        d=diag[eid]; downstream=r['downstream']
        result.append(dict(cid=r['cid'],episode_id=eid,scene=r['block']['build'],init=r['block']['init'],
            batch=item['batch'],lane=r['lane'],success=r['success'],T=r['total_t'],C=r['total_c'],
            open_ok=r['open_ok'],open_T=r['ta'],open_C=r['ca'],pick_present=downstream is not None,
            pick_success=bool(downstream[0])if downstream is not None else False,
            pick_T=downstream[1]if downstream is not None else 0.,pick_C=downstream[2]if downstream is not None else 0.,
            timeout=d['timeout_failure'],contact_failure=d['contact_failure'],
            physical_commit_content_sha256=sha_blob(commit),actual_handoff_without_reset=True))
    return result


def sha_blob(value):
    import hashlib
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def collect_chain(main,phase,expected_panels=None):
    # General closure is reused; its row extraction alone is not the component model.
    # The independent exact stage/handoff join below constructs stage increments.
    _,proofs=pilot().collect_phase(main,phase)
    banks={};seen=set()
    for item in read(ROOT/f'outputs/pipeline/{phase}/INVENTORY.json')['tasks']:
        result=ROOT/item['relative_result_dir']; done=read(result/'DRIVER_DONE.json')
        base=ROOT/f'outputs/pipeline/{phase}/remote_specs'; spec=read(base/(item['task_id']+'.json'))
        rawplan=read(base/(item['task_id']+'.raw_plan.json'))
        for source in done['merged']['sources']:
            cp=local_path(source['commit_path'],Path(rawplan['root']))
            assert sha(cp)==source['commit_sha256']
            commit=read(cp);success=read(cp.parents[2]/'SUCCESS.json')
            scenarios=read(local_path(success['lane_scenarios_path'],Path(rawplan['root'])))
            rows=join_chain_commit(commit,scenarios,spec,item,
                None if expected_panels is None else expected_panels[item['batch']]['layout'])
            for row in rows:
                key=(row['cid'],row['batch'],row['lane']);assert key not in seen;seen.add(key)
                banks.setdefault(row['cid'],[]).append(row)
    for rows in banks.values():analysis().validate_bank(rows,64,chain=True)
    return banks,proofs


def cost_report():
    """Canonical W2 files only; missing counters remain unknown, never measured zero."""
    ledger=read(OUT/'RESERVATIONS.json');sources=[]
    for phase,entry in ledger['phases'].items():
        for item in entry['tasks']:
            base=ROOT/item['relative_result_dir'];cp=base/'costs.json';rp=base/'raw_initialization_costs.json'
            row=dict(task_id=item['task_id'],phase=phase,canonical_host='wulab2',mirror_not_new_cost=True,
                cap=item['cap'],raw_cap=item['raw_cap'],counter_path=str(cp),raw_path=str(rp))
            if cp.exists()and rp.exists():
                c,r=read(cp),read(rp);row.update(counter_sha256=sha(cp),raw_sha256=sha(rp),
                    confirmed=c['physical_transitions_confirmed'],reserved=c['physical_transitions_reserved'],
                    raw_confirmed=r['raw_physics_lane_steps_confirmed'],raw_reserved=r['raw_physics_lane_steps_reserved'],
                    status=c['status'],gradient_updates=c['gradient_updates'])
                assert 0<=row['confirmed']<=row['reserved']<=item['cap']
                assert 0<=row['raw_confirmed']<=row['raw_reserved']<=item['raw_cap']
            else:row.update(status='UNKNOWN_COUNTER_NOT_COLLECTED',confirmed=None,reserved=None,raw_confirmed=None,raw_reserved=None)
            sources.append(row)
    complete=all(x['confirmed']is not None for x in sources)
    totals={k:sum(x[k]for x in sources)if complete else None for k in('confirmed','reserved','raw_confirmed','raw_reserved')}
    report=dict(sources=sources,totals=totals,all_counters_present=complete,control_cap=755200,raw_cap=107520,
        declared_control_reservation=sum(x['control_cap']for x in ledger['phases'].values()),
        declared_raw_reservation=sum(x['raw_cap']for x in ledger['phases'].values()),new_training=0,new_updates=0,
        uncertainty_note='reserved-confirmed is paid unresolved exposure, not refunded or imputed zero')
    if complete:assert totals['reserved']<=755200 and totals['raw_reserved']<=107520
    atomic(OUT/'ACTUAL_COSTS.json',report);return report


def publish_p1(p1result,rows):
    target=OUT/'P1_reports'
    if target.exists():
        manifest=read(target/'REPORT_MANIFEST.json')
        assert manifest['source_sha256']==ANALYSIS_SHA
        for name,digest in manifest['files'].items(): assert sha(target/name)==digest
        return
    native={m:{cid:rs for cid,rs in rows.get(m,{}).items()if not cid.endswith('_raw_control')}for m in('open','pick')}
    analysis().write_pilot_report(ROOT,dict(p1result,status=p1result.get('gate',{}).get('status',p1result.get('status'))),native)


def negative_report(p1result,main=None):
    if (OUT/'P1_NATIVE_ROWS.json').exists():
        rows=read(OUT/'P1_NATIVE_ROWS.json')
        publish_p1(p1result,rows)
    elif main is not None and (OUT/'P1_SMOKE_RESULT.json').exists():
        # Smoke completion was atomically sealed by the frozen P1 owner. Read
        # those closed native cases only; no new rollout or inference occurs.
        smoke=read(OUT/'PLAN_P1.json')['stages']['smoke']['phase']
        rows,_=pilot().collect_phase(main,smoke);publish_p1(p1result,rows)
    else:
        # Early construction/smoke failure is an implementation result, not a no-tradeoff experiment.
        target=OUT/'P1_reports';target.mkdir(exist_ok=False)
        for lang,body in [('ZH','P1未形成完整32回合组件表：实施或运行检查未通过，未提交P2或VAL。不能据此判断不存在trade-off。'),
                          ('EN','P1 lacks complete32episode component banks. An implementation/runtime check stopped the run. NoP2/VAL was submitted; no inference of absent trade-offs is justified.')]:
            (target/f'REPORT_{lang}.md').write_text(body+'\n')
        freeze(target/'P1_FIXED_GATE_RESULT.json',p1result)
    state('PILOT_NEGATIVE'if p1result.get('gate',{}).get('status')=='PILOT_NEGATIVE'else'P1_CHECK_STOP',
        reason=p1result.get('gate',{}).get('status',p1result.get('status')),all_later_phases_not_submitted=True)


def run(admission_sha):
    plan=verify(admission_sha)
    assert read(OUT/'STATE.json')['phase']=='PREPARED_NOT_LAUNCHED', 'One bounded full coordinator attempt'
    main,driver=pilot().dependencies();a=analysis();phase=pilot().module('wp10_frozen_library_selection',HERE/'phase_analysis.py')
    p1result=wait_p1(plan)
    if not p1result.get('gate',{}).get('passed'):
        negative_report(p1result,main);cost_report();return
    p1rows=read(OUT/'P1_NATIVE_ROWS.json');verify(admission_sha)
    publish_p1(p1result,p1rows)
    state('P2_PREPARING')
    specs=[(m,b,pilot().native_spec(m,b,[c for c in pilot().candidate_configs(m)if not c.endswith('_raw_control')]))
           for m in('open','pick')for b in(2,3)]
    p2,items=build_phase(main,driver,'P2',specs,plan)
    state('P2_RUNNING');pilot().submit_phase(main,p2,plan);pilot().wait_phase(main,p2,plan)
    extra,proofs=pilot().collect_phase(main,p2);banks=merge_native(p1rows,extra)
    native={m:{c:rs for c,rs in bs.items()if not c.endswith('_raw_control')}for m,bs in banks.items()}
    for groups in native.values():
        for rs in groups.values():a.validate_bank([a._native(r)for r in rs],64)
    library={m:phase.select_library(m,groups)for m,groups in native.items()}
    graph=phase.sparse_graph(library['open']['selected_candidate_ids'],library['pick']['selected_candidate_ids'])
    freeze(OUT/'P2_NATIVE_ROWS.json',native);freeze(OUT/'P2_LIBRARY.json',library);freeze(OUT/'P3_GRAPH.json',graph)
    if graph['status']!='FIXED_METADATA_DESIGN':
        freeze(OUT/'STRUCTURAL_STOP.json',dict(status=graph['status'],graph=graph,
            no_degree_relaxation=True,no_P3_or_VAL_submitted=True))
        (OUT/'STRUCTURAL_STOP_ZH.md').write_text('P2库选择后至少一个模块只剩一个符合原规则的方案，无法构建预先规定的双邻接稀疏图。保留P1/P2全部费用和结果，未降低图度数、未提交P3或VAL。这是结构门槛停止，不证明所有组合不存在取舍。\n')
        (OUT/'STRUCTURAL_STOP_EN.md').write_text('The frozen P2 library left a singleton module, so the predeclared degree-two sparse graph is unsupported. AllP1/P2 observations and costs remain; no graph degree was relaxed and noP3/VAL was submitted. This structural stop is not proof that no composition trade-off exists.\n')
        state('STRUCTURAL_STOP',reason=graph['status']);cost_report();return
    verify(admission_sha)
    cids=[e['combination_id']for e in graph['edges']]
    p3,items=build_phase(main,driver,'P3',[('chain',b,chain_spec(cids,b))for b in range(4)],plan)
    state('P3_RUNNING');pilot().submit_phase(main,p3,plan);pilot().wait_phase(main,p3,plan)
    chains,proofs=collect_chain(main,p3);freeze(OUT/'P3_CHAIN_ROWS.json',chains)
    # Rules are sealed before invoking any query computation. Choices are then frozen before VAL metadata.
    verify(admission_sha)
    freeze(OUT/'PLAN_P4.json',dict(protocol='wp10-P4-TRAIN-only-rules-v1',created_utc=now(),
        plan_full_sha256=sha(OUT/'PLAN_FULL.json'),rules=plan['P4'],analysis_sha256=ANALYSIS_SHA,
        inputs={str(OUT/name):sha(OUT/name)for name in('P2_NATIVE_ROWS.json','P2_LIBRARY.json','P3_GRAPH.json','P3_CHAIN_ROWS.json')},
        VAL_panels_or_tasks_created=False))
    state('P4_TRAIN_FREEZE')
    frozen=a.freeze_analysis(chains,native,library,graph=graph)
    frozen.update(frozen_utc=now(),plan_sha256=sha(OUT/'PLAN_P4.json'),plan_p4_sha256=sha(OUT/'PLAN_P4.json'),
        analysis_sha256=ANALYSIS_SHA,full_plan_sha256=sha(OUT/'PLAN_FULL.json'))
    a.write_train_outputs(ROOT,frozen);freeze(OUT/'FROZEN_CHOICES.json',frozen)
    # Root has pre-authorized only these deterministic freeze rules and caps.
    verify(admission_sha);tool=pilot().module('wp10_frozen_disjoint_VAL_panels',HERE/'val_panels.py')
    panels=tool.prepare(ROOT,OUT/'FROZEN_CHOICES.json',sha(OUT/'FROZEN_CHOICES.json'),
        plan_p4_sha256=sha(OUT/'PLAN_P4.json'),wp10a_manifest_path=plan['P5']['wp10a_manifest_path'],
        wp10a_manifest_sha256=plan['P5']['wp10a_manifest_sha256'])
    cids=frozen['validation_combinations'];assert 0<len(cids)<=16
    records=[('chain',b['batch'],chain_spec(cids,b['batch'],panel=b['local_panel_path'],
        spawn=panels['spawn_bank_path'],seed=b['seed'],split='test'))for b in panels['batches']]
    p5,items=build_phase(main,driver,'P5',records,plan)
    # Choice and new panel hashes form explicit prospective input bindings.
    freeze(OUT/'P5_PROSPECTIVE_FREEZE.json',dict(frozen_choices_sha256=sha(OUT/'FROZEN_CHOICES.json'),
        panels_manifest_sha256=sha(OUT/'panels/PANELS_MANIFEST.json'),plan_p5_sha256=sha(OUT/'PLAN_P5.json'),
        combinations=cids,created_before_P5_submission=True))
    state('P5_RUNNING');pilot().submit_phase(main,p5,plan);pilot().wait_phase(main,p5,plan)
    vals,proofs=collect_chain(main,p5,{b['batch']:b for b in panels['batches']})
    assert set(vals)==set(frozen['validation_combinations'])
    assert sha(OUT/'FROZEN_CHOICES.json')==read(OUT/'P5_PROSPECTIVE_FREEZE.json')['frozen_choices_sha256']
    freeze(OUT/'P5_VAL_ROWS.json',vals);cost_report();state('P6_SCORING')
    result=a.score_validation(vals,frozen,B=2000)
    freeze(OUT/'RESULTS.json',result);state('COMPLETE_SCORED',results_sha256=sha(OUT/'RESULTS.json'),
        frozen_choices_sha256=sha(OUT/'FROZEN_CHOICES.json'))
    a.render(ROOT)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('inspect','prepare','run'),nargs='?',default='inspect')
    parser.add_argument('--execute',action='store_true');parser.add_argument('--admission-sha256')
    args=parser.parse_args()
    if args.command=='inspect':
        print(json.dumps(dict(status='SOURCE_ONLY_NOT_LAUNCHED',source_sha256=sha(__file__),
            analysis_frozen=ANALYSIS_SHA!='PENDING_FROZEN_ANALYSIS',new_Env=0)))
    elif args.command=='prepare': print(json.dumps(prepare()))
    else:
        assert args.execute and args.admission_sha256, 'Root admission and explicit execute required'
        try:run(args.admission_sha256)
        except BaseException as exc:
            atomic(OUT/'FULL_ERROR.json',dict(utc=now(),error=repr(exc),all_paid_and_uncertain_preserved=True,no_auto_retry=True))
            state('STOPPED_PARTIAL',error=repr(exc));raise
