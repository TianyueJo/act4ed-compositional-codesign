#!/usr/bin/env python3
"""Freeze TRAIN query choices/forecasts, then evaluate on new unused VAL tasks."""
from pathlib import Path
import argparse, copy, importlib.util, json, math, sys, time

R=Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('supplement_close_helpers',HERE/'close_center.py')
cc=importlib.util.module_from_spec(sp);sp.loader.exec_module(cc)
assert cc.sha(HERE/'close_center.py')=='3b017fbc1fc3b92916cf09f2272bd24d6cafea7b889abd6984d88f483388007f'
OUT=R/'outputs/next_plan_20261207_v1/local_supplement'
FORECAST_SOURCE='work/wp2_newquery_prediction_freeze_20261207_v1/forecast.py'
FORECAST_SOURCE_SHA='1c2998fb3716995dc6f421c1730d92971a8013251f213019c5d53df98176f2c8'
FORECAST_PLAN='work/wp2_newquery_prediction_freeze_20261207_v1/PLAN_v2.json'
FORECAST_PLAN_SHA='ca41fe81a3a7fabdd7ac527f1e2cef2a88e5dc0596ba344e19d14a9f7df888ef'
FORECAST_MODELS=('native_independent_joint','pooled_pick_joint',
                 'prefix_resources_knn','prefix_resources_plus_interface_knn')

def validate_forecast(root,seed,sourcepath,cataloguepath):
    """Read-only admission: the exact prospective TRAIN forecast, not a placeholder."""
    def need(value,message):
        if not value:raise ValueError('Forecast admission: '+message)
    root=Path(root)
    need(seed in (7000,7001),'unsupported seed')
    sourcepath=Path(sourcepath);cataloguepath=Path(cataloguepath)
    forecastpath=root/f'outputs/wp5_forecast_freeze_20261207_v1/seed{seed}/FROZEN_PREDICTIONS.json'
    need(forecastpath.is_file(),'freeze predictions before any new VAL preparation')
    need(cc.sha(root/FORECAST_SOURCE)==FORECAST_SOURCE_SHA,'source bytes changed')
    need(cc.sha(root/FORECAST_PLAN)==FORECAST_PLAN_SHA,'PLAN bytes changed')
    cfg=cc.read(root/FORECAST_PLAN)
    for relative,digest in cfg['source_and_query_pins'].items():
        rel=Path(relative)
        need(not rel.is_absolute() and '..' not in rel.parts,'invalid dependency path')
        need(cc.sha(root/rel)==digest,'pinned dependency changed: '+relative)
    source=cc.read(sourcepath);catalogue=cc.read(cataloguepath);f=cc.read(forecastpath)
    query_sha=cc.sha(sourcepath)
    need(cfg['source_and_query_pins'].get(str(sourcepath.relative_to(root)))==query_sha,'query not pinned by PLAN')
    need(f.get('protocol')=='wp2-newquery-prediction-freeze-v1','protocol')
    need(f.get('status')=='FROZEN_BEFORE_NEW_INDEPENDENT_VAL','status')
    need(type(f.get('study_seed')) is int and f['study_seed']==seed,'wrong seed')
    need(f.get('source_sha256')==FORECAST_SOURCE_SHA and f.get('plan_sha256')==FORECAST_PLAN_SHA,'source/PLAN identity')
    need(f.get('query_source_sha256')==query_sha,'query hash')
    need(f.get('query_source_path')==str(sourcepath),'query path')
    need(source.get('status')=='FROZEN_TRAIN_ONLY_FUTURE_INDEPENDENT_VAL_REQUIRED'
         and source.get('old_queries_and_VAL_unchanged') is True,'TRAIN query scope')
    queries=[dict(query_id=q['id'],D=q['D'],C=q['C'],p_min=q['p_min']) for q in source['queries']]
    need(len(queries)==18 and len({q['query_id'] for q in queries})==18,'18 unique queries required')
    need(f.get('queries')==queries,'query identities/resources/thresholds changed')
    need(f.get('old_VAL_read') is False and f.get('new_VAL_read') is False,'VAL scope')
    need(all(type(f.get(k)) is int and f[k]==0 for k in
             ('new_environment_interactions','new_policy_inference','new_updates')),'nonzero or missing forecast cost')
    need(f.get('models')==list(FORECAST_MODELS),'model identities')
    need(f.get('training_provenance',{}).get('catalogue_sha256')==cc.sha(cataloguepath),'catalogue hash')
    combos={c['combination_id']:c['choices'] for c in catalogue['combinations']}
    need(len(combos)==len(catalogue['combinations'])==16,'16 unique catalogue combinations')
    rows=f.get('predictions')
    need(isinstance(rows,list) and len(rows)==64,'16x4 prediction rows required')
    expected={(cid,'M'+str(i)) for cid in combos for i in range(4)};seen=set()
    query_ids={q['query_id'] for q in queries};coverage={m:0 for m in ('M0','M1','M2','M3')}
    for row in rows:
        key=(row.get('combination_id'),row.get('model_label'))
        need(key in expected and key not in seen,'missing/duplicate/unknown combination-model identity')
        seen.add(key);cid,label=key;prediction=row.get('prediction',{})
        need(prediction.get('model')==FORECAST_MODELS[int(label[1])],'row model identity')
        need(row.get('open_candidate_id')==combos[cid]['open'] and
             row.get('pick_candidate_id')==combos[cid]['pick'],'row candidate identity')
        need(row.get('target_own_chain_prefix_used') is False and
             row.get('reference_outcomes_scored') is False,'forecast fitting/scoring scope')
        probabilities=prediction.get('probabilities')
        if probabilities is not None:
            need(isinstance(probabilities,dict) and set(probabilities)==query_ids,'probability query identities')
            need(all(type(p) in (int,float) and math.isfinite(p) and -1e-12<=p<=1+1e-12
                     for p in probabilities.values()),'invalid probability')
            coverage[label]+=1
    need(seen==expected,'incomplete 16x4 prediction identities')
    need(f.get('coverage')==coverage,'coverage/abstention mismatch')
    return {'forecast_sha256':cc.sha(forecastpath),'source_sha256':FORECAST_SOURCE_SHA,
            'plan_sha256':FORECAST_PLAN_SHA,'query_sha256':query_sha,'study_seed':seed,
            'queries':18,'combinations':16,'models':list(FORECAST_MODELS),'prediction_rows':64,
            'coverage':coverage,'validation':'metadata_only_before_any_new_VAL_task'}

def converted(source):
    rows=[]
    for q in source['queries']:
        primary=q['choices']['screen_n16']['choice'];sensitivity=q['choices']['shortlist_n64']['choice']
        rows.append({'query':{'query_id':q['id'],'duration_budget':q['D'],'contact_budget':q['C'],'pmin':q['p_min']},
                     'selected':None if primary is None else {'combination_id':primary['cid'],'TRAIN_summary':primary},
                     'shortlist64_sensitivity':None if sensitivity is None else {'combination_id':sensitivity['cid'],'TRAIN_summary':sensitivity}})
    assert len(rows)==18 and len({x['query']['query_id'] for x in rows})==18
    bases=source['required_baseline_candidates']
    assert len(bases)==4 and len(set(bases))==4
    ids={x for q in rows for x in [q['selected']['combination_id'] if q['selected'] else None,q['shortlist64_sensitivity']['combination_id'] if q['shortlist64_sensitivity'] else None] if x}
    return rows,sorted(ids|set(bases))

def plan_prepare(seed):
    own=OUT/f'seed{seed}'
    sourcepath=R/f'outputs/wp2_feasibility_surface_20261207_v1/seed{seed}/FROZEN_NEW_QUERIES.json'
    forecastpath=R/f'outputs/wp5_forecast_freeze_20261207_v1/seed{seed}/FROZEN_PREDICTIONS.json'
    cataloguepath=R/f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json'
    forecast_admission=validate_forecast(R,seed,sourcepath,cataloguepath)
    main=cc.deps();own.mkdir(parents=True,exist_ok=True)
    source=cc.read(sourcepath);queries,ids=converted(source)
    catalogue=cc.read(cataloguepath)
    combos=[c for c in catalogue['combinations'] if c['combination_id'] in ids]
    assert len(combos)==len(ids) and 4<=len(ids)<=16
    used={p for c in combos for p in c['choices'].values()}
    policies={c['candidate_id']:{'config':c['config'],'checkpoint':c['checkpoint']} for m in catalogue['modules'] for c in m['candidates'] if c['candidate_id'] in used}
    selection={'queries':queries,'baselines':{cid:{'combination_id':cid,'status':'fixed_same_variant_baseline'} for cid in source['required_baseline_candidates']},
               'primary_rule':'all16balancedSCREEN16','sensitivity_rule':'previously selected shortlist64 only, separate comparison',
               'source_queries_sha256':cc.sha(sourcepath),'frozen_forecast_path':str(forecastpath),'frozen_forecast_sha256':cc.sha(forecastpath),
               'forecast_admission':forecast_admission,
               'old_VAL_not_read_or_reused':True,'new_VAL_not_yet_created':True}
    cc.freeze(own/'FROZEN_SELECTION.json',selection)
    panels=cc.read(cc.CONTROL/'PANELS_MANIFEST.json')
    barrier={'selection_sha256':cc.sha(own/'FROZEN_SELECTION.json'),'forecasts_sha256':cc.sha(forecastpath),
             'panels_manifest_sha256':cc.sha(cc.CONTROL/'PANELS_MANIFEST.json'),'frozen_utc':cc.now(),
             'new_VAL_tasks_not_created_at_freeze':True,'not_preregistered_before_old_VAL':True,'original_four_queries_unchanged':True}
    if (own/'SELECTION_BARRIER.json').exists():
        previous=cc.read(own/'SELECTION_BARRIER.json');barrier['frozen_utc']=previous['frozen_utc']
    cc.freeze(own/'SELECTION_BARRIER.json',barrier)
    local=main.imports(R)[1];phase=f'ev6_next_local_supplement_s{seed}_final';inventory=[];tasks=[]
    for batch in range(4):
        panel=own/'panels'/f'local_new_val_{batch}.json'
        local.make_local_panel(Path(panels['new_panels']['local_supplement'][batch]['path']),main.native_open_path(R,'val'),panel,limit=16)
        tid=f'ev6_next_local_supplement_s{seed}_test_b{batch}'
        cap=len(combos)*16*400
        spec={'mode':'chain','env_id':'LocalDrawerRetrieval-v0','split':'test','task_plan_fp':str(panel),'spawn_data_fp':str(main.open_spawn(R,'val')),
              'num_envs':16,'seed':388000+1000*batch,'policies':policies,'combinations':combos,'repeats':1,'horizon':400,
              'transition_cap':cap,'wall_seconds':86400}
        tasks.append(main.write_eval(R,phase,tid,spec,'w2'))
        inventory.append({'family':'local','seed':seed,'phase':phase,'task_id':tid,'host':'w2',
                          'relative_result_dir':f'outputs/pipeline/{phase}/results/{tid}','cap':cap,
                          'planned_combinations':len(combos),'episodes_per_combination':16})
    for host in ('w1','w2'):main.freeze(R/f'outputs/pipeline/{phase}/queue_{host}.json',{'tasks':tasks if host=='w2' else []})
    main.freeze(R/f'outputs/pipeline/{phase}/INVENTORY.json',{'tasks':inventory,'allocated_cap':sum(x['cap'] for x in inventory),
                                                          'selection_sha256':barrier['selection_sha256'],'future_forecast_only_no_model_route_selection':True})
    plan={'source_sha256':cc.sha(__file__),'seed':seed,'phase':phase,'selection_barrier_sha256':cc.sha(own/'SELECTION_BARRIER.json'),
          'max_new_controls':sum(x['cap'] for x in inventory),'new_training':0,'separate_newVAL':True,'frozen_forecasts_before_VAL':True,
          'scope':'EmpiricalTRAINroute primary; shortlist64 sensitivity; M0-M3 forecast tested only on common measured candidate subset, not all16VAL',
          'deadline_epoch':min(cc.DEADLINE,time.time()+86400)}
    if (own/'PLAN.json').exists():plan['deadline_epoch']=cc.read(own/'PLAN.json')['deadline_epoch']
    cc.freeze(own/'PLAN.json',plan)
    if not (own/'STATE.json').exists():cc.atomic(own/'STATE.json',{'phase':'LAUNCH_FINAL','inventory':inventory,'created_utc':cc.now(),'plan_sha256':cc.sha(own/'PLAN.json')})
    print(json.dumps({'status':'PREPARED_ONLY','seed':seed,'combinations':len(combos),'new_controls_cap':plan['max_new_controls'],'forecast_pinned':True}))

def sync_inputs(main,own):
    code="import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v;p.write_bytes(v)"
    for p in sorted((own/'panels').glob('*.json')):
        main.remote_python(code,[str(Path(main.REMOTE_ROOT)/p.relative_to(R)),p.read_bytes().hex(),cc.sha(p)])

def run(seed,execute):
    assert execute;main=cc.deps();own=OUT/f'seed{seed}';plan=cc.read(own/'PLAN.json');state=cc.read(own/'STATE.json')
    assert plan['source_sha256']==cc.sha(__file__) and state['plan_sha256']==cc.sha(own/'PLAN.json')
    assert cc.sha(own/'SELECTION_BARRIER.json')==plan['selection_barrier_sha256']
    selection=cc.read(own/'FROZEN_SELECTION.json');barrier=cc.read(own/'SELECTION_BARRIER.json')
    assert cc.sha(own/'FROZEN_SELECTION.json')==barrier['selection_sha256'] and cc.sha(selection['frozen_forecast_path'])==barrier['forecasts_sha256']
    assert validate_forecast(R,seed,
        R/f'outputs/wp2_feasibility_surface_20261207_v1/seed{seed}/FROZEN_NEW_QUERIES.json',
        R/f'outputs/evaluation_ev6/localquick_v1/catalogues/local_s{seed}.json')==selection['forecast_admission']
    while time.time()<plan['deadline_epoch']:
        if state['phase']=='LAUNCH_FINAL':
            sync_inputs(main,own);main.launch_phase(R,plan['phase'],True);state['phase']='WAIT_FINAL';cc.atomic(own/'STATE.json',state)
        if state['phase']=='WAIT_FINAL':
            snaps={h:main.snapshot(R,h,f"outputs/pipeline/{plan['phase']}/queue_{h}.json") for h in ('w1','w2')}
            if all(main.all_terminal(x) for x in snaps.values()):
                assert all(t['state']=='completed' for x in snaps.values() for t in x['tasks']), 'Missing/partialVAL notcomplete'
                for item in state['inventory']:main.gather_one(R,item)
                main.merge_csv([R/i['relative_result_dir']/'episodes.csv' for i in state['inventory']],own/'test/episodes.csv')
                main.merge_csv([R/i['relative_result_dir']/'stages.csv' for i in state['inventory']],own/'test/stages.csv')
                compose,_=main.imports(R);groups,audit=compose.load_episodes(own/'test/episodes.csv','test')
                assert set(groups)=={c for c in selection['baselines']}|{q[k]['combination_id'] for q in selection['queries'] for k in ('selected','shortlist64_sensitivity') if q[k]}
                assert all(len(es)==64 for es in groups.values())
                accounting=main.numeric_stage_audit(own/'test/stages.csv','test',groups)
                assert not accounting['mismatches'] and not accounting['missing']
                assert cc.sha(own/'FROZEN_SELECTION.json')==barrier['selection_sha256']
                result=compose.evaluate_frozen(selection,groups)
                for q in selection['queries']:
                    chosen=q['shortlist64_sensitivity'];cid=chosen['combination_id'] if chosen else None
                    result['rows'].append({'query_id':q['query']['query_id'],'method':'shortlist64_sensitivity_not_primary','combination_id':cid,
                       'status':'observed' if cid else 'abstained','metrics':compose.query_stats(groups[cid],q['query']) if cid else None})
                result.update(phase='ACTUAL_NEW_VAL_RESULTS',audit=audit,stage_accounting=accounting,selection_sha256=barrier['selection_sha256'],
                              forecasts_sha256=barrier['forecasts_sha256'],no_test_reselection=True,statistics_pending_cluster_analysis=True)
                cc.freeze(own/'RESULTS.json',result);state['phase']='REPORTED';cc.atomic(own/'STATE.json',state);return
        state['last_poll_utc']=cc.now();cc.atomic(own/'STATE.json',state);time.sleep(30)
    state['phase']='DEADLINE_PARTIAL';cc.atomic(own/'STATE.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--seed',type=int,choices=[7000,7001],required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    plan_prepare(a.seed) if a.command=='prepare' else run(a.seed,a.execute)
