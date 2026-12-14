#!/usr/bin/env python3
"""New Close-centered study; unchanged reviewed ev6 physical evaluator/worker."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, copy, hashlib, importlib.util, json, math, os, sys, time

R=Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE=Path(__file__).resolve().parent
OUT=R/'outputs/next_plan_20261207_v1'
CONTROL=OUT/'close_center'
MAIN=R/'work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
MAIN_SHA='2349854158e6cf63fed72a72a3bfd087ae8f5ce46a9bb0b8704e0214a053c09c'
QUICK=R/'work/localquick_20261206_v1/coordinator.py'
QUICK_SHA='9ef20ea34ddbbee93209fca3fefe8eabaaebfcbb40983dc1acbc308ef675e86c'
ADOPTION_SHA='b52cf50accf0489ee5332d3c93e8912ded1770ef74a6e2a79942aeb56bc40313'
PHASE_CAL='ev6_next_closecenter_s7000_calibration'
PHASE_FINAL='ev6_next_closecenter_s7000_final'
DEADLINE=datetime.fromisoformat('2026-12-13T09:34:27.239513+00:00').timestamp()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def deps():
    assert sha(MAIN)==MAIN_SHA and sha(OUT/'ADOPTION.json')==ADOPTION_SHA
    assert sha(QUICK)==QUICK_SHA
    # Reuse the already reviewed, idempotent large-SSH-argument stdin adaptor.
    load('nextplan_pinned_transport_adaptor',QUICK).install_transport(R)
    return load('nextplan_pinned_main',MAIN)
def freeze(p,x):
    p=Path(p);raw=(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists(): assert p.read_bytes()==raw, str(p)
    else:
        with p.open('xb') as f:f.write(raw)
def atomic(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)+'\n');os.replace(t,p)
def now(): return datetime.now(timezone.utc).isoformat()

def subset(catalog,physical,policies):
    prefix={'open':'open_original','pick':'pick_original','place':'place_original'}
    keep=[c for c in physical if all(c['choices'][k]==v for k,v in prefix.items())]
    assert len(keep)==4 and {c['choices']['close'] for c in keep}=={'close_original','close_control_s7000','close_fast_s7000','close_gentle_s7000'}
    ids={c['combination_id'] for c in keep}
    used=set(v for c in keep for v in c['choices'].values())
    cat=copy.deepcopy(catalog);cat['combinations']=[c for c in catalog['combinations'] if c['combination_id'] in ids]
    cat['modules']=[dict(m,candidates=[c for c in m['candidates'] if c['candidate_id'] in used]) for m in cat['modules']]
    cat['scope']='Close-centered eight-stage bowl slice: fixed original navigation/Open/Pick/Place; four Close implementations'
    return cat,keep,{k:v for k,v in policies.items() if k in used}

def balanced_order(plans,salt):
    groups={}
    for p in plans: groups.setdefault(p['build_config_name'],[]).append(p)
    key=lambda s:hashlib.sha256((salt+'|'+s).encode()).hexdigest()
    scenes=sorted(groups,key=key)
    for scene in scenes:groups[scene].sort(key=lambda p:key(scene+'|'+p['init_config_name']))
    return [groups[s][i] for i in range(max(map(len,groups.values()))) for s in scenes if i<len(groups[s])]

def prepare_panels():
    prep=load('nextplan_metadata_prepare',R/'work/source_v1/codesign_hab/prepare.py')
    source=R/'work/assets/data/scene_datasets/replica_cad_dataset/rearrange/task_plans/set_table/sequential/val/all.json'
    native=read(source);old=read(R/'outputs/prepared_frozen/panels/final.json')
    oldids={p['init_config_name'] for p in old['plans']}
    remaining=[p for p in native['plans'] if p['init_config_name'] not in oldids]
    manifest={'selection':'metadata-only SHA256scene roundrobin; no outcomes','source_sha256':sha(source),'old64_excluded':sorted(oldids),'new_panels':{}}
    for family in ('local_supplement','close_center'):
        salt='next-plan-20261207-v1-'+family
        chosen=balanced_order(remaining,salt)[:64];assert len(chosen)==64
        ids={p['init_config_name'] for p in chosen};assert len(ids)==64 and not (ids&oldids)
        remaining=[p for p in remaining if p['init_config_name'] not in ids]
        rec=[]
        for batch in range(4):
            panel={'dataset':native['dataset'],'plans':[prep.bowl_prefix(p) for p in chosen[16*batch:16*(batch+1)]]}
            path=CONTROL/'panels'/f'{family}_val_{batch}.json';freeze(path,panel)
            rec.append({'batch':batch,'path':str(path),'sha256':sha(path),'initial_ids':[p['init_config_name'] for p in panel['plans']]})
        manifest['new_panels'][family]=rec
    freeze(CONTROL/'PANELS_MANIFEST.json',manifest)
    return manifest

def specs_for(split,catalog,physical,policies,panels):
    phase=PHASE_CAL if split=='calibration' else PHASE_FINAL
    result=[]
    for batch in range(4):
        host='w2' if batch%2==0 else 'w1'
        panel=(R/'outputs/prepared_frozen/panels/batches/calibration_000.json') if split=='calibration' else Path(panels['new_panels']['close_center'][batch]['path'])
        tid=f'ev6_next_closecenter_s7000_{"cal" if split=="calibration" else "test"}_b{batch}'
        spec={'mode':'chain','env_id':'SequentialTask-v0','split':split,'task_plan_fp':str(panel),'num_envs':16,
              'seed':188000+batch if split=='calibration' else 288000+batch,'policies':policies,'combinations':physical,'repeats':1,
              'horizon':5000,'transition_cap':320000,'wall_seconds':24*3600,
              'env_kwargs':{'task_cfgs':{'navigate':{'horizon':1000,'ignore_arm_checkers':True}}}}
        result.append((phase,tid,spec,host))
    return result

def write_phase(main,split,catalog,physical,policies,panels):
    inventory=[];queues={'w1':[],'w2':[]}
    for phase,tid,spec,host in specs_for(split,catalog,physical,policies,panels):
        task=main.write_eval(R,phase,tid,spec,host);queues[host].append(task)
        inventory.append({'family':'full','seed':7000,'phase':phase,'task_id':tid,'host':host,
                          'relative_result_dir':f'outputs/pipeline/{phase}/results/{tid}','cap':320000,'planned_combinations':4,'episodes_per_combination':16})
    for host,queue in queues.items():main.freeze(R/f'outputs/pipeline/{phase}/queue_{host}.json',{'tasks':queue})
    main.freeze(R/f'outputs/pipeline/{phase}/INVENTORY.json',{'tasks':inventory,'allocated_cap':1280000,'new_plan':'Closecenter WP4 only'})
    return inventory

def sync_new_inputs(main):
    # Old main.upload_phase intentionally knows only its original panel paths.
    # Upload our NEW immutable metadata explicitly, never replacing older inputs.
    paths=[CONTROL/'CATALOGUE.json',CONTROL/'PANELS_MANIFEST.json',*sorted((CONTROL/'panels').glob('*.json'))]
    code="import sys,hashlib;from pathlib import Path;p=Path(sys.argv[1]);v=bytes.fromhex(sys.argv[2]);assert hashlib.sha256(v).hexdigest()==sys.argv[3];p.parent.mkdir(parents=True,exist_ok=True);assert not p.exists() or p.read_bytes()==v,'newplan remote metadata differs';p.write_bytes(v)"
    for p in paths:
        target=Path(main.REMOTE_ROOT)/p.relative_to(R)
        main.remote_python(code,[str(target),p.read_bytes().hex(),sha(p)])

def prepare():
    main=deps();main.require_adoption(R)
    old=read(R/'outputs/evaluation_ev6/main/STATE.json')
    cat,physical,policies=subset(*main.catalog_for(R,7000,old['studies']['full_s7000']['available'],'full'))
    panels=prepare_panels()
    freeze(CONTROL/'CATALOGUE.json',cat);freeze(CONTROL/'PHYSICAL_COMBINATIONS.json',physical);freeze(CONTROL/'POLICIES.json',policies)
    plan={'protocol':'next-plan-closecenter-v1','source_sha256':sha(__file__),'main_sha256':MAIN_SHA,'quick_transport_adaptor_sha256':QUICK_SHA,'adoption_sha256':ADOPTION_SHA,
          'created_from_user_plan_sha256':read(OUT/'ADOPTION.json')['user_plan_sha256'],'catalogue_sha256':sha(CONTROL/'CATALOGUE.json'),
          'panels_manifest_sha256':sha(CONTROL/'PANELS_MANIFEST.json'),'seed':7000,'calibration_cap':1280000,'final_cap':1280000,
          'four_candidates_per_batch':4,'episodes_per_candidate_per_split':64,'new_training':0,'no_new_VAL_before_selection':True,
          'query_rule':read(OUT/'ADOPTION.json')['WP4_query_rule'],'hypothesis':read(OUT/'ADOPTION.json')['WP4_core_hypothesis'],
          'deadline_epoch':min(DEADLINE,time.time()+24*3600)}
    # Prospective walltime is frozen on the first prepare; idempotent reruns retain it.
    if (CONTROL/'PLAN.json').exists():plan['deadline_epoch']=read(CONTROL/'PLAN.json')['deadline_epoch']
    freeze(CONTROL/'PLAN.json',plan)
    inv=write_phase(main,'calibration',cat,physical,policies,panels)
    if not (CONTROL/'STATE.json').exists():atomic(CONTROL/'STATE.json',{'phase':'LAUNCH_CALIBRATION','calibration_inventory':inv,'created_utc':now(),'plan_sha256':sha(CONTROL/'PLAN.json')})
    print(json.dumps({'status':'PREPARED_ONLY','calibration_tasks':4,'calibration_cap':1280000,'final_not_created':True,'plan_sha256':sha(CONTROL/'PLAN.json')}))

def query_grid(eps,quantile):
    good=[e for e in eps if e.success]
    if good:
        ds=[math.ceil(quantile([e.duration for e in good],.5)),5000]
        cs=[quantile([e.contact for e in good],q) for q in (.25,.5,.75)]
        provenance='TRAIN Original successfultotalresources only; narrowTceilmedian,wide5000'
    else:
        ds=[3000,5000];cs=[10000,25000,50000];provenance='predeclared fallback: no Original calibration success'
    return {'provenance':provenance,'pmin':.5,'queries':[{'query_id':f'D{i}_C{j}','duration_budget':d,'contact_budget':c,'pmin':.5} for i,d in enumerate(ds) for j,c in enumerate(cs)]}

def collect(main,inventory,dest,split):
    for item in inventory:main.gather_one(R,item)
    paths=[R/i['relative_result_dir']/'episodes.csv' for i in inventory]
    stages=[R/i['relative_result_dir']/'stages.csv' for i in inventory]
    main.merge_csv(paths,dest/'episodes.csv');main.merge_csv(stages,dest/'stages.csv')
    compose,_=main.imports(R);groups,audit=compose.load_episodes(dest/'episodes.csv',split)
    assert len(groups)==4 and all(len(es)==64 for es in groups.values())
    accounting=main.numeric_stage_audit(dest/'stages.csv',split,groups)
    assert not accounting['mismatches'] and not accounting['missing'],accounting
    return compose,groups,audit,accounting

def run(execute):
    assert execute,'Explicit --execute required';main=deps();plan=read(CONTROL/'PLAN.json')
    assert plan['source_sha256']==sha(__file__) and sha(CONTROL/'PANELS_MANIFEST.json')==plan['panels_manifest_sha256']
    state=read(CONTROL/'STATE.json');assert state['plan_sha256']==sha(CONTROL/'PLAN.json')
    while time.time()<plan['deadline_epoch']:
        try:
            if state['phase']=='LAUNCH_CALIBRATION':
                sync_new_inputs(main);main.launch_phase(R,PHASE_CAL,True);state['phase']='WAIT_CALIBRATION';atomic(CONTROL/'STATE.json',state)
            if state['phase']=='WAIT_CALIBRATION':
                snaps={h:main.snapshot(R,h,f'outputs/pipeline/{PHASE_CAL}/queue_{h}.json') for h in ('w1','w2')}
                if all(main.all_terminal(v) for v in snaps.values()):
                    assert all(row['state']=='completed' for v in snaps.values() for row in v['tasks']), 'Terminal incompletecalibration; no reselection'
                    compose,groups,audit,account=collect(main,state['calibration_inventory'],CONTROL/'calibration','calibration')
                    original='open_original|pick_original|place_original|close_original'
                    queries=query_grid(groups[original],compose.quantile)
                    cat=compose.load_catalog(CONTROL/'CATALOGUE.json');selection=compose.select_queries(cat,groups,queries['queries'],min_episodes=64)
                    physical=read(CONTROL/'PHYSICAL_COMBINATIONS.json')
                    selection['baselines']={c['choices']['close']:{'combination_id':c['combination_id'],'status':'selected_fixed_before_VAL'} for c in physical}
                    selection.update(query_catalog=queries,calibration_audit=audit,stage_accounting=account,core_hypothesis=plan['hypothesis'],VAL_used=False)
                    freeze(CONTROL/'selection/FROZEN_QUERIES.json',queries);freeze(CONTROL/'selection/FROZEN_SELECTION.json',selection)
                    barrier={'selection_sha256':sha(CONTROL/'selection/FROZEN_SELECTION.json'),'queries_sha256':sha(CONTROL/'selection/FROZEN_QUERIES.json'),
                             'calibration_barriers':snaps,'new_VAL_not_created_at_freeze':True,'frozen_utc':now(),'hypothesis_not_enforced':True}
                    freeze(CONTROL/'selection/SELECTION_BARRIER.json',barrier)
                    state['selection_barrier']=barrier;state['phase']='CREATE_FINAL';atomic(CONTROL/'STATE.json',state)
            if state['phase']=='CREATE_FINAL':
                assert sha(CONTROL/'selection/FROZEN_SELECTION.json')==state['selection_barrier']['selection_sha256']
                state['final_inventory']=write_phase(main,'test',read(CONTROL/'CATALOGUE.json'),read(CONTROL/'PHYSICAL_COMBINATIONS.json'),read(CONTROL/'POLICIES.json'),read(CONTROL/'PANELS_MANIFEST.json'))
                state['phase']='LAUNCH_FINAL';atomic(CONTROL/'STATE.json',state)
            if state['phase']=='LAUNCH_FINAL':
                sync_new_inputs(main);main.launch_phase(R,PHASE_FINAL,True);state['phase']='WAIT_FINAL';atomic(CONTROL/'STATE.json',state)
            if state['phase']=='WAIT_FINAL':
                snaps={h:main.snapshot(R,h,f'outputs/pipeline/{PHASE_FINAL}/queue_{h}.json') for h in ('w1','w2')}
                if all(main.all_terminal(v) for v in snaps.values()):
                    assert all(row['state']=='completed' for v in snaps.values() for row in v['tasks']), 'Terminal incompleteVAL; preserve missing'
                    assert sha(CONTROL/'selection/FROZEN_SELECTION.json')==state['selection_barrier']['selection_sha256']
                    compose,groups,audit,account=collect(main,state['final_inventory'],CONTROL/'test','test')
                    result=compose.evaluate_frozen(read(CONTROL/'selection/FROZEN_SELECTION.json'),groups)
                    result.update(test_audit=audit,stage_accounting=account,new_panel_sha256=plan['panels_manifest_sha256'],status='actual_frozen_new_VAL_complete')
                    freeze(CONTROL/'RESULTS.json',result);state['phase']='REPORTED';atomic(CONTROL/'STATE.json',state);return
            state['last_poll_utc']=now();state.pop('last_error',None);atomic(CONTROL/'STATE.json',state)
        except Exception as e:
            state['last_error']=repr(e);state['last_error_utc']=now();atomic(CONTROL/'STATE.json',state)
            # Fail closed after any physical closure/schema/selection error. Network
            # resumption is an explicit operation, never automatic unboundedretry.
            raise
        time.sleep(30)
    state['phase']='DEADLINE_PARTIAL';atomic(CONTROL/'STATE.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--execute',action='store_true');a=p.parse_args()
    prepare() if a.command=='prepare' else run(a.execute)
