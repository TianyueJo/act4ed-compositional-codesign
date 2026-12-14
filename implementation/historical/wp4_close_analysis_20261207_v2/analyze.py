#!/usr/bin/env python3
"""Prepared-only, file-only descriptive Close analysis; default reads no outcomes."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,datetime,hashlib,importlib.util,json,math,random,statistics,sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PLAN_SHA='85910f2787bb6bbf9d8760ccf521eedad022684c9d380e3418fb7fae8e7fb85f'
CONTROL='outputs/next_plan_20261207_v1/close_center'
NATIVE_PHASE='ev6_aux_standalone_close_s7000_calibration'
NATIVE_TID='ev6_aux_standalone_close_s7000'
PINS={
 'compose':('work/source_v1/codesign_hab/compose.py','ef70e5e5a023702d770efb1b90ea53a9fa6373bd1c360c794be389bf14fa0e48'),
 'native':('work/offline_local_greedy_quick_v1/analyze.py','780f3cb330871e5e388b86fc25f5d851441c2b01fbde575c068cb3866945d61e'),
 'reader':('work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py','e789d7fd19576e7e84b4eed238a2b23130a2204962db457fb1458f7c1262b92b')}
class MissingData(RuntimeError):pass
def need(ok,text):
    if not ok:raise ValueError(text)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def safe(root,p):
    p=Path(p);root=Path(root).resolve()
    need(p.resolve()==p and root in p.parents,'Redirected/outside evidence path')
    return p
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s)
    sys.modules[name]=m;s.loader.exec_module(m);return m
def dependencies(root):
    need(sha(HERE/'PLAN.json')==PLAN_SHA,'Frozen analysis PLAN changed')
    cfg=read(HERE/'PLAN.json')
    for relative,h in cfg['metadata_pins'].items():
        need(sha(safe(root,root/relative))==h,'Frozen metadata differs: '+relative)
    modules={}
    for name,(relative,h) in PINS.items():
        p=safe(root,root/relative);need(sha(p)==h,'Frozen adapter differs: '+name)
        modules[name]=load('wp4_close_'+name,p)
    return cfg,modules
def paths(root):
    tasks=[]
    for split,phase,suffix in [('calibration','ev6_next_closecenter_s7000_calibration','cal'),
                                ('test','ev6_next_closecenter_s7000_final','test')]:
        for batch in range(4):
            tasks.append(dict(phase=phase,tid=f'ev6_next_closecenter_s7000_{suffix}_b{batch}',
                              split=split,batch=batch,native=False))
    tasks.append(dict(phase=NATIVE_PHASE,tid=NATIVE_TID,split='calibration',batch=None,native=True))
    return tasks
def inspect(root):
    required=[root/CONTROL/'selection'/n for n in
              ('FROZEN_QUERIES.json','FROZEN_SELECTION.json','SELECTION_BARRIER.json')]
    for item in paths(root):
        out=root/f"outputs/pipeline/{item['phase']}/results/{item['tid']}"
        required.extend(out/n for n in ('DRIVER_DONE.json','costs.json','raw_initialization_costs.json'))
    missing=[str(p.relative_to(root)) for p in required if not safe(root,p).is_file()]
    return dict(status='WAIT_COMPLETE_CAL_NEWVAL_NATIVE' if missing else 'FILES_PRESENT_NOT_YET_ANALYZED',
                missing=missing,outcomes_read=False,new_environment_steps=0)

def finite(v):
    x=float(v);need(math.isfinite(x) and x>=0,'Invalid resource');return x
def binary(v):
    need(v in (0,1,False,True),'Invalid outcome flag');return bool(v)
def summarize_features(robot_qvel,tcp_pose,opening=None):
    out={}
    if robot_qvel is not None:
        values=[float(x) for x in robot_qvel]
        need(values and all(math.isfinite(x) for x in values),'Invalid input velocity')
        out['robot_qvel_l2']=math.sqrt(sum(x*x for x in values))
    if tcp_pose is not None:
        need(len(tcp_pose)>=3 and all(math.isfinite(float(x)) for x in tcp_pose),'Invalid input TCP')
        out.update({f'tcp_{a}':float(tcp_pose[i]) for i,a in enumerate('xyz')})
    if opening is not None:
        need(math.isfinite(float(opening)),'Invalid input opening')
        out['recorded_opening_fraction']=float(opening)
    return out

def records_from_commit(commit,scenarios,batch,original_repeat,native=False):
    """No row-order joining; complete failure costs and zero-exposure entries retained."""
    cid=commit['combination_id'];need(commit['repeat']==original_repeat,'Wrong original repeat')
    lanes={int(s['lane']):s for s in scenarios}
    need(len(scenarios)==16 and set(lanes)==set(range(16)),'Incomplete scenario metadata')
    episodes=commit['episodes'];need(len(episodes)==16 and len({e['episode_id']for e in episodes})==16,'Incomplete atomic episodes')
    stages=defaultdict(dict)
    for s in commit['stages']:
        eid=s['episode_id'];stage=int(s['stage_id'])
        need(s['combination_id']==cid and stage not in stages[eid],'Duplicate/foreign stage')
        need(stage in ({0} if native else set(range(8))),'Foreign stage index')
        expected='close'if native else ('navigate','open','navigate','pick','navigate','place','navigate','close')[stage]
        need(s['stage_type']==expected,'Wrong stage type')
        stages[eid][stage]=s
    entries={}
    for h in commit['handoffs']:
        need(h['combination_id']==cid and int(h['repeat'])==original_repeat,'Foreign handoff')
        if h['stage']==6 and h['next_stage']==7:
            lane=int(h['lane']);need(lane not in entries,'Duplicate Close entry')
            need(h.get('reset_between_skills') is False,'Reset at physical handoff')
            entries[lane]=h
    rows=[]
    for e in episodes:
        need(e['combination_id']==cid,'Foreign episode')
        lane=int(e['episode_id'].split(':')[1]);need(lane in lanes,'Unknown episode lane')
        stage=stages.pop(e['episode_id'],{});total_t=finite(e['duration_steps']);total_c=finite(e['contact_cost'])
        sum_t=sum(finite(s['duration_steps']) for s in stage.values())
        sum_c=sum(finite(s['contact_cost']) for s in stage.values())
        need(math.isclose(sum_t,total_t,abs_tol=1e-5) and
             math.isclose(sum_c,total_c,rel_tol=1e-6,abs_tol=1e-5),'Failure/stage resources do not close')
        close_id=0 if native else 7;close=stage.get(close_id);success=binary(e['success'])
        reached=True if native else lane in entries
        need(native or (bool(stage.get(6,{}).get('completed',False))==reached),'Entry handoff/stage disagreement')
        need(not success or reached,'Success without Close entry')
        need((close is not None and binary(close['completed']))==success,'Final native stage/success disagreement')
        ct=finite(close['duration_steps']) if close else 0.;cc=finite(close['contact_cost']) if close else 0.
        need(reached or (ct==0 and cc==0),'Close cost before reaching Close')
        pt=total_t-ct;pc=total_c-cc
        features={}
        if not native and reached:
            h=entries[lane]
            need(math.isclose(float(h['total_duration_steps']),pt,abs_tol=1e-5) and
                 math.isclose(float(h['total_contact_cost']),pc,rel_tol=1e-6,abs_tol=1e-5),'Prefix handoff resources differ')
            features=summarize_features(h.get('robot_qvel'),h.get('tcp_pose'),
                                       h.get('articulation',{}).get('opening_fraction'))
        scenario=lanes[lane]
        rows.append(dict(cid=cid,episode_id=e['episode_id'],scene=scenario['build_config_name'],
            init=scenario['init_config_name'],batch=original_repeat if native else batch,lane=lane,
            success=int(success),reach=int(reached),close_exposed=int(ct>0),total_t=total_t,total_c=total_c,
            prefix_t=pt,prefix_c=pc,close_t=ct,close_c=cc,failed_stage=int(e.get('failed_stage',-1)),
            entry_features=features))
    need(not stages,'Foreign extra stage episodes');return rows

def load_task(root,item,modules):
    base=root/f"outputs/pipeline/{item['phase']}";out=base/'results'/item['tid']
    done=read(safe(root,out/'DRIVER_DONE.json'))
    need(done.get('status')=='completed','Partial driver is not a complete observation')
    plan,spec,planpath,specsha=modules['native'].actual_plan(root,base,item['tid'],done)
    need(plan['phase']==item['phase'] and plan['task_id']==item['tid'] and spec['split']==item['split'],'Wrong analysis scope')
    physical_root=Path(plan['root'])
    def local(value):
        p=safe(root,root/Path(value).relative_to(physical_root))
        need(out in p.parents,'Case evidence outside fixed result namespace');return p
    need(local(plan['output_dir']+'/DRIVER_DONE.json')==out/'DRIVER_DONE.json','Wrong physical output')
    costs=read(out/'costs.json');raw=read(out/'raw_initialization_costs.json')
    need(costs.get('status')==raw.get('status')=='completed','Partial paid evidence')
    need(done['costs_sha256']==sha(out/'costs.json') and done['raw_sha256']==sha(out/'raw_initialization_costs.json'),'Paid evidence hash mismatch')
    need(costs.get('gradient_updates')==0 and 0<=costs['physical_transitions_confirmed']<=costs['physical_transitions_reserved']<=spec['transition_cap'],'Invalid paid costs')
    reader=modules['reader']
    class Restricted(reader.Inputs):
        def check(self,relative):
            p=safe(root,root/relative);need(out in p.parents,'Read outside fixed result');return relative
        def read(self,relative,text=False):return super().read(self.check(relative),text=text)
        def hash(self,relative):return super().hash(self.check(relative))
    evidence=Restricted(root)
    integrity=reader.fresh_receipt_integrity(root,evidence,plan,spec,done,costs,raw)
    need(integrity['complete'] and not evidence.errors and not evidence.missing,'Fresh physical evidence incomplete')
    for relative,h in plan['source_sha256'].items():
        need(not Path(relative).is_absolute() and '..' not in Path(relative).parts,'Invalid source path')
        need(sha(safe(root,root/relative))==h,'Current physical input/source changed: '+relative)
    if item['native']:
        need((spec['mode'],spec['env_id'],spec['module_id'],spec['seed'],spec['num_envs'],spec['repeats'],spec['horizon'])==
             ('standalone','CloseSubtaskTrain-v0','close',91300,16,4,200),'Native Close protocol changed')
        inventory=read(root/'outputs/evaluation_ev6/aux/jobs/close_s7000/INVENTORY.json')
        expected={c['candidate_id']for c in inventory['candidates']}
        need({c['combination_id']for c in spec['combinations']}==set(spec['policies'])==expected,
             'Native candidate library changed')
    else:
        need((spec['mode'],spec['env_id'],spec['num_envs'],spec['repeats'],spec['horizon'])==
             ('chain','SequentialTask-v0',16,1,5000),'Close chain protocol changed')
        expected_seed=(188000 if item['split']=='calibration' else 288000)+item['batch']
        need(spec['seed']==expected_seed,'Wrong frozen batch seed')
        need(spec['combinations']==read(root/CONTROL/'PHYSICAL_COMBINATIONS.json'),'Frozen physical prefix/Close combinations changed')
        need(set(spec['policies'])=={v for c in spec['combinations']for v in c['choices'].values()},
             'Unexpected physical policy library')
    rows=[];basic_evidence=[]
    for source in done['merged']['sources']:
        commit=read(local(source['commit_path']));attempt=local(source['commit_path']).parents[2]
        need(all(x['split']==spec['split']for x in commit['episodes']+commit['stages']),'Foreign outcome split')
        success=read(attempt/'SUCCESS.json');scenarios=read(local(success['lane_scenarios_path']))
        block=records_from_commit(commit,scenarios,item['batch'],source['original_repeat'],item['native'])
        if item['native']:
            hooks=read(local(success['hooks_path']));bp=local(hooks['phases']['before_policy_load']['snapshot_path']).with_suffix('.basic.json')
            if bp.is_file():
                basic=read(bp);components=basic['components'];need(basic['lane_count']==16,'Basic snapshot lanes')
                for row in block:
                    i=row['lane'];row['entry_features']=summarize_features(components['robot_qvel'][i],components['tcp_pose'][i])
                basic_evidence.append(dict(path=str(bp.relative_to(root)),sha256_at_analysis=sha(bp),
                    qualification='Supplementary basic JSON is hashed now; capture did not seal its hash in HOOKS. Not a full-state equivalence certificate.'))
        rows.extend(block)
    return rows,dict(phase=item['phase'],task_id=item['tid'],physical_root=plan['root'],spec_sha256=specsha,
        done_sha256=sha(out/'DRIVER_DONE.json'),costs_sha256=done['costs_sha256'],raw_sha256=done['raw_sha256'],
        actual_paid_confirmed=costs['physical_transitions_confirmed'],actual_paid_reserved=costs['physical_transitions_reserved'],
        input_basic_evidence=basic_evidence,evidence_complete=True)

def metrics(rows,queries):
    n=len(rows);need(n>0,'Empty group is missing, not zero performance')
    reached=[r for r in rows if r['reach']];good=[r for r in rows if r['success']]
    success=sum(r['success']for r in rows);nr=len(reached)
    need(all(not r['success']or r['reach']for r in rows),'Prefix bottleneck identity fails')
    out=dict(n=n,success=success/n,reach=nr/n,conditional_close_success=success/nr if nr else None,
             close_control_exposure=sum(r['close_exposed']for r in rows)/n)
    for field in ('total_t','total_c','prefix_t','prefix_c','close_t','close_c'):
        out['all_mean_'+field]=statistics.fmean(r[field]for r in rows)
    for label,subset in [('reached',reached),('successful',good)]:
        for field in ('prefix_t','prefix_c','close_t','close_c'):
            out[label+'_mean_'+field]=statistics.fmean(r[field]for r in subset) if subset else None
    for q in queries:
        need(q['pmin']==.5,'Frozen pmin must remain .5')
        out['joint/'+q['query_id']]=sum(r['success'] and r['total_t']<=q['duration_budget'] and
                                             r['total_c']<=q['contact_budget']for r in rows)/n
    return out
def percentile(values,p):
    s=sorted(values);i=(len(s)-1)*p;j=int(i)
    return s[j]+(s[min(j+1,len(s)-1)]-s[j])*(i-j)
def cluster_intervals(groups,queries,cluster,replicates,seed,original):
    """Separate paired scene/config and process-block resampling, never IID64."""
    keys=sorted({r[cluster]for r in groups[original]})
    need(all(set(r[cluster]for r in rows)==set(keys)for rows in groups.values()),'Unpaired cluster support')
    blocks={cid:{k:[r for r in rows if r[cluster]==k]for k in keys}for cid,rows in groups.items()}
    rng=random.Random(seed);samples=defaultdict(list);deltas=defaultdict(list)
    for _ in range(replicates):
        draw=rng.choices(keys,k=len(keys));values={}
        for cid in groups:values[cid]=metrics([r for k in draw for r in blocks[cid][k]],queries)
        for cid,v in values.items():
            for name,value in v.items():
                if name=='n':continue
                if value is not None:samples[cid,name].append(value)
                reference=values[original][name]
                if value is not None and reference is not None:deltas[cid,name].append(value-reference)
    def intervals(bank):
        return {cid:{name:dict(valid_replicates=len(bank[cid,name]),
                percentile95=[percentile(bank[cid,name],.025),percentile(bank[cid,name],.975)] if bank[cid,name]else None)
                for name in metrics(groups[cid],queries)if name!='n'}for cid in groups}
    return dict(cluster=cluster,clusters=len(keys),replicates=replicates,paired_metadata_resampling=True,
                estimates=intervals(samples),difference_vs_original=intervals(deltas),
                qualification='Descriptive finite-panel cluster sensitivity; four process blocks are few; no universal guarantee or identical-trajectory pairing.')
def joint_cdf_discrepancy(native,chain):
    if not chain:return dict(status='UNDEFINED_NO_CLOSE_ENTRY',distance=None)
    out={}
    for success in (0,1):
        support=[r for r in native+chain if r['success']==success]
        ts={r['close_t']for r in support};cs={r['close_c']for r in support}
        out['success'if success else'failure']=max((abs(
            sum(r['success']==success and r['close_t']<=t and r['close_c']<=c for r in native)/len(native)-
            sum(r['success']==success and r['close_t']<=t and r['close_c']<=c for r in chain)/len(chain))
            for t in ts for c in cs),default=0.)
    return dict(status='DESCRIPTIVE_EMPIRICAL_JOINT_LOWER_ORTHANT',distance=out,
                qualification='Includes success/failure mass and incremental Close costs; not TV, a causal effect, a kernel identification, or a system guarantee.')
def feature_summary(rows):
    fields=sorted({k for r in rows for k in r['entry_features']})
    return {k:dict(observed=sum(k in r['entry_features']for r in rows),
            mean=statistics.fmean(r['entry_features'][k]for r in rows if k in r['entry_features']),
            median=statistics.median(r['entry_features'][k]for r in rows if k in r['entry_features']))for k in fields}
def native_marginal_proxy(prefixes,native,queries):
    """Retrospective only: actual prefix distribution plus independent native law."""
    need(prefixes and native,'Missing proxy input is not zero performance')
    joint={q['query_id']:sum(p['reach'] and n['success'] and
           p['prefix_t']+n['close_t']<=q['duration_budget'] and
           p['prefix_c']+n['close_c']<=q['contact_budget']for p in prefixes for n in native)/
           (len(prefixes)*len(native))for q in queries}
    return dict(joint=joint,all_path_mean_t=statistics.fmean(p['prefix_t']for p in prefixes)+
                statistics.fmean(p['reach']for p in prefixes)*statistics.fmean(n['close_t']for n in native),
                all_path_mean_c=statistics.fmean(p['prefix_c']for p in prefixes)+
                statistics.fmean(p['reach']for p in prefixes)*statistics.fmean(n['close_c']for n in native),
                qualification='Retrospective actual-prefix + independent nativeClose marginal; NEWVAL prefix access is oracle information, not a prospective predictor, guarantee, or deployment route.')
def chain_exchange_matrix(prefix_groups,train_groups,queries,actual_joint):
    """Swap empirical banks, not physical prefix policies; every bank is TRAIN-only."""
    need(len(prefix_groups)==len(train_groups)==4 and set(prefix_groups)==set(train_groups)==set(actual_joint),
         'Exact four prefix/downstream/reference identities required')
    rows=[]
    for prefix_id,prefix in sorted(prefix_groups.items()):
        for close_id,train in sorted(train_groups.items()):
            bank=[r for r in train if r['reach']]
            prediction=native_marginal_proxy(prefix,bank,queries) if bank else None
            if prediction is not None:
                prediction['qualification']='Empirical product of actual prefix_i and TRAIN Close_j conditional-on-entry increment bank, including downstream failures. It deliberately discards prefix-state/resource-to-Close dependence; no observed new physical composition or causal Close effect.'
            rows.append(dict(prefix_empirical_group=prefix_id,downstream_TRAIN_group=close_id,
                reference_actual_system=close_id,prefix_n=len(prefix),downstream_entry_n=len(bank),
                status='RETROSPECTIVE_EMPIRICAL_BANK_RECOMBINATION'if bank else'MISSING_TRAIN_CLOSE_ENTRIES',
                prediction=prediction,reference_actual_joint=actual_joint[close_id],
                prediction_minus_actual_j={q['query_id']:prediction['joint'][q['query_id']]-actual_joint[close_id][q['query_id']]
                    for q in queries}if prediction is not None else None))
    return dict(shape=[4,4],rows=rows,
        qualification='All four prefix policies are the same Original seven-stage policy sequence; i labels realized process/distribution samples only. Off-diagonal reference is the actual Close_j system. NEWVAL prefixes are retrospective oracle data. Outer-product cells are not independent new episodes. TRAIN conditional banks may shift across initialization/context; no new physical tuples, independence guarantee, rerouting, or prospective registration.')

def validate_panels(groups,split,expected_candidates):
    need(set(groups)==set(expected_candidates) and {len(v)for v in groups.values()}=={64},'Need exact4x64 complete observations')
    identities=None
    for rows in groups.values():
        ids={(r['batch'],r['scene'],r['init'])for r in rows}
        need(len(ids)==64 and {r['batch']for r in rows}==set(range(4)),'Duplicate/invalid batch panels')
        need(identities is None or ids==identities,'Candidates differ in declared scenario panel')
        identities=ids
        if split=='calibration':
            counts=Counter(r['init']for r in rows)
            need(len(counts)==16 and set(counts.values())=={4},'TRAIN must be16 configurations x4 process blocks')
        else:need(len({r['init']for r in rows})==64 and len({r['scene']for r in rows})==21,'NEWVAL must be64 configurations across21 scenes')

def analyze(root,cfg,modules):
    cat=read(root/CONTROL/'CATALOGUE.json');combos={c['combination_id']:c['choices']for c in cat['combinations']}
    close_ids={'close_original','close_control_s7000','close_fast_s7000','close_gentle_s7000'}
    need(len(combos)==4 and {v['close']for v in combos.values()}==close_ids,'Four frozen Close candidates required')
    need(all(all(c[k]==k+'_original'for k in ('open','pick','place'))for c in combos.values()),'Prefix changed')
    barrier=read(root/CONTROL/'selection/SELECTION_BARRIER.json')
    selection_path=root/CONTROL/'selection/FROZEN_SELECTION.json';query_path=root/CONTROL/'selection/FROZEN_QUERIES.json'
    need(sha(selection_path)==barrier['selection_sha256'] and sha(query_path)==barrier['queries_sha256'],'Frozen route/query identity changed')
    queryfile=read(query_path);queries=queryfile['queries'];selection=read(selection_path)
    need(len(queries)==6 and len({q['query_id']for q in queries})==6 and all(q['pmin']==.5 for q in queries),'Exactly six frozen p=.5 queries')
    need([q['query']for q in selection['queries']]==queries,'Selection query differs')
    collected=defaultdict(lambda:defaultdict(list));provenance=[]
    for item in paths(root):
        rows,proof=load_task(root,item,modules);provenance.append(proof)
        key='native'if item['native']else item['split']
        for row in rows:collected[key][row['cid']].append(row)
    validate_panels(collected['calibration'],'calibration',combos);validate_panels(collected['test'],'test',combos)
    validate_panels(collected['native'],'calibration',close_ids)
    inventory=read(root/'outputs/evaluation_ev6/aux/jobs/close_s7000/INVENTORY.json')
    native_meta={c['candidate_id']:c for c in inventory['candidates']}
    chain_meta={c['candidate_id']:c for m in cat['modules']if m['module_id']=='close'for c in m['candidates']}
    need(set(native_meta)==set(chain_meta)==close_ids and
         all(native_meta[c]['checkpoint_sha256']==chain_meta[c]['checkpoint_sha256']for c in close_ids),'Native/chain candidate weights differ')
    original=next(cid for cid,c in combos.items()if c['close']=='close_original')
    result=dict(protocol=cfg['protocol'],analysis_source_sha256=sha(__file__),plan_sha256=PLAN_SHA,
        declaration='Descriptive analysis plan, not a fresh prospective prediction registration; pre-existing nativeTRAIN reporting and possible NEWVAL collection are acknowledged.',
        queries=queries,selection_sha256=sha(selection_path),split_results={},native_comparison={},provenance=provenance)
    for split in ('calibration','test'):
        groups=collected[split]
        stats={cid:metrics(rows,queries)for cid,rows in groups.items()}
        result['split_results'][split]=dict(candidate_metrics=stats,
            empirical_prefix_bottleneck={cid:dict(reach_upper_bound=v['reach'],pmin=.5,
                observed_reach_below_frozen_threshold=v['reach']<.5,
                qualification='Empirical bound on this realized prefix; not a certified population upper bound or a counterfactual effect.')for cid,v in stats.items()},
            failure_stage_counts={cid:dict(Counter(str(r['failed_stage'])for r in rows if not r['success']))for cid,rows in groups.items()},
            scene_cluster=cluster_intervals(groups,queries,'scene',cfg['bootstrap_replicates'],cfg['bootstrap_seed'],original),
            process_batch_sensitivity=cluster_intervals(groups,queries,'batch',cfg['bootstrap_replicates'],cfg['bootstrap_seed']+1,original))
    for cid,choices in combos.items():
        nid=choices['close'];n=collected['native'][nid];chain=[r for r in collected['calibration'][cid]if r['reach']]
        result['native_comparison'][nid]=dict(native_n=len(n),chain_entry_n=len(chain),
            native_success=sum(r['success']for r in n)/len(n),
            chain_conditional_success=sum(r['success']for r in chain)/len(chain)if chain else None,
            joint_incremental_cost_comparison=joint_cdf_discrepancy(n,chain),
            native_initial_features=feature_summary(n),actual_chain_entry_features=feature_summary(chain),
            native_joint_samples=[{k:r[k]for k in ('success','close_t','close_c')}for r in n],
            chain_conditional_joint_samples=[{k:r[k]for k in ('success','close_t','close_c','prefix_t','prefix_c')}for r in chain])
        result['native_comparison'][nid]['retrospective_marginal_models']={
            split:dict(proxy=native_marginal_proxy(collected[split][cid],n,queries),
                       actual_joint={q['query_id']:result['split_results'][split]['candidate_metrics'][cid]['joint/'+q['query_id']]
                                     for q in queries})
            for split in ('calibration','test')}
    result['frozen_VAL_routing']=modules['compose'].evaluate_frozen(selection,{
        cid:[modules['compose'].Episode(r['episode_id'],bool(r['success']),r['total_t'],r['total_c'])for r in rows]
        for cid,rows in collected['test'].items()})
    result['native_train_uncertainty']=dict(
        scene_cluster=cluster_intervals(collected['native'],[],'scene',cfg['bootstrap_replicates'],
                                        cfg['bootstrap_seed']+2,'close_original'),
        process_block_sensitivity=cluster_intervals(collected['native'],[],'batch',cfg['bootstrap_replicates'],
                                                   cfg['bootstrap_seed']+3,'close_original'),
        qualification='Native bank resampled separately from the chain; no cross-bank physical pairing or causal contrast.')
    result['chain_Close_bank_exchange']={
        split:chain_exchange_matrix(collected[split],collected['calibration'],queries,
            {cid:{q['query_id']:result['split_results'][split]['candidate_metrics'][cid]['joint/'+q['query_id']]
                  for q in queries}for cid in combos})
        for split in ('calibration','test')}
    result['mechanism_qualifications']=cfg['mechanism_qualifications']
    result['native_descriptor_differences']=inventory['panel_manifest']['records']
    result['new_environment_interactions']=result['new_policy_inference']=result['new_updates']=0
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--analyze',action='store_true');a=p.parse_args();root=a.root.resolve()
    try:
        cfg,modules=dependencies(root);state=inspect(root)
        if state['missing']:print(json.dumps(state));return 75
        if not a.analyze:print(json.dumps(state));return 0
        target=root/cfg['output_relative'];need(not target.exists(),'Exclusive output exists; do not overwrite')
        result=analyze(root,cfg,modules);target.mkdir(parents=True)
        result['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        (target/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        text=['# WP4：完整链与 Close 条件表现','',
              '这是一份描述性分析；保留冻结六查询与 p=0.5，不重新选择策略或阈值。','',
              '|split|Close候选|整体成功|到达Close|条件Close成功|全轨迹平均T|全轨迹平均C|',
              '|---|---|---:|---:|---:|---:|---:|']
        for split,value in result['split_results'].items():
            for cid,v in value['candidate_metrics'].items():
                conditional='不可估计'if v['conditional_close_success']is None else f"{v['conditional_close_success']:.3f}"
                text.append(f"|{split}|{cid.split('|')[-1]}|{v['success']:.3f}|{v['reach']:.3f}|{conditional}|{v['all_mean_total_t']:.1f}|{v['all_mean_total_c']:.1f}|")
        text+=['','原生与真实链的比较使用不同输入条件，失败成本均保留；差异可能同时包含初始化分布、wrapper/物体配置及执行核变化，不作因果分解。',
               '输入特征缺失不填零。原生 basic JSON 是当前哈希的补充遥测，不能据此认证完整状态相同。四个Close共享Original前缀只在分布意义上成立，未假设逐轨迹相同。',
               'scene/config cluster 与4process/batch敏感性区间分别保存于JSON；它们不是连续接口合同或普适可靠性认证。']
        (target/'REPORT_ZH.md').write_text('\n'.join(text)+'\n')
        manifest={'source_sha256':sha(__file__),'plan_sha256':PLAN_SHA,
                  'files':{f.name:sha(f)for f in target.iterdir()if f.is_file()}}
        (target/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps({'status':'DESCRIPTIVE_COMPLETE','output':str(target)}));return 0
    except MissingData as e:print(json.dumps({'status':'WAIT','error':str(e)}));return 75
    except Exception as e:print(json.dumps({'status':'BLOCKED_INVALID_EVIDENCE','error':repr(e)}));return 2
if __name__=='__main__':raise SystemExit(main())
