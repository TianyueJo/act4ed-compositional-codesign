#!/usr/bin/env python3
"""Frozen supplemental prediction scoring. Default stat-only; never auto-runs."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import signal
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PLAN_SHA='6129a844ba5f4298260637bd7a27364e468836da11a1e0d614fa962cfe99cf57'
OUTPUT='outputs/wp5_newval_prediction_scores_20261207_v1'
MODELS=('M0','M1','M2','M3')
READER='work/evaluation_protocol_runtime_candidate_20261206_v6/integrated_report.py'
MAIN='work/evaluation_protocol_runtime_candidate_20261206_v6/main.py'
COMPOSE='work/source_v1/codesign_hab/compose.py'

class Waiting(RuntimeError):pass

def require(x,text):
    if not x:raise ValueError(text)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def owned(root,p):
    p=Path(p);require(p.is_absolute() and root in p.parents and p.resolve()==p,'Outside/redirected study path');return p

def module(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def dependencies(root):
    require(sha(HERE/'PLAN.json')==PLAN_SHA,'Scoring PLAN changed');cfg=read(HERE/'PLAN.json')
    for rel,d in cfg['source_pins'].items():require(sha(owned(root,root/rel))==d,'Pinned scorer dependency changed: '+rel)
    return cfg,module('wp5_score_reader',root/READER),module('wp5_score_main',root/MAIN),module('wp5_score_compose',root/COMPOSE)

def paths(root,seed):
    require(seed in (7000,7001),'Unknown seed')
    own=root/f'outputs/next_plan_20261207_v1/local_supplement/seed{seed}'
    phase=f'ev6_next_local_supplement_s{seed}_final'
    items=[]
    for b in range(4):
        tid=f'ev6_next_local_supplement_s{seed}_test_b{b}'
        items.append(dict(batch=b,tid=tid,phase=phase,result=root/f'outputs/pipeline/{phase}/results/{tid}'))
    return own,items

def inspect(root,seed):
    own,items=paths(root,seed)
    required=[own/f for f in ('PLAN.json','FROZEN_SELECTION.json','SELECTION_BARRIER.json','RESULTS.json','test/episodes.csv','test/stages.csv')]
    for item in items:
        required += [item['result']/f for f in ('DRIVER_DONE.json','costs.json','raw_initialization_costs.json','episodes.csv','stages.csv')]
    missing=[str(owned(root,p)) for p in required if not p.is_file()]
    return dict(status='WAIT_COMPLETE_NEW_VAL' if missing else 'READY_NOT_SCORED',seed=seed,missing=missing,old_VAL_read=False,actual_new_VAL_outcomes_read=False)

def load_layout(root,cfg):
    ref=cfg['panel_manifest'];path=owned(root,root/ref['path']);require(sha(path)==ref['sha256'],'New-panel manifest changed')
    manifest=read(path);layout=[];sources={};pins={str(path):sha(path)}
    rows=manifest['new_panels']['local_supplement'];require([r['batch'] for r in rows]==list(range(4)),'Four ordered metadata batches required')
    for item in rows:
        p=owned(root,Path(item['path']));rel=str(p.relative_to(root))
        require(cfg['panel_metadata_pins'].get(rel)==item['sha256']==sha(p),'Frozen metadata panel changed')
        source=read(p);plans=source['plans'];require(len(plans)==16 and [v['init_config_name'] for v in plans]==item['initial_ids'],'Initial-ID order changed')
        sources[item['batch']]=source;pins[str(p)]=sha(p)
        for lane,plan in enumerate(plans):layout.append(dict(block=item['batch'],lane=lane,effective_seed=388000+1000*item['batch'],scene=plan['build_config_name'],initial=plan['init_config_name']))
    require(len({r['initial'] for r in layout})==64 and len({r['scene'] for r in layout})==21,'Need fixed64 initializations across21 scenes')
    require(not ({r['initial'] for r in layout}&set(manifest['old64_excluded'])),'Old64 initial IDs leaked into new panel')
    return layout,sources,pins

def distinct_queries(forecast):
    rows=forecast['queries'];require(len(rows)==18 and len({r['query_id'] for r in rows})==18,'Need fixed18 query labels')
    groups={}
    for row in rows:
        require(math.isfinite(row['D']) and math.isfinite(row['C']),'Nonfinite query')
        groups.setdefault((row['D'],row['C']),[]).append(row)
    require(len(groups)==9 and all({r['p_min'] for r in g}=={.5,.75} and len(g)==2 for g in groups.values()),'Exactly9distinct budgets×2threshold labels required')
    return [dict(D=k[0],C=k[1],query_ids=[r['query_id'] for r in groups[k]],p_labels=[.5,.75]) for k in sorted(groups)]

def forecast_matrix(forecast,expected_cids,budgets):
    rows=forecast['predictions'];require(len(rows)==64,'Complete16x4forecast required')
    by={(r['combination_id'],r['model_label']):r for r in rows}
    allcids={r['combination_id'] for r in rows}
    require(len(by)==64 and len(allcids)==16 and set(by)=={(c,m) for c in allcids for m in MODELS},'Missing/duplicate forecast identities')
    arr=np.full((4,len(expected_cids),9),np.nan);reasons={}
    for ci,cid in enumerate(expected_cids):
        for mi,model in enumerate(MODELS):
            row=by[cid,model];pred=row['prediction']['probabilities']
            if pred is None:reasons.setdefault(cid,[]).append(model+': original predictor abstained');continue
            require(set(pred)=={r['query_id'] for r in forecast['queries']},'Forecast query identity changed')
            for qi,q in enumerate(budgets):
                a,b=[pred[key] for key in q['query_ids']]
                require(math.isfinite(a) and math.isfinite(b) and -1e-12<=a<=1+1e-12 and abs(a-b)<1e-12,'Duplicate p-label forecasts disagree')
                arr[mi,ci,qi]=a
    common=np.isfinite(arr).all(axis=(0,2))
    return arr,common,reasons

def csv_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))

def require_same_rows(merged,parts):
    token=lambda r:json.dumps(r,sort_keys=True,separators=(',',':'))
    require(Counter(map(token,merged))==Counter(map(token,parts)),'Merged table differs from complete actual batch tables')

def actual_plan(root,item,done):
    found=[]
    for stem in ('specs','remote_specs'):
        p=root/f"outputs/pipeline/{item['phase']}/{stem}/{item['tid']}.raw_plan.json"
        if p.is_file() and sha(p)==done['plan_sha256']:
            raw=read(p);sp=p.with_name(item['tid']+'.json');require(sha(sp)==raw['spec_sha256'],'Host-native spec SHA changed');found.append((raw,read(sp),p,sp))
    require(len(found)==1,'Missing/ambiguous actual submitted plan')
    return found[0]

def scoped(reader,root,result):
    class Scoped(reader.Inputs):
        def checked(self,relative):
            p=owned(root,root/relative);require(result in p.parents,'Old/other VAL evidence refused before read');return relative
        def read(self,relative,text=False):return super().read(self.checked(relative),text=text)
        def hash(self,relative):return super().hash(self.checked(relative))
    return Scoped(root)

def validate_local_panel(root,spec,raw,source,batch,cfg,pins):
    panel=root/Path(spec['task_plan_fp']).relative_to(raw['root']);owned(root,panel)
    expected=root/f"outputs/next_plan_20261207_v1/local_supplement/seed{cfg['study_seed']}/panels/local_new_val_{batch}.json"
    require(panel==expected,'Not the exact new native-local panel')
    require(raw['source_sha256'].get(str(panel.relative_to(root)))==sha(panel),'Converted panel not pinned by actual driver')
    local=read(panel);require(local['dataset']==source['dataset'] and len(local['plans'])==16,'Converted panel shape/split differs')
    semantic=lambda x:{k:v for k,v in x.items() if k not in ('uid','composite_subtask_uids')}
    for p,q in zip(local['plans'],source['plans']):
        require(p['build_config_name']==q['build_config_name'] and p['init_config_name']==q['init_config_name'],'Converted scene/init order changed')
        require([s['type'] for s in p['subtasks']]==['open','pick'] and semantic(p['subtasks'][0])==semantic(q['subtasks'][1]) and p['subtasks'][1]==q['subtasks'][3],'Converted Open/Pick physical descriptors changed')
    pins[str(panel)]=sha(panel)

def join_episode_rows(rows,layout,index_map,expected_cids):
    lookup={(r['effective_seed'],r['lane']):(i,r) for i,r in enumerate(layout)}
    arr=np.empty((len(expected_cids),64,3));seen=set()
    for e in rows:
        require(e['split']=='test' and e['combination_id'] in expected_cids,'Old/wrong outcome split or candidate')
        fields=e['episode_id'].split(':');require(len(fields)==4,'Invalid episode ID')
        seed,lane,build,plan=map(int,fields);require(seed==int(e['seed']) and (seed,lane) in lookup,'Wrong frozen seed/lane')
        pos,ctx=lookup[seed,lane];require(index_map[seed,lane]==(build,plan),'Episode build/task index differs from actual lane metadata')
        ci=expected_cids.index(e['combination_id']);require((ci,pos) not in seen,'Duplicate paired episode');seen.add((ci,pos))
        success=int(e['success']);T=float(e['duration_steps']);C=float(e['contact_cost'])
        require(success in (0,1) and math.isfinite(T) and math.isfinite(C) and T>=0 and C>=0,'Invalid actual joint episode')
        arr[ci,pos]=[success,T,C]
    require(len(seen)==len(expected_cids)*64,'Incomplete expected candidate64panels; no available-only analysis')
    return arr

def load_newval(root,seed,cfg,reader,main,compose):
    status=inspect(root,seed)
    if status['missing']:raise Waiting(json.dumps(status))
    ref=cfg['forecasts'][str(seed)];fp=owned(root,root/ref['path']);require(sha(fp)==ref['sha256'],'Frozen forecast changed')
    forecast=read(fp);require(forecast['study_seed']==seed and forecast['old_VAL_read'] is False and forecast['new_VAL_read'] is False,'Wrong prospective forecast')
    budgets=distinct_queries(forecast);cids=cfg['tested_subset_expected'][str(seed)]
    layout,sources,pins=load_layout(root,cfg);pins[str(fp)]=sha(fp)
    own,items=paths(root,seed);selection=read(own/'FROZEN_SELECTION.json');barrier=read(own/'SELECTION_BARRIER.json');producer=read(own/'PLAN.json');summary=read(own/'RESULTS.json')
    for p in (own/'FROZEN_SELECTION.json',own/'SELECTION_BARRIER.json',own/'PLAN.json',own/'RESULTS.json'):pins[str(p)]=sha(p)
    require(barrier['selection_sha256']==sha(own/'FROZEN_SELECTION.json') and barrier['forecasts_sha256']==ref['sha256']==selection['frozen_forecast_sha256'],'Selection/forecast barrier changed')
    require(barrier['panels_manifest_sha256']==cfg['panel_manifest']['sha256'] and producer['selection_barrier_sha256']==sha(own/'SELECTION_BARRIER.json'),'New panel/producer lineage changed')
    require(producer['phase']==items[0]['phase'] and producer['seed']==seed and producer['separate_newVAL'] is True and producer['frozen_forecasts_before_VAL'] is True,'Wrong producer protocol')
    selected=set(selection['baselines'])
    for row in selection['queries']:
        for k in ('selected','shortlist64_sensitivity'):
            if row[k]:selected.add(row[k]['combination_id'])
    require(selected==set(cids),'Selected subset changed after forecast')
    actual_queries=[dict(query_id=q['query']['query_id'],D=q['query']['duration_budget'],C=q['query']['contact_budget'],p_min=q['query']['pmin']) for q in selection['queries']]
    require(actual_queries==forecast['queries'],'Queries changed after forecast')
    require(summary['phase']=='ACTUAL_NEW_VAL_RESULTS' and summary['no_test_reselection'] is True and summary['forecasts_sha256']==ref['sha256'] and summary['selection_sha256']==barrier['selection_sha256'],'Actual result is not frozen NEWVAL')
    index_map={};parts={'episodes.csv':[],'stages.csv':[]};batches=[]
    for item in items:
        result=item['result'];done=read(result/'DRIVER_DONE.json');raw,spec,rp,sp=actual_plan(root,item,done)
        require(raw['phase']==item['phase'] and raw['task_id']==item['tid'],'Wrong actual NEWVAL task')
        require(spec['split']=='test' and spec['env_id']=='LocalDrawerRetrieval-v0' and spec['mode']=='chain' and spec['num_envs']==16 and spec['repeats']==1 and spec['horizon']==400 and spec['seed']==388000+1000*item['batch'],'Actual NEWVAL settings changed')
        require({c['combination_id'] for c in spec['combinations']}==set(cids) and len(spec['combinations'])==len(cids),'Incomplete/extra tested candidate')
        require(spec['transition_cap']==len(cids)*16*400==raw['env_step_transition_cap'],'Unchanged physical budget differs')
        validate_local_panel(root,spec,raw,sources[item['batch']],item['batch'],dict(cfg,study_seed=seed),pins)
        for rel,expected in raw['source_sha256'].items():
            require(not Path(rel).is_absolute() and '..' not in Path(rel).parts,'Bad actual source pin')
            p=owned(root,root/rel);require(sha(p)==expected,'Actual evaluator/policy source changed');pins[str(p)]=expected
        cost=read(result/'costs.json');rawcost=read(result/'raw_initialization_costs.json')
        require(done['status']==cost['status']==rawcost['status']=='completed' and done['costs_sha256']==sha(result/'costs.json') and done['raw_sha256']==sha(result/'raw_initialization_costs.json'),'Incomplete/changed cost closure')
        require(cost['gradient_updates']==0 and 0<=cost['physical_transitions_confirmed']<=cost['physical_transitions_reserved']<=spec['transition_cap'],'Invalid actual paid control counter')
        require(0<rawcost['raw_physics_lane_steps_confirmed']<=rawcost['raw_physics_lane_steps_reserved']<=raw['raw_initialization_lane_step_cap'],'Invalid raw initialization accounting')
        require(rawcost['plan_sha256']==sha(rp) and rawcost['spec_sha256']==sha(sp),'Raw ledger physical source identity differs')
        evidence=scoped(reader,root,result);integrity=reader.fresh_receipt_integrity(root,evidence,raw,spec,done,cost,rawcost)
        require(integrity['complete'] and not evidence.errors and not evidence.missing,'NEWVAL atomic/hook/binary closure failed')
        pins.update(evidence.hashes)
        physical=Path(raw['root'])
        for source in done['merged']['sources']:
            cp=root/Path(source['commit_path']).relative_to(physical);success=read(cp.parents[2]/'SUCCESS.json');lp=root/Path(success['lane_scenarios_path']).relative_to(physical)
            lanes=read(lp);require(len(lanes)==16,'Incomplete actual lanes')
            for lane in lanes:
                l=int(lane['lane']);ctx=layout[16*item['batch']+l]
                require(lane['build_config_name']==ctx['scene'] and lane['init_config_name']==ctx['initial'],'Actual lane differs from frozen original metadata')
                key=(spec['seed'],l);value=(int(lane['build_index']),int(lane['task_plan_index']))
                require(key not in index_map or index_map[key]==value,'Candidates use different declared lane scenarios');index_map[key]=value
        for name in parts:parts[name].extend(csv_rows(result/name))
        for p in (rp,sp,result/'DRIVER_DONE.json',result/'costs.json',result/'raw_initialization_costs.json'):pins[str(p)]=sha(p)
        batches.append(dict(batch=item['batch'],task_id=item['tid'],costs=cost,raw=rawcost,closure=integrity))
    merged={name:csv_rows(own/'test'/name) for name in parts}
    for name in parts:require_same_rows(merged[name],parts[name]);pins[str(own/'test'/name)]=sha(own/'test'/name)
    arr=join_episode_rows(merged['episodes.csv'],layout,index_map,cids)
    groups,audit=compose.load_episodes(own/'test/episodes.csv','test');require(not audit['invalid_groups_excluded'] and set(groups)==set(cids) and {len(es) for es in groups.values()}=={64},'Invalid actual64 groups')
    accounting=main.numeric_stage_audit(own/'test/stages.csv','test',groups)
    require(accounting['mismatches']==accounting['missing']==0,'Actual joint episode/stage T/C do not reconcile')
    provenance=dict(input_sha256=pins,forecast_sha256=ref['sha256'],selection_sha256=barrier['selection_sha256'],batches=batches,stage_accounting={k:v for k,v in accounting.items() if k!='rows'},original_panel_metadata_only_mapping=True,old_VAL_read=False)
    return arr,forecast,budgets,layout,cids,provenance

def events_from_joint(arr,budgets):
    d=np.array([q['D'] for q in budgets]);c=np.array([q['C'] for q in budgets])
    return (arr[...,0,None]==1)&(arr[...,1,None]<=d)&(arr[...,2,None]<=c)

def point_metrics(pred,observed):
    error=pred-observed[None,:,:]
    return dict(mae=np.mean(np.abs(error),axis=(1,2)),mse=np.mean(error**2,axis=(1,2)))

def cluster_weights(layout,B,rng,scheme):
    ids=[r['scene'] if scheme=='scene' else r['block'] for r in layout]
    unique=sorted(set(ids));require((scheme=='scene' and len(unique)==21) or (scheme=='process_block' and len(unique)==4),'Wrong cluster count')
    labels=np.array([unique.index(x) for x in ids]);draw=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=B)
    return draw[:,labels],len(unique)

def bootstrap(pred,events,layout,B,seed,scheme):
    raw=hashlib.sha256(f'2026120705:{seed}:{scheme}'.encode()).digest();rng=np.random.default_rng(int.from_bytes(raw[:8],'little'))
    weights,n=cluster_weights(layout,B,rng,scheme);denom=weights.sum(axis=1)
    require((denom>0).all(),'Empty bootstrap sample')
    q=np.einsum('be,ceq->bcq',weights,events.astype(float),optimize=False)/denom[:,None,None]
    errors=pred[None,:,:,:]-q[:,None,:,:];metrics=dict(mae=np.abs(errors).mean(axis=(2,3)),mse=(errors**2).mean(axis=(2,3)))
    ci={model:{field:np.quantile(values[:,i],[.025,.975]).tolist() for field,values in metrics.items()} for i,model in enumerate(MODELS)}
    deltas=[]
    for left,right in ((0,1),(1,3)):
        for metric,values in metrics.items():deltas.append(dict(left=MODELS[left],right=MODELS[right],metric=metric,sign='left minus right; negative favors left descriptively',percentile95=np.quantile(values[:,left]-values[:,right],[.025,.975]).tolist()))
    return dict(scheme=scheme,replicates=B,clusters=n,episode_denominator_range=[int(denom.min()),int(denom.max())],model_metric_percentile95=ci,paired_deltas=deltas,TRAIN_forecast_refitted=False,scope='Conditional fixed-forecast VAL sampling uncertainty only; approximate21scene/4process cluster bootstrap; not TRAIN fitting/selection uncertainty or causal attribution')

def score_arrays(arr,forecast,budgets,layout,cids,cfg,seed):
    pred,common,reasons=forecast_matrix(forecast,cids,budgets);events=events_from_joint(arr,budgets);observed=events.mean(axis=1)
    coverage=dict(planned_measured_candidates=len(cids),complete_episodes_per_candidate=64,common_candidates=[cid for cid,ok in zip(cids,common) if ok],excluded_prediction_candidates={cid:reasons.get(cid,['nonfinite prediction']) for cid,ok in zip(cids,common) if not ok},same_common_set_for_all4models_and9budgets=True,missing_imputation=False)
    per_cell=[dict(combination_id=cid,budget_index=qi,D=q['D'],C=q['C'],qualifying=int(events[ci,:,qi].sum()),episodes=64,observed_q=float(observed[ci,qi]),predictions={model:float(pred[mi,ci,qi]) if np.isfinite(pred[mi,ci,qi]) else None for mi,model in enumerate(MODELS)}) for ci,cid in enumerate(cids) for qi,q in enumerate(budgets)]
    stats={cid:dict(episodes=64,successes=int(arr[i,:,0].sum()),failures=int(64-arr[i,:,0].sum())) for i,cid in enumerate(cids)}
    if not common.any():return dict(status='NO_COMMON_PREDICTION_SUPPORT',coverage=coverage,cells=per_cell,metrics=None,bootstrap=None,actual_joint_success_counts=stats)
    selected=pred[:,common,:];target=observed[common];point=point_metrics(selected,target)
    metrics={model:{k:float(v[i]) for k,v in point.items()} for i,model in enumerate(MODELS)}
    boot={scheme:bootstrap(selected,events[common],layout,cfg['bootstrap']['replicates'],seed,scheme) for scheme in ('scene','process_block')}
    for scheme in boot:
        for row in boot[scheme]['paired_deltas']:row['observed_delta']=metrics[row['left']][row['metric']]-metrics[row['right']][row['metric']]
    stats={cid:dict(episodes=64,successes=int(arr[i,:,0].sum()),failures=int(64-arr[i,:,0].sum())) for i,cid in enumerate(cids)}
    return dict(status='COMPLETE_FIXED_FORECAST_NEWVAL_SCORES',coverage=coverage,distinct_budgets=9,p_threshold_labels_not_double_weighted=True,cells=per_cell,metrics=metrics,bootstrap=boot,actual_joint_success_counts=stats)

def report(out,result):
    coverage=result['coverage'];lines=[f"# 新独立VAL：固定组件预测评分（seed {result['study_seed']}）", "", f"实际测量候选{coverage['planned_measured_candidates']}，每候选64回合；四模型共同可预测候选{len(coverage['common_candidates'])}。9个不同(D,C)预算等权，p=.5/.75的重复标签不重复计权。失败/超时在回合分母内；缺预测不填0。", "", "|模型|MAE|MSE|场景聚类MAE 95%区间|", "|---|---:|---:|---|"]
    if result['metrics'] is None:lines += ["|全部|缺失|缺失|没有共同预测支持| "]
    else:
        for model in MODELS:
            x=result['metrics'][model];ci=result['bootstrap']['scene']['model_metric_percentile95'][model]['mae']
            lines.append(f"|{model}|{x['mae']:.6f}|{x['mse']:.6f}|{ci}|")
        lines += ["", "以下为描述差值，左减右，负值仅描述左侧误差较小；不据此挑模型、改路由或做因果归因。", "", "|差值|指标|点估计|21场景聚类95%区间|4进程块敏感性95%区间|", "|---|---|---:|---|---|"]
        other={(r['left'],r['right'],r['metric']):r for r in result['bootstrap']['process_block']['paired_deltas']}
        for row in result['bootstrap']['scene']['paired_deltas']:
            key=(row['left'],row['right'],row['metric'])
            lines.append(f"|{row['left']}−{row['right']}|{row['metric']}|{row['observed_delta']:.6f}|{row['percentile95']}|{other[key]['percentile95']}|")
    lines += ["", "区间只表示固定预测时VAL抽样的不确定性，不包含TRAIN拟合、定义查询、选候选的误差。64个不同初态分布于21个场景；4个进程批次包含不同的16初态，4簇敏感性受初态组合影响，不是同一场景的4次重复。小簇数bootstrap为近似，不能把不显著当等价。", "", "这是固定选择/基线并集的补充VAL（6或5组合），不代表完整16组合的新VAL。查询使用过全部SCREEN TRAIN，因此12/4仅是模型拟合的信息限制，不能宣称整个协议完全未见heldout或只支付了12组物理测量。旧VAL未读，原预测和选择未重拟合。", "", "完整逐候选/预算联合计数、缺失原因与费用及证据SHA见RESULTS.json和INPUT_PROVENANCE.json；本离线评分不新增环境交互。"]
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')

@contextmanager
def bounded(seconds):
    require(signal.getitimer(signal.ITIMER_REAL)[0]==0,'Active CPU timer');old=signal.getsignal(signal.SIGALRM)
    def timeout(*_):raise TimeoutError('Frozen300s per-seed CPU bound')
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--seed',type=int,required=True,choices=(7000,7001));p.add_argument('--score',action='store_true');a=p.parse_args();root=a.root.resolve()
    try:
        if not a.score:
            state=inspect(root,a.seed);print(json.dumps(state));return 75 if state['missing'] else 0
        cfg,reader,mainmod,compose=dependencies(root);state=inspect(root,a.seed)
        if state['missing']:print(json.dumps(state));return 75
        out=root/OUTPUT/f'seed{a.seed}';require(out.resolve()==out and not out.exists(),'Exclusive new scoring output required')
        start=time.monotonic()
        with bounded(cfg['bootstrap']['max_CPU_seconds_per_seed']):
            arr,forecast,budgets,layout,cids,provenance=load_newval(root,a.seed,cfg,reader,mainmod,compose)
            result=score_arrays(arr,forecast,budgets,layout,cids,cfg,a.seed)
        result.update(study_seed=a.seed,created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),source_sha256=sha(__file__),plan_sha256=PLAN_SHA,elapsed_seconds=time.monotonic()-start,interpretation_limits=cfg['interpretation_limits'],old_VAL_read=False,new_environment_interactions=0,TRAIN_forecasts_refitted=False,route_or_model_reselection=False)
        out.mkdir(parents=True);write(out/'RESULTS.json',result);write(out/'INPUT_PROVENANCE.json',provenance);report(out,result)
        write(out/'MANIFEST.json',dict(source_sha256=sha(__file__),plan_sha256=PLAN_SHA,files={f.name:sha(f) for f in out.iterdir() if f.is_file()}))
        print(json.dumps(dict(status=result['status'],output=str(out),common=result['coverage']['common_candidates'])));return 0
    except Waiting as e:print(str(e));return 75
    except TimeoutError as e:print(str(e),file=sys.stderr);return 124
    except Exception as e:print(json.dumps(dict(status='BLOCKED_INVALID_NEW_VAL',error=repr(e))));return 2
if __name__=='__main__':raise SystemExit(main())
