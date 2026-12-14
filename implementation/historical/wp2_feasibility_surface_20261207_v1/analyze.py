#!/usr/bin/env python3
"""TRAIN-only empirical feasibility surfaces. Default inspects existence only."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN_SHA = 'b301bb06b5ff13393e87fbfe078f910aa28db3548ed512aee216fbeb66041ded'
OUTPUT = 'outputs/wp2_feasibility_surface_20261207_v1'
REPORT = 'work/localquick_screen_report_v2/report.py'

class Waiting(RuntimeError): pass
class TimedOut(RuntimeError): pass

def require(value, text):
    if not value: raise ValueError(text)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''): h.update(x)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())
def atomic(path, data):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(path)

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def dependencies(root):
    require(sha(HERE/'PLAN.json')==PLAN_SHA,'WP2 frozen PLAN changed')
    cfg=read(HERE/'PLAN.json')
    for rel,digest in cfg['source_pins'].items():
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts,'Invalid dependency path')
        require(sha(root/rel)==digest,'Frozen dependency changed: '+rel)
    report=module('wp2_pinned_report',root/REPORT)
    _,quick,main,compose=report.dependencies(root)
    return cfg,report,quick,main,compose

def phase_paths(root,seed,kind):
    require(seed in (7000,7001),'Only frozen study seeds7000/7001')
    require(kind in ('screen','refine'),'Unknown TRAIN phase')
    phase=f'ev6_localquick_s{seed}_{kind}_calibration';tid=f'ev6_cal_localquick_s{seed}_{kind}'
    return dict(phase=phase,tid=tid,result=root/f'outputs/pipeline/{phase}/results/{tid}')

def inspect(root,seed):
    missing=[]
    control=root/'outputs/evaluation_ev6/localquick_v1'
    required=[control/f'catalogues/local_s{seed}.json',control/f'studies/{seed}/SCREEN_RESULT.json',control/f'studies/{seed}/SCREEN_BARRIER.json',control/f'studies/{seed}/REFINE_BARRIER.json']
    for kind in ('screen','refine'):
        p=phase_paths(root,seed,kind)
        required.extend(p['result']/f for f in ('DRIVER_DONE.json','costs.json','raw_initialization_costs.json','episodes.csv','stages.csv'))
        if not any(all((root/f"outputs/pipeline/{p['phase']}/{prefix}/{p['tid']}{suffix}").is_file() for suffix in ('.json','.raw_plan.json')) for prefix in ('specs','remote_specs')):
            missing.append(str(root/f"outputs/pipeline/{p['phase']}/{{specs|remote_specs}}/{p['tid']}"))
    missing.extend(str(p) for p in required if not p.is_file())
    return dict(status='WAITING_FOR_COMPLETE_TRAIN_PANELS' if missing else 'READY_FOR_TRAIN_INTEGRITY',seed=seed,missing=missing,outcomes_read=False,final_VAL_read=False)

def actual_plan(root,p,done):
    found=[]
    for prefix in ('specs','remote_specs'):
        path=root/f"outputs/pipeline/{p['phase']}/{prefix}/{p['tid']}.raw_plan.json"
        if path.is_file() and sha(path)==done['plan_sha256']:
            specpath=path.with_name(p['tid']+'.json');raw=read(path)
            require(sha(specpath)==raw['spec_sha256'],'Actual spec changed')
            found.append((raw,read(specpath),path,specpath))
    require(len(found)==1,'Missing/ambiguous actual TRAIN plan')
    return found[0]

def commit_records(root,p,raw,done,expected_split='calibration'):
    """Only prevalidated sources; join actual lane scenarios, not guessed lane labels."""
    physical=Path(raw['root']);records=[];pins={}
    def local(v):
        target=root/Path(v).relative_to(physical)
        require(target.resolve()==target and p['result'] in target.parents,'Outside this TRAIN result')
        return target
    for src in done['merged']['sources']:
        path=local(src['commit_path']);require(sha(path)==src['commit_sha256'],'Atomic commit changed')
        commit=read(path);success=read(path.parents[2]/'SUCCESS.json')
        lanespath=local(success['lane_scenarios_path'])
        require(sha(lanespath)==success['lane_scenarios_sha256'],'Lane scenarios changed')
        lanes={int(x['lane']):x for x in read(lanespath)}
        require(set(lanes)==set(range(16)),'Exactly16 lane scenarios required')
        require(commit['combination_id']==src['cid'] and commit['repeat']==src['original_repeat'],'Wrong atomic case identity')
        for ep in commit['episodes']:
            require(expected_split in ('calibration','engineering') and ep['split']==expected_split and ep['combination_id']==src['cid'],'Non-TRAIN or wrong combination')
            fields=ep['episode_id'].split(':');require(len(fields)==4,'Bad episode identity')
            seed,lane,build,plan=map(int,fields);ctx=lanes[lane]
            require(seed==int(ep['seed']) and build==ctx['build_index'] and plan==ctx['task_plan_index'],'Lane identity differs')
            require(int(ep['success']) in (0,1),'Bad success value')
            T=float(ep['duration_steps']);C=float(ep['contact_cost'])
            require(np.isfinite(T) and np.isfinite(C) and T>=0 and C>=0,'Invalid physical resources')
            records.append(dict(cid=src['cid'],episode_id=ep['episode_id'],scenario=ctx['build_config_name']+'|'+ctx['init_config_name'],block=seed,success=bool(int(ep['success'])),T=T,C=C))
        for f in (path,path.parents[2]/'SUCCESS.json',lanespath):pins[str(f)]=sha(f)
    return records,pins

def validate_panel(records,cids,expected_blocks):
    scenarios=sorted({x['scenario'] for x in records});blocks=sorted({x['block'] for x in records})
    require(len(scenarios)==16 and blocks==list(expected_blocks),'Need exact16 scenarios and expected process blocks')
    index={(x['cid'],x['scenario'],x['block']):x for x in records}
    require(len(index)==len(records)==len(cids)*16*len(blocks),'Duplicate/missing candidate-scenario-block sample')
    for cid in cids:
        require(len({x['episode_id'] for x in records if x['cid']==cid})==16*len(blocks),'Duplicate episode ID within combination')
    arr=np.empty((len(cids),16,len(blocks),3),dtype=np.float64)
    for i,cid in enumerate(cids):
        for s,scene in enumerate(scenarios):
            for b,block in enumerate(blocks):
                require((cid,scene,block) in index,'Missing balanced sample')
                x=index[cid,scene,block];arr[i,s,b]=[x['success'],x['T'],x['C']]
    return arr,scenarios,blocks

def load_data(root,seed):
    cfg,report,quick,main,compose=dependencies(root)
    status=inspect(root,seed)
    if status['missing']:raise Waiting(json.dumps(status))
    _,cat,groups,baselines,screen_prov=report.load_screen(root,seed)
    control=root/'outputs/evaluation_ev6/localquick_v1'
    sr=read(control/f'studies/{seed}/SCREEN_RESULT.json');ids=sorted(sr['refine_combination_ids'])
    require(len(ids)<=8 and set(ids)<=set(groups),'Invalid original adaptive shortlist')
    all_records={};phase_audits={};pins=dict(screen_prov['input_sha256'])
    for kind in ('screen','refine'):
        p=phase_paths(root,seed,kind);done=read(p['result']/'DRIVER_DONE.json')
        raw,spec,rp,sp=actual_plan(root,p,done)
        require(spec['split']=='calibration' and spec['env_id']=='LocalDrawerRetrieval-v0' and spec['num_envs']==16 and spec['horizon']==400,'Wrong TRAIN environment')
        require(spec['seed']==(88000 if kind=='screen' else 88001) and spec['repeats']==(1 if kind=='screen' else 3),'Wrong prospective process seeds')
        report.scope_guard(root,p,raw,done)
        if kind=='screen':audit={'actual_costs':screen_prov['actual_costs'],'actual_raw':screen_prov['actual_raw'],'accounting':screen_prov['stage_accounting'],'integrity':screen_prov['closure']}
        else:
            item=dict(phase=p['phase'],task_id=p['tid'],cap=295200,relative_result_dir=str(p['result'].relative_to(root)),episodes_per_combination=48,planned_combinations=len(ids))
            refine_groups,audit=quick.validate_calibration(root,item,main)
            require(set(refine_groups)==set(ids),'Refine must match the fixed SCREEN shortlist')
            barrierpath=control/f'studies/{seed}/REFINE_BARRIER.json';barrier=read(barrierpath)
            rows=barrier.get('w2',{}).get('tasks',[])
            require(barrier.get('w1',{}).get('tasks')==[] and len(rows)==1 and rows[0]['task_id']==p['tid'] and rows[0]['state']=='completed' and rows[0]['output_costs']==audit['actual_costs'],'Refine barrier not complete/current')
            pins[str(barrierpath)]=sha(barrierpath);pins.update(audit['input_sha256'])
        rec,cpins=commit_records(root,p,raw,done);all_records[kind]=rec;pins.update(cpins)
        pins.update({str(x):sha(x) for x in (rp,sp,p['result']/'DRIVER_DONE.json',p['result']/'costs.json',p['result']/'raw_initialization_costs.json')})
        phase_audits[kind]={k:audit[k] for k in ('actual_costs','actual_raw','integrity')}
        phase_audits[kind]['stage_accounting']={k:v for k,v in audit['accounting'].items() if k!='rows'}
    screen=all_records['screen'];refined=[x for x in screen if x['cid'] in ids]+all_records['refine']
    allids=sorted(groups)
    panels={}
    for label,rows,cids,blocks in (('screen_n16',screen,allids,[88000]),('shortlist_n64',refined,ids,[88000,88001,88002,88003])):
        arr,scenes,blockids=validate_panel(rows,cids,blocks)
        panels[label]=dict(array=arr,cids=cids,scenarios=scenes,blocks=blockids,records=rows)
    names={cid:{mid:cat['candidates'][mid][combo['choices'][mid]]['variant'] for mid in cat['module_ids']} for cid,combo in cat['combinations'].items()}
    return cfg,panels,dict(seed=seed,source_sha256=sha(__file__),plan_sha256=PLAN_SHA,input_sha256=pins,phase_audits=phase_audits,all16_catalogue_variants=names,baselines=baselines,final_VAL_read=False,new_physical_interactions=0)

def grid_for(arr):
    good=arr[...,0].astype(bool);t=arr[...,1][good];c=arr[...,2][good]
    if not len(t):return None
    D=np.unique(np.linspace(t.min(),t.max(),20));positive=c[c>0]
    if not len(positive):C=np.array([0.])
    elif (c==0).any():C=np.unique(np.r_[0.,np.geomspace(positive.min(),positive.max(),19)])
    else:C=np.unique(np.geomspace(positive.min(),positive.max(),20))
    return D,C

def event_tensor(arr,D,C):
    budgets=np.array([(d,c) for d in D for c in C])
    return (arr[...,0,None].astype(bool)&(arr[...,1,None]<=budgets[:,0])&(arr[...,2,None]<=budgets[:,1]))

def front_mask(feasible):
    """Last2 axes D,C increasing. Minimal feasible points, including all ties."""
    nC=feasible.shape[-1];anyrow=feasible.any(axis=-1)
    first=np.where(anyrow,feasible.argmax(axis=-1),nC)
    prior=np.minimum.accumulate(np.concatenate([np.full(first.shape[:-1]+(1,),nC),first[...,:-1]],axis=-1),axis=-1)
    return (np.arange(nC)==first[...,None]) & (first<prior)[...,None]

def degeneracy(boot_counts,n,p,shape,cids,required=.8):
    need=math.ceil(p*n-1e-12);witness=boot_counts>=need
    fronts=front_mask(witness.any(axis=1).reshape((-1,)+shape)).reshape((len(boot_counts),-1))
    size=fronts.sum(axis=1);valid=size>0;rate=float(valid.mean())
    covers=np.divide((witness&fronts[:,None,:]).sum(axis=2),size[:,None],out=np.zeros((len(size),len(cids))),where=size[:,None]>0)
    med=np.median(covers[valid],axis=0) if valid.any() else np.full(len(cids),np.nan)
    finite={cid:float(med[i]) for i,cid in enumerate(cids)} if valid.any() else {cid:None for cid in cids}
    best=float(np.max(med)) if valid.any() else None
    status='uncertain_insufficient_nonempty_fronts' if rate<required else ('degenerate_single_fixed_composition' if best>=.9 else 'nondegenerate_at_declared_precision')
    return dict(status=status,nonempty_replicates=int(valid.sum()),empty_replicates=int((~valid).sum()),nonempty_fraction=rate,max_fixed_candidate_median_coverage=best,fixed_candidate_median_coverage=finite,maximizing_fixed_candidates=[cid for i,cid in enumerate(cids) if valid.any() and abs(med[i]-best)<1e-12],criterion='max_pi median_b coverage(pi,front_b); all q>=p witnesses; empty fronts excluded and separately guarded'),fronts,witness

def rng_for(base,seed,panel,scheme):
    digest=hashlib.sha256(f'{base}:{seed}:{panel}:{scheme}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8],'little'))

def bootstrap_counts(events,B,rng,scheme):
    m,s,r,q=events.shape
    if scheme=='scenario':
        weights=rng.multinomial(s,np.full(s,1/s),size=B).astype(np.int16)
        return np.einsum('bs,msq->bmq',weights,events.sum(axis=2,dtype=np.int16),optimize=False,dtype=np.int32)
    require(scheme=='process_block' and r>=2,'Process bootstrap needs multiple blocks')
    weights=rng.multinomial(r,np.full(r,1/r),size=B).astype(np.int16)
    return np.einsum('br,mrq->bmq',weights,events.sum(axis=1,dtype=np.int16),optimize=False,dtype=np.int32)

def descriptive(arr,cids):
    out={}
    for cid,x in zip(cids,arr):
        flat=x.reshape(-1,3);good=flat[flat[:,0]==1]
        out[cid]=dict(n=len(flat),successes=len(good),failures=len(flat)-len(good),success_rate=len(good)/len(flat),mean_T_all=float(flat[:,1].mean()),mean_C_all=float(flat[:,2].mean()),mean_T_success=float(good[:,1].mean()) if len(good) else None,mean_C_success=float(good[:,2].mean()) if len(good) else None)
    return out

def analyze_panel(seed,label,panel,cfg,checkpoint):
    arr=panel['array'];cids=panel['cids'];n=arr.shape[1]*arr.shape[2];grid=grid_for(arr)
    result=dict(n_per_combination=n,combinations=cids,scenario_clusters=len(panel['scenarios']),process_blocks=panel['blocks'],statistics=descriptive(arr,cids),adaptive_shortlist=label=='shortlist_n64')
    if grid is None:return dict(**result,status='no_success_no_resource_grid',fronts={},bootstrap={})
    D,C=grid;shape=(len(D),len(C));events=event_tensor(arr,D,C);counts=events.sum(axis=(1,2));result.update(status='complete',grid={'D':D.tolist(),'C':C.tolist(),'shape':list(shape)},probability_surface={cid:(counts[i]/n).reshape(shape).tolist() for i,cid in enumerate(cids)},fronts={},bootstrap={})
    B=cfg['bootstrap']['replicates']
    for p in cfg['probability_thresholds']:
        mask=front_mask((counts>=math.ceil(p*n-1e-12)).any(axis=0).reshape(shape)).ravel();rows=[]
        for j in np.flatnonzero(mask):
            probs=counts[:,j]/n;best=probs.max()
            rows.append(dict(grid_index=int(j),D=float(D[j//len(C)]),C=float(C[j%len(C)]),all_witnesses=[cid for i,cid in enumerate(cids) if probs[i]>=p-1e-12],all_argmax=[cid for i,cid in enumerate(cids) if probs[i]==best],q_by_candidate={cid:float(probs[i]) for i,cid in enumerate(cids)}))
        result['fronts'][str(p)]=rows
    for scheme in ('scenario','process_block') if arr.shape[2]>1 else ('scenario',):
        bc=bootstrap_counts(events,B,rng_for(cfg['bootstrap']['seed'],seed,label,scheme),scheme);summary={}
        for p in cfg['probability_thresholds']:
            degen,fronts,witness=degeneracy(bc,n,p,shape,cids)
            stability=[]
            for row in result['fronts'][str(p)]:
                j=row['grid_index'];active=fronts[:,j];observed=[cids.index(cid) for cid in row['all_witnesses']]
                original_set=np.zeros(len(cids),bool);original_set[observed]=True
                same=(witness[:,:,j]==original_set).all(axis=1)
                stability.append(dict(grid_index=j,front_membership_frequency=float(active.mean()),witness_set_exact_frequency=float(same.mean()),witness_set_exact_given_front=float(same[active].mean()) if active.any() else None,witness_support_frequency={cid:float(witness[:,i,j].mean()) for i,cid in enumerate(cids)},q_percentile95={cid:np.quantile(bc[:,i,j]/n,[.025,.975]).tolist() for i,cid in enumerate(cids)}))
            summary[str(p)]=dict(degeneracy=degen,observed_front_stability=stability)
        result['bootstrap'][scheme]=dict(replicates=B,cluster_count=arr.shape[1] if scheme=='scenario' else arr.shape[2],results=summary,uncertainty_limit='cluster bootstrap approximation;16 scenarios or only4 process blocks; no certification/equivalence')
        checkpoint(label,scheme,result)
    return result

def query_freeze(panels):
    screen=panels['screen_n16']['array'];good=screen[screen[...,0]==1]
    if not len(good):return dict(status='abstain_no_successful_screen_episodes',queries=[])
    ds=np.quantile(good[:,1],[.35,.65,.9]);cs=np.quantile(good[:,2],[.35,.65,.9]);queries=[]
    for p in (.5,.75):
        for di,d in enumerate(ds):
            for ci,c in enumerate(cs):
                choices={}
                for label,panel in panels.items():
                    rows=[]
                    for cid,a in zip(panel['cids'],panel['array']):
                        flat=a.reshape(-1,3);ok=(flat[:,0]==1)&(flat[:,1]<=d)&(flat[:,2]<=c);k=int(ok.sum());q=k/len(flat)
                        rows.append(dict(cid=cid,n=len(flat),qualifying=k,q=q,mean_T_qualifying=float(flat[ok,1].mean()) if k else None,mean_C_qualifying=float(flat[ok,2].mean()) if k else None))
                    eligible=[x for x in rows if x['q']>=p]
                    chosen=min(eligible,key=lambda x:(-x['q'],x['mean_T_qualifying'],x['mean_C_qualifying'],x['cid'])) if eligible else None
                    choices[label]=dict(choice=chosen,all_candidate_scores=rows)
                queries.append(dict(id=f'wp2_p{p}_Tq{di}_Cq{ci}',D=float(d),C=float(c),p_min=p,choices=choices))
    return dict(status='FROZEN_TRAIN_ONLY_FUTURE_INDEPENDENT_VAL_REQUIRED',quantile_source='balanced all16 SCREEN successes; same budgets for separate N16/N64 candidate sets',T_quantiles=ds.tolist(),C_quantiles=cs.tolist(),queries=queries,new_candidates=sorted({q['choices'][label]['choice']['cid'] for q in queries for label in q['choices'] if q['choices'][label]['choice'] is not None}),old_queries_and_VAL_unchanged=True,validation_status='not validated; do not inspect/reuse old VAL for new queries')

def write_summary(out,seed,results,trigger,provenance):
    lines=[f"# WP2 TRAIN离线可行性分析：seed {seed}","", "本报告仅使用已经完成的TRAIN测量；未读取VAL，没有新增环境交互。SCREEN全16组各16回合，与自适应短名单各64回合分别分析。", "", "联合可行概率为同一回合成功且T≤D、C≤预算的比例；失败保留在分母。资源前沿是固定最多20×20网格上的最小可行预算，不是连续空间的精确边界。", "", "|面板|组合数|每组合N|p=.5/.75/.9前沿点数|p=.75固定单组合中位覆盖最大值|非空bootstrap比例|", "|---|---:|---:|---|---:|---:|"]
    for label,r in results.items():
        d=r.get('bootstrap',{}).get('scenario',{}).get('results',{}).get('0.75',{}).get('degeneracy',{})
        lines.append(f"|{label}|{len(r['combinations'])}|{r['n_per_combination']}|"+'/'.join(str(len(r.get('fronts',{}).get(str(p),[]))) for p in (.5,.75,.9))+f"|{d.get('max_fixed_candidate_median_coverage')}|{d.get('nonempty_fraction')}|")
    lines += ["",f"主判据状态：`{trigger['status']}`。seed7000的SCREEN场景聚类bootstrap是唯一WP3触发主分析；seed7001及N64均为敏感性/复核。机器可读决定在WP3_TRIGGER.json，不会自行启动实验。", "", "B=2000，场景聚类抽样保持组合之间共同场景结构；N64另列仅4个进程块的bootstrap敏感性。它们是小样本近似，不能以不显著宣称等价，也不能把64回合当64独立场景。空前沿重复单列；非空比例不足80%时不触发WP3。", "", "新18条查询仅根据SCREEN成功轨迹35/65/90%资源分位数冻结，p=.5/.75；N16与N64的选择集分列。它们必须使用新的独立VAL面板，不能追用已开始的旧VAL。原查询和路由均未修改。", "", "全部16组已经实际测量；此离线分析不证明组件测量成本节省，不证明混合方案必然胜出。N64只覆盖已选短名单，不能据此否定其余组合或声称完整16组N64最优。", "", "实际共享费用（控制transition与原始初始化lane-step分开）："]
    for kind,a in provenance['phase_audits'].items():
        c=a['actual_costs'];raw=a['actual_raw'];lines.append(f"- {kind}: confirmed={c['physical_transitions_confirmed']}, reserved={c['physical_transitions_reserved']}; raw初始化={raw.get('raw_physics_lane_steps_confirmed',raw.get('physical_transitions_confirmed','见INPUT_PROVENANCE'))}。")
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')

@contextmanager
def deadline(seconds):
    require(signal.getitimer(signal.ITIMER_REAL)[0]==0,'Existing CPU timer')
    old=signal.getsignal(signal.SIGALRM)
    def stop(*_):raise TimedOut('Frozen per-seed1800s CPU wall exceeded')
    signal.signal(signal.SIGALRM,stop);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)

def plots(out,panels,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for label,panel in panels.items():
        result=results[label];fig,ax=plt.subplots(figsize=(9,6))
        for cid,a in zip(panel['cids'],panel['array']):
            x=a.reshape(-1,3);good=x[x[:,0]==1]
            ax.scatter(good[:,1],good[:,2],s=13,alpha=.6,label=f'{cid} ({len(good)}/{len(x)})')
        ax.set(xlabel='Executed control steps T',ylabel='Native cumulative contact cost C',title=label+': successful joint (T,C); failures remain in denominator')
        ax.legend(fontsize=6,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout();fig.savefig(out/(label+'_success_resources.png'),dpi=170);plt.close(fig)
        if result['status']!='complete':continue
        fig,axes=plt.subplots(1,3,figsize=(15,4.5));D=result['grid']['D'];C=result['grid']['C'];surfaces=np.array(list(result['probability_surface'].values()));q=surfaces.max(axis=0)
        for ax,p in zip(axes,(.5,.75,.9)):
            im=ax.imshow(q.T,origin='lower',aspect='auto',vmin=0,vmax=1,extent=(-.5,len(D)-.5,-.5,len(C)-.5))
            front=result['fronts'][str(p)]
            for row in front:
                j=row['grid_index'];ax.scatter(j//len(C),j%len(C),facecolors='none',edgecolors='red',s=45)
            ax.set(title=f'p={p}; {len(front)} minimal grid budgets',xlabel='T grid index',ylabel='C grid index')
            ax.set_xticks([0,len(D)-1],labels=[f'{D[0]:.1f}',f'{D[-1]:.1f}']);ax.set_yticks([0,len(C)-1],labels=[f'{C[0]:.1f}',f'{C[-1]:.1f}'])
        fig.colorbar(im,ax=axes.tolist(),label='max empirical joint feasibility q');fig.savefig(out/(label+'_feasibility_fronts.png'),dpi=170,bbox_inches='tight');plt.close(fig)
        stat=result['bootstrap']['scenario']['results']['0.75'];cov=stat['degeneracy']['fixed_candidate_median_coverage']
        fig,axes=plt.subplots(1,2,figsize=(13,4.5))
        labels=list(cov);vals=[cov[k] if cov[k] is not None else 0 for k in labels]
        axes[0].barh(labels,vals);axes[0].axvline(.9,color='red',linestyle='--');axes[0].set(xlim=(0,1),xlabel='Median coverage of bootstrap frontier',title='One fixed candidate across resamples (p=.75)')
        st=stat['observed_front_stability'];axes[1].bar(range(len(st)),[x['front_membership_frequency'] for x in st]);axes[1].set(ylim=(0,1),xlabel='Observed frontier grid point',ylabel='Bootstrap frontier-membership frequency',title='Scenario-cluster stability; 16 clusters')
        axes[0].tick_params(axis='y',labelsize=7);fig.tight_layout();fig.savefig(out/(label+'_front_stability.png'),dpi=170);plt.close(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--seed',type=int,required=True,choices=(7000,7001));ap.add_argument('--analyze',action='store_true');args=ap.parse_args();root=args.root.resolve()
    if not args.analyze:print(json.dumps(inspect(root,args.seed),ensure_ascii=False));return 0
    out=root/OUTPUT/f'seed{args.seed}';started=time.monotonic();created=False
    try:
        # Validate all TRAIN evidence before claiming an output namespace.
        with deadline(1800):
            cfg,panels,provenance=load_data(root,args.seed)
            require(not out.exists(),'Exclusive output exists; no overwrite/reselection')
            out.mkdir(parents=True);created=True;atomic(out/'PLAN_COPY.json',cfg)
            atomic(out/'INPUT_PROVENANCE.json',provenance)
            results={}
            def checkpoint(label,scheme,result):atomic(out/f'PARTIAL_{label}.json',dict(status='partial_not_final',completed_scheme=scheme,result=result))
            for label,panel in panels.items():results[label]=analyze_panel(args.seed,label,panel,cfg,checkpoint)
            queries=query_freeze(panels);queries['required_baseline_candidates']=sorted(v['combination_id'] for v in provenance['baselines'].values());atomic(out/'FROZEN_NEW_QUERIES.json',queries)
            primary=results['screen_n16'].get('bootstrap',{}).get('scenario',{}).get('results',{}).get('0.75',{}).get('degeneracy')
            ismain=args.seed==7000
            trigger=dict(role='primary' if ismain else 'sensitivity_only',primary_panel='seed7000/screen_n16/scenario',source_result=primary,run_wp3=bool(ismain and primary and primary['status']=='degenerate_single_fixed_composition'),status=('uncertain_do_not_run_wp3' if not primary or primary['status']=='uncertain_insufficient_nonempty_fronts' else ('trigger_wp3' if primary['status']=='degenerate_single_fixed_composition' and ismain else 'no_primary_trigger')),no_automatic_execution=True)
            atomic(out/'WP3_TRIGGER.json',trigger)
            plots(out,panels,results);write_summary(out,args.seed,results,trigger,provenance)
            result=dict(status='COMPLETE_TRAIN_ONLY',created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),study_seed=args.seed,plan_sha256=PLAN_SHA,source_sha256=sha(__file__),elapsed_seconds=time.monotonic()-started,panels=results,wp3_trigger=trigger,query_freeze_sha256=sha(out/'FROZEN_NEW_QUERIES.json'),provenance_sha256=sha(out/'INPUT_PROVENANCE.json'),final_VAL_read=False,new_physical_interactions=0)
            atomic(out/'RESULTS.json',result)
            files={p.name:sha(p) for p in out.iterdir() if p.is_file()};atomic(out/'OUTPUT_SHA256.json',files)
            print(json.dumps(dict(status=result['status'],output=str(out),trigger=trigger)));return 0
    except Waiting as e:print(str(e));return 75
    except TimedOut as e:
        if created:atomic(out/'TIMEOUT.json',dict(status='PARTIAL_CPU_TIMEOUT',error=str(e),elapsed_seconds=time.monotonic()-started,final_VAL_read=False))
        print(str(e),file=sys.stderr);return 124
    except Exception as e:
        if created and not (out/'RESULTS.json').exists():atomic(out/'ERROR.json',dict(status='INVALID_OR_ERROR',error=repr(e),final_VAL_read=False))
        print(repr(e),file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
