#!/usr/bin/env python3
"""Bounded native TRAIN-only skill-quality diagnostics; never changes main routes.

The immutable primary coordinator remains separate. This auxiliary coordinator
reuses its frozen evaluation worker, UUID locks, evaluator and cost registry.
No policy training or held-out VAL evaluation is admitted here.
"""
from __future__ import annotations
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
PROTOCOL='ev6'
SHARED_REL='outputs/evaluation_ev6'
MAIN_REL=SHARED_REL+'/main'
AUX_REL=SHARED_REL+'/aux'
def control(root):return Path(root)/AUX_REL

MODULE_STAGE={'open':1,'pick':3,'place':5,'close':7}
SEEDS=(7000,7001,7002)
VARIANTS=('control','fast','gentle')
LIMIT=16
REPEATS=4
HORIZON=200
CANDIDATE_CAP=LIMIT*REPEATS*HORIZON
AUX_CAP=4*4*3*CANDIDATE_CAP


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');t.replace(p)
def freeze(p,value):
    p=Path(p)
    if p.exists():
        if read(p)!=value:raise RuntimeError(f'Frozen auxiliary input differs:{p}')
    else:atomic(p,value)
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def load_main(root):
    plan=read(root/MAIN_REL/'PIPELINE_PLAN.json')
    source=Path(plan['operational_script'])
    if plan.get('protocol')!=PROTOCOL or sha(source)!=plan['operational_sha256']:
        raise RuntimeError('Frozen NEW main operational source differs')
    main=load_module('standalone_frozen_main',source)
    main.require_adoption(root)
    return main,plan


def fresh_aux_state(root):
    old=read(Path(root)/'outputs/standalone_aux/STATE.json')
    return {'protocol':PROTOCOL,'phase':'RUNNING','started_epoch':old['started_epoch'],
      'studies':{f'{m}_s{s}':{'module_id':m,'seed':s,'phase':'WAIT_RELEVANT_TRAIN'}
                 for m in MODULE_STAGE for s in SEEDS}}


def validate_aux_state(root,state):
    old=read(Path(root)/'outputs/standalone_aux/STATE.json')
    if state.get('protocol')!=PROTOCOL or state.get('started_epoch')!=old['started_epoch']:
        raise RuntimeError('Old auxiliary state or reset wall clock cannot be inherited')
    if set(state.get('studies',{}))!={f'{m}_s{s}' for m in MODULE_STAGE for s in SEEDS}:
        raise RuntimeError('Unexpected new auxiliary study set')
    for study in state['studies'].values():
        item=study.get('item')
        if item and (not item['task_id'].startswith(PROTOCOL+'_') or not item['phase'].startswith(PROTOCOL+'_')):
            raise RuntimeError('Old auxiliary partial evidence cannot enter new candidate comparison')


def descriptor(task,close_identity=False):
    result={k:v for k,v in task.items() if k not in {'uid','composite_subtask_uids'}}
    if close_identity:result.pop('remove_obj_id',None)
    return result
def match_key(plan,task,close_identity=False):
    return (plan['build_config_name'],plan['init_config_name'],
            json.dumps(descriptor(task,close_identity),sort_keys=True,separators=(',',':')))


def make_panel(source_path,native_path,output_path,module,limit=LIMIT):
    """Exact native metadata match, except the explicitly declared Close removal."""
    source,native=read(source_path),read(native_path)
    if module not in MODULE_STAGE or source['dataset']!=native['dataset']:
        raise ValueError('Module/dataset mismatch; no split inference allowed')
    if 'Train' not in source['dataset'] or len(source['plans'])<limit:
        raise ValueError('Only the first16 frozen TRAIN plans are admitted')
    by_key={}
    for plan in native['plans']:
        tasks=plan.get('subtasks',[])
        if len(tasks)!=1 or tasks[0].get('type')!=module:raise ValueError('Native plan must be one typed skill')
        by_key.setdefault(match_key(plan,tasks[0],module=='close'),[]).append(plan)
    plans=[];records=[]
    for idx,source_plan in enumerate(source['plans'][:limit]):
        if not source_plan['init_config_name'].startswith('train/'):
            raise ValueError('A non-TRAIN initialization was supplied')
        source_task=source_plan['subtasks'][MODULE_STAGE[module]]
        if source_task['type']!=module:raise ValueError('Unexpected frozen chain stage')
        matches=by_key.get(match_key(source_plan,source_task,module=='close'),[])
        if len(matches)!=1:raise ValueError(f'{module} source row{idx}: expected exactly one native metadata match, found{len(matches)}')
        native_plan=copy.deepcopy(matches[0]);native_task=native_plan['subtasks'][0]
        differences={k:{'chain':source_task.get(k),'native_standalone':native_task.get(k)}
                     for k in set(descriptor(source_task))|set(descriptor(native_task))
                     if descriptor(source_task).get(k)!=descriptor(native_task).get(k)}
        label='EXACT_NATIVE_TASK_DESCRIPTOR'
        if module=='close':
            bowl_ids=[source_plan['subtasks'][j].get('obj_id') for j in (1,3,5)]
            if len(set(bowl_ids))!=1 or bowl_ids[0] is None:raise ValueError('Close diagnostic bowl identity is not unique')
            if source_task.get('remove_obj_id') is not None or native_task.get('remove_obj_id')!=bowl_ids[0]:
                raise ValueError('Unexpected Close object-removal difference')
            if set(differences)!={'remove_obj_id'}:raise ValueError('Undeclared Close physical metadata difference')
            label='NATIVE_STANDALONE_DIFFERENT_BOWL_PRESENCE'
        elif differences:raise ValueError('Undeclared native task metadata difference')
        uid=native_task.get('uid');uids=native_task.get('composite_subtask_uids')
        if not uid or uids!=[uid]:raise ValueError('Native singleton spawn UID is not explicit')
        plans.append(native_plan)
        records.append({'source_plan_index':idx,'source_uid':source_task['uid'],'native_spawn_uid':uid,
          'build_config_name':source_plan['build_config_name'],'init_config_name':source_plan['init_config_name'],
          'comparison_condition':label,'physical_metadata_differences':differences})
    if len({(p['build_config_name'],p['init_config_name']) for p in plans})!=limit:
        raise ValueError('Evaluator scenario assignment requires unique build/init rows')
    panel={'dataset':native['dataset'],'plans':plans};freeze(output_path,panel)
    manifest={'module_id':module,'source_sha256':sha(source_path),'native_plans_sha256':sha(native_path),
      'panel_sha256':sha(output_path),'selection':'first16 frozen TRAIN chain rows; physical metadata only; no outcomes',
      'native_initialization':'official single-skill premade spawn, not the actual predecessor handoff distribution',
      'matching_rule':'all descriptor fields exact except uid/composite UID; Close excludes only declared remove_obj_id and validates same bowl',
      'records':records}
    freeze(Path(output_path).with_suffix('.manifest.json'),manifest);return manifest


def native_spawn(root,module):
    return root/f'work/assets/data/scene_datasets/replica_cad_dataset/rearrange/spawn_data/set_table/{module}/train/spawn_data.pt'


def value_digest(value,torch):
    h=hashlib.sha256()
    def visit(x):
        if isinstance(x,torch.Tensor):
            if x.device.type!='cpu':raise ValueError('Filtering must occur entirely on CPU')
            t=x.detach().contiguous();h.update(b'tensor'+str(t.dtype).encode()+json.dumps(list(t.shape)).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            h.update(b'dict')
            for key in sorted(x):h.update(str(key).encode()+b'\0');visit(x[key])
        elif isinstance(x,(list,tuple)):
            h.update(type(x).__name__.encode())
            for item in x:visit(item)
        elif x is None or isinstance(x,(str,int,float,bool)):
            h.update(json.dumps(x,sort_keys=True,allow_nan=False).encode())
        else:raise TypeError(f'Unsupported spawn value type:{type(x)}')
    visit(value);return h.hexdigest()


def filter_spawn(source_path,panel_path,target_path):
    """Retain every sample/value for selected exact native UID keys; no resampling."""
    import torch
    torch.set_num_threads(2)
    source_path,panel_path,target_path=map(Path,(source_path,panel_path,target_path))
    uids=[p['subtasks'][0]['uid'] for p in read(panel_path)['plans']]
    if len(set(uids))!=len(uids):raise ValueError('Expected unique native UID rows')
    source_hash=sha(source_path)
    source=torch.load(source_path,map_location='cpu',weights_only=False)
    if not isinstance(source,dict):raise ValueError('Unexpected official spawn bank type')
    missing=[uid for uid in uids if uid not in source]
    if missing:raise ValueError(f'Native spawn UID missing:{missing}')
    kept={uid:source[uid] for uid in uids};records=[]
    for uid,values in kept.items():
        if not isinstance(values,dict) or not values:raise ValueError('Empty native spawn row')
        if not all(isinstance(v,torch.Tensor) and v.ndim>0 for v in values.values()):
            raise ValueError('Unexpected non-tensor spawn records; refuse silent projection')
        counts={len(v) for v in values.values()}
        if len(counts)!=1 or min(counts)<=0:raise ValueError('Inconsistent spawn sample counts')
        records.append({'uid':uid,'samples':next(iter(counts)),'values_sha256':value_digest(values,torch),
                        'fields':{k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in values.items()}})
    payload_hash=value_digest(kept,torch)
    target_path.parent.mkdir(parents=True,exist_ok=True)
    if target_path.exists():
        existing=torch.load(target_path,map_location='cpu',weights_only=False)
        if value_digest(existing,torch)!=payload_hash:raise RuntimeError('Existing filtered spawn values differ')
    else:
        tmp=target_path.with_name(target_path.name+f'.{os.getpid()}.tmp');torch.save(kept,tmp);tmp.replace(target_path)
    restored=torch.load(target_path,map_location='cpu',weights_only=False)
    if set(restored)!=set(uids) or value_digest(restored,torch)!=payload_hash:raise RuntimeError('Filtered spawn roundtrip differs')
    manifest={'source_sha256':source_hash,'source_bytes':source_path.stat().st_size,
      'panel_sha256':sha(panel_path),'filtered_sha256':sha(target_path),'filtered_bytes':target_path.stat().st_size,
      'all_selected_values_sha256':payload_hash,'selected_uid_count':len(uids),'source_uid_count':len(source),
      'all_samples_and_values_preserved':True,'filtering_device':'cpu','sampling_distribution_within_uid':'unchanged',
      'records':records}
    freeze(target_path.with_name(target_path.name+'.manifest.json'),manifest);return manifest


def prepare(root):
    main,plan=load_main(root);base=control(root);base.mkdir(parents=True,exist_ok=True)
    own_hash=sha(__file__);runtime=root/'work'/f'standalone_runtime_{own_hash[:12]}.py'
    if runtime.exists() and sha(runtime)!=own_hash:raise RuntimeError('Auxiliary immutable runtime differs')
    if not runtime.exists():runtime.write_bytes(Path(__file__).read_bytes())
    frozen={'version':2,'protocol':PROTOCOL,'old_aux_plan_sha256':sha(root/'outputs/standalone_aux/PLAN.json'),'operational_sha256':own_hash,'operational_script':str(runtime),
      'main_operational_script':plan['operational_script'],'main_operational_sha256':plan['operational_sha256'],
      'evaluation_source':plan['evaluation_source'],'evaluator_sha256':plan['evaluation_source_hashes']['codesign_hab/evaluate.py'],
      'training_queue_sha256':plan['training_queue_sha256'],'modules':list(MODULE_STAGE),'seeds':list(SEEDS),
      'native_train_plan_sha256':{m:sha(root/f'outputs/prepared_frozen/training/{m}.json') for m in MODULE_STAGE},
      'source_panel_sha256':sha(root/'outputs/prepared_frozen/panels/batches/calibration_000.json'),
      'lanes':LIMIT,'repeats':REPEATS,'horizon':HORIZON,'cap_per_candidate':CANDIDATE_CAP,
      'maximum_additional_calibration_transitions':AUX_CAP,'new_training_transitions':0,'heldout_transitions':0,
      'evaluation_hosts':['w1'],
      'combined_main_plus_aux_calibration_allocation':25500000+AUX_CAP,
      'main_route_changes':False,'close_condition':'NATIVE_STANDALONE_DIFFERENT_BOWL_PRESENCE',
      'wall_allowance_seconds':7*24*3600}
    assert AUX_CAP<=1000000 and 25500000+AUX_CAP<=30000000
    freeze(base/'PLAN.json',frozen);return main,plan,frozen


def panel_and_bank(root,module):
    main,_,aux=prepare(root)
    panel=root/MAIN_REL/f'panels/standalone_aux_{module}.json'
    manifest=make_panel(root/'outputs/prepared_frozen/panels/batches/calibration_000.json',
                        root/f'outputs/prepared_frozen/training/{module}.json',panel,module)
    bank=root/MAIN_REL/f'panels/standalone_aux_spawns/{module}.pt'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    result=subprocess.run([str(root/'work/env/bin/python'),aux['operational_script'],'--root',str(root),'filter-spawn',
        '--source',str(native_spawn(root,module)),'--panel',str(panel),'--target',str(bank)],
        check=True,capture_output=True,text=True,timeout=300,env=env)
    bank_manifest=read(bank.with_name(bank.name+'.manifest.json'))
    return panel,bank,manifest,bank_manifest


def copy_checkpoint(root,main,candidate,origin):
    """Own immutable copies avoid racing the main coordinator's sync folders."""
    aid=candidate['candidate_id'];rel=f'{AUX_REL}/checkpoints/{aid}/latest.pt'
    target=root/rel;target.parent.mkdir(parents=True,exist_ok=True)
    source=Path(candidate['checkpoint'])
    if origin=='w1':
        expected=sha(source)
        if not target.exists():
            tmp=target.with_name('latest.pt.incoming');shutil.copy2(source,tmp);tmp.replace(target)
    else:
        remote_source=main.rebased(str(source),root,True)
        expected=main.remote_python("import sys,hashlib;from pathlib import Path;print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())",[remote_source]).strip()
        if not target.exists():
            tmp=target.with_name('latest.pt.incoming')
            main.rsync('tianyue@10.45.6.114:'+remote_source,str(tmp));tmp.replace(target)
    if sha(target)!=expected:raise RuntimeError('Completed candidate checkpoint copy SHA differs')
    return dict(candidate,checkpoint=str(target),checkpoint_sha256=expected)


def prepare_job(root,module,seed,rows,origins):
    main,_,aux=prepare(root);panel,bank,panel_manifest,bank_manifest=panel_and_bank(root,module)
    base_catalog=read(root/f'outputs/prepared_frozen/catalogues/seed_{seed}.json')
    catalog=next(x for x in base_catalog['modules'] if x['module_id']==module)
    candidates=[];excluded=[]
    for c in catalog['candidates']:
        if c['variant']=='original':
            if sha(c['checkpoint'])!=c['checkpoint_sha256']:raise RuntimeError('Released parent checksum differs')
            candidates.append(c);continue
        row=rows[c['candidate_id']]
        if row['state']!='completed' or row['output_costs'].get('status') not in main.DONE_COST:
            excluded.append({'candidate_id':c['candidate_id'],'reason':'no completed retained checkpoint','worker_state':row['state']});continue
        origin=origins[c['candidate_id']]
        present=Path(c['checkpoint']).is_file() if origin=='w1' else main.remote_python(
            "import sys;from pathlib import Path;print(int(Path(sys.argv[1]).is_file()))",
            [main.rebased(c['checkpoint'],root,True)]).strip()=='1'
        if not present:
            excluded.append({'candidate_id':c['candidate_id'],'reason':'terminal-completed counter but checkpoint file is missing','worker_state':row['state']});continue
        candidates.append(copy_checkpoint(root,main,c,origins[c['candidate_id']]))
    phase=main.protocol_phase(f'aux_standalone_{module}_s{seed}_calibration');tid=main.protocol_task(f'aux_standalone_{module}_s{seed}')
    # Small diagnostics use W1's inter-task admission; a foreign-busy W2 must
    # not delay these checks. This host choice is frozen, not an outcome choice.
    host='w1'
    spec={'mode':'standalone','env_id':module.capitalize()+'SubtaskTrain-v0','module_id':module,
      'split':'calibration','task_plan_fp':str(panel),'spawn_data_fp':str(bank),
      'num_envs':LIMIT,'seed':88300+1000*list(MODULE_STAGE).index(module),
      'policies':{c['candidate_id']:{'config':c['config'],'checkpoint':c['checkpoint']} for c in candidates},
      'combinations':[{'combination_id':c['candidate_id'],'candidate_id':c['candidate_id']} for c in candidates],
      'repeats':REPEATS,'horizon':HORIZON,'transition_cap':len(candidates)*CANDIDATE_CAP,'wall_seconds':24*3600}
    task=main.write_eval(root,phase,tid,spec,host)
    for h in ('w1','w2'):freeze(root/f'outputs/pipeline/{phase}/queue_{h}.json',{'tasks':[task] if h==host else []})
    item={'family':'standalone','module_id':module,'seed':seed,'phase':phase,'host':host,'task_id':tid,
      'relative_result_dir':f'outputs/pipeline/{phase}/results/{tid}',
      'cap':spec['transition_cap'],'candidates':candidates,'excluded_candidates':excluded,
      'panel_manifest':panel_manifest,'spawn_manifest':bank_manifest,
      'uses_native_standalone_initialization':True,'main_routes_changed':False}
    freeze(control(root)/f'jobs/{module}_s{seed}/INVENTORY.json',item)
    return item


def mean(values):return sum(values)/len(values) if values else None
def metrics(eps):
    successes=[e for e in eps if e.success]
    return {'n':len(eps),'native_completions':len(successes),'native_completion_rate':len(successes)/len(eps),
      'all_episode_mean_steps':mean([e.duration for e in eps]),'all_episode_mean_contact':mean([e.contact for e in eps]),
      'successful_episode_mean_steps':mean([e.duration for e in successes]),
      'successful_episode_mean_contact':mean([e.contact for e in successes])}


def report(root,state,error=None):
    main,_,_=prepare(root);compose,_=main.imports(root);results=[];audits=[];cost_records=[]
    for study in state['studies'].values():
        item=study.get('item')
        if not item:continue
        status_path=root/f"outputs/pipeline/{item['phase']}/STATUS.json"
        status=read(status_path) if status_path.exists() else {}
        canonical_row=next((r for r in status.get(item['host'],{}).get('tasks',[]) if r['task_id']==item['task_id']),None)
        counter=canonical_row['output_costs'] if canonical_row else {}
        cost_records.append({'task_id':item['task_id'],'canonical_host':item['host'],
          'reserved':counter.get('physical_transitions_reserved'),'confirmed':counter.get('physical_transitions_confirmed'),
          'worker_state':canonical_row.get('state') if canonical_row else 'unknown','cost_status':counter.get('status'),
          'cap':item['cap'],'provenance_id':'pipeline/'+item['task_id']})
        folder=root/item['relative_result_dir'];ep_path=folder/'episodes.csv'
        if not ep_path.exists():continue
        groups,load_audit=compose.load_episodes(ep_path,'calibration')
        if (folder/'stages.csv').exists():
            audit=main.numeric_stage_audit(folder/'stages.csv','calibration',groups)
        else:audit={'missing':'all','mismatches':None}
        audits.append({'task_id':item['task_id'],'load_audit':load_audit,'accounting':audit})
        original=groups.get(item['module_id']+'_original',[]);original_by_id={e.episode_id:e for e in original}
        for c in item['candidates']:
            eps=groups.get(c['candidate_id'],[])
            row={'module_id':item['module_id'],'seed':item['seed'],'candidate_id':c['candidate_id'],
              'variant':c['variant'],'status':'observed' if len(eps)>=LIMIT*REPEATS else 'missing_or_partial',
              'metrics':metrics(eps) if eps else None,
              'comparison_condition':'NATIVE_STANDALONE_DIFFERENT_BOWL_PRESENCE' if item['module_id']=='close' else 'EXACT_NATIVE_TASK_DESCRIPTOR',
              'checkpoint_sha256':c['checkpoint_sha256']}
            pairs=[(original_by_id[e.episode_id],e) for e in eps if e.episode_id in original_by_id]
            good=[(a,b) for a,b in pairs if a.success and b.success]
            row['paired_vs_original']={'paired_episodes':len(pairs),
              'native_completion_rate_change':mean([int(b.success)-int(a.success) for a,b in pairs]),
              'all_episode_mean_steps_change':mean([b.duration-a.duration for a,b in pairs]),
              'all_episode_mean_contact_change':mean([b.contact-a.contact for a,b in pairs]),
              'both_success_episodes':len(good),'both_success_mean_steps_change':mean([b.duration-a.duration for a,b in good]),
              'both_success_mean_contact_change':mean([b.contact-a.contact for a,b in good])}
            results.append(row)
    all_observed=all(s['phase']=='REPORTED' for s in state['studies'].values())
    expected=sum(len(s.get('item',{}).get('candidates',[])) for s in state['studies'].values())
    accounting_ok=all(a['accounting']['missing']==0 and a['accounting']['mismatches']==0 for a in audits)
    complete=all_observed and len(results)==expected and expected>0 and all(r['status']=='observed' for r in results) and accounting_ok and not error
    cost_exact=bool(cost_records) and all(c['reserved'] is not None and c['confirmed'] is not None and c['worker_state'] in main.TERMINAL for c in cost_records)
    observed_reserved=sum(c['reserved'] or 0 for c in cost_records)
    observed_confirmed=sum(c['confirmed'] or 0 for c in cost_records)
    data={'initialization_comparison_mode':main.COMPARISON_MODE,'cross_process_trajectory_pairing':False,
      'paired_identifier_semantics':'Matched declared native scenario/repeat blocks; no identical physical trajectory claim',
      'scope':'additional TRAIN-only native single-skill diagnostics; no main selection or VAL changes',
      'completion':'complete_available_candidate_panels' if complete else 'partial_or_failed',
      'maximum_additional_real_calibration_transitions':AUX_CAP,'new_training_transitions':0,'new_heldout_transitions':0,
      'canonical_cost_records':cost_records,'reserved_transitions':observed_reserved if cost_exact else None,
      'confirmed_transitions':observed_confirmed if cost_exact else None,
      'last_observed_reserved_lower_bound':observed_reserved,'last_observed_confirmed_lower_bound':observed_confirmed,
      'rows':results,'stage_accounting_audits':audits,'studies':state['studies'],'error':error,
      'interpretation':'Standalone native completion is not conditional handoff compatibility. Close removes the bowl per official standalone task; full chain retains it. Successful-only resource means require joint inspection of completion changes.',
      'replication':'Three finetuning seeds share released parents; repeated original evaluation matches declared scenario/repeat blocks, not exact initial physical states or independent pretrained seeds.'}
    out=control(root);atomic(out/'REPORT.json',data)
    lines=['# 原生单技能质量与资源取舍（额外TRAIN诊断）','',
      '每个模块、每个微调seed：16个元数据匹配的TRAIN场景×4次原生初始化，最多200步；比较父策略、原奖励续训、快速与低接触版本。没有新增训练或VAL交互，不更改主实验选择。',
      '**Close采用原生单技能条件，会移除同一个碗；完整链保持碗存在。因此该行仅说明原生单技能质量，不能证明完整链兼容性。**',
      '同UID的所有原始spawn样本和值均保留；接触指标不是能耗或物理损伤。',
      '采用随机化重复区组的分布比较；同一场景/重复编号不保证跨进程完整物理状态或轨迹相同。','',
      '|模块|seed|变种|完成/样本|完成率|全部样本平均步数|全部样本平均接触|成功样本平均步数|成功样本平均接触|',
      '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    def fmt(v):return '—' if v is None else f'{v:.2f}'
    for r in results:
        v=r['metrics']
        if v:lines.append(f"|{r['module_id']}|{r['seed']}|{r['variant']}|{v['native_completions']}/{v['n']}|{v['native_completion_rate']:.1%}|{fmt(v['all_episode_mean_steps'])}|{fmt(v['all_episode_mean_contact'])}|{fmt(v['successful_episode_mean_steps'])}|{fmt(v['successful_episode_mean_contact'])}|")
    lines+=['','成功条件保持原生定义。成功样本资源对比受条件筛选影响，必须同时查看失败率；失败与缺失不填零。原始CSV、逐模块缺失/排除原因、配对变化和资源核对见REPORT.json及任务目录。',f"状态：{data['completion']}。额外校准最多{AUX_CAP:,}真实交互。"]
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n');return data


def run(root,execute,poll):
    if not execute:raise RuntimeError('Explicit run --execute is required after review')
    main,plan,aux=prepare(root);base=control(root)
    lock=(base/'coordinator.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read(base/'STATE.json') if (base/'STATE.json').exists() else fresh_aux_state(root)
    validate_aux_state(root,state)
    while True:
        try:
            if time.time()-state['started_epoch']>aux['wall_allowance_seconds']:raise RuntimeError('Finite auxiliary wall allowance exhausted')
            training={h:main.snapshot(root,h,q) for h,q in plan['training_queues'].items()}
            for h,snap in training.items():
                if snap.get('queue_sha256')!=plan['training_queue_sha256'][h]:raise RuntimeError('Frozen training queue differs')
            atomic(base/'TRAINING_STATUS.json',training)
            rows={t['task_id']:t for snap in training.values() for t in snap['tasks']}
            origins={t['task_id']:h for h,snap in training.items() for t in snap['tasks']}
            gate_path=root/SHARED_REL/'EVALUATOR_GATE.json'
            gate=read(gate_path) if gate_path.exists() else {}
            gate_ok=gate.get('status')=='ROOT_ADOPTED_PROTOCOL' and gate.get('evaluation_source_sha256')==aux['evaluator_sha256']
            for study in state['studies'].values():
                module,seed=study['module_id'],study['seed']
                if study['phase']=='WAIT_RELEVANT_TRAIN':
                    relevant=[f'{module}_{v}_s{seed}' for v in VARIANTS]
                    if not gate_ok or not main.gate_supports(root,'native_'+module) or not all(a in rows and rows[a]['state'] in main.TERMINAL for a in relevant):continue
                    try:study['item']=prepare_job(root,module,seed,rows,origins)
                    except ValueError as exc:
                        study['phase']='MISSING_METADATA';study['reason']=str(exc);atomic(base/'STATE.json',state);continue
                    freeze(base/f'jobs/{module}_s{seed}/TRAINING_BARRIER.json',{'tasks':[rows[a] for a in relevant],
                      'no_main_routing_changes':True,'no_final_outcomes_used':True})
                    study['phase']='LAUNCH';atomic(base/'STATE.json',state)
                if study['phase']=='LAUNCH':
                    main.launch_phase(root,study['item']['phase'],True);study['phase']='WAIT';atomic(base/'STATE.json',state)
                if study['phase']=='WAIT':
                    phase=study['item']['phase'];snaps={h:main.snapshot(root,h,f'outputs/pipeline/{phase}/queue_{h}.json') for h in ('w1','w2')}
                    atomic(root/f'outputs/pipeline/{phase}/STATUS.json',snaps)
                    if not all(main.all_terminal(s) for s in snaps.values()):
                        main.launch_phase(root,phase,True);continue
                    main.gather_one(root,study['item']);freeze(root/f'outputs/pipeline/{phase}/BARRIER.json',snaps)
                    study['phase']='REPORTED';atomic(base/'STATE.json',state)
            state['consecutive_errors']=0;state['last_poll_utc']=main.now();atomic(base/'STATE.json',state)
            if all(s['phase'] in {'REPORTED','MISSING_METADATA'} for s in state['studies'].values()):
                data=report(root,state);state['phase']='COMPLETE' if data['completion']=='complete_available_candidate_panels' else 'REPORTED_PARTIAL';atomic(base/'STATE.json',state);return
            time.sleep(poll)
        except (OSError,subprocess.SubprocessError,ValueError,RuntimeError,KeyError) as exc:
            state['last_error']=repr(exc);state['consecutive_errors']=state.get('consecutive_errors',0)+1;state['total_errors']=state.get('total_errors',0)+1;atomic(base/'STATE.json',state)
            if state['consecutive_errors']>=20 or time.time()-state['started_epoch']>aux['wall_allowance_seconds']:
                report(root,state,repr(exc));state['phase']='STOPPED_PARTIAL';atomic(base/'STATE.json',state);return
            time.sleep(poll)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    sub=p.add_subparsers(dest='command');sub.add_parser('inspect');sub.add_parser('prepare');sub.add_parser('status')
    sub.add_parser('metadata-check')
    f=sub.add_parser('filter-spawn');f.add_argument('--source',type=Path,required=True);f.add_argument('--panel',type=Path,required=True);f.add_argument('--target',type=Path,required=True)
    r=sub.add_parser('run');r.add_argument('--execute',action='store_true');r.add_argument('--poll-seconds',type=int,default=60)
    a=p.parse_args();root=a.root.resolve()
    if a.command in (None,'inspect'):
        print(json.dumps({'status':'CANDIDATE_NOT_ADOPTED_NO_LAUNCH','protocol':PROTOCOL,
            'source_sha256':sha(__file__),'new_control':str(control(root)),
            'new_main_plan':str(root/MAIN_REL/'PIPELINE_PLAN.json'),
            'production_ready':False,'environment_transitions':0,
            'all12_studies_fresh_including_old_REPORTED':True,
            'blockers':['Explicit main root adoption and per-native-module scope gate',
                        'Original deadline retained; original partial candidates never spliced']},indent=2));return
    if a.command=='filter-spawn':print(json.dumps(filter_spawn(a.source,a.panel,a.target),indent=2));return
    if a.command=='prepare':print(json.dumps(prepare(root)[2],indent=2));return
    if a.command=='status':
        path=control(root)/'STATE.json';print(json.dumps(read(path) if path.exists() else {'status':'not_started'},indent=2));return
    if a.command=='metadata-check':
        import tempfile
        with tempfile.TemporaryDirectory(prefix='standalone_metadata_',dir=root/'work') as td:
            summaries=[]
            for module in MODULE_STAGE:
                manifest=make_panel(root/'outputs/prepared_frozen/panels/batches/calibration_000.json',root/f'outputs/prepared_frozen/training/{module}.json',Path(td)/(module+'.json'),module)
                summaries.append({'module_id':module,'matched':len(manifest['records']),
                    'declared_condition_differences':sum(bool(r['physical_metadata_differences']) for r in manifest['records'])})
            print(json.dumps({'status':'passed','summaries':summaries,'environment_transitions':0,'services_launched':0},indent=2));return
    if not a.execute:p.error('run requires --execute after review')
    run(root,True,a.poll_seconds)

if __name__=='__main__':main()
