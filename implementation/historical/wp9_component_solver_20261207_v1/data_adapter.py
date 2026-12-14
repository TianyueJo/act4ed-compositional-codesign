"""WP9 CPU-only adapters. TRAIN and hash-gated VAL have separate entry points.

Solver-facing identifiers are anonymous; raw identities are exported separately.
No simulator, policy module, Torch load, model inference, or training is imported.
"""
from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
import copy
import hashlib
import importlib.util
import json
import math
import sys
import numpy as np

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE = Path(__file__).absolute().parent
OUT_REL = Path('outputs/wp9_component_solver_20261207_v1')
_PLAN_BINDINGS = {}
_MODULES = {}
_MAPPING = {'local': {}, 'close': {}}
PINS = {
    'wp1': ('work/wp1_prediction_hierarchy_20261207_v1/analyze.py', '14d92925a53e04197a338bb1fd41e07c44d4cf1e5cdc96e649d9e0380ee634d2'),
    'wp2': ('work/wp2_feasibility_surface_20261207_v1/analyze.py', 'ebe4741f427ec8d0ba3c68b0d4b5300704cd697f409789e1f5070638157252c8'),
    'quick': ('work/offline_composition_quick_v1/analyze.py', 'f5887297a32023095eb1137bbfb78d991198909109ad6214380ffd19f842f6a6'),
    'val': ('work/wp5_newval_prediction_scores_20261207_v1/score.py', '9adae06c880114ae379cf23f894167ebf49484e6fb13279fb9b13bf59d08ec24'),
    'oldval': ('work/localquick_original_val_report_20261207_v1/analyze.py', '9ed92b0581db67a05038677ec7f14b7c5c6a88bfa1666aa7ed41ef4e0fd17494'),
    'close': ('work/wp4_close_analysis_20261207_v2/analyze.py', 'b657fb059184b15a8c81c96d567c7cfb8357d4d4dbd839c7f1df342f50e26b39'),
}
FEATURE_NAMES = ('opening_fraction', 'drawer_normalized_velocity', 'tcp_relative_x',
                 'tcp_relative_y', 'tcp_relative_z', 'object_linear_speed',
                 'object_angular_speed', 'absolute_quaternion_dot')
ROW_DTYPE = np.dtype([
    ('o','i1'),('p','i1'),('c','i1'),('success','?'),('T','i8'),('C','f8'),
    ('open_success','?'),('T_open','i8'),('C_open','f8'),
    ('pick_present','?'),('pick_success','?'),('T_pick','i8'),('C_pick','f8'),
    ('reach','?'),('prefix_T','i8'),('prefix_C','f8'),('close_T','i8'),('close_C','f8'),
    ('opening','f8'),('tcp_distance','f8'),('lane','i2'),('repeat','i4'),
    ('scene','U160'),('init','U200'),('sample_id','U400')])


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())


def bind_plan(plan_sha256, root=ROOT):
    root=Path(root).resolve()
    paths=[root/'work/wp9_component_solver_20261207_v1/PLAN.json',root/OUT_REL/'PLAN.json']
    require(len(plan_sha256)==64 and all(sha(p)==plan_sha256 for p in paths), 'WP9 frozen PLAN mismatch')
    value=read(paths[0]);require(value['protocol']=='wp9-component-codesign-offline-v1', 'Wrong WP9 PLAN')
    _PLAN_BINDINGS[str(root)]=plan_sha256
    return value


def _plan(root):
    root=Path(root).resolve()
    require(str(root) in _PLAN_BINDINGS, 'Call bind_plan with the root-frozen SHA before any real data load')
    return bind_plan(_PLAN_BINDINGS[str(root)],root)


def _module(root, name):
    key=(str(root),name)
    rel,digest=PINS[name];p=Path(root)/rel
    require(sha(p)==digest,'Changed reviewed adapter: '+rel)
    if key not in _MODULES:
        spec=importlib.util.spec_from_file_location('wp9_adapter_'+name,p)
        m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
        _MODULES[key]=m
    return _MODULES[key]


def _local_mapping(root, seed):
    quick=_module(root,'quick');cat=quick.read(quick.inputs(root,seed)['catalogue'])
    ids,pairs=quick._ordered_catalogue(cat)
    private={mid:{f'{mid[0].upper()}{i+1}':raw for i,raw in enumerate(ids[mid])} for mid in ('open','pick')}
    _MAPPING['local'][str(seed)]=private
    reverse={raw:(i,j) for (i,j),raw in pairs.items()}
    return ids,pairs,reverse,cat


def _close_mapping():
    raw=['close_original','close_control_s7000','close_fast_s7000','close_gentle_s7000']
    _MAPPING['close']={f'C{i+1}':cid for i,cid in enumerate(raw)}
    return {cid:f'C{i+1}' for i,cid in enumerate(raw)}


def write_mapping(root=ROOT):
    """Call once after both TRAIN seeds and Close TRAIN; never feed this to a solver."""
    _plan(root)
    require(set(_MAPPING['local'])=={'7000','7001'} and len(_MAPPING['close'])==4,'Mapping not complete')
    p=Path(root)/OUT_REL/'CANDIDATE_MAPPING.json'
    text=json.dumps({'scope':'Identity map outside solver; numeric pair/tie order is fixed',**_MAPPING},ensure_ascii=False,indent=2)+'\n'
    if p.exists(): require(p.read_text()==text,'Existing identity map differs')
    else:
        with p.open('x') as f:f.write(text)
    return {'path':str(p),'sha256':sha(p)}


def _anon_local(record):
    r=copy.deepcopy(record);i,j=map(int,r['pair']);anon=f'O{i+1}/P{j+1}'
    eid=r.get('episode_id',r['sample_id'].split('/',1)[1])
    r.update(cid=anon,sample_id=anon+'/'+eid,episode_id=eid)
    r['handoff_present']=bool(r['open_ok']);r['pick_present']=r['downstream'] is not None
    if r['open_ok']:
        h=np.asarray(r['h'],float)
        require(h.shape==(8,) and np.isfinite(h).all(),'Successful Open has missing/nonfinite interface')
        r['opening_fraction']=float(h[0]);r['tcp_object_distance']=float(np.linalg.norm(h[2:5]))
    else:r['opening_fraction']=r['tcp_object_distance']=None
    return r


def _native_rows(groups, raw_to_anon):
    require(set(groups)==set(raw_to_anon),'Native candidate identity differs')
    result={}
    for raw,rows in groups.items():
        anon=raw_to_anon[raw];result[anon]=[]
        for old in rows:
            r=copy.deepcopy(old);r['cid']=anon
            r['sample_id']=anon+'/'+old['sample_id'].split('/',1)[1]
            result[anon].append(r)
        require(len(result[anon])==64,'Native bank must contain every failure among64')
    return result


def numpy_rows(records, kind='local'):
    a=np.zeros(len(records),dtype=ROW_DTYPE);a['o']=a['p']=a['c']=-1
    a['opening']=a['tcp_distance']=np.nan
    for ix,r in enumerate(records):
        a[ix]['success']=bool(r['success']);a[ix]['T']=int(r['total_t']);a[ix]['C']=r['total_c']
        a[ix]['lane']=r['lane'];a[ix]['repeat']=r.get('repeat',r.get('batch',0))
        a[ix]['sample_id']=r.get('sample_id',r.get('episode_id',''))
        a[ix]['scene']=r.get('scene',r.get('block',{}).get('build',''))
        a[ix]['init']=r.get('init',r.get('block',{}).get('init',''))
        if kind=='local':
            a[ix]['o'],a[ix]['p']=r['pair'];a[ix]['open_success']=r['open_ok']
            a[ix]['T_open']=int(r['ta']);a[ix]['C_open']=r['ca']
            a[ix]['pick_present']=r['downstream'] is not None
            if r['downstream'] is not None:
                b=r['downstream'];a[ix]['pick_success']=bool(b[0]);a[ix]['T_pick']=int(b[1]);a[ix]['C_pick']=b[2]
            if r.get('opening_fraction') is not None:a[ix]['opening']=r['opening_fraction']
            if r.get('tcp_object_distance') is not None:a[ix]['tcp_distance']=r['tcp_object_distance']
        elif kind=='close':
            a[ix]['c']=int(r['cid'][1:])-1;a[ix]['reach']=r['reach']
            a[ix]['prefix_T']=int(r['prefix_t']);a[ix]['prefix_C']=r['prefix_c']
            a[ix]['close_T']=int(r['close_t']);a[ix]['close_C']=r['close_c']
            if r.get('entry_opening_fraction') is not None:a[ix]['opening']=r['entry_opening_fraction']
    return a


def _ledger(root, result):
    result=Path(result);done=read(result/'DRIVER_DONE.json');phase=result.parents[1]
    plans=[read(p) for folder in ('specs','remote_specs') for p in [(phase/folder/(result.name+'.raw_plan.json'))] if p.is_file() and sha(p)==done['plan_sha256']]
    require(len(plans)==1,'Ambiguous canonical cost host')
    physical=plans[0]['root'];host={'/data/tianyuez/category_theory/mshab_research_20261206':'wulab1','/data/tianyue/category_theory/mshab_research_20261206':'wulab2'}[physical]
    c=read(result/'costs.json');raw=read(result/'raw_initialization_costs.json')
    require(c['status']==raw['status']=='completed','Incomplete historical paid input')
    require(sha(result/'costs.json')==done['costs_sha256'] and sha(result/'raw_initialization_costs.json')==done['raw_sha256'],'Changed historical cost receipt')
    return dict(canonical_host=host,relative_cost_path=str((result/'costs.json').relative_to(root)),cost_sha256=done['costs_sha256'],
        confirmed=c['physical_transitions_confirmed'],reserved=c['physical_transitions_reserved'],uncertain=c['unconfirmed_reserved'],
        raw_confirmed=raw['raw_physics_lane_steps_confirmed'],raw_reserved=raw['raw_physics_lane_steps_reserved'],raw_uncertain=raw['unconfirmed_reserved'])


def unique_costs(bundles):
    by={}
    for b in bundles:
        for row in b.get('costs',[]):
            key=(row['canonical_host'],row['relative_cost_path'])
            require(key not in by or by[key]==row,'Conflicting canonical cost source')
            by[key]=row
    return {'sources':list(by.values()),**{k:sum(x[k] for x in by.values()) for k in ('confirmed','reserved','uncertain','raw_confirmed','raw_reserved','raw_uncertain')},'new_environment_interactions':0,'note':'Historical sources, counted once; raw ticks are not added to controls. Fold12 is an information restriction, not12 physically measured combinations.'}


def fold_pairs(fold, root=ROOT):return _module(root,'quick').fold_pairs(fold)


def split_fold(records, fold, root=ROOT):
    fit,held=fold_pairs(fold,root)
    a=[r for r in records if tuple(r['pair']) in fit];b=[r for r in records if tuple(r['pair']) in held]
    require(len(fit)==12 and len(held)==4 and not fit&held,'Fold overlap')
    require(not ({r['sample_id'] for r in a}&{r['sample_id'] for r in b}),'Held-out samples leaked into fit')
    require({tuple(r['pair']) for r in a}==fit and {tuple(r['pair']) for r in b}==held,'Missing fold candidates')
    return a,b


def resample_bank(rows, rng, repeat_blocks=False, root=ROOT):
    return _module(root,'wp1').resample_bank(rows,rng,repeat_blocks)


def audit_local(records, expected_per_pair=16):
    counts=Counter(tuple(r['pair']) for r in records)
    require(set(counts)=={(i,j) for i in range(4) for j in range(4)} and set(counts.values())=={expected_per_pair},'Require balanced16-pair screen')
    require(len({r['sample_id'] for r in records})==len(records),'Duplicate local episode')
    lane_sets={pair:{r['lane'] for r in records if tuple(r['pair'])==pair} for pair in counts}
    require(all(v==set(range(16)) for v in lane_sets.values()),'Unpaired sixteen-lane panels')
    for r in records:
        require(bool(r['open_ok'])==bool(r['handoff_present'])==bool(r['downstream'] is not None),'Open handoff/Pick count differs')
        downstream=r['downstream'];tb=downstream[1] if downstream else 0;cb=downstream[2] if downstream else 0
        require(r['total_t']==r['ta']+tb,'Local integer step sum differs')
        require(math.isclose(r['total_c'],r['ca']+cb,rel_tol=1e-6,abs_tol=1e-6),'Local contact sum differs')
        require(not r['success'] or (r['open_ok'] and downstream[0]),'Success cannot precede physical Pick')
        require(r['open_ok'] or (r['h'] is None and not r['success']),'Failure fabricated interface')
    opened=sum(r['open_ok'] for r in records)
    return dict(episodes=len(records),combinations=16,episodes_per_combination=expected_per_pair,
                open_successes=opened,Open_handoffs=opened,Pick_samples=opened,
                open_failures=len(records)-opened,failed_episode_resources_retained=True,step_contact_sums_match=True)


def load_train(seed, root=ROOT):
    root=Path(root).resolve();_plan(root);require(seed in (7000,7001),'Only frozen two seeds')
    quick=_module(root,'quick');wp1=_module(root,'wp1');wp2=_module(root,'wp2')
    records,prov=quick.load_calibration(root,seed);ids,pairs,reverse,cat=_local_mapping(root,seed)
    rows=[_anon_local(x) for x in records];audit=audit_local(rows)
    native_loader=wp1.dependency(root,'native');compose=wp1.dependency(root,'compose')
    native={};proof={};ledgers=[_ledger(root,quick.inputs(root,seed)['result'])]
    for mid in ('open','pick'):
        groups,npv,_=wp1.load_native_rows(root,seed,mid,native_loader,cat,compose)
        native[mid]=_native_rows(groups,{raw:f'{mid[0].upper()}{i+1}' for i,raw in enumerate(ids[mid])})
        proof[mid]=npv;ledgers.append(_ledger(root,native_loader.paths_for(root,seed,mid)['result']))
    _,panels,panel_prov=wp2.load_data(root,seed)
    panel=panels['shortlist_n64'];refined={}
    for raw in panel['cids']:
        pair=reverse[raw];name=f'O{pair[0]+1}/P{pair[1]+1}'
        refined[name]=[dict(cid=name,pair=list(pair),sample_id=name+'/'+v['episode_id'],episode_id=v['episode_id'],success=int(v['success']),total_t=v['T'],total_c=v['C'],scenario=v['scenario'],block=v['block']) for v in panel['records'] if v['cid']==raw]
        require(len(refined[name])==64,'Selected N64 incomplete')
    require(len(refined)<=8,'Wrong adaptive subset')
    ledgers.append(_ledger(root,wp2.phase_paths(root,seed,'refine')['result']))
    # Cross-loader equality: the WP2 screen must be the same256 actual joint observations.
    raw_screen={(r['cid'],r['sample_id'].split('/',1)[1]):(int(r['success']),r['total_t'],r['total_c']) for r in records}
    other={(r['cid'],r['episode_id']):(int(r['success']),r['T'],r['C']) for r in panels['screen_n16']['records']}
    require(raw_screen==other,'WP1/quick and WP2 joint screen banks differ')
    for f in range(4):split_fold(rows,f,root)
    return dict(kind='local_train',seed=seed,records=rows,rows=numpy_rows(rows),native=native,
        refinement_n64=refined,audit=audit,costs=ledgers,
        provenance={'screen':prov,'native':proof,'train_panels':panel_prov,'VAL_read':False},
        feature_names=FEATURE_NAMES,mapping_file=str(root/OUT_REL/'CANDIDATE_MAPPING.json'))


def verify_freeze_receipt(freeze_receipt, root=ROOT):
    root=Path(root).resolve();_plan(root)
    require(isinstance(freeze_receipt,dict),'Explicit freeze receipt required')
    required={'choices_path','choices_sha256','manifest_path','manifest_sha256'}
    require(required<=set(freeze_receipt),'Freeze receipt lacks four exact path/SHA fields')
    paths={}
    for field in ('choices','manifest'):
        p=Path(freeze_receipt[field+'_path']);p=p if p.is_absolute() else root/p
        require(root/OUT_REL in p.parents and p.resolve()==p,'Freeze evidence outside NEW WP9 namespace')
        require(sha(p)==freeze_receipt[field+'_sha256'],'Frozen choices/manifest SHA mismatch')
        paths[field]=p
    require(paths['choices'].name=='FROZEN_CHOICES.json','Unexpected choice filename')
    manifest=read(paths['manifest'])
    require(manifest.get('files',{}).get('FROZEN_CHOICES.json')==freeze_receipt['choices_sha256'],'Manifest does not seal choices before VAL load')
    choices=read(paths['choices'])
    require(choices.get('plan_sha256')==_PLAN_BINDINGS[str(root)],'Choices belong to a different WP9 PLAN')
    return choices


def _val_bundle(arr,layout,cids,reverse,provenance,cohort):
    require(arr.shape==(len(cids),64,3),'Wrong VAL matrix shape')
    anonymous=[];records=[]
    for ci,raw in enumerate(cids):
        require(raw in reverse,'VAL candidate outside TRAIN catalogue')
        pair=reverse[raw];anon=f'O{pair[0]+1}/P{pair[1]+1}';anonymous.append(anon)
        for pos,ctx in enumerate(layout):
            success,t,c=arr[ci,pos]
            records.append(dict(cid=anon,pair=list(pair),success=int(success),total_t=float(t),total_c=float(c),
                scene=ctx['scene'],init=ctx['initial'],batch=ctx['block'],lane=ctx['lane'],
                sample_id=f"{anon}/{cohort}/{ctx['block']}:{ctx['lane']}"))
    return dict(kind='local_val',cohort=cohort,array=arr.copy(),cids=anonymous,layout=copy.deepcopy(layout),records=records,provenance=provenance)


def load_val(seed, freeze_receipt, root=ROOT, include_old=False):
    root=Path(root).resolve();verify_freeze_receipt(freeze_receipt,root)
    _,_,reverse,_=_local_mapping(root,seed)
    mod=_module(root,'val');cfg,reader,main,compose=mod.dependencies(root)
    arr,_,budgets,layout,cids,prov=mod.load_newval(root,seed,cfg,reader,main,compose)
    result=_val_bundle(arr,layout,cids,reverse,prov,'new64')
    result['cohorts']={'new64':{k:v for k,v in result.items() if k!='cohorts'}}
    result['budgets']=budgets
    if include_old:result['cohorts']['old64']=load_old_val(seed,freeze_receipt,root)
    result['cohort_policy']='NEW64 primary. Never pool old/new64 or replace an unmeasured selection.'
    return result


def load_old_val(seed, freeze_receipt, root=ROOT):
    root=Path(root).resolve();verify_freeze_receipt(freeze_receipt,root)
    old=_module(root,'oldval');wp2=_module(root,'wp2')
    _,_,quick,main,compose=wp2.dependencies(root)
    _,_,groups,_,_,prov=old.verify_seed(root,seed,quick,main,compose)
    _,_,reverse,_=_local_mapping(root,seed);cids=sorted(groups)
    metadata=sorted(prov['actual_scenario_metadata'],key=lambda r:(r['batch'],r['lane']))
    layout=[dict(scene=r['build_config_name'],initial=r['init_config_name'],block=r['batch'],lane=r['lane']) for r in metadata]
    arr=np.empty((len(cids),64,3))
    for ci,cid in enumerate(cids):
        lookup={((int(e.episode_id.split(':')[0])-99000)//1000,int(e.episode_id.split(':')[1])):e for e in groups[cid]}
        require(len(lookup)==64,'Duplicate old64 configuration')
        for pos,ctx in enumerate(layout):
            ep=lookup[ctx['block'],ctx['lane']];arr[ci,pos]=[ep.success,ep.duration,ep.contact]
    return _val_bundle(arr,layout,cids,reverse,prov,'old64')


def _anon_close(rows, native=False):
    mapping=_close_mapping();result=[]
    for old in rows:
        r=copy.deepcopy(old);raw=r['cid'] if native else r['cid'].split('|')[-1]
        require(raw in mapping,'Unknown fixed Close candidate');r['cid']=mapping[raw]
        r['sample_id']=r['cid']+'/'+r['episode_id'];r['repeat']=r['batch']
        r['entry_opening_fraction']=r.get('entry_features',{}).get('recorded_opening_fraction')
        if r['entry_opening_fraction'] is not None:require(math.isfinite(r['entry_opening_fraction']),'Invalid Close opening')
        result.append(r)
    return result


def _load_close(split, root):
    mod=_module(root,'close');_,modules=mod.dependencies(root)
    chains=[];natives=[];proof=[];ledgers=[]
    for item in mod.paths(root):
        if item['split']!=split or (split=='test' and item['native']):continue
        rows,p=mod.load_task(root,item,modules);proof.append(p)
        result=root/f"outputs/pipeline/{item['phase']}/results/{item['tid']}";ledgers.append(_ledger(root,result))
        if item['native']:natives.extend(rows)
        else:chains.extend(rows)
    rawgroups=defaultdict(list)
    for x in chains:rawgroups[x['cid']].append(x)
    require(len(rawgroups)==4,'Four Close chains required');mod.validate_panels(rawgroups,split,list(rawgroups))
    if split=='calibration':
        p=root/'outputs/close_dual_query_supplement_20261207_v1/PREFIX_DIAGNOSTIC_TRAIN_ROWS.json';published=read(p)
        require(published['val_outcomes_read'] is False,'Published reference not TRAIN-only')
        cols=('cid','episode_id','success','reach','prefix_t','prefix_c','close_t','close_c')
        require(Counter(tuple(x[k] for k in cols) for x in chains)==Counter(tuple(x[k] for k in cols) for x in published['rows']),'Close TRAIN rows differ from published reach/cost reference')
    anonymous=_anon_close(chains);groups=defaultdict(list)
    for row in anonymous:groups[row['cid']].append(row)
    native_groups=defaultdict(list)
    for row in _anon_close(natives,True):native_groups[row['cid']].append(row)
    if split=='calibration':require(set(native_groups)=={'C1','C2','C3','C4'} and {len(v) for v in native_groups.values()}=={64},'Native Close bank incomplete')
    return dict(kind='close_train' if split=='calibration' else 'close_val',seed=7000,
        prefix_rows=anonymous,chain_rows=dict(groups),native_rows=dict(native_groups),rows=numpy_rows(anonymous,'close'),
        provenance=proof,costs=ledgers,audit={'episodes':256,'per_candidate':{k:len(v) for k,v in groups.items()},
        'reach_by_candidate':{k:sum(v['reach'] for v in rs) for k,rs in groups.items()},
        'native_per_candidate':{k:len(v) for k,v in native_groups.items()},'published_TRAIN_match':split=='calibration'},
        missing_entry_opening=sum(r['reach'] and r['entry_opening_fraction'] is None for r in anonymous))


def load_close_train(seed=7000, root=ROOT):
    root=Path(root).resolve();_plan(root);require(seed==7000,'Only Close seed7000')
    return _load_close('calibration',root)


def load_close_val(seed=7000, freeze_receipt=None, root=ROOT):
    root=Path(root).resolve();verify_freeze_receipt(freeze_receipt,root);require(seed==7000,'Only Close seed7000')
    return _load_close('test',root)


def audit_counts(bundle):
    if bundle['kind']=='local_train':return audit_local(bundle['records'])
    require(bundle['kind'] in ('close_train','close_val'),'Unsupported audit kind')
    require(set(bundle['chain_rows'])=={'C1','C2','C3','C4'} and {len(v) for v in bundle['chain_rows'].values()}=={64},'Close denominator mismatch')
    require(len(bundle['prefix_rows'])==256,'Prefix failure mass missing')
    for r in bundle['prefix_rows']:
        require(r['total_t']==r['prefix_t']+r['close_t'],'Close exact time sum mismatch')
        require(math.isclose(r['total_c'],r['prefix_c']+r['close_c'],rel_tol=1e-6,abs_tol=1e-6),'Close contact sum mismatch')
        require(not r['success'] or r['reach'],'Close success before actual handoff')
    return bundle['audit']


def write_train_cache(bundle, root=ROOT):
    root=Path(root).resolve();_plan(root)
    require(bundle['kind'] in ('local_train','close_train'),'TRAIN cache only')
    name=f"local_train_s{bundle['seed']}.json" if bundle['kind']=='local_train' else 'close_train_s7000.json'
    p=root/OUT_REL/'train_cache'/name;p.parent.mkdir(parents=True,exist_ok=True)
    value={k:v for k,v in bundle.items() if k!='rows'}
    value.update(cache_protocol='wp9-TRAIN-only-json-cache-v1',plan_sha256=_PLAN_BINDINGS[str(root)],adapter_sha256=sha(__file__))
    def convert(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,set):return sorted(v)
        raise TypeError(type(v).__name__)
    text=json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False,default=convert)+'\n'
    if p.exists():require(p.read_text()==text,'Existing TRAIN cache differs')
    else:
        with p.open('x') as f:f.write(text)
    return {'path':str(p),'sha256':sha(p),'kind':bundle['kind'],'seed':bundle['seed']}


def read_train_cache(path, expected_sha256, root=ROOT):
    root=Path(root).resolve();_plan(root);p=Path(path)
    require(root/OUT_REL/'train_cache' in p.parents and p.resolve()==p,'TRAIN cache outside new scope')
    require(sha(p)==expected_sha256,'TRAIN cache SHA mismatch')
    b=read(p)
    require(b['cache_protocol']=='wp9-TRAIN-only-json-cache-v1' and b['plan_sha256']==_PLAN_BINDINGS[str(root)] and b['adapter_sha256']==sha(__file__),'TRAIN cache source/PLAN differs')
    if b['kind']=='local_train':
        b['rows']=numpy_rows(b['records']);audit_local(b['records'])
    else:
        require(b['kind']=='close_train','Cache is not TRAIN');b['rows']=numpy_rows(b['prefix_rows'],'close');audit_counts(b)
    return b
