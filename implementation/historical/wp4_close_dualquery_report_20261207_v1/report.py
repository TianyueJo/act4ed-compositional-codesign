#!/usr/bin/env python3
"""File-only Close dual-objective report. Default inspection reads no outcomes."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse, datetime, hashlib, importlib.util, json, random, statistics, sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ANALYZER='work/wp4_close_analysis_20261207_v2/analyze.py'
ANALYZER_SHA='b657fb059184b15a8c81c96d567c7cfb8357d4d4dbd839c7f1df342f50e26b39'
SUPPLEMENT='outputs/close_dual_query_supplement_20261207_v1/FROZEN_SUPPLEMENT.json'
SUPPLEMENT_SHA='cdab33c162c79c08a079d43c7a3bf02af4f09cf58f6b47df728c24f98fd1a60a'
OUT='outputs/wp4_close_dualquery_report_20261207_v1'
PLAN_SHA='3580f55942c8f709a1bda3b041930e13b0b38ff46eb2cbc8abc4c5a71c596c40'
class MissingData(RuntimeError):pass

def need(ok,text):
    if not ok:raise ValueError(text)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def load_analyzer(root):
    p=root/ANALYZER;need(sha(p)==ANALYZER_SHA,'Reviewed analyzer changed')
    s=importlib.util.spec_from_file_location('close_dual_report_analyzer',p)
    m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
    return m

def inspect(root):
    expected=[root/SUPPLEMENT]
    for batch in range(4):
        base=root/f'outputs/pipeline/ev6_next_closecenter_s7000_final/results/ev6_next_closecenter_s7000_test_b{batch}'
        expected.extend(base/n for n in ('DRIVER_DONE.json','costs.json','raw_initialization_costs.json'))
    missing=[str(p.relative_to(root))for p in expected if not p.is_file()]
    return dict(status='WAIT_FROZEN_SUPPLEMENT_AND_COMPLETE_VAL'if missing else'FILES_PRESENT_NOT_SCORED',
                missing=missing,outcomes_read=False,new_environment_steps=0)

def counts(v):
    n=v['n']
    def count(name):
        x=n*v[name];need(abs(x-round(x))<1e-7,'Nonintegral observed count');return round(x)
    reach=count('reach');success=count('success');exposure=count('close_control_exposure')
    return dict(n=n,success_count=success,actual_entry_count=reach,positive_action_entry_count=exposure,
                zero_action_entry_count=reach-exposure,conditional_success=success/reach if reach else None)

def entry_summaries(rows,analyzer):
    def summary(values):
        if not values:return dict(n=0,mean=None,median=None,q25=None,q75=None,iqr=None)
        lo=analyzer.percentile(values,.25);hi=analyzer.percentile(values,.75)
        return dict(n=len(values),mean=statistics.fmean(values),median=statistics.median(values),
                    q25=lo,q75=hi,iqr=hi-lo)
    return {label:{field:summary([r[field]for r in subset])
                  for field in ('total_t','total_c','prefix_t','prefix_c','close_t','close_c')}
            for label,subset in [('all_actual_entries',[r for r in rows if r['reach']]),
                                  ('successful_entries_only',[r for r in rows if r['success']])]}

def family_intervals(groups,queries,routes,original,analyzer,replicates,seed):
    """Three fixed primary contrasts, paired scene draws; no test winner search."""
    primary=[q for q in queries if q['duration_budget']==5000]
    need(len(primary)==3,'Exactly three primary contrasts required')
    keys=sorted({r['scene']for r in groups[original]})
    blocks={cid:{k:[r for r in rows if r['scene']==k]for k in keys}for cid,rows in groups.items()}
    rng=random.Random(seed);samples={q['query_id']:[]for q in primary}
    for _ in range(replicates):
        draw=rng.choices(keys,k=len(keys))
        for q in primary:
            cid=routes[q['query_id']];d=q['duration_budget'];c=q['contact_budget']
            def probability(candidate):
                rows=[r for k in draw for r in blocks[candidate][k]]
                return sum(r['success']and r['total_t']<=d and r['total_c']<=c for r in rows)/len(rows)
            samples[q['query_id']].append(probability(cid)-probability(original))
    tail=.05/(2*3)
    return {qid:dict(confidence=1-.05/3,valid_replicates=len(values),
                    percentile_interval=[analyzer.percentile(values,tail),analyzer.percentile(values,1-tail)],
                    method='Approximate Bonferroni percentile scene-cluster interval, family of three fixed D=5000 contrasts; finite 1000-replicate tail approximation.')
            for qid,values in samples.items()}

def summarize(groups,queries,routes,original,analyzer,replicates=1000,seed=268881):
    """All selection is supplied by sealed TRAIN routes; never select using these rows."""
    metrics={cid:analyzer.metrics(rows,queries)for cid,rows in groups.items()}
    scene=analyzer.cluster_intervals(groups,queries,'scene',replicates,seed,original)
    process=analyzer.cluster_intervals(groups,queries,'batch',replicates,seed+1,original)
    family=family_intervals(groups,queries,routes,original,analyzer,replicates,seed)
    rows=[]
    for q in queries:
        qid=q['query_id'];cid=routes[qid];need(cid in groups,'Frozen route missing actual candidate')
        metric='joint/'+qid
        rows.append(dict(query=q,selected_combination_id=cid,selected_count=round(metrics[cid][metric]*64),n=64,
            role='primary'if q['duration_budget']==5000 else'secondary',
            original_count=round(metrics[original][metric]*64),
            selected_minus_original=metrics[cid][metric]-metrics[original][metric],
            scene_cluster95=scene['estimates'][cid][metric],
            paired_difference_scene_cluster95=scene['difference_vs_original'][cid][metric],
            process_batch_sensitivity95=process['difference_vs_original'][cid][metric],
            primary_family_bonferroni_interval=family.get(qid),
            original_p05_feasibility_choice=None))
    return dict(query_rows=rows,candidate_metrics=metrics,candidate_counts={cid:counts(v)for cid,v in metrics.items()},
                scene_cluster=scene,process_batch_sensitivity=process,
                entry_resource_summaries={cid:entry_summaries(rows,analyzer)for cid,rows in groups.items()},
                failure_stage_counts={cid:dict(Counter(str(r['failed_stage'])for r in rows if not r['success']))
                                      for cid,rows in groups.items()})


def load_supplement(root,expected_sha):
    p=root/SUPPLEMENT
    if not p.is_file():raise MissingData('Frozen TRAIN supplement missing')
    need(expected_sha==SUPPLEMENT_SHA and sha(p)==expected_sha,'Externally pinned TRAIN supplement changed')
    value=read(p)
    need(value['protocol']=='close-dual-query-supplement-v1','Wrong supplement protocol')
    need(value['source_sha256']=='7fa82b32155d42933f278630319fce75e82f0a4a9ce2925e0e4475ee7e115864' and
         value['plan_sha256']=='f0e375873654c629899d4007c0f0fff320358bc52a6a8cb72dfbb8741a5aaafc',
         'Supplement source/PLAN not independently reviewed')
    for relative,h in value['input_sha256'].items():
        need(relative.startswith('outputs/') and '..'not in Path(relative).parts and
             '/test/'not in relative and '/final/'not in relative,'Unexpected TRAIN/timing input')
        need(sha(root/relative)==h,'Frozen TRAIN/timing input changed')
    need(value['original_pmin_queries_unchanged']is True and value['original_pmin_all_six_abstain']is True,
         'Original feasibility selection changed')
    need(value['new_environment_interactions']==value['new_training_updates']==0,'Supplement changed physical scope')
    return value


def score(root,expected_sha):
    need(sha(HERE/'PLAN.json')==PLAN_SHA,'Frozen statistical PLAN changed')
    supplement=load_supplement(root,expected_sha)
    queries,routes,original=unpack_supplement(supplement)
    analyzer=load_analyzer(root);cfg,modules=analyzer.dependencies(root)
    groups=defaultdict(list);provenance=[]
    for item in analyzer.paths(root):
        if item['split']!='test' or item['native']:continue
        rows,proof=analyzer.load_task(root,item,modules);provenance.append(proof)
        for r in rows:groups[r['cid']].append(r)
    analyzer.validate_panels(groups,'test',list(groups))
    expected_ids={c['combination_id']for c in supplement['routes'][0]['candidate_counts']}
    need(set(groups)==expected_ids and original in groups,'Exact four Close candidates required')
    result=summarize(groups,queries,routes,original,analyzer)
    result.update(protocol='wp4-close-dualquery-val-descriptive-v1',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_sha256=sha(__file__),plan_sha256=sha(HERE/'PLAN.json'),supplement_sha256=expected_sha,
        supplement_frozen_utc=supplement['frozen_utc'],provenance=provenance,
        qualifications=[
          'Supplement frozen after physical VAL collection started, before reading its outcome scores; not a pre-collection registration.',
          'Original p=0.5 feasibility queries and abstentions remain unchanged. This separate objective maximizes joint functional success at the same resource budgets without lowering success standards.',
          'Every failed episode stays in the denominator64. Zero-action actual Close entries stay in the conditional denominator; no-entry conditional rates/replicates are undefined, not zero.',
          'Scene-cluster intervals pair declared scenes across candidates, not bitwise trajectories. Four process batches are a separate small-cluster sensitivity. Intervals condition on frozen TRAIN choices and do not cover their selection uncertainty.',
          'Three D=5000 contrasts form the primary family; approximate Bonferroni 98.333% percentile scene-cluster intervals supplement ordinary 95% intervals. Three D=548 contrasts are secondary descriptive only; do not promote the best-looking query.',
          'No native-versus-chain causal inference, no model or route reselection from VAL, no extra physical evaluation.'],
        new_environment_steps=0,new_policy_inference=0,new_updates=0)
    return result

def unpack_supplement(value):
    rows=value['routes'];need(len(rows)==6 and len({r['query_id']for r in rows})==6,'Six unique frozen queries required')
    queries=[];routes={};original=None
    for r in rows:
        candidates=r['candidate_counts'];need(len(candidates)==4,'Four TRAIN candidates required')
        need([c['variant']for c in candidates]==['Original','Continue','Fast','Gentle'],'Fixed tie order changed')
        need(all(c['n']==64 and type(c['qualifying_successes'])is int and 0<=c['qualifying_successes']<=64 and
                 c['q']==c['qualifying_successes']/64 for c in candidates),'Invalid TRAIN counts')
        ids=[c['combination_id']for c in candidates];need(len(set(ids))==4,'Duplicate TRAIN candidate')
        need(original is None or original==ids[0],'Original identity differs across queries');original=ids[0]
        counts=[c['qualifying_successes']for c in candidates];best=max(counts)
        chosen=0 if best-counts[0]<2 else next(i for i in (1,2,3)if counts[i]==best)
        need(r['selected_combination_id']==ids[chosen] and r['selected_count']==counts[chosen],
             'Supplement route does not follow sealed TRAIN rule')
        need(r['original_pmin_query_selected']is None and r['minimum_probability_filter']is None,'Original abstention/dual objective changed')
        d=r['duration_budget'];need(d in (5000,548),'Unexpected original duration budget')
        need(r['role']==('primary'if d==5000 else'secondary'),'Primary/secondary label changed')
        queries.append(dict(query_id=r['query_id'],duration_budget=d,contact_budget=r['contact_budget'],pmin=.5))
        routes[r['query_id']]=r['selected_combination_id']
    need(sum(q['duration_budget']==5000 for q in queries)==3,'Three primary budgets required')
    return queries,routes,original


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--score',action='store_true');p.add_argument('--supplement-sha256');a=p.parse_args();root=a.root.resolve()
    try:
        state=inspect(root)
        if not a.score:print(json.dumps(state));return 75 if state['missing']else 0
        need(a.supplement_sha256 is not None and len(a.supplement_sha256)==64,'Root-pinned supplement SHA required')
        if state['missing']:raise MissingData(', '.join(state['missing']))
        target=root/OUT;need(not target.exists(),'Exclusive output already exists')
        result=score(root,a.supplement_sha256);target.mkdir(parents=True)
        (target/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        lines=['# Close 双目标补充报告','',
            '原 p=0.5 可行性选择保持弃权；本报告仅评分在阅 VAL 成绩前另行冻结的 max-function 选择。',
            '规则冻结晚于物理 VAL 启动，不能称为采集前注册。','',
            '|query|冻结选择|joint命中/64|Original命中/64|差值|配对scene-cluster95%|',
            '|---|---|---:|---:|---:|---|']
        for r in result['query_rows']:
            label={'close_original':'Original','close_control_s7000':'Continue','close_fast_s7000':'Fast','close_gentle_s7000':'Gentle'}[r['selected_combination_id'].split('|')[-1]]
            lines.append(f"|{r['query']['query_id']}|{label}|{r['selected_count']}|{r['original_count']}|{r['selected_minus_original']:.4f}|{r['paired_difference_scene_cluster95']['percentile95']}|")
        lines+=['','三项 D=5000 是主查询家族；JSON 额外列 Bonferroni 98.333% 近似 cluster CI。D=548 三项仅次要描述，不选最好结果宣传。',
                '所有失败保留。条件 Close 以实际进入为分母，包括 0 action 进入；无进入不是成功率 0。',
                'C 为接触代价；不是能耗。CI 是固定有限面板抽样敏感性，不含 TRAIN 选配不确定性。']
        (target/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
        (target/'MANIFEST.json').write_text(json.dumps(dict(source_sha256=sha(__file__),plan_sha256=sha(HERE/'PLAN.json'),
            files={p.name:sha(p)for p in target.iterdir()if p.is_file()}),indent=2)+'\n')
        print(json.dumps(dict(status='DESCRIPTIVE_COMPLETE',output=str(target))));return 0
    except MissingData as e:print(json.dumps(dict(status='WAIT',error=str(e))));return 75
    except Exception as e:print(json.dumps(dict(status='BLOCKED_INVALID_EVIDENCE',error=repr(e))));return 2
if __name__=='__main__':raise SystemExit(main())
