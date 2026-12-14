"""Render closed prospective WP9 scores; never collect, fit, choose or bootstrap."""
from pathlib import Path
from collections import Counter
import argparse
import copy
import csv
import hashlib
import json

import numpy as np

ROOT = Path('/data/tianyuez/category_theory/mshab_research_20261206')
HERE = Path(__file__).resolve().parent
REL = Path('outputs/wp9_prospective_val_20261207_v1')
COLORS = {'M0':'#1976d2', 'K1':'#008577', 'K3':'#e59b00', 'K6':'#e59b00',
          'whole_chain_train_table':'#8958ad'}


class Waiting(RuntimeError):
    pass


def require(ok, text):
    if not ok:
        raise ValueError(text)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    p = Path(p)
    require(p.resolve() == p, 'Redirected report input')
    return json.loads(p.read_text())


def _gate(root):
    """Outcome files are not opened before the parent's completed-scoring gate."""
    base = root / REL
    state = read(base / 'STATE.json')
    if state.get('phase') != 'COMPLETE_SCORED':
        raise Waiting('WAIT_COMPLETE_SCORED')
    plan = read(base / 'PLAN.json'); freeze = read(base / 'PROSPECTIVE_FREEZE.json')
    require(freeze['PLAN_sha256'] == sha(base / 'PLAN.json'), 'Prospective PLAN changed')
    require(freeze['choices_sha256'] == sha(base / 'FROZEN_CHOICES.json'), 'Frozen choices changed')
    require(freeze['physical_result_dirs_absent'] and freeze['new_outcomes_not_created'], 'Missing precollection freeze evidence')
    require(plan['source_sha256'].get(str(HERE / 'report_outputs.py')) == sha(__file__), 'Renderer was not pinned by prospective PLAN')
    return base, state, plan, freeze


def _validate(results, frozen, freeze_sha):
    allrows = []
    for seed in (7000, 7001):
        result = results[seed]; ch = frozen[f'seed{seed}']
        expected = []
        for r in ch['E2']:
            expected.extend([(r['model'], r['query'], r['candidate'], 'functionality'),
                             (r['model'], r['query'], r['dual_candidate'], 'dual_max_function')])
        actual = [(r['model'], r['query'], r['candidate'], r['status_kind'])
                  for r in result['rows'] if r['model'] != 'fixed_O1P1']
        require(actual == expected, 'Renderer refuses changed/omitted frozen routes')
        require(result['prospective_freeze_sha256'] == freeze_sha, 'Scores belong to another prospective freeze')
        require(result['n_per_candidate'] == 64 and len(result['candidate_ids']) == (12 if seed == 7000 else 11), 'Incomplete23subject coverage')
        require(not result['old_scores_merged'] and not result['test_reselection'] and not result['refit'], 'Old score merge/refit refused')
        baseline = [r for r in result['rows'] if r['model'] == 'fixed_O1P1']
        require(len(baseline) == 18 and all(r['candidate'] == 'O1/P1' for r in baseline), 'Fixed Original coverage differs')
        for row in result['rows']:
            if row['candidate'] is None:
                require(row['status'] == 'ABSTAIN' and row['n'] is None and row['q'] is None, 'Abstention imputed')
            else:
                require(row['status'] == 'SCORED' and row['n'] == 64 and row['successes']/64 == row['q'], 'Incomplete primary score')
                require(row['baseline_successes']/64 == row['baseline_q'] and
                        (row['successes']-row['baseline_successes'])/64 == row['difference'], 'Changed paired score')
        require([(r['model'], r['mode'], r['query'], r['candidate']) for r in result['contracts']] ==
                [(r['model'], r['mode'], r['query'], r['candidate']) for r in ch['E3']], 'Secondary contract rerouting refused')
        allrows.extend(dict(seed=seed, **copy.deepcopy(r)) for r in result['rows'])
    require(len(allrows) == 288 and Counter(r['status'] for r in allrows) == {'SCORED':190, 'ABSTAIN':98}, '288label/190active/98abstain accounting differs')
    return allrows


def _csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v, ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def _save(fig, base, stem):
    for ext in ('png','pdf'):
        path = base / (stem+'.'+ext); require(not path.exists(), 'Exclusive figure exists')
        fig.savefig(path, dpi=180, bbox_inches='tight')


def figures(base, seed, result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = result['rows']; models = list(dict.fromkeys(r['model'] for r in rows if r['model'] != 'fixed_O1P1'))
    labels = list(dict.fromkeys((r['query']['D'],r['query']['C']) for r in rows))
    fig, axes = plt.subplots(2,len(models),figsize=(3.2*len(models),6),squeeze=False)
    for ri, kind in enumerate(('functionality','dual_max_function')):
        for ci, model in enumerate(models):
            ax = axes[ri,ci]; unique = {}
            for r in rows:
                if r['model']==model and r['status_kind']==kind and r['status']=='SCORED':
                    unique[(r['query']['D'],r['query']['C'],r['candidate'])] = r
            group=list(unique.values());ax.plot([0,1],[0,1],color='#999999',lw=.8)
            if group:
                ax.scatter([r['predicted_q'] for r in group],[r['q'] for r in group],s=30,color=COLORS[model],alpha=.75)
            else:
                ax.text(.5,.5,'All labels abstained',ha='center',va='center',transform=ax.transAxes,fontsize=9)
            title_model='Whole-chain table'if model=='whole_chain_train_table'else model
            title_kind='p-constrained'if kind=='functionality'else'dual max-q'
            ax.set(xlim=(0,1),ylim=(0,1),xlabel='Fixed TRAIN forecast',ylabel='Fresh observed joint q')
            ax.set_title(f'{title_model}\n{title_kind} | {len(group)} route-budget cells',fontsize=10)
            ax.grid(alpha=.16)
    fig.suptitle(f'Seed{seed}: selected-route forecasts, complete fresh64 panel',y=1.025,fontsize=13)
    fig.tight_layout();_save(fig,base,f'F1_FORECAST_VS_FRESH_s{seed}');plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(12,7.5),squeeze=False)
    for ri,kind in enumerate(('functionality','dual_max_function')):
        for ci,p in enumerate((.5,.75)):
            ax=axes[ri,ci];ax.axhline(0,color='#777777',lw=.8)
            for mi,model in enumerate(models):
                group=[r for r in rows if r['model']==model and r['status_kind']==kind and r['query']['p']==p]
                lookup={(r['query']['D'],r['query']['C']):r for r in group};xs=[];ys=[];lo=[];hi=[]
                for bi,budget in enumerate(labels):
                    r=lookup.get(budget)
                    if r is None or r['status']!='SCORED':continue
                    a,b=r['paired_scene_difference95'];v=r['difference']
                    xs.append(bi+(mi-(len(models)-1)/2)*.13);ys.append(100*v)
                    lo.append(100*(v-a));hi.append(100*(b-v))
                if xs:
                    # Draw endpoints directly: a percentile interval need not
                    # contain its point estimate in every finite sample.
                    ax.vlines(xs,np.asarray(ys)-lo,np.asarray(ys)+hi,color=COLORS[model],alpha=.7,lw=1)
                    ax.plot(xs,ys,'o',ms=4,color=COLORS[model],label=model,alpha=.85)
                else:ax.plot([],[],marker='x',ls='',color=COLORS[model],label=model+' (all abstain)')
            ax.set(xticks=range(9),xticklabels=[f'B{i+1}'for i in range(9)],xlabel='Frozen resource budget',
                   ylabel='Joint q - Original (percentage points)',title=f'{kind}; p={p}')
            ax.grid(alpha=.15);ax.legend(fontsize=7,loc='best')
    fig.suptitle(f'Seed{seed}: all9budgets; pointwise paired scene95 intervals',fontsize=13)
    caption='; '.join(f'B{i+1}:D={d:g},C={c:.1f}'for i,(d,c)in enumerate(labels))
    fig.text(.5,.015,caption,ha='center',fontsize=7,wrap=True)
    fig.text(.5,-.015,'Gaps mean abstention, not q=0. Shared labels/starts are correlated; intervals are not simultaneous guarantees.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.055,1,.96]);_save(fig,base,f'F2_PAIRED_DIFFERENCES_s{seed}');plt.close(fig)


def _table(rows, zh):
    header='|seed|model / objective|query|D|C|p|status|candidate|hits/64|Original/64|difference pp [scene95]|'
    lines=[header,'|---|---|---|---:|---:|---:|---|---|---:|---:|---|']
    for r in rows:
        q=r['query'];observed=r['status']=='SCORED'
        delta='—'
        if observed:
            a,b=r['paired_scene_difference95'];delta=f"{100*r['difference']:.2f} [{100*a:.2f},{100*b:.2f}]"
        lines.append(f"|{r['seed']}|{r['model']} / {r['status_kind']}|{q['query_id']}|{q['D']:g}|{q['C']:.2f}|{q['p']:g}|{r['status']}|{r['candidate'] or '—'}|{str(r['successes'])+'/64'if observed else '—'}|{str(r['baseline_successes'])+'/64'if observed else '—'}|{delta}|")
    return lines


def render(root=ROOT):
    root=Path(root).resolve();base,state,plan,freeze=_gate(root)
    targets=['SUMMARY_ZH.md','REPORT_ZH.md','REPORT_EN.md','E2_ALL_QUERY_SCORES.csv','E3_SECONDARY_SCORES.csv','REPORT_MANIFEST.json']
    require(not any((base/n).exists() for n in targets), 'Exclusive report outputs already exist')
    results={s:read(base/f'seed{s}/RESULTS.json') for s in(7000,7001)}
    rows=_validate(results,read(base/'FROZEN_CHOICES.json'),sha(base/'PROSPECTIVE_FREEZE.json'))
    costs=read(base/'ACTUAL_COSTS.json')
    secondary=[dict(seed=s,**copy.deepcopy(r)) for s in(7000,7001)for r in results[s]['contracts']]
    _csv(base/'E2_ALL_QUERY_SCORES.csv',rows);_csv(base/'E3_SECONDARY_SCORES.csv',secondary)
    for s in(7000,7001):figures(base,s,results[s])
    common_zh=['本轮是固定选择的前瞻补测：23个组合（12+11），每组合64回合，共1,472回合。两个seed使用同一批新初态和场景元数据，分别报告；不是1,472个独立场景，也不把两个seed合并为独立128初态。',
        '全部288个E2查询/模型/目标标签完整保留：190项已评分，98项为冻结弃权。相同9个资源预算各带p=.5/.75，且模型和路线共享场景，因此不是288个独立试验；不计算“可用查询平均获胜者”。',
        '模型为M0、K1、TRAIN选择的bestK及整链表。seed7000的bestK=K1，不是额外模型或独立复制；seed7001保留bestK实际标签。whole_chain_train_table使用WP9匿名平局规则，不冒充旧WP2路线。',
        '每项q是同一轨迹原生成功且T≤D、累计机器人接触C≤预算的比例，失败留在64分母。C不是能量。所有区间直接引用冻结评分器结果：场景聚类配对95%逐点区间，4批进程敏感性独立列于CSV；不作同时认证或事后选择正结果。',
        '新64初态来自未使用的官方VAL初态池，场景布局仍是同21类熟悉场景，不是新场景OOD；配对指相同场景/初态/spawn/seed元数据，不是GPU轨迹逐位相同。这里只执行Open→Pick局部链，不是完整SetTable。',
        'E3只作覆盖内的次要评分；未收集候选仍UNSCORABLE，弃权保留null，可靠性空分母未定义，不能填1。未改变原生成功标准、选择、预算或奖励；报告器没有拟合、重选或重算bootstrap。']
    common_en=['Fixed choices were frozen before this fresh validation:23subjects(12+11),64episodes each,1472total. Both training seeds share64new initial configurations and are reported separately; they are not1472independent scenes or128independent starts.',
        'All288E2 model/query/objective labels are retained:190scored and98frozen abstentions. Nine resource budgets have two p labels and share scenes; these are correlated labels, not288independent tests. No available-query winner average is reported.',
        'Roles are M0,K1,TRAIN-selected bestK,and whole-chain table. Seed7000 bestK=K1 is not another independent model. The table uses WP9 anonymous ties, not the exact historical WP2 route.',
        'q counts native success AND same-trajectory T<=D AND accumulated robot contact<=C, including failures in64. Contact is not energy. Pointwise paired scene-cluster95 intervals and separate4-process sensitivity are copied from the fixed scorer, without rebootstrap or simultaneous guarantees.',
        'The64unused officialVAL initializations belong to the same21familiar scene layouts, not scene OOD. Pairing is metadata correspondence, not bitwise GPU trajectories. The physical scope is local Open-to-Pick, not full SetTable.',
        'E3 is secondary and scored only where collected. Missing candidates remain UNSCORABLE, abstention is null, and undefined reliability is never replaced by1. No refitting,rerouting,reward change or bootstrap occurs in this renderer.']
    links='[PLAN](PLAN.json) · [PROSPECTIVE FREEZE](PROSPECTIVE_FREEZE.json) · [ACTUAL COSTS](ACTUAL_COSTS.json) · [E2 CSV](E2_ALL_QUERY_SCORES.csv) · [E3 CSV](E3_SECONDARY_SCORES.csv)'
    costtext=json.dumps(costs,ensure_ascii=False,indent=2)
    summary=['# 固定WP9选择：全量新初态验证','','\n\n'.join(common_zh),'',f"实际控制步确认 {costs['new_control_confirmed']:,} / 预约 {costs['new_control_reserved']:,}，上限 {costs['control_cap']:,}；初始化原始物理tick确认 {costs['raw_lane_ticks_confirmed']:,} / 预约 {costs['raw_lane_ticks_reserved']:,}，与控制步分账。训练/更新0；报告再利用不重复计费。",'',links,'','[完整中文表](REPORT_ZH.md) · [English report](REPORT_EN.md)']
    for filename,title,paragraphs,zh in [('REPORT_ZH.md','前瞻新64初态：全部冻结查询结果',common_zh,True),('REPORT_EN.md','Prospective fresh64: every frozen query result',common_en,False)]:
        lines=['# '+title,'','\n\n'.join(paragraphs),'',links,'']
        for s in(7000,7001):
            lines += [f'## Seed{s}','',f"Candidates={len(results[s]['candidate_ids'])}; scene clusters={results[s]['cluster_count']['scene']}; process blocks=4.",'']
            lines += _table([r for r in rows if r['seed']==s],zh)
            lines += ['',f'![Fixed forecast vs fresh](F1_FORECAST_VS_FRESH_s{s}.png)',f'![All frozen resource budgets: differences](F2_PAIRED_DIFFERENCES_s{s}.png)','']
            lines += ['### Secondary contract coverage','','```json',json.dumps(results[s]['contract_reliability_secondary'],ensure_ascii=False,indent=2),'```','']
        lines += ['## Cost provenance','','```json',costtext,'```','']
        with(base/filename).open('x')as f:f.write('\n'.join(lines)+'\n')
    with(base/'SUMMARY_ZH.md').open('x')as f:f.write('\n'.join(summary)+'\n')
    artifacts=[base/n for n in targets if n!='REPORT_MANIFEST.json']+sorted(base.glob('F[12]_*.png'))+sorted(base.glob('F[12]_*.pdf'))
    manifest=dict(protocol='wp9-prospective-reports-v1',source_sha256=sha(__file__),
        input_sha256={str((base/n).relative_to(root)):sha(base/n) for n in ('STATE.json','PLAN.json','PROSPECTIVE_FREEZE.json','FROZEN_CHOICES.json','ACTUAL_COSTS.json','seed7000/RESULTS.json','seed7001/RESULTS.json')},
        files={p.name:sha(p)for p in artifacts},all288labels=True,active_scored=190,frozen_abstain=98,
        refit=False,reroute=False,rebootstrap=False,new_environment_interactions=0)
    with(base/'REPORT_MANIFEST.json').open('x')as f:json.dump(manifest,f,indent=2);f.write('\n')
    return manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--render',action='store_true');a=p.parse_args()
    try:
        if a.render:result=render(a.root);print(json.dumps(dict(status='REPORTS_COMPLETE',files=len(result['files']))))
        else:_gate(a.root.resolve());print('READY_NOT_RENDERED')
        return 0
    except(FileNotFoundError,Waiting)as e:print(str(e));return 75
    except Exception as e:print(json.dumps(dict(status='REPORT_BLOCKED',error=repr(e))));return 2


if __name__=='__main__':raise SystemExit(main())
