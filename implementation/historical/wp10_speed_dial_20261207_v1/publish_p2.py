"""Publish closed P2 native64 observations and the already frozen library.

Default inspect reads metadata only. --publish never selects or runs an Env.
It is separate from, and does not edit, the frozen full coordinator.
"""
from pathlib import Path
import argparse
import csv
import importlib.util
import json
import os
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT=ROOT/'outputs/wp10_speed_dial_20261207_v1'
ANALYSIS_SHA='9769bb57192c6b33f795ebb015bb429008a060268324f41998bc6a9d439b2333'
PHASE_SHA='6fa72b4f251fdac4fd03042808e0bd6c01a948759123c1337beea165b039c372'

def sha(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m

def summary(banks,library,graph,analysis,phase):
    """No selection call: check each frozen summary against its underlying rows."""
    rows=[]
    assert set(banks)==set(library)=={'open','pick'}
    for skill in('open','pick'):
        expected=set(phase.candidate_ids(skill));assert set(banks[skill])==expected
        kept=library[skill]['selected_candidate_ids']
        assert kept[0]==skill+'_original__scale1.0' and set(kept)<=expected
        for cid in phase.candidate_ids(skill):
            raw=banks[skill][cid]
            normalized=[analysis._native(r)for r in raw];analysis.validate_bank(normalized,64)
            measured=phase.native_summary(raw,64,cid)
            assert measured==library[skill]['all_summaries'][cid], 'Frozen library summary does not match closed P2 rows'
            gate=library[skill]['eligibility'][cid]
            rows.append(dict(module=skill,candidate=cid,n=64,successes=measured['successes'],
                success_rate=measured['success_rate'],mean_T=measured['mean_t'],mean_C=measured['mean_c'],
                timeout_failures=measured['failure_counts']['timeout_failure'],contact_failures=measured['failure_counts']['contact_failure'],
                retained=cid in kept,eligible=gate['eligible'],on_native_front=gate['on_native_3D_front'],
                relative_T_change=gate['relative_mean_t_change'],relative_C_change=gate['relative_mean_c_change'],
                success_retention=gate['success_retention']))
    structural=graph['status']!='FIXED_METADATA_DESIGN'
    if structural:assert any(len(library[m]['selected_candidate_ids'])==1 for m in('open','pick'))
    return dict(rows=rows,structural_stop=structural,graph_status=graph['status'],
        retained={m:library[m]['selected_candidate_ids']for m in('open','pick')},
        all_failure_resources_retained=True,already_frozen_selection_not_recomputed=True)

def publish():
    paths=[OUT/name for name in('PLAN_FULL.json','P2_NATIVE_ROWS.json','P2_LIBRARY.json','P3_GRAPH.json')]
    assert all(p.is_file()for p in paths), 'WAIT: P2 not closed/frozen'
    plan=read(paths[0])
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest
    assert sha(HERE/'analysis.py')==ANALYSIS_SHA and sha(HERE/'phase_analysis.py')==PHASE_SHA
    analysis=module('wp10_P2_publisher_analysis',HERE/'analysis.py')
    phase=module('wp10_P2_publisher_phase',HERE/'phase_analysis.py')
    data=summary(read(paths[1]),read(paths[2]),read(paths[3]),analysis,phase)
    target=OUT/'P2_reports';assert not target.exists(), 'Exclusive P2 report already exists'
    target.mkdir(parents=True)
    with(target/'ALL_NATIVE_COMPONENTS_64.csv').open('x',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data['rows'][0]));writer.writeheader();writer.writerows(data['rows'])
    with(target/'FROZEN_NATIVE_LIBRARY.json').open('x')as stream:json.dump(data,stream,indent=2,allow_nan=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for col,skill in enumerate(('open','pick')):
        ax=axes[0,col];bubble=axes[1,col]
        sub=[r for r in data['rows']if r['module']==skill]
        for i,r in enumerate(sub):
            ax.scatter(r['mean_T'],r['mean_C'],s=85 if r['retained'] else 40,marker='o'if r['retained']else'x',c=[plt.get_cmap('tab10')(i)])
            ax.annotate(r['candidate'].split('__')[-1]+f"  {r['successes']}/64"+(' retained'if r['retained']else''),
                (r['mean_T'],r['mean_C']),xytext=(5,8+11*i),textcoords='offset points',fontsize=8,
                arrowprops=dict(arrowstyle='-',color='#999',lw=.5))
            size=35+160*r['mean_C']/max(1.,max(x['mean_C']for x in sub))
            bubble.scatter(r['mean_T'],r['success_rate'],s=size,c=[plt.get_cmap('tab10')(i)],alpha=.65,
                marker='o'if r['retained']else'X')
            bubble.annotate(r['candidate'].split('__')[-1],(r['mean_T'],r['success_rate']),
                xytext=(5,8+11*i),textcoords='offset points',fontsize=8,
                arrowprops=dict(arrowstyle='-',color='#999',lw=.5))
        ax.set(title=skill,xlabel='All-episode mean T (control steps)',ylabel='All-episode mean contact force-sum');ax.grid(alpha=.2);ax.margins(.2)
        bubble.set(title=skill+'; larger bubble: greater mean contact (within skill)',xlabel='All-episode mean T (control steps)',ylabel='Native success /64',ylim=(-.04,1.06))
        bubble.grid(alpha=.2);bubble.margins(.2)
    fig.suptitle('P2 native64 component effects; all failures included; fixed library selection')
    fig.tight_layout()
    for ext in('png','pdf'):fig.savefig(target/f'F1_P2_native_components.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    lines=['# P2 原生组件库：64回合结果','',f"固定图状态：`{data['graph_status']}`。",'',
        '| 模块 | 动作方案 | 成功数/64 | 全回合mean T | 全回合mean C | 已保留 |',
        '|---|---|---:|---:|---:|---|']
    for r in data['rows']:lines.append(f"|{r['module']}|{r['candidate'].split('__')[-1]}|{r['successes']}/64|{r['mean_T']:.3f}|{r['mean_C']:.3f}|{r['retained']}|")
    lines+=['','这些是16个TRAIN初态×4个独立新进程块的实测回合；不是64个独立场景，也不是独立训练种子。全部失败和资源仍在分母，接触force-sum不等于能耗。',
        'P2规则已预先固定：以scale1.0为基线，成功率不下降超过20个百分点且全回合meanT或meanC相对变化严格大于15%，再按冻结规则最多保留三个额外方案。表中选择直接复制已冻结库，不从报告重新选择。',
        '均值上的变化不是joint(success,T,C)组合优势的证明；不同动作方案共享同一公开父策略。未达到门槛不代表所有可能策略都不存在trade-off。']
    if data['structural_stop']:lines+=['','至少一个模块只剩基线，无法让每个候选连接两个不同的上下游。流程按预定规则停止，没有降低图度数、提交链组合或查看速度方案的新VAL。该结果说明当前动作包装器未建立足够的可组合候选库，不是实现故障，也不是所有co-design问题的否定。']
    else:lines+=['','保留库满足稀疏图结构要求；实际链连接与新VAL的性能仍须分别看后续物理结果，本表不提前宣称兼容或优势。']
    (target/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    (target/'REPORT_EN.md').write_text('# P2 native component library:64episodes each\n\n'+
        f"Frozen graph status: `{data['graph_status']}`. The CSV retains all five dials per module and all failures. These are16TRAIN configurations across four fresh-process blocks, not64independent scenes or RL seeds. Selection is copied from the frozen P2 library: success within20percentage points ofscale1, and an absolute relative meanT or meanC change strictly above15%, then the predeclared ranking. No selection is recomputed by this report. Means do not establish joint chance-constrained composition gains; contact force-sum is not energy.\n\n"+
        ('A singleton module makes the fixed degree-two graph unsupported. The run stops without reducing graph degree or submitting P3/VAL. This is an informative structural negative, not a software failure or a universal absence of trade-offs.\n'if data['structural_stop']else'The library permits the frozen sparse graph; chain compatibility and freshVAL gains require their separate actual results.\n'))
    manifest=dict(source_sha256=sha(__file__),analysis_sha256=ANALYSIS_SHA,phase_sha256=PHASE_SHA,
        inputs={str(p):sha(p)for p in paths},files={p.name:sha(p)for p in target.iterdir()},new_Env=0,new_fitting=0,new_selection=0)
    (target/'REPORT_MANIFEST.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    return dict(status='P2_REPORTS_WRITTEN',structural_stop=data['structural_stop'],new_Env=0)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.publish:print(json.dumps(publish()))
    else:print(json.dumps(dict(status='WAIT'if not(OUT/'P2_LIBRARY.json').exists()else'READY_NOT_PUBLISHED',new_Env=0)))
