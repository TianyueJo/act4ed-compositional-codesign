#!/usr/bin/env python3
"""WP9 presentation functions. No simulator/GPU/data loading at import.

All numerical predictions, contrasts, uncertainty bands and selections are
supplied by the numeric experiment runner. This module draws them and writes
bilingual descriptive reports; it never selects a model using VAL outcomes.
"""
from pathlib import Path
from collections import defaultdict
import argparse, hashlib, importlib.util, json, math, sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODELS=('M0','K1','K3','K6')
COLORS={'Measured':'#333333','M0':'#6f64a8','K1':'#008c82','K3':'#2874b5','K6':'#df9331',
        'Native':'#6f64a8','Chain K1':'#008c82','Chain K3':'#2874b5','TRAIN measured':'#444444','VAL measured':'#c85c5c'}


def need(ok,text):
    if not ok:raise ValueError(text)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    return plt

def _save(fig,stem):
    stem=Path(stem);stem.parent.mkdir(parents=True,exist_ok=True);files=[]
    for ext in ('png','pdf'):
        p=stem.with_suffix('.'+ext);need(not p.exists(),'Do not overwrite report figure: '+str(p))
        fig.savefig(p,dpi=220,bbox_inches='tight');files.append(p)
    _pyplot().close(fig);return files

def _surface(values,n):
    x=np.asarray(values,dtype=float)
    if x.ndim==1:x=x[None,:]
    need(x.ndim==2 and x.shape[1]==n and np.isfinite(x).all(),'Missing/misaligned surface; never fill missing with zero')
    return x

def _front(grid,values,p):
    x=np.asarray(grid,dtype=float);q=np.asarray(values,dtype=float)
    need(x.ndim==2 and x.shape[1]==2 and q.shape==(len(x),),'Front dimensions differ')
    need(np.isfinite(x).all()and np.isfinite(q).all(),'Nonfinite front input')
    feasible=np.flatnonzero(q>=p);ids=[]
    if len(feasible):
        f=x[feasible]
        dominates=np.all(f[:,None,:]<=f[None,:,:],axis=2)&np.any(f[:,None,:]<f[None,:,:],axis=2)
        ids=feasible[~dominates.any(axis=0)].tolist()
    return x[sorted(ids,key=lambda i:(x[i,0],-x[i,1]))]

def front_panels(grid,measured_q,model_q,best_K,stem,seed,p_values=(.5,.75,.9)):
    """F1: cross-fit empirical catalogue envelope, discrete resource antichains."""
    plt=_pyplot();grid=np.asarray(grid,dtype=float)
    bank={'Measured':_surface(measured_q,len(grid)),'M0':_surface(model_q['M0'],len(grid)),
          'K1':_surface(model_q['K1'],len(grid))}
    if best_K not in ('M0','K1'):bank[best_K]=_surface(model_q[best_K],len(grid))
    fig,axes=plt.subplots(1,len(p_values),figsize=(12,3.8),squeeze=False)
    for ax,p in zip(axes[0],p_values):
        for name,q in bank.items():
            f=_front(grid,q.max(axis=0),p)
            if len(f):ax.plot(f[:,0],f[:,1],'o--',ms=3,lw=1.1,color=COLORS[name],label=name+(' (TRAIN-chosen)'if name==best_K and name!='K1'else''))
            else:ax.plot([],[],color=COLORS[name],label=name+' (empty)')
        ax.set(title=f'p = {p:g}',xlabel='Time budget D (control steps)',ylabel='Contact budget Cmax')
        ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=7)
    fig.suptitle(f'Component-predicted and measured resource antichains — seed {seed}',fontsize=12)
    fig.text(.5,.015,'Discrete TRAIN grid; dashed connectors guide the eye. Predictions use held-out-combination cross-fitting; all 16 combinations were already measured.\nBest K is chosen using TRAIN cross-fit errors: model-selection optimism remains; this is not a continuous-state guarantee.',ha='center',fontsize=7.5)
    fig.subplots_adjust(bottom=.24,top=.80,wspace=.35);return _save(fig,stem)


def model_metrics(seed_rows,stem):
    """F2 input rows: seed,model,grid_mae,query_mae,regret; optional noise band."""
    plt=_pyplot();seeds=sorted({r['seed']for r in seed_rows});fig,axes=plt.subplots(len(seeds),2,figsize=(9,3.1*len(seeds)),squeeze=False)
    for row,seed in enumerate(seeds):
        selected={r['model']:r for r in seed_rows if r['seed']==seed}
        for col,key,label in ((0,'query_mae','MAE at nine fixed resource budgets'),(1,'regret','Selection regret (probability)')):
            ax=axes[row,col];need(set(selected)==set(MODELS),'Four model rows required')
            y=[selected[m][key]for m in MODELS];ax.plot(range(4),y,'o-',color='#235789',lw=1.4)
            for i,v in enumerate(y):ax.annotate(f'{v:.3f}',(i,v),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
            noise=selected['M0'].get('noise',{}).get(key)
            if noise is not None:
                if noise.get('low')is not None and noise.get('high')is not None:ax.axhspan(noise['low'],noise['high'],color='#aaaaaa',alpha=.18,label='Empirical resampling reference')
                center=noise.get('median',noise.get('mean'))
                if center is not None:ax.axhline(center,color='#888888',ls='--',lw=1)
                ax.legend(frameon=False,fontsize=7)
            ax.set(xticks=range(4),xticklabels=MODELS,ylabel=label,title=f'Seed {seed}');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Prediction errors and resource-query decisions',fontsize=12)
    fig.text(.5,.012,'Point estimates shown; paired model-difference intervals are reported in the tables. The empirical resampling band is neither an irreducible noise bound nor an equivalence margin.',ha='center',fontsize=7.5)
    fig.subplots_adjust(bottom=.14,top=.87,hspace=.38,wspace=.34);return _save(fig,stem)


def learning_curve(rows,stem):
    """F3: repeated offline subset means/IQR, not confidence intervals."""
    plt=_pyplot();seeds=sorted({r['seed']for r in rows});fig,axes=plt.subplots(len(seeds),2,figsize=(9,3.1*len(seeds)),squeeze=False)
    grouped=defaultdict(list)
    for r in rows:grouped[r['seed'],r['model'],r['m']].append(r)
    for ri,seed in enumerate(seeds):
        for ci,key,label in ((0,'query_mae','MAE at nine resource budgets'),(1,'regret','Selection regret (probability)')):
            ax=axes[ri,ci]
            for model in MODELS:
                xs=sorted(m for s,mo,m in grouped if(s,mo)==(seed,model));ys=[];lo=[];hi=[]
                for m in xs:
                    vals=np.array([r[key]for r in grouped[seed,model,m]],dtype=float)
                    vals=vals[np.isfinite(vals)]
                    ys.append(float(vals.mean())if len(vals)else np.nan)
                    lo.append(float(np.quantile(vals,.25))if len(vals)else np.nan)
                    hi.append(float(np.quantile(vals,.75))if len(vals)else np.nan)
                if xs:ax.plot(xs,ys,'o-',color=COLORS[model],label=model,ms=3);ax.fill_between(xs,lo,hi,color=COLORS[model],alpha=.09)
            xs=sorted(m for s,mo,m in grouped if(s,mo)==(seed,'M0'));ys=[];lo=[];hi=[]
            for m in xs:
                vals=np.array([r.get('noise_'+key,np.nan)for r in grouped[seed,'M0',m]],dtype=float)
                vals=vals[np.isfinite(vals)]
                ys.append(float(vals.mean())if len(vals)else np.nan)
                lo.append(float(np.quantile(vals,.25))if len(vals)else np.nan)
                hi.append(float(np.quantile(vals,.75))if len(vals)else np.nan)
            if xs:ax.plot(xs,ys,'--',color='#777777',label='Resampling reference',lw=1);ax.fill_between(xs,lo,hi,color='#777777',alpha=.09)
            ax.set(xticks=(4,6,8,12),xlabel='Combinations used to fit (offline subset)',ylabel=label,title=f'Seed {seed}');ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=7)
    fig.suptitle('Offline component reuse versus measured-combination count',fontsize=12)
    fig.text(.5,.012,'Lines: subset means; shading: IQR across the frozen 50 subset draws, not a CI. All 16 combinations were physically measured and paid; this experiment does not establish realized measurement savings.',ha='center',fontsize=7.4)
    fig.subplots_adjust(bottom=.15,top=.87,hspace=.40,wspace=.34);return _save(fig,stem)


def close_predictions(rows,stem):
    """F4 normalized long rows: candidate,D,C,series,q; null q remains a gap."""
    plt=_pyplot();candidates=sorted({r['candidate']for r in rows});ds=sorted({r['D']for r in rows})
    fig,axes=plt.subplots(len(ds),len(candidates),figsize=(3.1*len(candidates),2.8*len(ds)),squeeze=False)
    series_order=('TRAIN measured','VAL measured','Native','Chain K1','Chain K3')
    for di,d in enumerate(ds):
        for ci,candidate in enumerate(candidates):
            ax=axes[di,ci]
            for series in series_order:
                block=sorted([r for r in rows if r['D']==d and r['candidate']==candidate and r['series']==series],key=lambda r:r['C'])
                if not block:continue
                xx=[r['C']for r in block];yy=[np.nan if r['q']is None else r['q']for r in block]
                ax.plot(xx,yy,'o-'if'measured'in series else'o--',color=COLORS[series],ms=3,lw=1.1,label=series)
            ax.set(title=f'{candidate}; D = {d:g}',xlabel='Contact budget Cmax',ylabel='Joint system success probability',ylim=(-.025,1.025));ax.grid(alpha=.15)
            ax.ticklabel_format(axis='x',style='sci',scilimits=(4,4))
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=5,loc='upper center',bbox_to_anchor=(.5,.94),frameon=False,fontsize=8)
    fig.suptitle('Fixed-prefix Close composition: native and chain-derived kernels',fontsize=12)
    fig.text(.5,.01,'All paths include prefix failures and costs. Native Close removes the bowl; the physical chain retains it. These are different input conditions, not a causal effect. Missing predictions remain missing.',ha='center',fontsize=7.3)
    fig.subplots_adjust(top=.80,bottom=.13,hspace=.50,wspace=.35);return _save(fig,stem)


def contract_regions(grid,measured_q,model_q,contract_by_K,stem,seed,p_values=(.5,.75,.9)):
    """F5: discrete empirical/predicted/nominal-contract resource frontiers."""
    plt=_pyplot();grid=np.asarray(grid,dtype=float);measured=_surface(measured_q,len(grid)).max(axis=0)
    ks=[k for k in ('K1','K3','K6')if k in contract_by_K];fig,axes=plt.subplots(len(ks),len(p_values),figsize=(11,2.8*len(ks)),squeeze=False)
    for ki,k in enumerate(ks):
        pred=_surface(model_q[k],len(grid)).max(axis=0)
        point=_surface(contract_by_K[k]['point'],len(grid)).max(axis=0)
        lower=_surface(contract_by_K[k]['lower'],len(grid)).max(axis=0)
        for pi,p in enumerate(p_values):
            ax=axes[ki,pi];feasible=measured>=p
            ax.scatter(grid[feasible,0],grid[feasible,1],s=10,marker='s',color='#bbbbbb',alpha=.28,label='Measured feasible grid')
            for label,q,color,marker in [('Measured',measured,'#333333','s'),('Component prediction',pred,'#008c82','o'),('Point contract',point,'#df9331','^'),('Nominal CP contract',lower,'#6f64a8','D')]:
                f=_front(grid,q,p)
                if len(f):ax.plot(f[:,0],f[:,1],marker+'--',ms=3,lw=1,color=color,label=label)
                else:ax.plot([],[],color=color,label=label+' (empty)')
            ax.set(title=f'{k}; p = {p:g}',xlabel='Time budget D (control steps)',ylabel='Contact budget Cmax');ax.grid(alpha=.12)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,frameon=False,fontsize=7)
    fig.suptitle(f'TRAIN resource regions and nominal contracts — seed {seed}',fontsize=12)
    fig.text(.5,.008,'CP bounds are class-average IID approximations, not state-uniform or simultaneous guarantees. Fallback adds class-exchangeability assumptions. Discrete frontiers only; empty regions are reported, not filled.',ha='center',fontsize=7.3)
    fig.subplots_adjust(top=.88,bottom=.10,hspace=.50,wspace=.35);return _save(fig,stem)


def _fmt(x):return 'NA'if x is None else(f'{x:.4f}'if isinstance(x,(float,np.floating))else str(x))
def _table(headers,rows):
    escape=lambda x:_fmt(x).replace('|','\\|')
    return ['|'+'|'.join(headers)+'|','|'+'|'.join('---'for _ in headers)+'|']+['|'+'|'.join(map(escape,row))+'|'for row in rows]


def write_reports(output_root,summary):
    """Summary accepts already computed numbers/intervals, never refits results.

    Required normalized fields: model_rows, best_K_by_seed, evidence_rows and
    provenance. Optional val_rows, contract_summary, limitations, figure_files.
    evidence_rows are {hypothesis,seed,metric,estimate,paired95,interpretation}.
    """
    root=Path(output_root);need(all(not(root/n).exists()for n in ('REPORT_ZH.md','REPORT_EN.md')),'Do not overwrite WP9 report')
    modelrows=summary['model_rows'];best=summary['best_K_by_seed'];seeds=sorted(best,key=str)
    first=[]
    for seed in seeds:
        r={v['model']:v for v in modelrows if str(v['seed'])==str(seed)}
        first.append(f"{seed}: M0 {_fmt(r['M0']['query_mae'])}, K1 {_fmt(r['K1']['query_mae'])}")
    val=summary.get('val_rows',[]);scorable=sum(r.get('status')in('SCORABLE','SCORED')for r in val)
    h1=[]
    for seed in seeds:
        entries={r['metric'].split(': ')[-1]:r for r in summary.get('evidence_rows',[])
                 if str(r['seed'])==str(seed)and r['hypothesis']=='H1'}
        def positive(metric):
            ci=entries.get(metric,{}).get('paired95');return ci is not None and ci[0]>0
        h1.append((seed,positive('query_mae'),positive('regret')))
    full_h1=all(a and b for _,a,b in h1)
    fixedlimits=[
      ('真实的16组首筛均已测量并付费；四折12/4及E5只是离线信息限制，不是已实现的采集节省。','All 16 screening combinations were measured and paid; 12/4 cross-fitting and E5 restrict information offline, not realized acquisition cost.'),
      ('VAL已被人阅览过；此次代码在评分前冻结的检验是回顾性的。模型选择依据TRAIN，选配缺少VAL时不可评分且不替换。','VAL was previously revealed to people; code-before-score freezing makes this a retrospective check. TRAIN chooses models; unmeasured VAL choices stay unscorable and are not replaced.'),
      ('NEW64与OLD64仅按已冻结可评分规则分别使用，不合并；不同cohort之间不能伪称同一配对试验。','NEW64 and OLD64 are used separately under the frozen coverage rule, never pooled; results from different cohorts are not one paired experiment.'),
      ('whole_chain_train_table 是本轮匿名候选平局规则重算的TRAIN查表对照，不等同于旧WP2按均值T/C平局规则冻结的路由；新旧选择不能混称。','whole_chain_train_table is recomputed using this study\'s anonymous candidate tie rule. It is not the earlier WP2 route frozen using mean-T/C tie-breaking; these selections must not be conflated.'),
      ('K细化的区间重叠或落在经验重抽样带内，不能证明K1充分或模型等价。经验噪声参考并非不可约噪声下界。','Overlapping intervals or performance inside the resampling reference do not establish K1 sufficiency or equivalence. The empirical noise reference is not an irreducible lower bound.'),
      ('合同为类别平均/IID近似；隐藏状态、过程依赖、fallback及多重搜索均限制其解释，不能称逐状态统一认证。','Contracts use class-average/IID approximations; hidden state, process dependence, fallback and multiple searches prevent state-uniform certification.'),
      ('C是非手指机器人接触代价，不是能耗、损伤或安全保证；联合资源来自同一轨迹，失败保留。','C is nonfinger robot contact cost, not energy, damage or a safety guarantee. Resource events use same-trajectory joint outcomes and retain failures.')]
    for language in ('ZH','EN'):
        zh=language=='ZH';lines=['# WP9：组件驱动的 co-design 离线求解器'if zh else'# WP9: Offline component-driven co-design solver','']
        # Exactly three opening conclusions, with no unsupported significance claim.
        lines += [
          (('H1在两seed的误差与遗憾上均获配对区间支持。'if full_h1 else'H1仅获部分或混合支持：误差改善与遗憾改善分别检验，不能由MAE结论替代遗憾证据。')if zh else('H1 has paired-interval support for both error and regret in both seeds.'if full_h1 else'H1 has only partial or mixed support: error and regret require separate evidence, and MAE improvement does not establish regret improvement.'))+' '+('九预算MAE：'if zh else'Nine-budget MAE: ')+'; '.join(first)+'.',
          ('TRAIN选择的接口粒度为：'if zh else'TRAIN-selected interface granularity is: ')+'; '.join(f'{s}: {best[s]}'for s in seeds)+('；该选择的乐观偏差与配对证据需同时考虑。'if zh else'; model-selection optimism and paired evidence remain relevant.'),
          (f'当前VAL评分记录中{scorable}/{len(val)}条可评分；不可用项不得替换或据可用项宣称优越，合同缺少可评分分母时可靠性不可估计。'if zh else f'{scorable}/{len(val)} reported VAL score records are scorable; missing choices are not replaced or used for available-only superiority claims, and contract reliability is undefined without a scorable denominator.'),'']
        lines += ['## 预测与选择误差'if zh else'## Prediction and decision errors','']
        lines += _table(['seed','model','supported/requested','grid MAE','9-budget MAE','regret'],[[r['seed'],r['model'],f"{r.get('available_candidates')}/{r.get('requested_candidates')}",r.get('grid_mae'),r.get('query_mae'),r.get('regret')]for r in modelrows])
        lines += ['','### 实际接口粒度'if zh else'### Effective interface granularity','']
        lines += _table(['seed','model','fit','fallback banks','total banks'],[[r.get(k)for k in ('seed','model','fit','fallback','total')]for r in summary.get('fallback_rows',[])])
        lines += ['','名义K不等于实际条件类别数；任一稀疏类别触发整个候选回退到K1。'if zh else'Nominal K is not effective conditioning granularity; any sparse class sends the entire candidate back to K1.']
        lines += ['','## H1–H4 证据'if zh else'## H1–H4 evidence','']
        evidence=summary.get('evidence_rows',[])
        lines += _table(['claim','seed','metric','estimate','paired 95%','interpretation'],[[r.get('hypothesis'),r.get('seed'),r.get('metric'),r.get('estimate'),r.get('paired95'),r.get('interpretation')]for r in evidence])
        lines += ['','### 前沿覆盖与空集'if zh else'### Frontier coverage and empty sets','']
        lines += _table(['seed','model','p','Hausdorff','empty status','shared/union','tie-aware support'],
                         [[r.get(k)for k in ('seed','model','p','hausdorff','empty_status','shared_over_union','support_agreement')]
                          for r in summary.get('front_rows',[])])
        lines += ['','## VAL 可评分性'if zh else'## VAL score coverage','']
        lines += _table(['seed','model','query','status','selected','cohort','joint count','n'],[[r.get('seed'),r.get('model'),r.get('query_id'),r.get('status'),r.get('selected'),r.get('cohort'),r.get('count'),r.get('n')]for r in val])
        lines += ['','### 离线复用覆盖'if zh else'### Offline reuse coverage','']
        lines += _table(['seed','m','model','subsets','mean supported','min supported','requested'],[[r.get(k)for k in ('seed','m','model','subsets','mean_supported','min_supported','requested')]for r in summary.get('e5_coverage',[])])
        lines += ['','## 名义合同'if zh else'## Nominal contracts','', '```json',json.dumps(summary.get('contract_summary',{}),ensure_ascii=False,indent=2),'```','']
        lines += ['## Close'if zh else'## Close composition','']
        close=summary.get('close_summary',{})
        lines += _table(['model','query','frozen Close','predicted q','VAL count','VAL n'],
            [[r.get('model'),r.get('query_id'),r.get('candidate'),r.get('predicted_q'),r.get('VAL_count'),r.get('VAL_n')]for r in close.get('VAL_scores',[])])
        lines += ['','六预算平均有符号偏差（预测−实测）；不是显著性检验。'if zh else'Mean signed bias over six budgets (prediction minus observation); not a significance test.','']
        lines += _table(['model','Close','TRAIN bias','VAL bias','positive VAL bias points/6'],
            [[r.get(k)for k in ('model','candidate','TRAIN_bias','VAL_bias','positive_VAL_points')]for r in close.get('bias_rows',[])])
        lines += ['','```json',json.dumps({k:v for k,v in close.items()if k not in ('VAL_scores','bias_rows')},ensure_ascii=False,indent=2),'```','']
        lines += ['## 图'if zh else'## Figures','']
        for filename in summary.get('figure_files',[]):
            if str(filename).endswith('.png'):lines.append(f'![{Path(filename).stem}]({filename})')
        lines += ['','## 局限'if zh else'## Limitations','']
        lines += ['- '+text[0 if zh else 1]for text in fixedlimits]
        lines += ['- '+str(x)for x in summary.get('limitations',[])]
        lines += ['','## 来源'if zh else'## Provenance','', '```json',json.dumps(summary['provenance'],ensure_ascii=False,indent=2),'```','']
        (root/f'REPORT_{language}.md').write_text('\n'.join(lines)+'\n')
    return [root/'REPORT_ZH.md',root/'REPORT_EN.md']


def _freeze_guard(base,provenance):
    """Verify the existing numeric-runner gate before reading any WP9 VAL JSON."""
    receipt_path=base/'FROZEN_CHOICES_RECEIPT.json';receipt=read(receipt_path)
    paths={}
    for kind in ('choices','manifest'):
        path=Path(receipt[kind+'_path'])
        if not path.is_absolute():path=ROOT/path
        need(base.resolve()in path.resolve().parents and path.resolve()==path,'VAL freeze path outside WP9')
        need(sha(path)==receipt[kind+'_sha256'],'WP9 freeze evidence changed')
        paths[kind]=path;provenance[str(path)]=sha(path)
    need(read(paths['manifest'])['files']['FROZEN_CHOICES.json']==receipt['choices_sha256'],'Choices were not sealed')
    need(read(paths['choices'])['plan_sha256']==sha(base/'PLAN.json'),'Freeze belongs to a different PLAN')
    provenance[str(receipt_path)]=sha(receipt_path)


def _contract_summary(train_choices,val_contracts):
    """Descriptive query-label coverage, not independent reliability trials."""
    reference=np.asarray(train_choices['refinement_q'],dtype=float)
    budgets=[tuple(x)for x in train_choices['budgets']];result={}
    for model in ('K1','K3','K6'):
        for mode in ('point','lower'):
            selected=[r for r in train_choices['E3']if r['model']==model and r['mode']==mode]
            ref_feasible=[]
            for r in selected:
                label=r['query'];index=budgets.index((label['D'],label['C']))
                valid=reference[:,index][np.isfinite(reference[:,index])]
                if len(valid)and valid.max()>=label['p']:ref_feasible.append(r)
            actual=[r for r in val_contracts if r['model']==model and r['mode']==mode]
            scored=[r for r in actual if r['status']=='SCORED'];good=sum(r['observed_meets_p']for r in scored)
            found=sum(r['candidate']is not None for r in ref_feasible)
            result[model+'/'+mode]=dict(nominal_feasible_query_labels=sum(r['candidate']is not None for r in selected),
                scored_nominal_query_labels=len(scored),observed_meets_p=good,
                descriptive_reliability=good/len(scored)if scored else None,
                N64_reference_feasible_query_labels=len(ref_feasible),solver_finds_any_among_reference_feasible=found,
                proof_fraction_of_measured_N64_reference=found/len(ref_feasible)if ref_feasible else None,
                reference_candidate_count=len(train_choices['refinement_candidates']),
                query_labels_not_independent_trials=True,formal_certification=False)
    return result


def load_report_inputs(base,include_val=False):
    """Read only exact completed WP9 JSONs. VAL access is explicit and gated.

    Caller may inspect TRAIN schema with include_val=False. Final rendering
    requires include_val=True AFTER parent authorization and numeric completion.
    """
    base=Path(base).resolve();provenance={};seeds=[];modelrows=[];e5rows=[];evidence=[];frontrows=[];valrows=[];contracts={};fallbackrows=[]
    def take(path):
        need(path.is_file(),'Missing completed numeric result: '+str(path))
        value=read(path);provenance[str(path)]=sha(path);return value
    plan=take(base/'PLAN.json')
    need(sha(base/'PLAN.json')=='2e6e0129eaa1bc6033317fc8da5341658d5e98962283bfafbea605a95d6c7d39','Different WP9 PLAN')
    if include_val:_freeze_guard(base,provenance)
    for seed in (7000,7001):
        folder=base/f'seed{seed}';train=take(folder/'TRAIN_RESULTS.json');full=take(folder/'FULL_TRAIN_PREDICTIONS.json')
        contract=take(folder/'CONTRACT_RESULTS.json');choices=take(folder/'TRAIN_CHOICES.json')
        ngrid=len(train['D'])*len(train['C']);grid=np.asarray(train['queries'][:ngrid],dtype=float)
        need(ngrid==len(grid)and len(train['queries'])==ngrid+9,'Grid/nine-budget layout changed')
        need(grid.tolist()==[[d,c]for d in train['D']for c in train['C']],'Grid ordering changed')
        boot=train['bootstrap'];noise=boot['noise_sampling_reference']
        noisedict={key:dict(n=v['n'],mean=v['mean'],low=None if v['percentile95']is None else v['percentile95'][0],
                           high=None if v['percentile95']is None else v['percentile95'][1])for key,v in noise.items()}
        for model in MODELS:
            row=dict(seed=seed,model=model,**train['point_metrics'][model],noise=noisedict)
            modelrows.append(row)
            for p,value in row['fronts'].items():frontrows.append(dict(seed=seed,model=model,p=float(p),**value))
        for contrast in boot['contrasts']:
            left=contrast['left'];right=contrast['right'];metric=contrast['metric'];ci=contrast['percentile95']
            pointleft=train['point_metrics'][left][metric];pointright=train['point_metrics'][right][metric]
            meaning='NA: no common support'if ci is None else('interval includes zero'if ci[0]<=0<=ci[1]else'positive left-minus-right'if ci[0]>0 else'negative left-minus-right')
            evidence.append(dict(hypothesis='H1'if(left,right)==('M0','K1')else'H2'if left=='K1'else'exploratory',
                seed=seed,metric=left+' − '+right+': '+metric,estimate=None if pointleft is None or pointright is None else pointleft-pointright,
                paired95=ci,interpretation=meaning+'; unadjusted finite-panel contrast',replicates=contrast['n']))
        e5rows.extend(dict(seed=seed,**r)for r in train['E5_rows'])
        for model in ('K1','K3','K6'):
            foldbanks=[v for f in train['folds'][model]for v in f['fallback'].values()]
            fullbanks=list(full['kernel_meta'][model]['fallback'].values())
            for fit,banks in [('crossfit',foldbanks),('all16 TRAIN',fullbanks)]:
                fallbackrows.append(dict(seed=seed,model=model,fit=fit,fallback=sum(bool(v['fallback'])for v in banks),total=len(banks)))
        val=None
        if include_val:
            val=take(folder/'VAL_RESULTS.json')
            need(val['retrospective']is True and val['new_simulation']==0,'VAL score provenance differs')
            for r in val['scores']:
                valrows.append(dict(seed=seed,model=r['model']+':'+r['status_kind'],query_id=r['query']['query_id'],
                    status=r['status'],selected=r['candidate'],count=r.get('successes'),n=r.get('n'),
                    cohort=r.get('cohort'),difference=r.get('difference'),paired_scene95=r.get('paired_scene95')))
            contracts[seed]=_contract_summary(choices,val['contracts'])
        seeds.append(dict(seed=seed,grid=grid,measured_q=np.asarray(train['measured'],float)[:,:ngrid],
            model_q={k:np.asarray(v,float)[:,:ngrid]for k,v in train['predictions'].items()},best_K='K'+str(train['best_K']),
            full_model_q={k:np.asarray(v,float)[:,:ngrid]for k,v in full['predictions'].items()},
            contract_by_K={k:{mode:np.asarray(value[mode],float)[:,:ngrid]for mode in ('point','lower')}for k,value in contract['surfaces'].items()},
            train=train,full=full,choices=choices,val=val))
    close_train=take(base/'close_s7000/TRAIN_RESULTS.json');close_val=None;close_rows=[]
    if include_val:close_val=take(base/'close_s7000/VAL_RESULTS.json')
    series={'nativeK1':'Native','chainK1':'Chain K1','chainK3':'Chain K3'};closebias=[]
    for model,candidates in close_train['predictions'].items():
        for candidate,value in candidates.items():
            if value['q']is not None:
                predicted=np.asarray(value['q'],float);actual=np.asarray(value['TRAIN_actual_q'],float)
                valactual=None if close_val is None else np.asarray(close_val['actual_VAL_q_by_candidate'][candidate],float)
                closebias.append(dict(model=model,candidate=candidate,TRAIN_bias=float((predicted-actual).mean()),
                    VAL_bias=None if valactual is None else float((predicted-valactual).mean()),
                    positive_VAL_points=None if valactual is None else int((predicted>valactual+1e-12).sum())))
            for j,q in enumerate(close_train['queries']):
                close_rows.append(dict(candidate=candidate,D=q['duration_budget'],C=q['contact_budget'],series=series[model],q=None if value['q']is None else value['q'][j]))
                if model=='nativeK1':
                    close_rows.append(dict(candidate=candidate,D=q['duration_budget'],C=q['contact_budget'],series='TRAIN measured',q=value['TRAIN_actual_q'][j]))
                    if close_val is not None:close_rows.append(dict(candidate=candidate,D=q['duration_budget'],C=q['contact_budget'],series='VAL measured',q=close_val['actual_VAL_q_by_candidate'][candidate][j]))
    limitations=[]
    if close_train['opening_classification']['observed_entry_openings']==0:
        limitations.append('Close K3 has no observed opening telemetry and falls back to K1 throughout; this dataset cannot test a finer Close-opening abstraction.')
    for item in seeds:
        if item['train']['bootstrap']['partial']:limitations.append(f"Seed {item['seed']} bootstrap has fewer than 200 completed replicates; uncertainty is partial.")
    coverage=[]
    for seed in (7000,7001):
        for m in (4,6,8,12):
            for model in MODELS:
                rows=[r for r in e5rows if(r['seed'],r['m'],r['model'])==(seed,m,model)]
                coverage.append(dict(seed=seed,m=m,model=model,subsets=len(rows),
                    mean_supported=float(np.mean([r['available_candidates']for r in rows]))if rows else None,
                    min_supported=min((r['available_candidates']for r in rows),default=None),requested=16-m))
    summary=dict(model_rows=modelrows,best_K_by_seed={r['seed']:r['best_K']for r in seeds},evidence_rows=evidence,
        fallback_rows=fallbackrows,e5_coverage=coverage,
        front_rows=frontrows,val_rows=valrows,contract_summary=contracts,
        close_summary=dict(opening_classification=close_train['opening_classification'],prefix_bound=close_train['prefix_bound'],
                           qualifiers=close_train['qualifications'],VAL_scores=[]if close_val is None else close_val['scores'],bias_rows=closebias),
        limitations=limitations,provenance=dict(files=provenance,PLAN_sha256=sha(base/'PLAN.json'),
            new_environment_steps=0,report_only=True,crossfit_catalogue_not_single_deployable_library=True))
    return dict(seeds=seeds,model_rows=modelrows,E5_rows=e5rows,close_rows=close_rows,summary=summary,provenance=provenance)


def render_completed(base,include_val=False):
    """One final render only; never generate a partial report as completed."""
    need(include_val,'Final reports require explicit authorized VAL inclusion; no premature render')
    base=Path(base).resolve();need(not(base/'REPORT_ARTIFACTS_MANIFEST.json').exists(),'Report outputs already exist')
    bundle=load_report_inputs(base,include_val=True);files=[]
    for item in bundle['seeds']:
        seed=item['seed'];files.extend(front_panels(item['grid'],item['measured_q'],item['model_q'],item['best_K'],base/f'F1_fronts_pred_vs_measured_s{seed}',seed))
        files.extend(contract_regions(item['grid'],item['measured_q'],item['full_model_q'],item['contract_by_K'],base/f'F5_contract_regions_s{seed}',seed))
    files.extend(model_metrics(bundle['model_rows'],base/'F2_error_vs_K'))
    files.extend(learning_curve(bundle['E5_rows'],base/'F3_learning_curve'))
    files.extend(close_predictions(bundle['close_rows'],base/'F4_close_native_vs_chain'))
    bundle['summary']['figure_files']=[str(p)for p in files]
    files.extend(write_reports(base,bundle['summary']))
    manifest=dict(source_sha256=sha(__file__),input_sha256=bundle['provenance'],
                  files={str(p.relative_to(base)):sha(p)for p in files},new_environment_steps=0,statistics_refitted=False)
    with(base/'REPORT_ARTIFACTS_MANIFEST.json').open('x')as f:json.dump(manifest,f,ensure_ascii=False,indent=2);f.write('\n')
    return manifest


def inspect(root=ROOT):
    root=Path(root);base=root/'outputs/wp9_component_solver_20261207_v1'
    expected=[base/f'seed{s}'/'TRAIN_RESULTS.json'for s in (7000,7001)]
    return dict(status='PRESENT_NOT_RENDERED'if all(p.is_file()for p in expected)else'WAIT_NUMERIC_RESULTS',
                missing=[str(p)for p in expected if not p.is_file()],outcomes_read=False,new_environment_steps=0)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--render',action='store_true');p.add_argument('--include-val',action='store_true');a=p.parse_args()
    if a.render:
        m=render_completed(a.root/'outputs/wp9_component_solver_20261207_v1',a.include_val)
        print(json.dumps(dict(status='COMPLETED_REPORTS_RENDERED',files=len(m['files']))))
    else:print(json.dumps(inspect(a.root)))
