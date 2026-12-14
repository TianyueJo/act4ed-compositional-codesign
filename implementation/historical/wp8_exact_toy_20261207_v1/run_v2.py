#!/usr/bin/env python3
"""Exact finite resource/failure toy; no simulator, policy or dataset input."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import itertools
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PLAN_SHA='f726e7d36ebb380ab92bbef93f7afd5c62f4803048a8512551d5b10e8592608d'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rational(x):return dict(numerator=x.numerator,denominator=x.denominator,text=str(x))
def law(rows):
    out={}
    for r in rows:
        key=(*r['resource'],r['state']);out[key]=out.get(key,F(0))+F(r['p'])
    assert sum(out.values())==1 and all(p>=0 for p in out.values())
    return out
def bind(mu,kernel):
    out={}
    for (t,c,x),p in mu.items():
        if x is None:
            out[(t,c,None)]=out.get((t,c,None),F(0))+p
        else:
            for (u,v,y),q in kernel(x).items():
                key=(t+u,c+v,y);out[key]=out.get(key,F(0))+p*q
    assert sum(out.values())==1
    return out
def compose(a,b):return lambda h:bind(a(h),b)
def unit(h):return {(0,0,h):F(1)}
def probability(mu,budget=None):
    return sum((p for (t,c,h),p in mu.items() if h is not None and
                (budget is None or (t<=budget[0] and c<=budget[1]))),F(0))
def serialize(mu):
    return [dict(resource=[t,c],state=h,probability=rational(p))
            for (t,c,h),p in sorted(mu.items(),key=lambda x:(x[0][0],x[0][1],str(x[0][2])))]
def mixture(initial,kernel):
    out={}
    for h,p in initial.items():
        for key,q in kernel(int(h)).items():out[key]=out.get(key,F(0))+F(p)*q
    assert sum(out.values())==1
    return out

def main():
    plan=json.loads((HERE/'PLAN.json').read_text());assert sha(HERE/'PLAN.json')==PLAN_SHA
    case=plan['counterexample'];A0=lambda _:law(case['A0']);A1=lambda _:law(case['A1'])
    B=lambda h:law(case['B'][str(h)])
    nativeB=mixture(case['B_native_initial'],B)
    native_profile_checks=[]
    for d,c,p in itertools.product(range(4),range(2),(F(0),F(1,4),F(1,2),F(3,4),F(1))):
        q0,q1=probability(A0(0),(d,c)),probability(A1(0),(d,c))
        assert q0==q1
        native_profile_checks.append(dict(budget=[d,c],p_min=rational(p),A0_feasible=q0>=p,A1_feasible=q1>=p))
    true0,true1=compose(A0,B)(0),compose(A1,B)(0)
    q0,q1=probability(true0,case['system_budget']),probability(true1,case['system_budget'])
    proxy=probability(A0(0))*probability(nativeB)
    assert q0==1 and q1==0 and proxy==F(1,2)
    counterexample=dict(native_A0=serialize(A0(0)),native_A1=serialize(A1(0)),
        native_B_uniform=serialize(nativeB),budget=case['system_budget'],
        closed_form_profiles=dict(A0_and_A1='q_A(D,C)=1 whenD>=1,C>=0; otherwise0',
            B_native='q_B_native(D,C)=1/2 whenD>=1,C>=0; otherwise0',
            boolean='d_i(p,D,C)=1[q_i(D,C)>=p]; bothsystems shareallthesecomponentprofiles'),
        finite_critical_profile_checks=native_profile_checks,
        independent_native_product_proxy_both=rational(proxy),
        true_A0_then_B=serialize(true0),true_A1_then_B=serialize(true1),
        true_budget_success_A0=rational(q0),true_budget_success_A1=rational(q1),
        robust_uniform_B_lower_bound_over_both_states=rational(min(probability(B(h)) for h in (0,1))),
        identical_summary_nonidentifiability=True)

    toy=plan['conditional_bound'];A=lambda _:law(toy['A']);B2=lambda h:law(toy['B'][str(h)]);C=lambda h:law(toy['C'][str(h)])
    a_budget,b_budget=toy['A_success_budget'],toy['B_success_budget'];total=[a_budget[i]+b_budget[i] for i in range(2)]
    pA=probability(A(0),a_budget);cond={h:probability(B2(h),b_budget) for h in (0,1)};pB=min(cond.values())
    trueAB=compose(A,B2)(0);joint=probability(trueAB,total)
    assert pA==F(3,4) and cond=={0:F(1),1:F(1,2)} and pB==F(1,2)
    assert joint==F(1,2) and joint>=pA*pB==F(3,8)
    assert trueAB[(2,3,None)]==F(1,4) and trueAB[(4,5,None)]==F(1,4)
    wrong_average=probability(mixture({'0':'1/2','1':'1/2'},B2))
    assert wrong_average==F(3,4) and pA*wrong_average>joint
    expected=[sum((F(key[i])*p for key,p in trueAB.items()),F(0)) for i in range(2)]
    assert expected==[F(3),F(7,2)]
    unit_checks=[]
    for label,k in [('A',A),('B',B2),('C',C)]:
        for h in (0,1):
            assert compose(unit,k)(h)==compose(k,unit)(h)==k(h)
            unit_checks.append(dict(kernel=label,state=h,left=True,right=True))
    left=compose(compose(A,B2),C)(0);right=compose(A,compose(B2,C))(0)
    assert left==right and probability(left)==F(1,4)
    assert left[(2,3,None)]==F(1,4) and left[(4,5,None)]==F(1,4) and left[(5,4,None)]==F(1,4)
    conditional=dict(A_success_budget=a_budget,B_success_budget=b_budget,total_budget=total,
        p_A=rational(pA),B_conditional_success={str(h):rational(p) for h,p in cond.items()},
        uniform_conditional_p_B=rational(pB),product_lower_bound=rational(pA*pB),
        exact_joint_budget_success=rational(joint),bound_verified=joint>=pA*pB,
        B_uniform_native_average=rational(wrong_average),invalid_native_average_product=rational(pA*wrong_average),
        full_AB_distribution=serialize(trueAB),failure_resources_retained=True,
        all_path_expected_resource=[rational(x) for x in expected],
        unit_checks=unit_checks,associativity_exact=left==right,
        left_three_component_distribution=serialize(left),right_three_component_distribution=serialize(right))
    result=dict(protocol=plan['protocol'],plan_sha256=sha(HERE/'PLAN.json'),source_sha256=sha(__file__),
        arithmetic='exact fractions, no random sampling',counterexample=counterexample,
        conditional_guarantee=conditional,nonclaims=plan['nonclaims'],
        new_environment_steps=0,new_policy_inference=0,new_gradient_updates=0,VAL_read=False)
    out=ROOT/'outputs/wp8_exact_toy_20261207_v2';out.mkdir(parents=True,exist_ok=False)
    with (out/'RESULTS.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4));x=[0,1]
    ax.bar([v-.17 for v in x],[.5,.5],.34,label='Native-independent product proxy')
    bars=ax.bar([v+.17 for v in x],[1.,0.],.34,label='True state-aware composition')
    for pos,val in zip([-.17,.83,.17,1.17],[.5,.5,1.,0.]):ax.text(pos,val+.025,str(F(val)),ha='center')
    ax.set(xticks=x,xticklabels=['A0 -> B','A1 -> B'],ylim=(0,1.17),ylabel='Exact budget-success probability',title='Identical native component profiles; different handoff states')
    ax.legend(loc='upper right',fontsize=8);fig.tight_layout();fig.savefig(out/'TOY.png',dpi=180);fig.savefig(out/'TOY.pdf');plt.close(fig)
    lines=['# 接口信息为何不能随单技能平均成绩一起丢掉：精确有限例子','',
      '这不是机器人实验，也不是新定理。以下只有两个交接状态0和1，所有概率均为精确分数，无随机抽样或学习。','',
      '| 系统 | A独立成功率／资源 | B在均匀原生初态下的成功率／资源 | 独立乘积代理 | 真实串联成功率 |','|---|---|---|---:|---:|',
      '| A0→B | 1；(1,0)，留下状态0 | 1/2；(1,0) | 1/2 | 1 |',
      '| A1→B | 1；(1,0)，留下状态1 | 同一个B、同一原生分布 | 1/2 | 0 |','',
      'B仅在进入状态0时成功。预算为(2,0)；两条链都消耗2个时间单位，失败链也保留这2个单位。A0与A1在任意单技能资源预算及概率门槛下的平均成功可行曲线完全一致，两个系统的B原生曲线也相同。但实际交接分布分别为δ0与δ1，使系统结果分别为1与0。','',
      '所以，仅从这些丢掉接口的单技能平均profile，无法唯一推出系统结果：任何只接收这些相同摘要的规则都会给两个系统相同答案，却不可能同时等于1和0。这里的独立乘积只是示例代理，不是假定所有co-design方法都采用乘积。','',
      '这不推翻Boolean co-design。若功能／资源合同保留B需要的交接状态或支持集合，Boolean可行关系同样能够区分A0与A1。反例针对的是信息已经被平均摘要抹掉；不是针对Bool值本身、范畴论或所有模块化设计框架。','',
      '## 什么时候乘积下界是正确的','',
      '第二个例子中，A以1/4到达状态0、以1/2到达状态1、以1/4失败；成功资源均为(1,1)。B在状态0的预算内成功率为1，在状态1为1/2，成功资源为(2,2)。于是pA=3/4，针对每个可达成功前缀都有统一条件下界pB=1/2。','',
      '按条件概率积分：P(EA∩EB)=1/4×1+1/2×1/2=1/2 ≥ (3/4)(1/2)=3/8。EA与EB不需要独立；需要的是对EA之后每个相关状态／历史都有同一个有效条件下界。两阶段成功资源逐项相加为(3,3)，因此该交集保证属于总预算内成功事件。','',
      '相反，B在均匀原生初态下的平均成功率为3/4；直接相乘得到9/16，高于真实1/2，不能当作保证。原生平均成功率不是统一的条件下界。','',
      '## 失败资源、单位与结合律','',
      'A先失败的概率1/4，保留资源(2,3)；A成功后B失败的概率1/4，保留(1,1)+(3,4)=(4,5)。完整AB分布的成功质量为1/2，不能删掉失败后重归一化为1。全路径期望资源为(3,7/2)，不能用成功样本的(3,3)代替。','',
      '再接C：每个成功交接状态以1/2成功、资源(1,2)，以1/2失败、资源(2,1)。精确枚举得到三段成功概率1/4；A失败、B失败、C失败各有1/4质量，已消耗资源分别为(2,3)、(4,5)、(5,4)，成功资源(4,5)。两种括号给出逐项相同的完整有理数分布，且零消耗、保留状态的单位核在所有两状态输入下满足左右单位律。','',
      '机器文件RESULTS.json保存所有分数、失败分支、预算检查、六组左右单位检查和两种括号的完整分布。枚举只是检验这个有限例子，不代替一般命题的证明。','',
      f'![相同原生摘要与不同真实串联]({out}/TOY.png)']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines)+'\n')
    with (out/'MANIFEST.json').open('x') as f:json.dump(dict(plan_sha256=sha(HERE/'PLAN.json'),source_sha256=sha(__file__),files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='MANIFEST.json'}),f,indent=2);f.write('\n')
    print(json.dumps(dict(status='EXACT_FINITE_TOY_VERIFIED',output=str(out))))

if __name__=='__main__':main()
