from pathlib import Path
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
OUT=ROOT/'outputs/wp8_composition_extension_20261207_v1'
fig,ax=plt.subplots(figsize=(14,6.4))
fig.patch.set_facecolor('#f6f8fb');ax.set_facecolor('#f6f8fb')
ax.set(xlim=(0,14),ylim=(0,6.4));ax.axis('off')
navy='#182b49';teal='#008f83';muted='#55677e'
def box(x,y,w,h,title,body,color=teal):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',lw=1.4,ec=color,fc='white'))
    ax.text(x+w/2,y+h-.3,title,ha='center',va='center',fontsize=14,fontweight='bold',color=color)
    ax.text(x+w/2,y+.38,body,ha='center',va='center',fontsize=10.5,color=navy,linespacing=1.45)
def arrow(a,b,color=navy,style='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,lw=1.5,color=color,linestyle=style))
ax.text(.3,6.02,'Choose implementations; compose kernels; then ask a budget question',fontsize=19,fontweight='bold',color=navy)
ax.text(.3,5.58,'A fixed implementation is selected per stage before execution. Failure retains consumed resources.',fontsize=11.5,color=muted)
box(.35,3.1,2.2,1.65,'Initial condition',r'$h_0\sim\mu$'+'\nOne simulation')
box(3.05,3.1,2.5,1.65,'Stage A catalogue',r'Choose $\pi_A\in\Pi_A$'+'\n'+r'Kernel $K_A^{\pi_A}$')
box(6.25,3.1,2.5,1.65,'Stage B catalogue',r'Choose $\pi_B\in\Pi_B$'+'\n'+r'Kernel $K_B^{\pi_B}$')
box(9.45,3.1,2.5,1.65,'Later stages',r'Choose $\pi_i\in\Pi_i$'+'\nKleisli composition')
arrow((2.6,3.93),(3.02,3.93));arrow((5.6,3.93),(6.22,3.93));arrow((8.8,3.93),(9.42,3.93))
ax.text(5.9,4.24,r'$h_A$',ha='center',fontsize=12,color=navy)
ax.text(9.1,4.24,r'$h_B$',ha='center',fontsize=12,color=navy)
box(3.45,.78,5.0,1.45,'Add resource increments',r'$(T,C)=\sum_i(T_i,C_i)$'+'\nStop on failure; keep failed trajectories')
for x in (4.3,7.5,10.7):arrow((x,3.02),(6,2.3),teal)
box(9.15,.78,4.45,1.45,'Project to a design query',r'$q=\Pr(G,\ T\leq D,\ C\leq C_{\max})$'+'\n'+r'Feasible iff $\exists\boldsymbol{\pi}:q\geq p$',navy)
arrow((8.55,1.5),(9.05,1.5))
ax.text(.35,.25,'State spaces type the handoff; contract demands and budgets carry the orders. This diagram defines semantics, not a claim of an implemented component-only solver.',fontsize=9.5,color=muted)
for ext in ('png','pdf','svg'):fig.savefig(OUT/f'CO_DESIGN_COMPOSITION.{ext}',dpi=180,bbox_inches='tight',facecolor=fig.get_facecolor())
plt.close(fig)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest={'source_sha256':sha(Path(__file__)),'files':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='MANIFEST.json'},'new_Env':0,'VAL_read':False,'purpose':'formal_semantic_addendum_and_static_scientific_figure_not_new_experimental_result','previous_layout_archived':'history/initial_before_layout_fix'}
(OUT/'MANIFEST.json').unlink()
with (OUT/'MANIFEST.json').open('x') as f:json.dump(manifest,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({'outputs':len(manifest['files']),'manifest_sha256':sha(OUT/'MANIFEST.json')}))
