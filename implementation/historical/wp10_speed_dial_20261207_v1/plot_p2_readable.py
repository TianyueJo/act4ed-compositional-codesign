"""New readable companion figures from the already published, frozen P2 TRAIN CSV.

No fitting, selection, policy inference, simulator, or VAL access. Existing
P2 reports and their manifest are read/verified and never modified.
"""
from pathlib import Path
import csv
import hashlib
import json

ROOT=Path('/data/tianyuez/category_theory/mshab_research_20261206')
OLD=ROOT/'outputs/wp10_speed_dial_20261207_v1/P2_reports'
NEW=ROOT/'outputs/wp10_speed_dial_20261207_v1/P2_readable_figures_20261207_v2'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def main():
    old_manifest=OLD/'REPORT_MANIFEST.json';before=sha(old_manifest)
    manifest=json.loads(old_manifest.read_text())
    for name,digest in manifest['files'].items():assert sha(OLD/name)==digest
    with(OLD/'ALL_NATIVE_COMPONENTS_64.csv').open(newline='')as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==10 and {r['module']for r in rows}=={'open','pick'}
    assert all(int(r['n'])==64 for r in rows)
    assert not NEW.exists(), 'Exclusive new companion output; old report is not overwritten'
    NEW.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter,StrMethodFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,
        'axes.labelsize':11,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
    suffixes=['scale0.6','scale0.8','scale1.0','scale1.25','smooth0.5']
    colors=['#3566A3','#25968B','#3E4350','#D28B31','#9666A6']
    labels=['A','B','C','D','E'];mapping={};all_table=[]
    for skill in('open','pick'):
        by_suffix={r['candidate'].split('__')[1]:r for r in rows if r['module']==skill}
        assert set(by_suffix)==set(suffixes)
        records=[by_suffix[s]for s in suffixes]
        fig=plt.figure(figsize=(13,7.7));gs=fig.add_gridspec(2,2,height_ratios=[3.5,1.7],hspace=.40,wspace=.28)
        ax=fig.add_subplot(gs[0,0]);bx=fig.add_subplot(gs[0,1]);tab=fig.add_subplot(gs[1,:]);tab.axis('off')
        fig.subplots_adjust(left=.085,right=.975,top=.82,bottom=.105)
        fig.suptitle(skill.title()+': native component choices',fontsize=19,fontweight='bold',x=.085,ha='left',y=.97)
        fig.text(.085,.913,'64 episodes per variant = 16 TRAIN configurations × 4 fresh-process blocks; failures included',fontsize=11,color='#555')
        fig.text(.085,.873,'A  scale 0.6     B  scale 0.8     C  scale 1.0 (Original)     D  scale 1.25     E  smooth 0.5',fontsize=11)
        offsets_c=([(-15,12),(-23,-17),(9,12),(10,9),(10,-15)]if skill=='open'else[(10,0),(10,9),(-18,-16),(-19,13),(10,-14)])
        offsets_s=([(9,-15),(-23,-19),(10,11),(0,-20),(10,10)]if skill=='open'else[(-16,-19),(10,3),(-17,9),(-23,-19),(11,11)])
        cmax=max(float(r['mean_C'])for r in records)
        texts=[]
        for i,r in enumerate(records):
            T,C,p=float(r['mean_T']),float(r['mean_C']),float(r['success_rate'])
            retained=r['retained']=='True';original=suffixes[i]=='scale1.0'
            marker='*'if original else'o';width=2.3 if retained else 1.1
            face=colors[i]if retained else'white'
            ax.scatter([T],[C],s=170 if original else 90,marker=marker,
                facecolor=face,edgecolor=colors[i],linewidth=width,zorder=3)
            bx.scatter([T],[p],s=310*C/cmax,facecolor=face,edgecolor=colors[i],linewidth=width,alpha=.85,zorder=3)
            for axis,x,y,offset in[(ax,T,C,offsets_c[i]),(bx,T,p,offsets_s[i])]:
                texts.append(axis.annotate(labels[i],(x,y),xytext=offset,textcoords='offset points',fontsize=12,fontweight='bold',
                    color=colors[i],ha='left',va='center',arrowprops=dict(arrowstyle='-',color=colors[i],lw=.9),annotation_clip=True))
            mapping[skill+'/'+labels[i]]=r['candidate']
            textsuffix='scale '+suffixes[i][5:]if suffixes[i].startswith('scale')else'smooth 0.5'
            texts.append(None)
            table_row=[labels[i],textsuffix,f"{r['successes']} / 64",f"{T:.2f}",f"{C:,.1f}",
                'Yes'if retained else'—','Yes'if original else'—','Yes'if r['on_native_front']=='True'else'—']
            all_table.append(dict(r,label=labels[i]))
            if i==0:table=[]
            table.append(table_row)
        ax.set(title='Time–contact trade-off',xlabel='Mean duration T [control steps]',ylabel='Mean contact C [native force-sum]')
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        bx.set(title='Time–success; bubble area encodes contact',xlabel='Mean duration T [control steps]',ylabel='Native success rate [episodes / 64]',ylim=(.72,1.045))
        bx.yaxis.set_major_formatter(PercentFormatter(1))
        for axis in(ax,bx):axis.grid(alpha=.20,zorder=0);axis.margins(x=.17,y=.17)
        cell=tab.table(cellText=table,colLabels=['ID','Action dial','Success','Mean T','Mean C','Retained','Original','3D front'],
            colWidths=[.055,.17,.13,.12,.14,.125,.12,.14],bbox=[0,.08,1,.92],cellLoc='center')
        cell.auto_set_font_size(False);cell.set_fontsize(11)
        for (ri,ci),c in cell.get_celld().items():
            c.set_edgecolor('#d4d9df');c.set_linewidth(.65)
            if ri==0:c.set_facecolor('#edf1f5');c.set_text_props(weight='bold')
            elif ci==0:c.set_facecolor(colors[ri-1]);c.set_text_props(color='white',weight='bold')
            elif ri%2==0:c.set_facecolor('#f7f9fb')
        fig.text(.085,.055,'Filled / bold outline = retained; hollow = not retained; star = Original. Bubble scale is per module.',fontsize=10,color='#555')
        fig.text(.085,.025,'Descriptive TRAIN results. Front uses success ↑, time ↓, contact ↓. No chain-compatibility or significance claim; contact is not energy.',fontsize=9.4,color='#555')
        for ext in('png','pdf'):fig.savefig(NEW/f'P2_{skill}_readable.{ext}',dpi=190,facecolor='white')
        plt.close(fig)
    with(NEW/'METRIC_TABLE_WITH_IDS.csv').open('x',newline='')as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_table[0]));writer.writeheader();writer.writerows(all_table)
    assert sha(old_manifest)==before
    for name,digest in manifest['files'].items():assert sha(OLD/name)==digest
    note={'protocol':'wp10-P2-readable-companion-v1','source_sha256':sha(__file__),
        'inputs':{str(old_manifest):before,str(OLD/'ALL_NATIVE_COMPONENTS_64.csv'):sha(OLD/'ALL_NATIVE_COMPONENTS_64.csv')},
        'label_mapping':mapping,'files':{p.name:sha(p)for p in NEW.iterdir()},
        'old_report_and_manifest_unchanged':True,'new_Env':0,'new_inference':0,'new_fitting':0,'new_selection':0,'VAL_read':False,
        'qualification':'Descriptive native TRAIN means/empirical rates only; all64 failures retained; bubble size per module; front/retained copied from frozen table'}
    (NEW/'PROVENANCE.json').write_text(json.dumps(note,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'READABLE_COMPANIONS_CREATED','output':str(NEW),'source_sha256':sha(__file__)}))

if __name__=='__main__':main()
