"""Render the manuscript figure from the archived source tables."""
from pathlib import Path
import os

ITEM = Path(__file__).resolve().parents[1]
DATA = ITEM / "source_data"
OUTPUT = Path(os.environ.get("BIOTOX_OUTPUT", ITEM.parents[1] / "work" / "figures" / ITEM.name))
OUTPUT.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

s = pd.read_csv(DATA/'screening_summary.csv').set_index('percent')
a = pd.read_csv(DATA/'screening_assay.csv')
cases = pd.read_csv(DATA/'screening_cases.csv')
tasks = cases.columns[1:13]
short = [t.split('-',1)[1].replace('gamma','γ') for t in tasks]
pcts = [5,10,20]
ink, muted, grid = '#172e44','#435a6d','#dce5ea'
chem, fusion = '#354B60','#006DA8'
events = ['Rescue','New FN','Correction','New FP','Unchanged','Missing']
colors = ['#006A9D','#713208','#007D66','#BC5700','#EDF2F5','#A5B3BF']
depth_colors = ['#354B60','#006DA8','#B94E0B']
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans',
    'font.size':8.5,'text.color':ink,'xtick.color':muted,'ytick.color':ink,
    'axes.labelcolor':muted,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
    'axes.spines.top':False,'axes.spines.left':True,'axes.spines.bottom':True,'axes.edgecolor':'#435A6D',
    'axes.spines.right':False,'grid.color':grid,'grid.linewidth':.5,'axes.unicode_minus':True})

def save(fig,stem):
    for ext in ['pdf']:
        fig.savefig(OUTPUT/(stem+'.'+ext),dpi=600,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)

def title(x,center,y,letter,label):
    fig.text(x,y,letter,weight='bold',size=14,va='baseline')
    fig.text(center,y,label,ha='center',weight='normal',size=9.4,va='baseline')

def legend(handles,x,y,gap=1.35,fs=8.2):
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(x,y),frameon=False,
        ncol=len(handles),columnspacing=gap,handlelength=1.05,handletextpad=.46,fontsize=fs)

def patches(labels,cols):
    return [Patch(facecolor=c,label=l) for l,c in zip(labels,cols)]


# Matched random sampling without replacement in each held-out assay and fold.
fold = pd.read_csv(DATA/'screening_fold.csv')
assert len(fold)==180 and not fold.duplicated(['percent','task','fold']).any()
assert (fold.K == np.ceil(fold.n * fold.percent / 100)).all()
fold['random_hits'] = fold.K * (fold.active / fold.n)
s['expected_hits'] = fold.groupby('percent').random_hits.sum()
assert s.index.tolist() == pcts
for model in ['chem','fusion']:
    s[model+'_EF'] = s[model+'_hits']/s.expected_hits
    np.testing.assert_allclose(s[model+'_EF'],s['micro_'+model+'_precision']/(s.expected_hits/s.K))
    np.testing.assert_allclose(s[model+'_hits'],fold.groupby('percent')[model+'_hits'].sum())
assert (s.delta_hits==s.Rescue-s['New FN']).all()
assert (s.delta_hits==s.Correction-s['New FP']).all()
print(s[['expected_hits','chem_EF','fusion_EF']])

mpl.rcParams.update({'xtick.major.pad':3,'ytick.major.pad':3,'axes.linewidth':.6})
fig=plt.figure(figsize=(7.2,8.8))
r=s.loc[10]
random='#b5c2cc'
for x,center,letter,name in zip([.012,.318,.681],[.171,.492,.8505],'ABC',
                                ['Selection changes','Active pairs and EF','Precision and recall']):
    title(x,center,.886,letter,name)
def chart(left,width,upper,ticks,labels=None):
    ax=fig.add_axes([left,.642,width,.207])
    ax.set_ylim(0,upper)
    ax.set_yticks(ticks,labels if labels else None)
    ax.tick_params(labelsize=8.1)
    ax.grid(axis='y')
    return ax

ax=chart(.072,.198,365,[0,100,200,300])
for x,ids in enumerate([[0,3],[1,2]]):
    y=0
    for i in ids:
        count=int(r[events[i]])
        ax.bar(x,count,bottom=y,width=.64,color=colors[i])
        ax.text(x,y+count/2,str(count),ha='center',va='center',color='white',weight='bold',size=8.2)
        y+=count
ax.set(xlim=(-.55,1.55),xticks=[0,1],xticklabels=['Entered','Exited'])
ax=chart(.37,.244,885,[0,200,400,600])
for i,(col,c) in enumerate(zip(['expected_hits','chem_hits','fusion_hits'],[random,chem,fusion])):
    v=r[col]
    ax.bar(i,v,width=.72,color=c)
    text=f'{v:.0f}'
    ax.text(i,v+17,text,va='bottom',ha='center',weight='bold',size=8.2)
    ax.text(i,v/2,f'{v/r.expected_hits:.2f}×',va='center',ha='center',weight='bold',size=7.6,color=ink if not i else 'white')
ax.plot([1,1,2,2],[757,782,782,757],color=ink,lw=.65)
ax.text(1.5,801,f'{r.delta_hits:+.0f}',ha='center',va='bottom',size=8.2,weight='bold',color=fusion)
ax.set(xlim=(-.52,2.52),xticks=range(3),xticklabels=['Random','Top-5','Fusion'])
ax=chart(.724,.253,72,[0,20,40,60],['0%','20%','40%','60%'])
for i,metric in enumerate(['precision','recall']):
    for j,(m,c) in enumerate([('chem',chem),('fusion',fusion)]):
        v=100*r['micro_'+m+'_'+metric]
        x=i+(j-.5)*.398
        ax.bar(x,v,width=.365,color=c)
        ax.text(x,v+1.25,f'{v:.1f}',va='bottom',ha='center',weight='bold',size=8.2)
    change = 100 * (r['micro_fusion_'+metric] - r['micro_chem_'+metric])
    y = max(r['micro_'+m+'_'+metric] for m in ['chem','fusion']) * 100 + 9
    ax.plot([i-.199,i-.199,i+.199,i+.199],[y-2,y,y,y-2],color=ink,lw=.65)
    ax.text(i,y+1.4,f'{change:+.2f} pp',ha='center',va='bottom',size=8.2,weight='bold',color=fusion)
ax.set(xlim=(-.54,1.54),xticks=[0,1],xticklabels=['Precision','Recall'])
event_handles = [Line2D([], [], marker='o' if i < 2 else 's', markersize=7,
                        markeredgewidth=1.5, linestyle='none', color=color,
                        markerfacecolor=color if i < 2 else 'none', label=events[i])
                 for i, color in enumerate(colors[:4])]
legend(patches(['Top-5 ensemble','Late × L2 fusion','Random'],[chem,fusion,random]),.5,.067,fs=8.5)
legend(event_handles + patches(events[4:], colors[4:]), .5, .027, gap=1.5, fs=8.5)
for j,left in enumerate([.166,.663]):
    title(.012+.497*j,.255+.497*j,.55,'DE'[j],['Most frequent rescues','Most frequent corrections'][j])
    subset=cases[cases.panel=='DE'[j]]
    matrix=subset[tasks].apply(lambda col: col.map(dict(zip(events,range(6))))).to_numpy(dtype=float)
    assert matrix.shape==(15,12) and np.isfinite(matrix).all()
    ax=fig.add_axes([left,.191,.247,.313])
    ax.pcolormesh(np.arange(13),np.arange(16),matrix,cmap=ListedColormap(colors),
                  vmin=-.5,vmax=5.5,linewidth=.32,edgecolors='white',antialiased=False)
    ax.set(xlim=(0,12),ylim=(15,0),yticks=np.arange(15)+.5,yticklabels=subset.compound,
           xticks=np.arange(12)+.5)
    ax.set_xticklabels(short,rotation=53,ha='right',rotation_mode='anchor')
    ax.tick_params(pad=2.1,labelsize=7.9)
    for label in ax.get_xticklabels():
        if label.get_text() in {'Aromatase','ARE','ATAD5','p53'}:
            label.set_weight('bold')
            label.set_color(ink)
    for k, marker in enumerate(['o', 'o', 's', 's']):
        rows, cols = np.where(matrix == k)
        ax.scatter(cols+.5, rows+.5, marker=marker, s=12, linewidths=.8, edgecolors='white',
                   facecolors='white' if k in (0, 1) else 'none')
    ax.axvline(7,color=muted,lw=.65)
    for x0,lab in [(3.5,'NR'),(9.5,'SR')]:
        ax.text(x0,-.51,lab,ha='center',size=7.9,weight='bold')
    side=fig.add_axes([left+.26,.191,.069,.313])
    for sign,ix in [(-1,[1,3]),(1,[0,2])]:
        starts=np.zeros(15)
        for idx in ix:
            counts=sign*(matrix==idx).sum(axis=1)
            side.barh(np.arange(15)+.5,counts,left=starts,height=.65,color=colors[idx])
            starts+=counts
    side.axvline(0,lw=.6,color=muted)
    side.set(ylim=(15,0),xlim=(-5.5,5.5),xticks=[-5,0,5],xticklabels=['−5','0','5'],yticks=[])
    side.tick_params(labelsize=7.8,pad=2)
    side.text(0,-.51,'Events',ha='center',size=7.9,weight='bold')
save(fig,'Figure_04')
