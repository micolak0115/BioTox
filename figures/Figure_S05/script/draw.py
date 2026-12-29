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
    'font.size':9.5,'text.color':ink,'xtick.color':muted,'ytick.color':ink,
    'axes.labelcolor':muted,'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,
    'axes.spines.top':False,'axes.spines.left':True,'axes.spines.bottom':True,'axes.edgecolor':muted,
    'axes.spines.right':False,'grid.color':grid,'grid.linewidth':.5,'axes.unicode_minus':True})

def save(fig,stem):
    for ext in ['pdf']:
        fig.savefig(OUTPUT/(stem+'.'+ext),dpi=600)
    plt.close(fig)

def panel(row, index, label):
    # Anchor the letter and title to the same axes rectangle in each row.
    letters, heading, bottom, height = [
        ('ABCD', .966, .79, .115),
        ('EFG', .724, .433, .236),
        ('HIJ', .351, .053, .244),
    ][row]
    left, right, gap = .143, .968, .066
    width = (right - left + gap) / len(letters) - gap
    x = left + index * (width + gap)
    ax = fig.add_axes([x, bottom, width, height])
    fig.text(x - .052, heading, letters[index], weight='bold', size=14, va='baseline')
    fig.text(x + width / 2, heading, label, ha='center', va='baseline',
             size=9.1 if row == 0 else 10.4)
    return ax

def legend(handles,x,y,gap=1.35,fs=9.6):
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
fig = plt.figure(figsize=(7.2,10.25))
legend(patches(['Top-5 ensemble','Late × L2 fusion'],[chem,fusion]),.5555,.932,fs=9.6)

labels=[f'Top {p}%' for p in pcts]
for i,(metric,name) in enumerate(zip(['hits','precision','recall','EF'],['Active pairs','Macro precision','Macro recall','Enrichment factor'])):
    ax = panel(0, i, name)
    for j,(model,color) in enumerate([('chem',chem),('fusion',fusion)]):
        v=s[model+'_'+metric].values if i in [0,3] else s['macro_'+model+'_'+metric].values*100
        for h,b in enumerate(v):
            yy=h+(j-.5)*.354
            ax.barh(yy,b,height=.34,color=color)
            label=f'{b:.0f}' if i==0 else f'{b:.2f}' if i==3 else f'{b:.1f}'
            ax.text(b-[20,1.4,1.4,.12][i],yy,label,ha='right',va='center',size=8.55,weight='bold',color='white')
    ax.set(ylim=(2.46,-.46),yticks=range(3),yticklabels=labels if not i else [],xlim=(0,[900,75,75,7.1][i]))
    if not i:ax.set_xticks([0,400,800])
    elif i==3:
        ax.set_xticks([0,2,4,6],['0','2×','4×','6×'])
        ax.axvline(1,color=ink,ls=(0,(3,2)),lw=.85)
    else:ax.set_xticks([0,25,50,75],['0%','25%','50%','75%'])
    ax.tick_params(labelsize=8.6)
    ax.grid(axis='x')
legend(patches(['New FN','Rescue','New FP','Correction'],[colors[i] for i in (1,0,3,2)]),.5555,.692,gap=2)
for i,p in enumerate(pcts):
    ax = panel(1, i, f'Top {p}%')
    q=a[a.percent==p].set_index('task').loc[tasks]
    y=np.arange(12)
    for k in range(4):
        sign=1 if k in [0,2] else -1
        ax.barh(y+(-.219 if k<2 else .219),sign*q[events[k]],height=.425,color=colors[k])
    ticks=np.array([-2,-1,0,1,2])*[10,20,40][i]
    lim=[26,46,84][i]
    ax.set(yticks=y,yticklabels=[t.replace('gamma','γ') for t in tasks] if not i else [],
           xlim=(-lim,lim),ylim=(11.56,-.56),xticks=ticks,xticklabels=abs(ticks))
    ax.axvline(0,lw=.6,color=ink)
    ax.grid(axis='x')
    ax.tick_params(labelsize=9.0)
    ax.set_xlabel('← New     Resolved →',size=8.9,labelpad=3)
markers=['o','s','^']
legend([Line2D([],[],marker=m,lw=0,markersize=5.5,color=c,label=l) for m,c,l in zip(markers,depth_colors,labels)],.5555,.32,gap=2.1)
for i,key in enumerate(['delta_hits','delta_precision_pp','delta_recall_pp']):
    ax = panel(2, i, ['Δ active pairs', 'Δ precision (pp)', 'Δ recall (pp)'][i])
    y=np.arange(12)
    for k,p in enumerate(pcts):
        q=a[a.percent==p].set_index('task').loc[tasks]
        row=y+(k-1)*.31
        ax.hlines(row,0,q[key],color=depth_colors[k],linewidth=1.05,zorder=2)
        ax.scatter(q[key],row,marker=markers[k],s=24 if k!=2 else 32,
                   color=depth_colors[k],edgecolors='white',linewidth=.3,zorder=3)
    ax.set(yticks=y,yticklabels=[t.replace('gamma','γ') for t in tasks] if not i else [],
           ylim=(11.55,-.55),xlim=(-7.5,21.3),xticks=[-5,0,5,10,15,20])
    ax.axvline(0,lw=.8,color=muted)
    ax.grid(axis='x')
    ax.tick_params(labelsize=9.0)
    ax.set_xlabel('Fusion − Top-5 ensemble',labelpad=4,size=8.8)
    for h in range(0,12,2):
        ax.axhspan(h-.5,h+.5,color='#f1f5f8',zorder=-2,lw=0)
save(fig,'Figure_S05')
