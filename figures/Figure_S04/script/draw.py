from pathlib import Path
import os

ITEM = Path(__file__).resolve().parents[1]
DATA = ITEM / "source_data"
OUTPUT = Path(os.environ.get("BIOTOX_OUTPUT", ITEM.parents[1] / "work" / "figures" / ITEM.name))
OUTPUT.mkdir(parents=True, exist_ok=True)

import numpy as np,pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

data=pd.read_csv(DATA/'matched_assay_ap.csv')
cells=['MCF7','HepG2'];ctx=['M = MCF7 × 24 h','H = HepG2 × 6 h (context sensitivity analysis)']
tasks=list(data.task.unique()); short=[t[3:].replace('gamma','γ') for t in tasks]
families=['Nuclear receptor','Stress response','All 12 assays']
chem=['ECFP4','GCN','GAT','GIN','GraphSAGE','Chemprop','GraphMVP_finetuned','ChemBERTa_finetuned']
ens='Ensemble_top5';concat='Multiview_top3'
refs=chem+[ens,'Ensemble_top8',concat,'Multiview_top8']
heads=['L1','L2','MLP']
reps=['Shuffle','PC','Bio','AE','Hallmark']
bio=[r+'_'+k for r in reps for k in heads]
strats=['Early','Residual','Late']
models=[s+'_'+k for s in strats for k in heads]
names=dict(zip(refs,['ECFP4 (LR)',*chem[1:6],'GraphMVP','ChemBERTa','Top-5 ensemble','Full ensemble','Top-3 concat','Full concat']))
for k in bio+models:
 r,h=k.split('_')
 names[k]=dict(zip(reps,['Shuffled Gene978','PCA123','Gene978','AE123','Hallmark ssGSEA'])).get(r,r)+' × '+h
colors = {ens: '#354B60', 'Bio_L2': '#B94E0B'}
colors.update({key: '#006A9D' for key in models})
ink='#192934';grid='#dbe2e6';muted='#536572'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':ink,'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.axisbelow':True,'grid.color':grid,'grid.linewidth':.45,'xtick.major.size':2.5,'ytick.major.size':0,'hatch.linewidth':.65})
def patch(c,l,h=False):return Patch(facecolor=c,edgecolor='white',hatch='////' if h else None,label=l)
def legend(fig,handles,y=.966,n=None):
 fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,y),frameon=False,ncol=n or len(handles),handlelength=1.8,handletextpad=.45,columnspacing=1.7)
def contexts(fig,y=.966):legend(fig,[patch(muted,ctx[i],i) for i in range(2)],y)
def panel(a, letter, title, pad=8):
    pos = a.get_position()
    a.figure.text(pos.x0 - (.128 if letter != 'B' else .019), pos.y1 + .013, letter, weight="bold", size=15)
    a.set_title(title, fontsize=10.5, pad=pad)
def save(fig,num):
 p=OUTPUT/('Figure_'+num)
 fig.savefig(p.with_suffix('.pdf'),dpi=600)
 plt.close(fig)
def metric(split,i):
 s=data[data.split==split]
 if i<2:s=s[s.task.str.startswith(['NR','SR'][i])]
 return s.pivot_table(index='model',columns='cell',values='AP')[cells]
v=metric('valid',2);test=metric('test',2)
assert np.allclose(v.loc[refs,cells[0]],v.loc[refs,cells[1]])
assert np.allclose(test.loc[refs,cells[0]],test.loc[refs,cells[1]])
def paired(a, keys, mat, ys, lab):
 baseline = mat.loc[ens, cells[0]]
 for y, k in zip(ys, keys):
  c = colors[k]
  for i, cell in enumerate(cells[:1] if k == ens else cells):
   x = mat.loc[k, cell]
   pos = y if k == ens else y + (i-.5)*.46
   a.barh(pos, x, height=.62 if k == ens else .43, color=c, hatch='////' if i else None, edgecolor='white', linewidth=0)
   a.text(x/2, pos, f'{x:.3f}', color='white', ha='center', va='center', size=8.1, weight='bold', bbox=dict(facecolor=c, edgecolor='none', pad=.45))
   change = 'Reference\n(Context-free)' if k == ens else f'{x-baseline:+.3f}'.replace('-', '−')
   a.text(.837 if lab else .507, pos, change, ha='center', va='center', size=7.6 if k == ens else 8.1, linespacing=1.05, bbox=dict(facecolor='white', edgecolor='none', pad=.15))
 a.set(xlim=(0,.96 if lab else .6),ylim=(ys[-1]+.65,ys[0]-.65),yticks=ys,yticklabels=[names[k] if lab else '' for k in keys],xticks=np.arange(0,.81 if lab else .61,.2))
 a.grid(axis='x')
winners=[[v.loc[[s+'_'+k for k in heads],c].idxmax() for s in strats] for c in cells]
assert winners[0]==winners[1]
def matched_performance():
 ks=[ens,'Bio_L2',*winners[0],'Late_L2']
 fig=plt.figure(figsize=(7.8,9.55))
 gs=fig.add_gridspec(3,2,top=.91,bottom=.131,left=.185,right=.986,wspace=.125,hspace=.55,height_ratios=[1.55,1.05,.8])
 contexts(fig,.97)
 for i in range(2):
  a=fig.add_subplot(gs[0,i]);panel(a,'AB'[i],families[i])
  mat=metric('test',i);paired(a,ks,mat,np.arange(len(ks))*1.1,i==0)
  a.axvline(mat.loc[ens,cells[0]],ls=':',color=ink,lw=1,zorder=1.1)
  a.set_xlabel('Test macro-AUPRC')
  b=fig.add_subplot(gs[i+1,:]);panel(b,'CD'[i],['NR assay differences','SR assay differences'][i],pad=12)
  ts=tasks[:7] if not i else tasks[7:]
  t=data[(data.split=='test')&data.task.isin(ts)].pivot(index='task',columns=['model','cell'],values='AP').loc[ts]
  x=np.array([t[k,c]-t[ens,c] for j in range(3) for i_cell,c in enumerate(cells) for k in [winners[i_cell][j]]]).T
  im=b.imshow(x,cmap='RdBu',aspect='auto',vmin=-.25,vmax=.25)
  for (r,j),z in np.ndenumerate(x):
   b.text(j,r,("0.000" if abs(z)<.0005 else f"{z:+.3f}".replace("-", "−")),size=8.8,ha='center',va='center',color='white' if abs(z)>.166 else '#0E1720')
  for j in np.arange(1.5,5,2):b.axvline(j,color='white',lw=2)
  b.set_yticks(range(len(ts)),[short[tasks.index(q)] for q in ts])
  b.set_xticks(np.arange(6),['M','H']*3,fontsize=8.5);b.tick_params(length=0)
  for j,k in enumerate(winners[0]):
   b.text((j+.5)/3,-.13,names[k],ha='center',va='top',transform=b.transAxes,size=8.9)
  for label, conflict in zip(b.get_yticklabels(), x[:,0]*x[:,1] < 0):
   if conflict: label.set_weight('bold')
 cb=fig.colorbar(im,cax=fig.add_axes([.275,.042,.45,.012]),orientation='horizontal',extend='both',ticks=[-.25,-.125,0,.125,.25])
 cb.set_label('ΔAUPRC relative to the Top-5 ensemble')
 save(fig,'S04')

matched_performance()
