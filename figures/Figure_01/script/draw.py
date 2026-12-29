"""Publication overview of all completed primary unimodal representations."""
from pathlib import Path
import os

ITEM = Path(__file__).resolve().parents[1]
DATA = ITEM / "source_data"
OUTPUT = Path(os.environ.get("BIOTOX_OUTPUT", ITEM.parents[1] / "work" / "figures" / ITEM.name))
OUTPUT.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
SOURCES=[DATA/'main_table.tsv',DATA/'bio_all_data.tsv',DATA/'AE_results.tsv',DATA/'results.tsv']
CHEM=['ECFP4','GCN','GAT','GIN','GraphSAGE','Chemprop','GraphMVP_finetuned','ChemBERTa_finetuned']
GROUPS=[CHEM,['Ensemble_top5','Ensemble_top8'],['Multiview_top3','Multiview_top8']]
REPS=['Shuffled','PC123','Gene978','AE123','ssGSEA50']
GROUPS += [[f'Bio_{r}_{h}' for h in ['L1','L2','MLP']] for r in REPS]
ORDER=sum(GROUPS,[])
chemical_labels=['ECFP4 (LR)','GCN','GAT','GIN','GraphSAGE','Chemprop','GraphMVP (fine-tuned)','ChemBERTa (fine-tuned)','Top-5 ensemble','Full ensemble','Top-3 concat','Full concat']
rep_labels=['Shuffled Gene978','PCA123','Gene978','AE123','Hallmark ssGSEA']
LABELS=chemical_labels+['L1','L2','MLP'] * len(rep_labels)
COLORS = ['#527F98'] * 8 + ['#00659B'] * 2 + ['#243D59'] * 2 + ['#997154'] * 3 + ['#B94E0B'] * 12
SELECTED = {'Ensemble_top5', 'Multiview_top3', 'Bio_Gene978_L2'}
CHEM_COUNT = sum(map(len, GROUPS[:3]))
positions=[];boundaries=[];cursor=0.
for group in GROUPS:
    if positions:boundaries.append(cursor-.7)
    positions.extend(cursor+np.arange(len(group)))
    cursor+=len(group)+.65
positions=np.array(positions)
table=pd.concat([pd.read_table(p) for p in SOURCES],ignore_index=True).set_index('model').loc[ORDER]
assert len(table)==27 and table.index.is_unique
scores=table[['NR_macro','SR_macro','ALL_macro']].to_numpy();assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
tasks=[c for c in table.columns if c.startswith(('NR-','SR-'))];assert len(tasks)==12
for scope in ['NR','SR','ALL']:
    columns=tasks if scope=='ALL' else [t for t in tasks if t.startswith(scope+'-')]
    np.testing.assert_allclose(table[scope+'_macro'],table[columns].mean(axis=1),atol=1e-12)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.labelsize':7.6,'axes.titlesize':9,'text.color':'#20262C','axes.labelcolor':'#20262C','xtick.color':'#20262C','ytick.color':'#20262C','axes.edgecolor':'#8B9298','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':True,'axes.axisbelow':True,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'biotox_unimodal_overview','hatch.linewidth':.65})
fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 189 / 25.4), sharey=True, sharex=True)
fig.subplots_adjust(left=.257, right=.987, bottom=.075, top=.926, wspace=.105)
annotations = []
split = (positions[CHEM_COUNT - 1] + positions[CHEM_COUNT]) / 2
bottom, top = -.55, positions[-1] + .55
for index, (ax, column, title) in enumerate(zip(
    axes, ['NR_macro', 'SR_macro', 'ALL_macro'], ['NR', 'SR', 'All (12 assays)']
)):
    ax.axhspan(bottom, split, color='#EDF4F8', linewidth=0, zorder=0)
    ax.axhspan(split, top, color='#FAF2EC', linewidth=0, zorder=0)
    values = table[column].to_numpy()
    bars = ax.barh(positions, values, height=.70, color=COLORS, edgecolor='white', linewidth=.45)
    for bar_index in (9, 11, CHEM_COUNT, CHEM_COUNT + 1, CHEM_COUNT + 2):
        bars[bar_index].set_hatch('///')
    for y, value, model in zip(positions, values, ORDER):
        annotations.append(ax.text(value + .019, y, f'{value:.3f}', va='center', fontsize=7.55,
                                   weight='bold' if model in SELECTED else 'normal'))
    ax.set_xlim(0, .80)
    ax.set_ylim(top, bottom)
    ax.set_xticks([0, .2, .4, .6], ['0', '0.2', '0.4', '0.6'])
    ax.set_yticks(positions, LABELS)
    ax.tick_params(axis='y', length=0, pad=4, labelleft=index == 0)
    ax.tick_params(axis='x', length=3, width=.6, labelsize=8)
    ax.grid(axis='x', color='#D4DDE3', linewidth=.5)
    ax.axhline(split, color='#B5BFC5', linewidth=.75)
    ax.set_title(title, weight='normal', pad=8)
    fig.text(ax.get_position().x0 - .018, .941, 'ABC'[index], weight='bold', fontsize=14)
for j, name in enumerate(rep_labels):
    ax = axes[0]
    mid = positions[CHEM_COUNT + j * 3 + 1]
    tr = ax.get_yaxis_transform()
    ax.plot([-.26]*2, [mid-1.19, mid+1.19], transform=tr, clip_on=False, color='#536572', lw=.9)
    annotations.append(ax.text(-.31, mid, name.replace(' ', '\n'), va='center', ha='right',
                               transform=tr, fontsize=8.5, weight='bold' if name == 'Gene978' else 'normal'))
for label, model in zip(axes[0].get_yticklabels(), ORDER):
    if model in SELECTED:
        label.set_weight('bold')
        label.set_color('black')
annotations.append(fig.supxlabel('Test macro-AUPRC', x=.6175, y=.019, fontsize=8))

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for artist in annotations + axes[0].get_yticklabels():
    box = artist.get_window_extent(renderer)
    assert fig.bbox.contains(*box.get_points()[0]) and fig.bbox.contains(*box.get_points()[1]), (artist, box)
for extension in ['pdf']:
    fig.savefig(OUTPUT / f'Figure_01.{extension}', dpi=600, facecolor='white')
plt.close(fig)
