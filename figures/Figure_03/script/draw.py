import csv
from pathlib import Path
import os

ITEM = Path(__file__).resolve().parents[1]
DATA = ITEM / "source_data"
OUTPUT = Path(os.environ.get("BIOTOX_OUTPUT", ITEM.parents[1] / "work" / "figures" / ITEM.name))
OUTPUT.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as p
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm
import numpy as np



def read(filename):
    with (DATA / filename).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))

macro = {(r["model"], r["split"], r["scope"]): float(r["AP"])
         for r in read("macro_metrics.tsv")}
endpoint = {(r["model"], r["task"]): float(r["AP"])
            for r in read("endpoint_metrics.tsv") if r["split"] == "test"}
strategies = ("Early", "Residual", "Late")
winners = {r["strategy"]: r for r in read("validation_winners.tsv")
           if r["configuration"] == "Main"}
models = ["Main_Ensemble", "Bio_L2"] + [winners[s]["model"] for s in strategies]
names = ["Top-5 ensemble", "Gene978 × L2"] + [
    f"{s} × {winners[s]['learner']}" for s in strategies]
validation = np.array([macro[m, "valid", "ALL"] for m in models])
for i, strategy in enumerate(strategies, start=2):
    assert validation[i] == max(macro[f"Main_{strategy}_{learner}", "valid", "ALL"]
                                for learner in ("L1", "L2", "MLP"))
best = 2 + int(np.argmax(validation[2:]))
assert np.allclose([macro[models[0], "test", g] for g in ("NR", "SR")],
                   [.5960549659289176, .38961043829445424])
p.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.size':9.75,'axes.labelsize':10.5,'axes.edgecolor':'#435A6D','axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False})
fig=p.figure(figsize=(7.65,10.1))
grid=fig.add_gridspec(2,2,height_ratios=[1.29,1.55],left=.166,right=.988,top=.914,bottom=.152,wspace=.335,hspace=.34)
for col,(family,tasks) in enumerate([('NR','AR AR-LBD AhR Aromatase ER ER-LBD PPAR-gamma'),('SR','ARE ATAD5 HSE MMP p53')]):
    tasks=tasks.split()

    scores = np.array([macro[m, "test", family] for m in models])
    diffs = scores - scores[0]
    ap = np.array([[endpoint[m, f"{family}-{t}"] for m in models] for t in tasks])
    data = ap - ap[:, :1]
    assert np.allclose(ap.mean(axis=0), scores)
    assert np.allclose(data.mean(axis=0), diffs)
    ax=fig.add_subplot(grid[0,col])
    y = np.array([0., 1., 2.25, 3.45, 4.65])
    labels = names
    ax.axvline(scores[0],color='#273847',linestyle=':',linewidth=1.1,zorder=3)
    ax.barh(0, scores[0], height=.55, color='#273847', zorder=2)
    ax.text(scores[0]/2, 0, f'{scores[0]:.4f}', color='white', weight='bold',
            ha='center', va='center', size=9)
    note_x = .747 if not col else .547
    ax.text(note_x, 0, 'Reference', ha='center', va='center', fontsize=8.1,
            color='#273847', style='italic', bbox=dict(fc='white',ec='none',pad=.5))
    for i,model in enumerate(models[1:], 1):
        for j,variant in enumerate([model,model+'_Shuffle']):
            v = macro[variant, 'test', family]
            assert np.isclose(v, np.mean([endpoint[variant, f"{family}-{t}"] for t in tasks]))
            pos = y[i] + (j-.5)*.475
            color = ['#006698','#536677'][j]
            ax.barh(pos,v,color=color,height=.445,edgecolor='white',linewidth=0,
                    hatch='////' if j else None,zorder=2)
            outside = v < .18
            ax.text(v+.016 if outside else v/2, pos, f'{v:.4f}', va='center',
                    ha='left' if outside else 'center', fontsize=8.9,
                    color='#273847' if outside else 'white', weight='bold', zorder=5,
                    bbox=dict(fc='white' if outside else color,ec='none',pad=.65))
            delta = v - scores[0]
            ax.text(note_x, pos, f'{delta:+.4f}'.replace('-', '−'), ha='center',
                    va='center', size=8.9, color='#17354A',
                    bbox=dict(fc='white',ec='none',pad=.5))
    ax.axhline(1.625,color='#C9D4DC',lw=.65)
    ax.set(xlim=(0,.84 if not col else .64),xticks=[0,.2,.4,.6],yticks=y,
           yticklabels=labels if not col else ['']*len(models),ylim=(y[-1]+.55,-.55),
           xlabel='Test macro-AUPRC')
    ax.get_yticklabels()[best].set_weight('bold')
    ax.grid(axis='x',color='#E2E7EB')
    ax.tick_params(axis='y',length=0,labelsize=8.9)
    ax.set_title(f"{family} macro-AUPRC", pad=13, fontsize=10.75)
    pos = ax.get_position()
    fig.text(pos.x0 - (.145 if not col else .073), pos.y1 + .017, 'AB'[col], fontsize=15, weight='bold')

    ax=fig.add_subplot(grid[1,col])
    heat=np.vstack((data[:,1:].sum(axis=0),data[:,1:]))
    im=ax.imshow(heat,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-.25,vcenter=0,vmax=.25))
    for (i,j),v in np.ndenumerate(heat):
        ax.text(j,i,('0.000' if abs(v)<.0005 else f'{v:+.3f}'),ha='center',va='center',fontsize=8.65,
                color='white' if abs(v)>.166 else '#0E1720')
    ax.set(ylim=(len(tasks)+.5,-.5),xticks=range(4),xticklabels=[name.replace(" × ", "\n× ") for name in names[1:]],
           yticks=range(1+len(tasks)),yticklabels=['Σ ΔAUPRC']+[t.replace('gamma','γ') for t in tasks])
    ax.tick_params(axis='x',labelsize=9.15)
    ax.get_xticklabels()[best - 1].set_fontweight('bold')
    # marked only where every model clears the reference, so the mark reports a property of
    # the assay rather than of one fitted model; on this split that is the submitted set
    for tick,v in zip(ax.get_yticklabels()[1:],(data[:,1:]>0).all(axis=1)):
        if v:
            tick.set_fontweight('bold')
            tick.set_color('black')
    ax.set_xticks(np.arange(5)-.5,minor=True)
    ax.set_yticks(np.arange(len(tasks)+2)-.5,minor=True)
    ax.grid(which='minor',color='white',linewidth=1.4)
    ax.tick_params(which='both',length=0,pad=5)
    ax.set_title(f"{family} assay-level differences", pad=10, fontsize=10.75)
    pos = ax.get_position()
    fig.text(pos.x0 - (.145 if not col else .073), pos.y1 + .017, 'CD'[col], fontsize=15, weight='bold')
cb=fig.colorbar(im,cax=fig.add_axes([.342,.061,.46,.016]),orientation='horizontal',ticks=[-.25,-.125,0,.125,.25],extend='both')
cb.ax.tick_params(labelsize=8.8)
cb.set_label('Δ test AUPRC vs Top-5 ensemble')
cb.outline.set_visible(False)
from matplotlib.lines import Line2D
fig.legend(handles=[Patch(facecolor='#006698',label='Measured'),
                    Patch(facecolor='#536677',edgecolor='white',hatch='////',label='Shuffled'),
                    Line2D([],[],color='#273847',ls=':',label='Top-5 molecular ensemble')],
           loc='upper center', bbox_to_anchor=(.54,1.0), ncol=3, frameon=False)
fig.canvas.draw()
for ax in fig.axes[:-1]:
    assert ax.spines['left'].get_visible()
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]:
        bounds = label.get_window_extent(fig.canvas.get_renderer())
        assert 0 <= bounds.x0 and bounds.x1 <= fig.bbox.width, (label, bounds)
for ext in ('pdf',):
    fig.savefig(OUTPUT/f'Figure_03.{ext}',dpi=600,facecolor='white')
