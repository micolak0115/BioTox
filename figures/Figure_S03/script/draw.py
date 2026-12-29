"""Validation macro-AP in the primary and matched cohorts."""
from pathlib import Path
import os
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

item = Path(__file__).resolve().parents[1]
data = item / "source_data"
out = Path(os.environ.get("BIOTOX_OUTPUT", item.parents[1] / "work/figures" / item.name))
out.mkdir(parents=True, exist_ok=True)
primary = pd.read_table(data / "macro_metrics.tsv").query("split == 'valid' and scope == 'ALL'").set_index("model").AP
matched = pd.read_csv(data / "matched_assay_ap.csv").query("split == 'valid'")
assert not matched.duplicated(["cell", "model", "task"]).any()
models = ["Ensemble_top5", "Bio_L2"] + [f"{s}_{h}" for s in ("Early", "Residual", "Late") for h in ("L1", "L2", "MLP")]
labels = ["Top-5 ensemble", "Gene978 × L2"] + [m.replace("_", " × ") for m in models[2:]]
primary_keys = ["Main_Ensemble", "Bio_L2"] + ["Main_" + m for m in models[2:]]
scores = [primary.loc[primary_keys].to_numpy()]
for cell in ("MCF7", "HepG2"):
    block = matched[matched.cell == cell].pivot(index="model", columns="task", values="AP").loc[models]
    assert block.shape == (11, 12) and block.notna().all().all()
    scores.append(block.mean(axis=1).to_numpy())
ink, blue = "#172E44", "#226E92"
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 9.5, "text.color": ink, "xtick.color": ink,
                     "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#536572", "axes.linewidth": .65, "hatch.linewidth": .65})
fig, axes = plt.subplots(1, 3, figsize=(7.55, 6.65))
fig.subplots_adjust(left=.21, right=.987, top=.84, bottom=.155, wspace=.35)
y = np.array([0, 1, 2.55, 3.55, 4.55, 6.10, 7.10, 8.10, 9.65, 10.65, 11.65])
titles = ["Primary MCF7 × 24 h", "Matched MCF7 × 24 h", "Matched HepG2 × 6 h"]
for i, (ax, values, name, n) in enumerate(zip(axes, scores, titles, (302, 146, 146))):
    best = 2 + values[2:].argmax()
    print(name, models[best], values[best])
    pos = ax.get_position()
    fig.text(pos.x0 - .042, .914, "ABC"[i], weight="bold", fontsize=14)
    role = ["Primary analysis", "Matched reference", "Sensitivity analysis"][i]
    ax.set_title(f"{role}\n{name}\n(N = {n})", loc="center", pad=12, fontsize=9.4, linespacing=1.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DEE6EC", lw=.55)
    ax.axvline(values[0], ls=":", lw=1.25, color=ink, zorder=4,
               path_effects=[pe.withStroke(linewidth=2.35, foreground="white")])
    for j, (pos, v) in enumerate(zip(y, values)):
        color = ink if j < 2 else blue
        ax.barh(pos, v, color=color, height=.71, edgecolor="white", linewidth=0,
                hatch="////" if j == best else None, zorder=2)
        ax.text(v / 2, pos, f"{v:.4f}", va="center", ha="center", color="white",
                weight="bold" if j == best else "normal", fontsize=9.1,
                bbox=dict(facecolor=color, edgecolor="none", pad=.9))
    ax.set(yticks=y, yticklabels=labels if i == 0 else [], ylim=(12.3,-.65),
           xlim=(0,.735), xticks=[0,.2,.4,.6])
    if i == 0:
        for tick, model in zip(ax.get_yticklabels(), models):
            if model in ("Late_L1", "Late_L2"):
                tick.set_weight("bold")
    ax.tick_params(length=0, pad=5)
fig.text(.6,.077,"Validation macro-AUPRC",ha="center",fontsize=10.5)
fig.legend(handles=[Patch(facecolor=blue, edgecolor="white", hatch="////",
                          label="Best fusion model per cohort")],
           loc="center", bbox_to_anchor=(.6,.034), frameon=False, fontsize=9.6)
fig.savefig(out / "Figure_S03.pdf")
plt.close(fig)
