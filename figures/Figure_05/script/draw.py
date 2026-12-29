"""Draw the transcriptomic gene contributions for Figure 5 or Figure S6."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
METRIC = "mean_absolute_logit_term"
INK = "#172E44"


def draw(item):
    output = Path(os.environ.get("BIOTOX_OUTPUT", item.parents[1] / "work" / "figures" / item.name))
    output.mkdir(parents=True, exist_ok=True)
    panels = pd.read_table(item / "source_data" / "panels.tsv")
    ranking = pd.read_table(ITEM / "source_data" / "gene_ranking.tsv")
    assert panels.panel.tolist() == list("ABCDEFGH"[:len(panels)])
    assert panels.assay.is_unique and len(panels) in (4, 8)
    assert ranking.groupby("assay").size().eq(978).all()
    top = (ranking.sort_values(["assay", METRIC, "entrez_gene_id"], ascending=[True, False, True])
           .groupby("assay", sort=False).head(8).copy())
    assert len(top) == 12 * 8 and top["gene_symbol"].notna().all()
    top.insert(1, "importance_rank", top.groupby("assay").cumcount() + 1)
    displayed = panels.merge(top.drop(columns="rank"), on="assay", validate="one_to_many")
    assert len(displayed) == len(panels) * 8
    displayed.to_csv(output / "assay_gene_logit_importance_top8.tsv", sep="\t", index=False)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK,
        "axes.linewidth": .75, "axes.axisbelow": True, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .75,
        "xtick.major.size": 3, "ytick.major.size": 0,
    })
    rows = len(panels) // 2
    height = 7.25 if rows == 2 else 9.55
    fig, axes = plt.subplots(rows, 2, figsize=(7.35, height), sharex=True)
    fig.subplots_adjust(left=.128, right=.968, top=1-.49/height, bottom=.75/height,
                        hspace=.56 if rows == 2 else .4, wspace=.49)
    maximum = .020 if item.name == "Figure_S06" else .025
    assert displayed[METRIC].max() <= maximum
    for ax, (letter, assay) in zip(axes.flat, panels.itertuples(index=False, name=None)):
        group = displayed[displayed.panel == letter]
        symbols = group.gene_symbol
        labels = symbols.where(~symbols.duplicated(keep=False),
                               symbols + " (" + group.entrez_gene_id.astype(str) + ")")
        color = "#00659B" if assay.startswith("NR-") else "#B94E0B"
        ax.barh(np.arange(8), group[METRIC], color=color, height=.69)
        ax.set(yticks=range(8), yticklabels=labels, ylim=(7.55, -.55), xlim=(0, maximum))
        ticks = np.arange(0, maximum + .0001, .005)
        ax.set_xticks(ticks, ["0" if t == 0 else f"{t:.3f}" for t in ticks])
        ax.tick_params(axis="x", labelsize=8.4, pad=4)
        ax.tick_params(axis="y", labelsize=9.4 if rows == 2 else 8.7, pad=4)
        for tick in ax.get_yticklabels():
            tick.set_fontstyle("italic")
        if rows == 2:
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_xlabel("Mean absolute logit contribution", fontsize=9.5)
        ax.grid(axis="x", color="#DAE3EA", lw=.55)
        pos = ax.get_position()
        y = pos.y1 + .205 / height
        fig.text(pos.x0 - .108, y, letter, ha="left", va="center", weight="bold", fontsize=15)
        fig.text((pos.x0 + pos.x1) / 2, y, assay.replace("PPAR-gamma", "PPAR-γ"),
                 ha="center", va="center", fontsize=11.3)
    if rows != 2:
        fig.text(.55, .14 / height, "Mean absolute contribution to the transcriptomic logit",
             ha="center", va="center", fontsize=10.8)
    fig.savefig(output / f"{item.name}.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    draw(ITEM)
