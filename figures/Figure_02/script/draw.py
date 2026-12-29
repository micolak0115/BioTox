"""Render the NR/SR unimodal test comparison from the archived overview table."""

import csv
from math import isclose
from pathlib import Path
import os

ITEM = Path(__file__).resolve().parents[1]
DATA = ITEM / "source_data"
OUTPUT = Path(os.environ.get("BIOTOX_OUTPUT", ITEM.parents[1] / "work" / "figures" / ITEM.name))
OUTPUT.mkdir(parents=True, exist_ok=True)

from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SOURCE = DATA / "unimodal.tsv"
PANELS = {
    "NR": ("L2", ["AR", "AR-LBD", "AhR", "Aromatase", "ER", "ER-LBD", "PPAR-gamma"]),
    "SR": ("L2", ["ARE", "ATAD5", "HSE", "MMP", "p53"]),
}
COLORS = ["#00659B", "#243D59", "#B94E0B", "#67757D"]
LEGEND = ["Top-5 ensemble", "Top-3 concat", "Gene978 × L2", "Shuffled Gene978 × L2"]
OFFSETS = [-0.285, -0.095, 0.095, 0.285]


def read_panel(source, family, head, endpoints):
    model_ids = ["Ensemble_top5", "Multiview_top3", f"Bio_Gene978_{head}", f"Bio_Shuffled_{head}"]
    metrics = [f"{family}_macro", *(f"{family}-{endpoint}" for endpoint in endpoints)]
    columns = [[float(source[model][metric]) for metric in metrics] for model in model_ids]
    for model, values in zip(model_ids, columns):
        if not all(0 <= value <= 1 for value in values):
            raise ValueError(f"Invalid AUPRC for {family}, {model}")
        if not isclose(values[0], mean(values[1:]), abs_tol=1e-12):
            raise ValueError(f"Macro AUPRC does not match endpoint mean for {family}, {model}")
    return zip(metrics, zip(*columns))


def draw():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": True, "axes.edgecolor": "#77828A",
        "axes.linewidth": 0.55, "axes.axisbelow": True,
        "text.color": "#1E2B35", "axes.labelcolor": "#1E2B35",
        "xtick.color": "#1E2B35", "ytick.color": "#1E2B35",
        "hatch.linewidth": 0.55,
    })
    with SOURCE.open(newline="") as stream:
        source = {row["model"]: row for row in csv.DictReader(stream, delimiter="\t")}

    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 178 / 25.4), sharex=True)
    fig.subplots_adjust(left=0.125, right=0.983, top=0.875, bottom=0.104, wspace=0.31)
    handles = [
        Patch(facecolor=color, edgecolor="white", linewidth=0.4,
              hatch="///" if index == 3 else None, label=label)
        for index, (label, color) in enumerate(zip(LEGEND, COLORS))
    ]
    legend = fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.50, 0.994),
                        frameon=False, columnspacing=1.2, handletextpad=0.5, fontsize=8)
    annotations = []
    exported = []
    for letter, ax, (family, (head, endpoints)) in zip("AB", axes, PANELS.items()):
        # Keep the macro rows aligned while distributing endpoints over each panel.
        centers = [0] + [1.14 + i * (5.94 / (len(endpoints) - 1)) for i in range(len(endpoints))]
        ax.axhspan(-0.49, 0.49, facecolor="#EEF2F5", linewidth=0, zorder=0)
        ax.axhline(0.49, color="#CCD6DC", linewidth=0.6)
        bio_leads = []
        for center, (metric, values) in zip(centers, read_panel(source, family, head, endpoints)):
            bio_leads.append(not metric.endswith("_macro") and values[2] > values[0])
            for idx, (offset, color, value) in enumerate(zip(OFFSETS, COLORS, values)):
                ax.barh(center + offset, value, height=0.175, color=color, edgecolor="white",
                        linewidth=0.35, hatch="///" if idx == 3 else None)
                annotations.append(ax.text(
                    value + 0.016, center + offset, f"{value:.3f}", va="center",
                    fontsize=7.5, fontweight="bold" if idx == 2 and bio_leads[-1] else "normal",
                ))
            exported.append([family, metric, head, *values])

        ticks = ["Macro"] + [e.replace("PPAR-gamma", "PPARγ") for e in endpoints]
        ax.set_yticks(centers, ticks)
        for label, leads in zip(ax.get_yticklabels(), bio_leads):
            if leads:
                label.set_weight("bold")
                label.set_color("black")
        ax.set_ylim(7.61, -0.49)
        ax.set_xlim(0, 0.86)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
        ax.grid(axis="x", color="#DCE4E8", linewidth=0.55)
        ax.tick_params(axis="y", length=0, pad=4.5)
        ax.tick_params(axis="x", length=3, width=0.55, pad=3)
        ax.set_title(family, fontsize=9, fontweight="normal", pad=7)
        annotations.append(fig.text(ax.get_position().x0 - .07, .889, letter, weight="bold", fontsize=14))
    xlabel = fig.supxlabel("Test AUPRC", x=0.55, y=0.027, fontsize=8.5)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in [legend, xlabel, *annotations, *(tick for ax in axes for tick in ax.get_yticklabels())]:
        box = artist.get_window_extent(renderer)
        if box.x0 < 0 or box.y0 < 0 or box.x1 > fig.bbox.width or box.y1 > fig.bbox.height:
            raise ValueError(f"Clipped figure element {artist}")

    fig.savefig(OUTPUT / "Figure_02.pdf", facecolor="white")
    fig.savefig(OUTPUT / "Figure_02.png", facecolor="white", dpi=600)
    plt.close(fig)

    with (OUTPUT / "Figure_02_data.tsv").open("w", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(["family", "metric", "bio_head", "ensemble_top5", "concat_top3",
                        "gene978", "shuffled_gene978"])
        table.writerows(exported)


if __name__ == "__main__":
    draw()
