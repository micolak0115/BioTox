"""Plot the frozen 12-endpoint validation scores for unimodal model selection."""

import csv
import json
from math import isclose
from pathlib import Path
import os

ITEM = Path(__file__).resolve().parents[1]
DATA = ITEM / "source_data"
OUTPUT = Path(os.environ.get("BIOTOX_OUTPUT", ITEM.parents[1] / "work" / "figures" / ITEM.name))
OUTPUT.mkdir(parents=True, exist_ok=True)


import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

COLORS = {
    "ensemble": "#00659B", "multiview": "#B94E0B", "chemical": "#527F98",
    "Gene978": "#B94E0B", "PCA123": "#B94E0B", "AE123": "#B94E0B",
    "Hallmark ssGSEA": "#B94E0B", "Shuffled Gene978": "#67757D",
}


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_json(path):
    return json.loads(path.read_text())


def configure_bars(ax, labels, scores, colors, emphasized=(), controls=()):
    for index, (score, color) in enumerate(zip(scores, colors)):
        selected = index in emphasized
        ax.barh(index, score, height=0.66, color=color, edgecolor="white",
                linewidth=0.45, hatch="///" if index in controls else None)
        ax.text(score + 0.012, index, f"{score:.3f}", va="center", fontsize=8.6,
                weight="bold" if selected else "normal",
                color="black" if selected else "#24313A")
    ax.set_yticks(range(len(labels)), labels)
    for index in emphasized:
        ax.get_yticklabels()[index].set_weight("bold")
        ax.get_yticklabels()[index].set_color("black")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_xlim(0, 0.6)
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(axis="x", color="#DFE5E9", linewidth=0.55)


def draw():
    ranked = read_json(DATA / "view_ranking.json")
    candidates = read_tsv(DATA / "Table_sensitivity_topk.tsv")
    selections = read_json(DATA / "selection.json")
    overview = read_tsv(DATA / "unimodal.tsv")
    bio = {row["model"]: float(row["validation_macro_ap"]) for row in overview if row["kind"] == "bio"}
    bio_id = "Bio_Gene978_L2"
    bio_locked_score = read_json(
        DATA / "selection_lock.json"
    )["selected"]["Bio_L2"]["validation_AP"]
    if max(bio, key=bio.get) != bio_id or not isclose(bio[bio_id], bio_locked_score):
        raise ValueError("Gene978 L2 does not match the archived validation results")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.0, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": True,
        "axes.edgecolor": "#819098", "axes.linewidth": 0.55, "axes.axisbelow": True,
        "text.color": "#24313A", "axes.labelcolor": "#24313A", "hatch.linewidth": 0.55,
        "xtick.major.size": 2.8, "ytick.major.size": 2.8,
    })
    fig = plt.figure(figsize=(196 / 25.4, 185 / 25.4))
    layout = fig.add_gridspec(2, 2, left=0.265, right=0.982, bottom=0.093, top=0.936,
                              hspace=0.56, wspace=.91, width_ratios=[1.05, 0.95])
    individual = fig.add_subplot(layout[0, 0])
    aggregate = fig.add_subplot(layout[1, 0])
    biological = fig.add_subplot(layout[:, 1])
    for letter, ax, title in zip(
        "ABC", [individual, aggregate, biological],
        ["Molecular models", "Molecular combinations", "Transcriptome only"],
    ):
        ax.set_title(title, fontsize=10.4, pad=8)
        fig.text(0.024 if letter != "C" else .562, ax.get_position().y1 + .017, letter, weight="bold", fontsize=14)

    view_labels = {
        "GraphMVP_finetuned": "GraphMVP (fine-tuned)",
        "ChemBERTa_finetuned": "ChemBERTa (fine-tuned)",
    }
    view_scores = [row["validation_macro_ap"] for row in ranked]
    configure_bars(individual, [view_labels.get(row["model"], row["model"]) for row in ranked],
                   view_scores, [COLORS["chemical"]] * len(ranked),
                   emphasized=(view_scores.index(max(view_scores)),))
    individual.set_xlabel("Validation macro-AUPRC")

    exported = [("individual", row["model"], "", row["validation_macro_ap"], "view ranking") for row in ranked]
    for group, label, offset in [
        ("ensemble", "Top-5 ensemble", (0, 8)), ("multiview", "Top-3 concat", (4, -25))
    ]:
        series = sorted((row for row in candidates if row["kind"] == group), key=lambda row: int(row["k"]))
        k = [int(row["k"]) for row in series]
        scores = [float(row["validation_macro_ap"]) for row in series]
        chosen = max(range(len(series)), key=scores.__getitem__)
        locked_id = selections[group]["validation_selected"]
        if k != list(range(1, 9)) or series[chosen]["model"] != locked_id:
            raise ValueError(f"Validation maximum does not match the saved {group} selection")
        color = COLORS[group]
        is_ensemble = group == "ensemble"
        aggregate.plot(k, scores, marker="o" if is_ensemble else "s", markersize=3.5,
                       color=color, linestyle="-" if is_ensemble else "--", linewidth=1.25)
        aggregate.scatter(k[chosen], scores[chosen], s=38, facecolor=color, edgecolor="black",
                          marker="o" if is_ensemble else "s", linewidth=0.7, zorder=4)
        aggregate.annotate(f"{label}\n{scores[chosen]:.3f}",
                           (k[chosen], scores[chosen]), xytext=offset, textcoords="offset points",
                           ha="center", va="bottom" if is_ensemble else "top",
                           color="black", weight="bold", fontsize=9)
        for row, score in zip(series, scores):
            status = "selected within method" if row["model"] == locked_id else "candidate"
            exported.append((group, row["model"], row["k"], score, status))
    aggregate.spines["left"].set_visible(True)
    aggregate.set(xlim=(0.65, 8.35), ylim=(0.467, 0.578), xticks=range(1, 9),
                  xlabel="Number of views (k)", ylabel="Validation macro-AUPRC")
    aggregate.yaxis.set_major_locator(MultipleLocator(0.02))
    aggregate.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
    aggregate.grid(axis="y", color="#DFE5E9", linewidth=0.55)

    representations = [
        ("Gene978", "Gene978"), ("PC123", "PCA123"), ("AE123", "AE123"),
        ("ssGSEA50", "Hallmark ssGSEA"), ("Shuffled", "Shuffled Gene978"),
    ]
    rows = [(f"Bio_{code}_{head}", name, head) for code, name in representations
            for head in ["L1", "L2", "MLP"]]
    emphasized = [index for index, (model, _, _) in enumerate(rows) if model == bio_id]
    controls = [index for index, (_, name, _) in enumerate(rows) if name.startswith("Shuffled")]
    configure_bars(biological, [head for _, _, head in rows],
                   [bio[model] for model, _, _ in rows], [COLORS[name] for _, name, _ in rows],
                   emphasized, controls)
    for j, (_, name) in enumerate(representations):
        mid = 3*j + 1
        tr = biological.get_yaxis_transform()
        biological.plot([-.25]*2, [mid-1.19, mid+1.19], transform=tr,
                        clip_on=False, color="#536572", lw=.9)
        biological.text(-.30, mid, name.replace(" ", "\n"), va="center", ha="right",
                        transform=tr, weight="bold" if name == "Gene978" else "normal")
    for boundary in (2.5, 5.5, 8.5, 11.5):
        biological.axhline(boundary, color="#DFE5E9", linewidth=0.55, zorder=0)
    biological.set_xlabel("Validation macro-AUPRC")
    for model, name, _ in rows:
        status = ("highest transcriptome-only validation score" if model == bio_id
                  else "shuffled control" if name.startswith("Shuffled") else "candidate")
        exported.append(("bio", model, "", bio[model], status))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        if not fig.bbox.contains(*ax.get_tightbbox(renderer).get_points()[0]):
            raise ValueError("Figure element exceeds bottom or left canvas boundary")
        if not fig.bbox.contains(*ax.get_tightbbox(renderer).get_points()[1]):
            raise ValueError("Figure element exceeds top or right canvas boundary")
    right_edge = biological.get_tightbbox(renderer).x0
    if max(ax.get_tightbbox(renderer).x1 for ax in (individual, aggregate)) + 4 > right_edge:
        raise ValueError("Insufficient horizontal separation between panels")
    fig.savefig(OUTPUT / "Figure_S02.pdf", facecolor="white")
    fig.savefig(OUTPUT / "Figure_S02.png", facecolor="white", dpi=600)
    plt.close(fig)

    with (OUTPUT / "Figure_S02_data.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["panel_group", "model", "k", "validation_macro_AUPRC", "role"])
        writer.writerows(exported)


if __name__ == "__main__":
    draw()
