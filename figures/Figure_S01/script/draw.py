"""Paired LINCS batch diagnostics on the original principal axes."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

item = Path(__file__).resolve().parents[1]
data = item / "source_data"
out = Path(os.environ.get("BIOTOX_OUTPUT", item.parents[1] / "work/figures" / item.name))


def load_data():
    scores = pd.read_csv(data / "paired_pca_coordinates.csv")
    effects = pd.read_csv(data / "lincs_combat_associations.csv").set_index("pc")
    assert scores.sample_id.is_unique and len(scores) == 7543
    assert scores.batch_id.nunique() == 94 and scores.batch_id.value_counts().min() >= 2
    assert list(effects.index) == list(range(1, 218))
    assert (effects.n == len(scores)).all() and (effects.levels == 94).all()
    for pc in (1, 2, 5):
        for stage, key in [("before", "before"), ("after", "corrected_original")]:
            y = scores[f"{key}_PC{pc}"]
            residual = y - y.groupby(scores.batch_id).transform("mean")
            adjusted = 1 - residual.pow(2).sum() / (len(y) - 94) / y.var()
            np.testing.assert_allclose(adjusted, effects.loc[pc, "adjusted_r2_" + stage], atol=1e-10)
    return scores, effects


def draw():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    scores, effects = load_data()
    ink, blue, orange, grey = "#172E44", "#00689B", "#C34D0A", "#ABB7C4"
    mpl.rcParams.update({"font.size": 9.5, "pdf.fonttype": 42, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#536572", "axes.linewidth": .7,
                         "xtick.major.size": 3, "ytick.major.size": 3})
    fig, axes = plt.subplots(2, 2, figsize=(7.45, 6.95))
    fig.subplots_adjust(left=.115, right=.978, top=.914, bottom=.135, wspace=.32, hspace=.84)
    titles = ["Before ComBat", "After ComBat", "Batch association", "Batch means on PC5"]
    for ax, letter, title in zip(axes.flat, "ABCD", titles):
        pos = ax.get_position()
        fig.text(pos.x0-.098, pos.y1+.025, letter, fontsize=15, weight="bold")
        ax.set_title(title, fontsize=11, pad=12)
    ids = scores.batch_id.value_counts().head(3).index
    colors = ["#0072B2", "#D55E00", "#009E73"]
    summaries = []
    for ax, key in zip(axes[0], ["before", "corrected_original"]):
        cols = [key+"_PC1", key+"_PC2"]
        for batch, color in zip([None, *ids], [grey, *colors]):
            subset = scores[scores.batch_id.eq(batch) if batch else ~scores.batch_id.isin(ids)]
            ax.scatter(*subset[cols].to_numpy().T, s=5 if batch else 3,
                       c=color, alpha=.55 if batch else .27, linewidths=0, rasterized=True)
        means = scores.groupby("batch_id")[cols].mean()
        distance = np.linalg.norm(means - scores[cols].mean(), axis=1)
        summaries.append(pd.DataFrame({"PC1": means.iloc[:,0], "PC2": means.iloc[:,1],
                                       "distance": distance}).add_prefix(key+"_"))
        centers = means.loc[ids].to_numpy().T
        ax.scatter(*centers, s=39, marker="D", facecolors=colors,
                   edgecolor="white", linewidth=.95, zorder=3)
        # The corrected centroids coincide at print resolution on the shared axes.
        if key == "corrected_original":
            inset = ax.inset_axes([.655, .53, .32, .245])
            inset.set(xlim=(-.045, .125), ylim=(-.025, .04), xticks=[0, .1], yticks=[0, .03])
            inset.tick_params(labelsize=6.6, length=2, pad=1)
            inset.set_title("Centroids", fontsize=7.7, pad=2)
            inset.scatter(*centers, s=29, marker="D", facecolors=colors,
                          edgecolor="white", linewidth=.65)
            ax.annotate("", xy=(.03, .005), xytext=(.655, .53),
                        textcoords="axes fraction", arrowprops=dict(
                            arrowstyle="-", lw=.65, color=ink, shrinkB=5))
        ax.text(.97, .94, f"Median distance (94 batches)  {np.median(distance):.2f}",
                ha="right", va="top", transform=ax.transAxes, fontsize=8.6)
        ax.set(xlim=(-38,58), ylim=(-12,38), xticks=[-30,-10,10,30,50],
               xlabel="Original PC1 score", ylabel="Original PC2 score")
    out.mkdir(exist_ok=True, parents=True)
    pd.concat(summaries, axis=1).to_csv(out / "batch_centroids.csv")
    labels = [b.split("_")[0]+" "+b.split("_")[3] for b in ids] + ["Other batches", "Batch centroid"]
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=5) for c in colors+[grey]]
    handles.append(Line2D([], [], marker="D", ls="", color=ink, markerfacecolor="white", ms=5))
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.527,.548), ncol=5,
               frameon=False, handletextpad=.1, columnspacing=.8, fontsize=8.7)
    c, d = axes[1]
    for ax in (c,d):
        ax.axhline(0, color="#8395A0", lw=.7, zorder=0)
        ax.grid(axis="y", color="#DEE6EC", lw=.5)
        ax.set_axisbelow(True)
    means = scores.groupby("batch_id")[["before_PC5", "corrected_original_PC5"]].mean().sort_values("before_PC5")
    for stage, color, marker, key in [("before",blue,"o","before_PC5"), ("after",orange,"^","corrected_original_PC5")]:
        c.plot(effects.index, effects["adjusted_r2_"+stage], color=color,
               marker=marker, ms=2.2, mew=0, lw=.7, label=stage.capitalize()+" ComBat")
        d.scatter(np.arange(1,95), means[key], s=13, color=color, marker=marker, linewidths=0)
    peak = effects.adjusted_r2_before.idxmax()
    assert peak == 5
    value = effects.loc[peak, "adjusted_r2_before"]
    c.scatter(peak, value, s=24, color=blue, zorder=4)
    c.annotate(f"PC{peak} (maximum adjusted $R^2$ = {value:.3f})",
               (peak, value), xytext=(16, -2), textcoords="offset points",
               va="center", fontsize=8.8, color=ink,
               bbox=dict(facecolor="white", edgecolor="none", pad=.6),
               arrowprops=dict(arrowstyle="-", color=ink, lw=.7))
    c.set(xlim=(-4,222), xticks=[1,50,100,150,200], ylim=(-.04,.53),
          xlabel="Original principal component", ylabel=r"Adjusted $R^2$ for batch")
    d.set(xlim=(-1,96), xticks=[1,20,40,60,80,94], xlabel="Batch rank before ComBat",
          ylabel="Mean original PC5 score")
    handles, labels = c.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.535,.048), ncol=2,
               markerscale=2.5, frameon=False, handletextpad=.35)
    fig.savefig(out / "Figure_S01.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    draw()
