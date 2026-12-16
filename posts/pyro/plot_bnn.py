from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import f1_score

HERE = Path(__file__).parent
OUT_PATH = HERE.parents[1] / "images" / "bnn_f1_before_after.svg"
GRID_OUT_PATH = HERE.parents[1] / "images" / "bnn_uncertainty_grid.svg"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#ec4647"])
# On the page the text column is 627pt wide, so figures up to 8.7in keep these sizes (in pt)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10.5, "axes.titlesize": 10.5})
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#338ced", "#0e3d7e"])


def sample_scores(p, y_test):
    return np.array([f1_score(y_test, p_s > 0.5, average="macro") for p_s in p])


def mean_prediction_score(p, y_test):
    return f1_score(y_test, p.mean(axis=0) > 0.5, average="macro")


def plot_test_points(ax, x_test, y_test):
    negative, positive = x_test[y_test == 0], x_test[y_test == 1]
    ax.scatter(negative[:, 0], negative[:, 1], s=36, marker="o", facecolor="white", edgecolor="#333333", linewidth=0.8)
    ax.scatter(positive[:, 0], positive[:, 1], s=42, marker="^", facecolor="#333333", edgecolor="white", linewidth=0.6)


def plot_grid(data):
    glucose, age = data["glucose"], data["age"]
    fig, (ax_mean, ax_std) = plt.subplots(1, 2, figsize=(8.7, 3.7), sharey=True)

    mesh = ax_mean.pcolormesh(glucose, age, data["p_mean"], cmap=DIVERGING, vmin=0, vmax=1, shading="auto", rasterized=True)
    for p_sample in data["p_samples"]:
        ax_mean.contour(glucose, age, p_sample, levels=[0.5], colors="#333333", linewidths=0.6, alpha=0.3)
    ax_mean.contour(glucose, age, data["p_mean"], levels=[0.5], colors="#000000", linewidths=2)
    fig.colorbar(mesh, ax=ax_mean, label="Mean of p")
    ax_mean.set_title("Mean prediction and decision boundaries")

    mesh = ax_std.pcolormesh(glucose, age, data["p_std"], cmap=SEQUENTIAL, vmin=0, shading="auto", rasterized=True)
    fig.colorbar(mesh, ax=ax_std, label="Std of p")
    ax_std.set_title("Disagreement between samples from q")

    for ax in (ax_mean, ax_std):
        plot_test_points(ax, data["x_test"], data["y_test"])
        ax.set_xlabel("Plasma glucose concentration")
    ax_mean.set_ylabel("Age (years)")

    handles = [
        Line2D([], [], color="#000000", linewidth=2, label="Boundary of mean p"),
        Line2D([], [], color="#333333", linewidth=0.6, alpha=0.5, label="Boundary of one sample from q"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#333333", markersize=7, label="Test: negative"),
        Line2D([], [], marker="^", linestyle="", markerfacecolor="#333333", markeredgecolor="white", markersize=7, label="Test: positive"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(GRID_OUT_PATH, transparent=True, dpi=200)


def main():
    data = np.load(HERE / "bnn_predictive.npz")
    plot_grid(data)
    scores = {
        "Before training": (data["p_before"], "#808080"),
        "After training": (data["p_after"], "#1A6ABF"),
    }
    scores = {label: (sample_scores(p, data["y_test"]), mean_prediction_score(p, data["y_test"]), color)
              for label, (p, color) in scores.items()}
    bins = np.linspace(min(s.min() for s, _, _ in scores.values()),
                       max(s.max() for s, _, _ in scores.values()), 40)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for label, (s, mean_score, color) in scores.items():
        ax.hist(s, bins=bins, color=color, alpha=0.6, label=label)
        ax.axvline(mean_score, color=color, linewidth=3, alpha=0.5, zorder=2)
        for bound in np.percentile(s, [2.5, 97.5]):
            ax.axvline(bound, color=color, linewidth=1.5, linestyle="--", zorder=3)

    handles, _ = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], color="#333333", linewidth=3, alpha=0.5, label="F1 of mean p"),
        Line2D([], [], color="#333333", linewidth=1.5, linestyle="--", label="95% interval"),
    ]
    ax.set_xlabel("Macro F1 on the test set")
    ax.set_ylabel("Samples from q")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_PATH, transparent=True)


if __name__ == "__main__":
    main()
