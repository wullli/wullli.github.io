from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.metrics import f1_score

HERE = Path(__file__).parent
IMAGES = HERE.parents[1] / "images"
TRAITS_OUT_PATH = IMAGES / "irt_trait_violins.svg"
CALIBRATION_OUT_PATH = IMAGES / "irt_calibration.svg"
F1_OUT_PATH = IMAGES / "irt_f1_bootstrap.svg"
# On the page the text column is 627pt wide, so figures up to 8.7in keep these sizes (in pt)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 10.5, "axes.titlesize": 10.5})


def log_normal_mean(loc, scale):
    return np.exp(loc + scale ** 2 / 2)


def plot_traits(params):
    # Same colors as \cdiff, \cdisc and \cabil in the posts
    traits = [
        (r"Difficulty $\beta_i$", "items", params["difficulties_loc"], "#6f2f10"),
        (r"Discrimination $a_i$", "items",
         log_normal_mean(params["discriminations_loc"], params["discriminations_scale"]), "#846c1b"),
        (r"Ability $\theta_j$", "annotators", params["abilities_loc"], "#066357"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 3.5))
    for ax, (title, unit, values, color) in zip(axes, traits):
        violin = ax.violinplot(values, widths=0.8, showextrema=False, points=200)
        violin["bodies"][0].set(facecolor=color, edgecolor=color, alpha=0.45)
        q1, median, q3 = np.percentile(values, [25, 50, 75])
        ax.vlines(1, q1, q3, color=color, linewidth=5)
        ax.scatter(1, median, s=22, color="white", edgecolor=color, zorder=3)
        ax.set_title(title)
        ax.set_xticks([1], [f"{len(values):,} {unit}"])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Posterior mean")
    fig.tight_layout()
    fig.savefig(TRAITS_OUT_PATH, transparent=True)


def wilson_interval(rate, count, z=1.96):
    center = (rate + z ** 2 / (2 * count)) / (1 + z ** 2 / count)
    half_width = z * np.sqrt(rate * (1 - rate) / count + z ** 2 / (4 * count ** 2)) / (1 + z ** 2 / count)
    return center - half_width, center + half_width


def calibration_curve(probs, y_true):
    # Bins are centered on 0, 0.1, ..., 1, so the vote shares of 5 annotators do not fall on bin edges
    bins = np.rint(probs * 10).astype(int)
    counts = np.bincount(bins, minlength=11)
    used = counts > 0
    counts = counts[used]
    confidence = np.bincount(bins, weights=probs, minlength=11)[used] / counts
    frequency = np.bincount(bins, weights=y_true, minlength=11)[used] / counts
    return confidence, frequency, counts


def expected_calibration_error(confidence, frequency, counts):
    return np.average(np.abs(confidence - frequency), weights=counts)


def plot_calibration(params):
    gt_items, gt_labels = params["gt_items"], params["gt_labels"]
    vote_shares = params["vote_shares"][gt_items]
    methods = [
        ("IRT", params["label_probs"][gt_items], "#1A6ABF", "o-"),
        ("Soft majority vote", vote_shares, "#B8680A", "s--"),
        ("Majority vote", (vote_shares > 0.5).astype(float), "#AD1457", "D:"),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], color="#b0b0b0", linewidth=1, label="Perfect calibration")
    for name, probs, color, style in methods:
        confidence, frequency, counts = calibration_curve(probs, gt_labels)
        ece = expected_calibration_error(confidence, frequency, counts)
        brier = np.mean((probs - gt_labels) ** 2)
        print(f"{name}: ECE {ece:.3f}, Brier score {brier:.3f}, bin counts {counts}")
        low, high = wilson_interval(frequency, counts)
        ax.vlines(confidence, low, high, color=color, linewidth=1.2)
        ax.plot(confidence, frequency, style, color=color, linewidth=1.8, markersize=6.5,
                markeredgecolor="white", markeredgewidth=0.8, label=f"{name} (ECE {ece:.3f})")
    ax.set_xlabel("Predicted probability of label 1")
    ax.set_ylabel("Observed frequency of label 1")
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(CALIBRATION_OUT_PATH, transparent=True)


def bootstrap_scores(predictions, y_true, num_resamples=2_000):
    rng = np.random.default_rng(0)
    resamples = rng.integers(0, len(y_true), (num_resamples, len(y_true)))
    return np.array([[f1_score(y_true[idx], y_pred[idx], average="macro") for y_pred in predictions]
                     for idx in resamples])


def plot_f1_bootstrap(params):
    gt_items, gt_labels = params["gt_items"], params["gt_labels"]
    methods = [("IRT", "label_probs", "#1A6ABF"), ("Majority vote", "vote_shares", "#AD1457")]
    predictions = [params[key][gt_items] > 0.5 for _, key, _ in methods]
    scores = bootstrap_scores(predictions, gt_labels)
    bins = np.linspace(scores.min(), scores.max(), 50)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for (name, _, color), y_pred, s in zip(methods, predictions, scores.T):
        point_estimate = f1_score(gt_labels, y_pred, average="macro")
        interval = np.percentile(s, [2.5, 97.5])
        print(f"{name}: F1 {point_estimate:.3f}, 95% interval {interval.round(3)}")
        ax.hist(s, bins=bins, color=color, alpha=0.6, label=name)
        ax.axvline(point_estimate, color=color, linewidth=3, alpha=0.5, zorder=2)
        for bound in interval:
            ax.axvline(bound, color=color, linewidth=1.5, linestyle="--", zorder=3)
    difference = scores[:, 0] - scores[:, 1]
    print(f"F1 difference: 95% interval {np.percentile(difference, [2.5, 97.5]).round(3)}")

    handles, _ = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], color="#333333", linewidth=3, alpha=0.5, label="F1 on all items"),
        Line2D([], [], color="#333333", linewidth=1.5, linestyle="--", label="95% interval"),
    ]
    ax.set_xlabel("Macro F1 on the items with ground truth")
    ax.set_ylabel("Bootstrap resamples")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=4)
    fig.tight_layout()
    fig.savefig(F1_OUT_PATH, transparent=True)


def main():
    params = np.load(HERE / "irt_params.npz")
    plot_traits(params)
    plot_calibration(params)
    plot_f1_bootstrap(params)


if __name__ == "__main__":
    main()
