from pathlib import Path

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from crowdkit.datasets import load_dataset
from pyro.infer import SVI, TraceEnum_ELBO, config_enumerate
from pyro.optim import Adam
from sklearn.metrics import f1_score
from pyro.distributions import constraints

STANDARD_NORMAL = dist.Normal(0.0, 1.0)
PARAMS_PATH = Path(__file__).with_name("irt_params.npz")


def load_relevance():
    labels, true_labels = load_dataset("relevance-2")
    items, tasks = pd.factorize(labels["task"])
    annotators, _ = pd.factorize(labels["worker"])
    gt_items = pd.Index(tasks).get_indexer(true_labels.index)
    return (
        items,
        annotators,
        labels["label"].to_numpy(),
        gt_items,
        true_labels.to_numpy(),
    )


def to_dense(items: np.ndarray, annotators: np.ndarray, labels: np.ndarray):
    order = np.argsort(items, kind="stable")
    sorted_items = items[order]
    counts = np.bincount(sorted_items)
    slots = np.arange(len(items)) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    shape = (len(counts), counts.max())

    label_matrix = torch.zeros(shape)
    annotator_matrix = torch.zeros(shape, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.bool)
    label_matrix[sorted_items, slots] = torch.as_tensor(labels[order]).float()
    annotator_matrix[sorted_items, slots] = torch.as_tensor(
        annotators[order]
    ).long()
    mask[sorted_items, slots] = True
    return annotator_matrix, label_matrix, mask


@config_enumerate
def model(
    annotator_matrix: torch.Tensor,
    label_matrix: torch.Tensor,
    mask: torch.Tensor,
    n_annotators: int,
):
    n_items, n_slots = label_matrix.shape
    difficulties = pyro.sample(
        "beta", STANDARD_NORMAL.expand([n_items]).to_event(1)
    )
    discriminations = pyro.sample(
        "a", dist.LogNormal(0.0, 1.0).expand([n_items]).to_event(1)
    )
    abilities = pyro.sample(
        "theta", STANDARD_NORMAL.expand([n_annotators]).to_event(1)
    )

    with pyro.plate("items", n_items, dim=-2):
        latent_labels = pyro.sample("z", dist.Bernoulli(0.5))
        with pyro.plate("slots", n_slots, dim=-1):
            p_correct = torch.sigmoid(
                discriminations[:, None]
                * (abilities[annotator_matrix] - difficulties[:, None])
            )
            label_probs = (
                p_correct * latent_labels
                + (1 - p_correct) * (1 - latent_labels)
            )
            pyro.sample(
                "l",
                dist.Bernoulli(probs=label_probs).mask(mask),
                obs=label_matrix,
            )


def guide(
    annotator_matrix: torch.Tensor,
    label_matrix: torch.Tensor,
    mask: torch.Tensor,
    n_annotators: int,
):
    n_items = label_matrix.shape[0]
    difficulties_loc = pyro.param("beta_loc", torch.zeros(n_items))
    difficulties_scale = pyro.param(
        "beta_scale", torch.full((n_items,), 1.0),
        constraint=constraints.positive,
    )

    discriminations_loc = pyro.param("a_loc", torch.zeros(n_items))
    discriminations_scale = pyro.param(
        "a_scale", torch.full((n_items,), 1.0),
        constraint=constraints.positive,
    )

    abilities_loc = pyro.param("theta_loc", torch.ones(n_annotators))
    abilities_scale = pyro.param(
        "theta_scale", torch.full((n_annotators,), 1.0),
        constraint=constraints.positive,
    )

    pyro.sample(
        "beta",
        dist.Normal(difficulties_loc, difficulties_scale).to_event(1),
    )
    pyro.sample(
        "a",
        dist.LogNormal(discriminations_loc, discriminations_scale).to_event(1),
    )
    pyro.sample(
        "theta",
        dist.Normal(abilities_loc, abilities_scale).to_event(1),
    )


def fit(annotator_matrix, label_matrix, mask, n_annotators):
    svi = SVI(
        model, guide, Adam({"lr": 0.05}), TraceEnum_ELBO(max_plate_nesting=2)
    )
    for step in range(1_000):
        loss = svi.step(annotator_matrix, label_matrix, mask, n_annotators)

        if step % 100 == 0:
            print(f"Loss in step {step}: {loss}")


def posterior_label_probs(
    annotator_matrix, label_matrix, mask, n_annotators, num_samples: int = 100
):
    elbo = TraceEnum_ELBO(max_plate_nesting=2)
    with torch.no_grad():
        probs = [
            elbo.compute_marginals(
                model, guide, annotator_matrix, label_matrix, mask, n_annotators
            )["z"].probs
            for _ in range(num_samples)
        ]
    return torch.stack(probs).mean(0).squeeze(-1).numpy()


def score(y_pred: np.ndarray, y_true: np.ndarray):
    return f1_score(y_true, y_pred, average="macro")


def evaluate(
    label_probs: np.ndarray, gt_items: np.ndarray, gt_labels: np.ndarray
):
    y_pred = (label_probs[gt_items] > 0.5).astype(int)
    return score(y_pred, gt_labels)


def majority_vote(items: np.ndarray, labels: np.ndarray):
    return np.bincount(items, weights=labels) / np.bincount(items)


def chance(n_items: int, seed: int = 0):
    return np.random.default_rng(seed).random(n_items)


def export(
    label_probs: np.ndarray,
    vote_shares: np.ndarray,
    gt_items: np.ndarray,
    gt_labels: np.ndarray,
):
    param_store = pyro.get_param_store()
    params = {
        "discriminations_loc": param_store["a_loc"],
        "discriminations_scale": param_store["a_scale"],
        "difficulties_loc": param_store["beta_loc"],
        "difficulties_scale": param_store["beta_scale"],
        "abilities_loc": param_store["theta_loc"],
        "abilities_scale": param_store["theta_scale"],
    }
    params = {
        name: value.detach().cpu().numpy() for name, value in params.items()
    }
    params |= {
        "label_probs": label_probs,
        "vote_shares": vote_shares,
        "gt_items": gt_items,
        "gt_labels": gt_labels,
    }
    np.savez(PARAMS_PATH, **params)
    return params


def main():
    pyro.set_rng_seed(0)
    items, annotators, labels, gt_items, gt_labels = load_relevance()
    print(
        f"{len(labels)} labels of {items.max() + 1} items "
        f"by {annotators.max() + 1} annotators, "
        f"ground truth for {len(gt_items)} items"
    )

    annotator_matrix, label_matrix, mask = to_dense(items, annotators, labels)
    n_annotators = annotators.max() + 1

    pyro.clear_param_store()
    fit(annotator_matrix, label_matrix, mask, n_annotators)

    label_probs = posterior_label_probs(
        annotator_matrix, label_matrix, mask, n_annotators
    )
    params = export(
        label_probs, majority_vote(items, labels), gt_items, gt_labels
    )
    print(f"F1 score: {evaluate(params['label_probs'], gt_items, gt_labels)}")
    print(
        "Majority vote F1 score: "
        f"{evaluate(params['vote_shares'], gt_items, gt_labels)}"
    )
    print(
        "Chance F1 score: "
        f"{evaluate(chance(items.max() + 1), gt_items, gt_labels)}"
    )


if __name__ == "__main__":
    main()
