---
title: Unsupervised Item Response Models with Pyro 
date: 2026-10-13
summary: This article describes the basic implementation process of unsupervised item response theory (IRT) models for label inference.
tags: pyro, item response theory, unsupervised learning
draft: true
---

## Test Theory versus Annotation
When collecting categorical annotations on a crowdsourcing platform, one might want to infer the true label, since a majority vote can be noisy.
A common approach to this is the GLAD model [@NIPS2009_f899139d], which its authors relate to item response theory (IRT).
IRT models are fit to test responses and estimate quantities such as the difficulty of each question, how well each question discriminates between strong and weak test-takers, and the ability of each test-taker. However, GLAD is not a standard IRT model.
I thought to myself that annotation seems to be the unsupervised counterpart to test taking: the annotators take the test, but nobody knows the correct answers. To my surprise I found relatively little literature 
on the topic of applying approaches from IRT to annotations, prompting me to try out unsupervised IRT models myself.
This post contains a simplified version of IRT models for label inference. A more complete overview of this topic can be found in our preprint [@wullschleger2026learningcrowdsunsuperviseditem], 
which also discusses the multi-class setting and similar models to the one shown here with some bells and whistles. 


## The Data

We use the Toloka Aggregation Relevance 2 dataset [@toloka2016relevance2], which contains binary relevance labels for query-document pairs collected on the Toloka crowdsourcing platform in 2016, and load it through Crowd-Kit [@ustalov2024crowdkit].


The annotations might look something like this:

$$
\begin{array}{c|cccccc}
l_{ij} & j=1 & j=2 & j=3 & j=4 & j=5 & j=6 \\
\hline
i=1 & 1 & 1 & \cdot & 0 & 1 & \cdot \\
i=2 & 0 & \cdot & 0 & 0 & \cdot & 1 \\
i=3 & \cdot & 1 & 1 & \cdot & 0 & 1 \\
i=4 & 1 & 0 & \cdot & 1 & \cdot & 0 \\
i=5 & \cdot & 0 & 0 & \cdot & 0 & 0
\end{array}
$$

Here, $l_{ij}$ dentoes the label give to item $i$ by annotator $j$. We want to build a model that infers which is the true label (latent), given these annotations.
Why? Because, the majority vote might fail in cases where we have spammers or annotators that missunderstood the task. 


```python fold-imports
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
```

```python fold-imports
def load_relevance():
    labels, true_labels = load_dataset("relevance-2")
    items, tasks = pd.factorize(labels["task"])
    annotators, _ = pd.factorize(labels["worker"])
    gt_items = pd.Index(tasks).get_indexer(true_labels.index)
    return items, annotators, labels["label"].to_numpy(), gt_items, true_labels.to_numpy()
```

## The Model

### The Generative Model

![Graphical model of the unsupervised 2PL IRT model: the label y_ij of annotator j for item i depends on the item's discrimination a_i, difficulty b_i and true label z_i, and on the annotator's ability theta_j](images/irt_graphical_model.svg)

$$
p_{ij} = \sigma\big(a_i (\theta_j - b_i)\big)
$$

The discrimination $a_i$ sets the slope of the curve, while the ability $\theta_j$ and the difficulty $b_i$ shift it.
GLAD instead uses $\sigma(\theta_j e^{\gamma_i})$, so both of its parameters only change the slope [@wullschleger2026learningcrowdsunsuperviseditem].
The standard form keeps the well-established IRT interpretations.

$$
y_{ij} \sim \clik{\mathrm{Bernoulli}\big(p_{ij} z_i + (1 - p_{ij})(1 - z_i)\big)}
$$

```python fold-imports
@config_enumerate
def model(annotator_matrix: torch.Tensor, label_matrix: torch.Tensor, mask: torch.Tensor, n_annotators: int):
    n_items, n_slots = label_matrix.shape
    difficulties = pyro.sample("b", STANDARD_NORMAL.expand([n_items]).to_event(1))
    discriminations = pyro.sample("a", dist.LogNormal(0.0, 1.0).expand([n_items]).to_event(1))
    abilities = pyro.sample("theta", STANDARD_NORMAL.expand([n_annotators]).to_event(1))

    with pyro.plate("items", n_items, dim=-2):
        latent_labels = pyro.sample("z", dist.Bernoulli(0.5))
        with pyro.plate("slots", n_slots, dim=-1):
            p_correct = torch.sigmoid(discriminations[:, None] * (abilities[annotator_matrix] - difficulties[:, None]))
            label_probs = p_correct * latent_labels + (1 - p_correct) * (1 - latent_labels)
            pyro.sample("y", dist.Bernoulli(probs=label_probs).mask(mask), obs=label_matrix)
```

### The Variational Distribution

```python fold-imports
def guide(annotator_matrix: torch.Tensor, label_matrix: torch.Tensor, mask: torch.Tensor, n_annotators: int):
    n_items = label_matrix.shape[0]
    difficulties_loc = pyro.param("b_loc", torch.zeros(n_items))
    difficulties_scale = pyro.param("b_scale", torch.full((n_items,), 1.0), constraint=constraints.positive)

    discriminations_loc = pyro.param("a_loc", torch.zeros(n_items))
    discriminations_scale = pyro.param("a_scale", torch.full((n_items,), 1.0), constraint=constraints.positive)

    abilities_loc = pyro.param("theta_loc", torch.ones(n_annotators))
    abilities_scale = pyro.param("theta_scale", torch.full((n_annotators,), 1.0), constraint=constraints.positive)

    pyro.sample("b", dist.Normal(difficulties_loc, difficulties_scale).to_event(1))
    pyro.sample("a", dist.LogNormal(discriminations_loc, discriminations_scale).to_event(1))
    pyro.sample("theta", dist.Normal(abilities_loc, abilities_scale).to_event(1))
```

### Summing Out the True Labels

```python fold-imports
def to_dense(items: np.ndarray, annotators: np.ndarray, labels: np.ndarray):
    order = np.argsort(items, kind="stable")
    sorted_items = items[order]
    counts = np.bincount(sorted_items)
    slots = np.arange(len(items)) - np.repeat(np.cumsum(counts) - counts, counts)
    shape = (len(counts), counts.max())

    label_matrix = torch.zeros(shape)
    annotator_matrix = torch.zeros(shape, dtype=torch.long)
    mask = torch.zeros(shape, dtype=torch.bool)
    label_matrix[sorted_items, slots] = torch.as_tensor(labels[order]).float()
    annotator_matrix[sorted_items, slots] = torch.as_tensor(annotators[order]).long()
    mask[sorted_items, slots] = True
    return annotator_matrix, label_matrix, mask
```

## Training with SVI

```python fold-imports
def fit(annotator_matrix, label_matrix, mask, n_annotators):
    svi = SVI(model, guide, Adam({"lr": 0.05}), TraceEnum_ELBO(max_plate_nesting=2))
    for step in range(1_000):
        loss = svi.step(annotator_matrix, label_matrix, mask, n_annotators)

        if step % 100 == 0:
            print(f"Loss in step {step}: {loss}")
```

## Inferring the True Labels

```python fold-imports
def posterior_label_probs(annotator_matrix, label_matrix, mask, n_annotators, num_samples: int = 100):
    elbo = TraceEnum_ELBO(max_plate_nesting=2)
    with torch.no_grad():
        probs = [elbo.compute_marginals(model, guide, annotator_matrix, label_matrix, mask, n_annotators)["z"].probs
                 for _ in range(num_samples)]
    return torch.stack(probs).mean(0).squeeze(-1).numpy()
```

## Does It Work?

```python fold-imports
def score(y_pred: np.ndarray, y_true: np.ndarray):
    return f1_score(y_true, y_pred, average="macro")


def evaluate(label_probs: np.ndarray, gt_items: np.ndarray, gt_labels: np.ndarray):
    y_pred = (label_probs[gt_items] > 0.5).astype(int)
    return score(y_pred, gt_labels)
```

### Baselines

```python fold-imports
def majority_vote(items: np.ndarray, labels: np.ndarray):
    return np.bincount(items, weights=labels) / np.bincount(items)


def chance(n_items: int, seed: int = 0):
    return np.random.default_rng(seed).random(n_items)
```

### Exporting the Parameters

```python fold-imports
def export(label_probs: np.ndarray):
    param_store = pyro.get_param_store()
    params = {
        "discriminations_loc": param_store["a_loc"],
        "discriminations_scale": param_store["a_scale"],
        "difficulties_loc": param_store["b_loc"],
        "difficulties_scale": param_store["b_scale"],
        "abilities_loc": param_store["theta_loc"],
        "abilities_scale": param_store["theta_scale"],
    }
    params = {name: value.detach().cpu().numpy() for name, value in params.items()}
    params["label_probs"] = label_probs
    np.savez(PARAMS_PATH, **params)
    return params
```

### Putting It Together

```python fold-imports
def main():
    pyro.set_rng_seed(0)
    items, annotators, labels, gt_items, gt_labels = load_relevance()
    print(f"{len(labels)} labels of {items.max() + 1} items by {annotators.max() + 1} annotators, "
          f"ground truth for {len(gt_items)} items")

    annotator_matrix, label_matrix, mask = to_dense(items, annotators, labels)
    n_annotators = annotators.max() + 1

    pyro.clear_param_store()
    fit(annotator_matrix, label_matrix, mask, n_annotators)

    params = export(posterior_label_probs(annotator_matrix, label_matrix, mask, n_annotators))
    print(f"F1 score: {evaluate(params['label_probs'], gt_items, gt_labels)}")
    print(f"Majority vote F1 score: {evaluate(majority_vote(items, labels), gt_items, gt_labels)}")
    print(f"Chance F1 score: {evaluate(chance(items.max() + 1), gt_items, gt_labels)}")
```

## Conclusion

### Complete Code

```python fold-imports collapsed
{% include "irt.py" %}
```

