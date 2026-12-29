---
title: Unsupervised Item Response Models with Pyro 
date: 2026-12-16
summary: This post describes the basic implementation process of unsupervised item response theory (IRT) models for label inference.
tags: pyro, item response theory, unsupervised learning
draft: true
---

In this post, we will have a closer look at a practical problem in ML: inferring ground truths for dataset samples given multiple \cann{annotator} labels. Commonly
we use majority vote for this, but there are cases where this has drawbacks.

## Test Theory versus Annotation
When collecting categorical annotations on a crowdsourcing platform, one might want to infer the true label, since a majority vote can be noisy.
A common approach to this is the GLAD model [@NIPS2009_f899139d], which its authors relate to item response theory (IRT).
IRT models are fit to test responses and estimate quantities such as the \cdiff{difficulty} of each question, how well each question \cdisc{discriminates} between strong and weak test-takers, and the \cabil{ability} of each test-taker. However, GLAD is not a standard IRT model.

When I first heard about IRT and GLAD, I thought to myself that annotation seems to be the unsupervised counterpart to test taking: the \cann{annotators} take the test, but nobody knows the correct answers. To my surprise, I found relatively little literature 
on the topic of applying approaches from IRT to annotations, prompting me to try out unsupervised IRT models myself.
This post contains a simplified version of IRT models for label inference. A more complete overview of this topic can be found in our preprint [@wullschleger2026learningcrowdsunsuperviseditem], 
which also discusses the multi-class setting and similar models to the one shown here with some bells and whistles. 

{% paper "wullschleger2026learningcrowdsunsuperviseditem" %}


## The Data

We use the Toloka Aggregation Relevance 2 dataset [@toloka2016relevance2], which contains binary relevance labels for query-document pairs collected on the Toloka crowdsourcing platform in 2016, and load it through Crowd-Kit [@ustalov2024crowdkit].


The annotations might look something like this:

$$
\begin{array}{c|cccccc}
l_{\citem{i}\cann{j}} & \cann{j}=1 & \cann{j}=2 & \cann{j}=3 & \cann{j}=4 & \cann{j}=5 & \cann{j}=6 \\
\hline
\citem{i}=1 & 1 & 1 & \cdot & 0 & 1 & \cdot \\
\citem{i}=2 & 0 & \cdot & 0 & 0 & \cdot & 1 \\
\citem{i}=3 & \cdot & 1 & 1 & \cdot & 0 & 1 \\
\citem{i}=4 & 1 & 0 & \cdot & 1 & \cdot & 0 \\
\citem{i}=5 & \cdot & 0 & 0 & \cdot & 0 & 0
\end{array}
$$

Here, $l_{\citem{i}\cann{j}}$ denotes the label given to \citem{item} $\citem{i}$ by \cann{annotator} $\cann{j}$. We want to build a model that infers which is the true label (latent), given these annotations.
Why? Because the majority vote might fail in cases where we have spammers or \cann{annotators} that misunderstood the task. Below is the code for loading the dataset. 
When loaded, the `relevance-2` dataset contains triples of worker ID, task ID and binary label. `pd.factorize` makes it so we get an index per unique ID for tasks 
and \cann{annotators} (workers). Since the ground truths still have the string task IDs, we need to also use the factorized enumeration. Since `tasks` holds the ordered 
original task IDs, we can build a `pd.Index` and look up the position of the task IDs in the true label data in `tasks` with `get_indexer`. 


```python fold-imports irt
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

```python fold-imports irt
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
```

Because of how Pyro averages over the unknown true labels, which we explain later, we need the annotations in rectangular tensors. The code below handles this.
In case we have fewer annotations for a particular item than our matrix allows, we pad with 0 and mask padded values in calculations of e.g., likelihoods.

```python fold-imports irt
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
```

The label matrix lists the annotator votes for an item, while the annotator matrix identifies the annotators.
For example, if item 0 was labeled by annotators 7, 2 and 9, and item 1 only by annotator 4, the matrices are shown below.
The last two entries of the second row are padded.

$$
\text{labels} = \begin{bmatrix} 1 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}
\quad
\text{annotators} = \begin{bmatrix} 7 & 2 & 9 \\ 4 & 0 & 0 \end{bmatrix}
\quad
\text{mask} = \begin{bmatrix} 1 & 1 & 1 \\ 1 & 0 & 0 \end{bmatrix}
$$


## The Model

Standard logistic IRT models produce logits in a particular way using \citem{item} and test-taker traits, such that the traits have a desired interpretation.
For example, $\cabil{\theta}_{\cann{j}}$ denotes the \cabil{ability} of a test-taker $\cann{j}$, and $\cdiff{\beta}_{\citem{i}}$ the \cdiff{difficulty} of a test question $\citem{i}$. When subtracting the \cdiff{difficulty} of $\citem{i}$ from the \cabil{ability} of $\cann{j}$, 
we can see that the logit becomes negative when the \cdiff{difficulty} is larger than the \cabil{ability}, meaning the chance of $\cann{j}$ answering the question correctly is below 50%. In this post, we consider a
2-parameter logistic model (short 2PL, Eq. 1), which additionally features a \cdisc{discrimination} $\cdisc{a}_{\citem{i}}$ for an \citem{item} that decides the slope of the logistic curve. For low-\cdisc{discrimination} \citem{items}, chances that
\cann{annotators} with vastly different \cabil{abilities} solve them correctly or incorrectly will change less with \cabil{ability}, perhaps because there is some ambiguity in the test question (\citem{item}).

$$
\tag{1}
p_{\citem{i}\cann{j}} = \sigma\big(\cdisc{a}_{\citem{i}} (\cabil{\theta}_{\cann{j}} - \cdiff{\beta}_{\citem{i}})\big)
$$

Here, $p_{\citem{i}\cann{j}}$ is the probability that \cann{annotator} $\cann{j}$ gives \citem{item} $\citem{i}$ its true label, so $p_{\citem{i}\cann{j}} = P(l_{\citem{i}\cann{j}} = z_{\citem{i}})$, where $l_{\citem{i}\cann{j}}$ is the given label and $z_{\citem{i}}$ the unknown true label.
The logistic function $\sigma(x) = \frac{1}{1 + e^{-x}}$ maps the logit to a probability between 0 and 1.

The \cdisc{discrimination} $\cdisc{a}_{\citem{i}}$ sets the slope of the curve, while the \cabil{ability} $\cabil{\theta}_{\cann{j}}$ and the \cdiff{difficulty} $\cdiff{\beta}_{\citem{i}}$ shift it.
GLAD instead uses $\sigma(\cabil{\theta}_{\cann{j}} e^{\gamma_{\citem{i}}})$, so both of its parameters only change the slope.
The standard form keeps the well-established IRT interpretations.

![Probability of a correct answer as a function of annotator ability. (a) The difficulty beta_i shifts the curve horizontally. (b) The discrimination a_i changes its slope around the difficulty.](images/irt_traits.svg)

The graphical model is shown below. The label is a Bernoulli draw whose parameter is $p_{\citem{i}\cann{j}}$ if the true label is 1, and $1 - p_{\citem{i}\cann{j}}$ if it is 0.

$$
l_{\citem{i}\cann{j}} \sim \clik{\mathrm{Bernoulli}\big(p_{\citem{i}\cann{j}} z_{\citem{i}} + (1 - p_{\citem{i}\cann{j}})(1 - z_{\citem{i}})\big)}
$$

![Graphical model of the unsupervised 2PL IRT model: the label l_ij of annotator j for item i depends on the item's discrimination a_i, difficulty beta_i and true label z_i, and on the annotator's ability theta_j](images/irt_graphical_model.svg)


We can define this model in Pyro as follows:

```python fold-imports irt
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
```

Note that we expand the prior for difficulties and discriminations to the number of items, since each item has a separate value. 
The same goes for abilities and the number of annotators. 

The `pyro.plate` is easiest to understand when looking at the graphical model from earlier.
Plates are the boxes in the figure: they tell Pyro that the draws inside are conditionally independent, so it can process them as a batch.
The `items` plate draws one true label $z_{\citem{i}}$ per \citem{item}. The `slots` plate replaces the \cann{annotator} plate and runs over the labels an \citem{item} received,
which are independent given $p_{\citem{i}\cann{j}}$ and $z_{\citem{i}}$.

### The Variational Distribution

In this example we define all traits as independent normal distributions (except discrimination), where $\mu$ and $\sigma$ are learned Pyro parameters.
Since discrimination cannot be negative (this would flip the meaning of abilities and Betas), we use a Log-normal distribution instead.

```python fold-imports irt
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
```

The model is not identifiable: replacing $(\cabil{\theta}, \cdiff{\beta}, z)$ with $(-\cabil{\theta}, -\cdiff{\beta}, 1 - z)$ results in an equivalent model. However, if we assume that the majority vote is mostly right, we can initialize $\cabil{\theta}$ with each annotator's accuracy against the majority vote, rescaled to $[-1, 1]$. This makes a flipped solution unlikely [@wullschleger2026learningcrowdsunsuperviseditem].


## Training with SVI

Training with SVI is similar to the BNN example, except that our observed data is the annotator and label matrices. 
In principle we could sample $z_i$ by adding it to the guide, however, since there are only 2 possible values (0 and 1), 
we get more accurate gradients if we average the likelihoods over all 2 possibilities, weighted by their prior probability. This is what `TraceEnum_ELBO` does.
To decide what to average over, we use the `@config_enumerate` decorator on the model. 
This will average likelihoods over possible $z_i$, since it's the only enumerable value (Bernoulli) that is not observed.
In order for Pyro to do this automatically, the labels of each item need their own dimension, so that it can combine them per item before averaging. This is why we defined matrices for the data with `to_dense` before.

```python fold-imports irt
def fit(annotator_matrix, label_matrix, mask, n_annotators):
    svi = SVI(
        model, guide, Adam({"lr": 0.05}), TraceEnum_ELBO(max_plate_nesting=2)
    )
    for step in range(1_000):
        loss = svi.step(annotator_matrix, label_matrix, mask, n_annotators)

        if step % 100 == 0:
            print(f"Loss in step {step}: {loss}")
```

## Inferring the True Labels
Since we enumerated $z_i$, we have no guide for it. To calculate the posterior for the labels, we do the following:
1. Draw a sample from the posterior (guide) of the traits ($a_i$, $\beta_i$, $\theta_j$).
2. Run it through the model for both $z_i = 0$ and $z_i = 1$.
3. Compute likelihoods of all annotator labels of an item for both values of $z_i$.
4. Take the product with the prior and normalize by the total so that both values sum to 1.
5. Repeat this for multiple samples and take the mean.

```python fold-imports irt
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
```

## Does It Work?

Like in the BNN example, we calculate F1 score using sklearn, but this time we calculate the score of our estimate of the label against the true known label that we did not use in the model fit. In practice we do not know the true label of course.

The evaluation just entails thresholding our estimate of the true label and calling the score function.


```python fold-imports irt
def score(y_pred: np.ndarray, y_true: np.ndarray):
    return f1_score(y_true, y_pred, average="macro")


def evaluate(
    label_probs: np.ndarray, gt_items: np.ndarray, gt_labels: np.ndarray
):
    y_pred = (label_probs[gt_items] > 0.5).astype(int)
    return score(y_pred, gt_labels)
```

### Baselines

As a comparison we want to see if our model is more accurate than the majority vote or a random baseline.

```python fold-imports irt
def majority_vote(items: np.ndarray, labels: np.ndarray):
    return np.bincount(items, weights=labels) / np.bincount(items)


def chance(n_items: int, seed: int = 0):
    return np.random.default_rng(seed).random(n_items)
```

### Exporting the Parameters

We might also want to investigate the traits that our model came up with. We can export them from the Pyro parameter store as follows.

```python fold-imports irt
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
```

### Putting It Together

Running the whole script entails:

1. Loading the data with `load_relevance`.
2. Generating the matrices with `to_dense`.
3. Fitting the model with SVI.
4. Calculating the $z_{\citem{i}}$ probs, $P(z_{\citem{i}} = 1 \mid l)$.
5. Exporting the parameters $\cdisc{a}_{\citem{i}}$, $\cdiff{\beta}_{\citem{i}}$ and $\cabil{\theta}_{\cann{j}}$.
6. Evaluating against the known ground truth.

```python fold-imports irt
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
```

### The Learned Traits

A violin plot of the latent trait is shown below. It reveals that most annotators have an ability above zero, which means they are expected to answer 
an annotation task with average difficulty (0) correctly more than 50% of the time.

![Distribution of the posterior means over items (difficulty beta_i, discrimination a_i) and annotators (ability theta_j). The bars show the interquartile range and the white dots the median.](images/irt_trait_violins.svg)

### Calibration

We can also check if our probabilities are better calibrated than e.g., soft majority vote (mean of annotator labels). Which indeed is the case as the calibration plot below shows.

![Calibration of the probability of label 1 on the items with ground truth, for the IRT model, the soft majority vote (share of votes for 1) and the hard majority vote. Error bars are 95% Wilson intervals, ECE is the expected calibration error.](images/irt_calibration.svg)

### Comparing against Majority Vote

The figure below shows 2k bootstrapped F1 scores by sampling from the items with replacement. We can clearly see that the IRT model outperforms majority vote on this dataset as indicated (for example) by the small overlap of the two distributions and distance between the 95% CIs.

![Macro F1 of the IRT model and the majority vote on 2,000 bootstrap resamples of the items with ground truth. The thick lines show the F1 on all items, the dashed lines the 95% intervals.](images/irt_f1_bootstrap.svg)

## Conclusion

In this post, we implemented another example of a Bayesian model using SVI in which we performed label-inference and enumerated over a Bernoulli variable.
We have shown that on this dataset, we can achieve better estimates of the ground truth from annotations than a simple majority vote by
using an unsupervised variant of an IRT model.

Note that the implementation in our preprint differs from the one shown here. The true label $z_{\citem{i}}$ is still discrete, but instead of enumerating it during SVI, we alternate between two steps:
we compute a soft estimate $\hat{z}_{\citem{i}}$, the posterior probability of each class given the current traits, and then take an SVI step on the traits given $\hat{z}_{\citem{i}}$.
We do not infer $\hat{z}_{\citem{i}}$ with SVI as well, because it would then need its own prior, which turned out to have a large influence on the calibration of the inferred labels. For details, consult the preprint.

### Complete Code

```python fold-imports irt collapsed
{% include "irt.py" %}
```

