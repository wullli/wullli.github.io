---
title: Pyro Fundamentals
date: 2026-10-13
summary: Implementing the Bayesian neural network from the previous part in Pyro and training it with stochastic variational inference (SVI).
tags: pyro, bayesian neural networks, variational inference
draft: true
---

## Overview

In this part of the series, we will implement the example BNN from the last part in pyro and test the implementation on the Pima Indians Diabetes Database dataset 
through openml. The dataset contains 768 instances of 9 attributes for a patient, with the target being a binary indicator whether or not the patient exhibited signs of
diabetes when the measurements were taken. It therefore represents a binary classification problem. To match the example BNN, we will only consider 2 attributes as input
for the classifier: Plasma glucose concentration a 2 hours in an oral glucose tolerance test and 2-Hour serum insulin (mu U/ml). 


## Building the BNN 

Below follows the code for the Bayesian neural network (BNN) model from the previous part in Pyro.

We start with the imports and some constants. We have 5 neurons in the hidden layer, two inputs and one output. 
Furthermore, we set the prior for the BNN parameters to a standard normal.

```python fold-imports
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
from pyro.distributions import constraints
from sklearn.metrics import f1_score
from pyro.infer import Predictive

DIM = 5
PRIOR = dist.Normal(0.0, 1.0)
IN_DIM = 2
OUT_DIM = 1
```



Next, we define what happens during a forward pass of the network:


```python fold-imports
def forward(x: torch.Tensor, 
            weights_hidden: torch.Tensor, 
            weights_out: torch.Tensor, 
            bias_h: torch.Tensor,
            bias_o: torch.Tensor):
    h = torch.matmul(x, weights_hidden) + bias_h
    h = torch.relu(h)
    y = torch.matmul(h, weights_out) + bias_o
    return y
```


Then we define the generative model. This is where Pyro comes into play for the first time.

```python fold-imports
def model(x: torch.Tensor, y: torch.Tensor | None = None):
    weights_hidden = pyro.sample("w_h", PRIOR.expand([IN_DIM, DIM]).to_event(2))
    weights_out = pyro.sample("w_o", PRIOR.expand([DIM, OUT_DIM]).to_event(2))
    bias_h = pyro.sample("b_h", PRIOR.expand([DIM]).to_event(1))
    bias_o = pyro.sample("b_o", PRIOR.expand([1]).to_event(1))

    logits = forward(x, weights_hidden, weights_out, bias_h, bias_o).flatten()
    with pyro.plate("data", x.shape[0]):
        pyro.deterministic("p", torch.sigmoid(logits))
        return pyro.sample("y", dist.Bernoulli(logits=logits), obs=y)
```

What initially might be confusing is the `pyro.sample` here. The `expand` function here is necessary,
since the prior is univariate and would return just one dimension when sampling. However, 
we want our weights to be a matrix, where each element is drawn independently from this prior.
The `expand` just allows us to add batch dimensions for the sampling. The `to_event(2)` denotes that we
will treat the sampled weight matrix as a single random variable subsequently (joint), with the 
argument indicating how many of the dimensions should be considered event instead of batch dimensions.

Subsequently, the logits are calculated using the sampled parameters and an output is sampled using
a Bernoulli distribution with the logits as its parameter. If an observation is given, the outputs 
are not actually sampled and the `pyro.sample("y", dist.Bernoulli(logits=logits), obs=y)`
will simply return the observation `y`. However, in that case, the statement will have the effect of marking this node
in the underlying Bayesian network Pyro generates as observed and calculating how likely the observation is given
our current distribution (Bernoulli of the logits). This score is saved in the background and it corresponds to the likelihood of the evidence lower bound (ELBO)
as previously introduced ($$$$).
 

$$
\text{ELBO} = \underbrace{\mathbb{E}_{\boldsymbol{\Theta} \sim q}\big[\log p(\mathbf{x} \mid \boldsymbol{\Theta})\big]}_{\text{reconstruction / data fit}} - \underbrace{D_\text{KL}\big(q(\boldsymbol{\Theta}) \parallel p(\boldsymbol{\Theta})\big)}_{\text{regularization}}
$$



```python fold-imports
def guide(x: torch.Tensor, y: torch.Tensor | None = None):
    weights_hidden_loc = pyro.param("w_h_loc", torch.randn(IN_DIM, DIM))
    weights_hidden_scale = pyro.param("w_h_scale", torch.full((IN_DIM, DIM), 0.1), constraint=constraints.positive)

    weights_out_loc = pyro.param("w_o_loc", torch.randn(DIM, OUT_DIM))
    weights_out_scale = pyro.param("w_o_scale", torch.full((DIM, OUT_DIM), 0.1), constraint=constraints.positive)

    bias_h_loc = pyro.param("b_h_loc", torch.full((DIM,), 0.0))
    bias_h_scale = pyro.param("b_h_scale", torch.full((DIM,), 0.05), constraint=constraints.positive)

    bias_o_loc = pyro.param("b_o_loc", torch.full((1,), 0.0))
    bias_o_scale = pyro.param("b_o_scale", torch.full((1,), 0.05), constraint=constraints.positive)

    pyro.sample("w_h", dist.Normal(weights_hidden_loc, weights_hidden_scale).to_event(2))
    pyro.sample("w_o", dist.Normal(weights_out_loc, weights_out_scale).to_event(2))
    pyro.sample("b_h", dist.Normal(bias_h_loc, bias_h_scale).to_event(1))
    pyro.sample("b_o", dist.Normal(bias_o_loc, bias_o_scale).to_event(1))
```


![Left: the learned q for the diabetes BNN, with glucose and pedigree as inputs. Right: one sample from q, which is an ordinary network](images/bnn_q_sample_diabetes.svg)

Each sample from $q$ gives a slightly different network and therefore a slightly different prediction. The spread of these predictions is the uncertainty of our model.

## Fitting the Model
Defining how to fit the model is quite simple in Pyro:

```python fold-imports
def fit(x_train, y_train):
    x_train_tensor = torch.as_tensor(x_train).float()

    y_train_tensor = torch.as_tensor(y_train).float()

    svi = SVI(model, guide, Adam({"lr": 0.001}), Trace_ELBO())
    for step in range(10_000):
        loss = svi.step(x_train_tensor, y_train_tensor)

        if step % 1000 == 0:
            print(f"Loss in step {step}: {loss}")
```

This converts the features and labels into tensors, creates an SVI optimizer that uses Adam for gradient descent and a `Trace_ELBO` loss. The *trace* here refers to the fact that Pyro needs to track what actual instances were sampled for random Variables and what parameter values were used to calculate the ELBO. In the background the fit and producing a *Trace* graph object for each execution of the model, containing the traced properties. Using the trace, the likelihood in the elbo can be calculated using ... .

## Evaluation
First we define our main function. Initially we set a seed for reproducibility, fetch the data from openml and split it into a 70% train and 30% test split before $z$-normalisation. We convert the binary target into an integer where 1 indicates a positive diagnosis and 0 a negative.
To test if our model actually trains, we first run the same model with random parameters through the evaluation and calculate the F1 and CI. Later we fit the model and run the evaluation again.
```python fold-imports
def main():
    pyro.set_rng_seed(0)
    x, y = fetch_openml("diabetes", version=1, return_X_y=True, as_frame=False)

    data: list[np.ndarray]
    data = train_test_split(x, y, random_state=0, test_size=0.3)
    x_train, x_test, y_train, y_test = data
    x_train, x_test = x_train[:, [1, 4]], x_test[:, [1, 4]]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    y_train = (y_train == "tested_positive").astype(int)
    y_test = (y_test == "tested_positive").astype(int)

    pyro.clear_param_store()
    guide(torch.as_tensor(x_train_scaled).float())  # creates w_h_loc, w_h_scale, w_o_

    f1, ci = evaluate(x_test_scaled, y_test)
    print(f"F1 score before: {f1}, CI: [{ci[0]}, {ci[1]}]")

    fit(x_train_scaled, y_train)

    f1, ci = evaluate(x_test_scaled, y_test)
    print(f"F1 score after: {f1}, CI: [{ci[0]}, {ci[1]}]")

```


The evaluation function takes the test data, converts it into tensors and takes 500 samples from the posterior distribution to estimate the performance of our model. We can get the confidence intervals for our predictions by simply looking up the percentiles on the 500 samples. For the point estimate we use the mean over the 500 samples.


### 

```python fold-imports
def evaluate(x_test, y_test):
    x_test_tensor = torch.as_tensor(x_test).float()
    y_test_tensor = torch.as_tensor(y_test).float().detach().numpy()

    predictive = Predictive(model, guide=guide, num_samples=500)(x_test_tensor, None)


    y_pred_scores = np.array([score(y_pred_p, y_test_tensor) for y_pred_p in predictive["p"]])

    ci_lower = np.percentile(y_pred_scores, 2.5)
    ci_upper = np.percentile(y_pred_scores, 97.5)

    mean_score = score(predictive["p"].mean(dim=0), y_test_tensor)
    return mean_score, (ci_lower, ci_upper) 
```

```python fold-imports
def score(y_pred_p: torch.Tensor, y_test_tensor):
    y_pred = y_pred_p > 0.5
    return f1_score(y_test_tensor, y_pred.detach().numpy(), average='macro')
```

```
F1 score before: 0.4713631865413162, CI: [0.40463917525773196, 0.6500277140928833]
Loss in step 0: 383.72550159692764
Loss in step 1000: 326.34576147794724
Loss in step 2000: 318.8103500008583
Loss in step 3000: 307.4944089651108
Loss in step 4000: 309.21527421474457
Loss in step 5000: 307.93951135873795
Loss in step 6000: 304.6851567029953
Loss in step 7000: 310.8294025659561
Loss in step 8000: 308.0360019207001
Loss in step 9000: 307.19950807094574
F1 score after: 0.6944444444444444, CI: [0.6124978767401499, 0.6944444444444444]
```

## Complete Code
```python fold-imports
{% include "bnn.py" %}
```
