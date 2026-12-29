---
title: Pyro Through the Example of a BNN
date: 2026-12-16
summary: Implementing the Bayesian neural network from the previous part in Pyro and training it with stochastic variational inference (SVI).
tags: pyro, bayesian neural networks, variational inference
draft: true
---

## The Example Problem

One of my supervisors told me his PhD supervisor would always tell him "Math is easy until you try to solve an example". The same holds for ML in my experience. 
In order to understand the fundamentals of Pyro, we will implement the example BNN from the last part in Pyro and test the implementation on the Pima Indians Diabetes Database [@smith1988adap] 
through OpenML [@vanschoren2014openml]. The dataset contains 768 patients with eight attributes each and a binary target that indicates whether or not the patient exhibited signs of
diabetes in the past or at measurement. It therefore represents a binary classification problem. To match the example BNN, we will only consider two attributes as input
for the classifier: Plasma glucose concentration at 2 hours in an oral glucose tolerance test and age (years). 


## The Network

Below follows the code for the Bayesian neural network (BNN) model from the previous part in Pyro.
We start with the imports and some constants. We have five neurons in the hidden layer, two inputs and one output. 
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
from pathlib import Path
from pyro.distributions import constraints
from sklearn.metrics import f1_score
from pyro.infer import Predictive

DIM = 5
PRIOR = dist.Normal(0.0, 1.0)
IN_DIM = 2
OUT_DIM = 1
PREDICTIVE_PATH = Path(__file__).with_name("bnn_predictive.npz")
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


### The Generative Model

When defining the generative model, Pyro comes into play for the first time.
The generative model defines our model of the data generation. It contains our assumptions about
how the data we observe comes to be, i.e. the stochastic process that predicts the target from the
features.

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

What initially might be confusing is the `pyro.sample` here. The `expand` function is necessary,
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
our current distribution (Bernoulli of the logits). This score is saved in the background and it corresponds to the log-likelihood term of the evidence lower bound (ELBO)
as previously introduced:
 

$$
\text{ELBO} = \underbrace{\mathbb{E}_{\boldsymbol{\Theta} \sim q}\big[\log p(\mathbf{y} \mid \mathbf{x}, \boldsymbol{\Theta})\big]}_{\text{reconstruction / data fit}} - \underbrace{D_\text{KL}\big(q(\boldsymbol{\Theta}) \parallel p(\boldsymbol{\Theta})\big)}_{\text{regularisation}}
$$

In contrast to the previous part, the likelihood is now $p(\mathbf{y} \mid \mathbf{x}, \boldsymbol{\Theta})$ instead of $p(\mathbf{x} \mid \boldsymbol{\Theta})$.
This is because our model is supervised: it does not model the features $\mathbf{x}$, it only predicts the targets $\mathbf{y}$ given the features.



### The Variational Distribution

The variational distribution defines how our approximate posterior $q$ is parameterised, i.e. what an optimiser can change to get closer to the true posterior during training.
With `pyro.param` we can tell Pyro which values of $q$ are parameters that can be changed and we also tell it how to initialise the parameters. 
```python fold-imports
def guide(x: torch.Tensor, y: torch.Tensor | None = None):
    weights_hidden_loc = pyro.param("w_h_loc", torch.randn(IN_DIM, DIM))
    weights_hidden_scale = pyro.param(
        "w_h_scale", torch.full((IN_DIM, DIM), 0.1),
        constraint=constraints.positive,
    )

    weights_out_loc = pyro.param("w_o_loc", torch.randn(DIM, OUT_DIM))
    weights_out_scale = pyro.param(
        "w_o_scale", torch.full((DIM, OUT_DIM), 0.1),
        constraint=constraints.positive,
    )

    bias_h_loc = pyro.param("b_h_loc", torch.full((DIM,), 0.0))
    bias_h_scale = pyro.param(
        "b_h_scale", torch.full((DIM,), 0.05),
        constraint=constraints.positive,
    )

    bias_o_loc = pyro.param("b_o_loc", torch.full((1,), 0.0))
    bias_o_scale = pyro.param(
        "b_o_scale", torch.full((1,), 0.05),
        constraint=constraints.positive,
    )

    pyro.sample(
        "w_h",
        dist.Normal(weights_hidden_loc, weights_hidden_scale).to_event(2),
    )
    pyro.sample(
        "w_o",
        dist.Normal(weights_out_loc, weights_out_scale).to_event(2),
    )
    pyro.sample("b_h", dist.Normal(bias_h_loc, bias_h_scale).to_event(1))
    pyro.sample("b_o", dist.Normal(bias_o_loc, bias_o_scale).to_event(1))
```
In contrast to a standard neural network, where each weight is a parameter, we instead have a distribution for each weight, thus `loc` parameters define the mean and `scale` parameters
define the standard deviation of the distributions of the weights and biases. The `to_event(.)` tells Pyro which dimensions are part of the event and which are batch dimensions. Since our
weights are a matrix, and biases are a vector, this is 2 dimensions for weights and 1 for biases. The figure below illustrates what happens when we sample from $q$. 


![Left: the learned q for the diabetes BNN, with glucose and age as inputs. Right: one sample from q, which is an ordinary network](images/bnn_q_sample_diabetes.svg)

Each sample from $q$ gives a slightly different network and therefore a slightly different prediction. The spread of these predictions is the uncertainty of our model.

## Training with SVI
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

This converts the features and labels into tensors, sets up SVI with the Adam optimiser for gradient descent and a `Trace_ELBO` loss. 

**One SVI-step in Pyro roughly translates to the following:**
1. Call the guide and sample an instance of the network using our current parameters (weight and bias distributions). The observed data is not used in the guide.
2. Call the model with the observed data and calculate the $-\text{ELBO}$ (to turn maximisation into minimisation), scoring the sampled network under the priors and data.
The sample calls in the model do not sample new weights and biases from the prior. Pyro replaces them with the guide's samples of the same name and only scores them under the prior.
3. Calculate the gradient with respect to our parameters using the $-\text{ELBO}$.
4. Step on the parameters using a learning rate and the gradients.

In step 2, Pyro estimates the ELBO from above with a single sample $\boldsymbol{\Theta} \sim q$:

$$
\text{ELBO} \approx \underbrace{\log p(\mathbf{y} \mid \mathbf{x}, \boldsymbol{\Theta})}_{\text{reconstruction / data fit}} + \underbrace{\log p(\boldsymbol{\Theta}) - \log q(\boldsymbol{\Theta})}_{\text{negative regularisation}}
$$

The first term is the log-likelihood of the targets $\mathbf{y}$ given the features $\mathbf{x}$ (both observed) and our single sample from $q$, which estimates the expected log-likelihood. We can simply plug in the values we sampled from $q$
to get an instance of the neural network, forward pass it and sum the log of the probability it gives the true target over all data points. This is our estimate of the data fit. For the second term we can evaluate the prior log-densities at
our sample and we can also evaluate the log-density of our sample under $q$ with its current parameters. The difference $\log p(\boldsymbol{\Theta}) - \log q(\boldsymbol{\Theta})$ gives us an estimate of the regularisation term.

## Does It Learn?
First we define our main function. Initially we set a seed for reproducibility, fetch the data from OpenML and split it into a 70% train and 30% test split before $z$-normalisation. We convert the binary target into an integer where 1 indicates a positive diagnosis and 0 a negative.
To test if our model actually trains, we first run the same model with random parameters through the evaluation and calculate the F1 and its 95% interval. Later we fit the model and run the evaluation again.
```python fold-imports
def main():
    pyro.set_rng_seed(0)
    x, y = fetch_openml("diabetes", version=1, return_X_y=True, as_frame=False)

    data: list[np.ndarray]
    data = train_test_split(x, y, random_state=0, test_size=0.3)
    x_train, x_test, y_train, y_test = data
    x_train, x_test = x_train[:, [1, 7]], x_test[:, [1, 7]]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    y_train = (y_train == "tested_positive").astype(int)
    y_test = (y_test == "tested_positive").astype(int)

    pyro.clear_param_store()
    # initializes the variational parameters in the param store
    guide(torch.as_tensor(x_train_scaled).float())

    f1, ci, scores_before, p_before = evaluate(x_test_scaled, y_test)
    print(f"F1 score before: {f1}\n95% interval: [{ci[0]}, {ci[1]}]")

    fit(x_train_scaled, y_train)

    f1, ci, scores_after, p_after = evaluate(x_test_scaled, y_test)
    print(f"F1 score after: {f1}\n95% interval: [{ci[0]}, {ci[1]}]")

    p_superior = (scores_after[:, None] > scores_before[None, :]).mean()
    print(f"P(after > before): {p_superior}")

    np.savez(PREDICTIVE_PATH, p_before=p_before, p_after=p_after, y_test=y_test)
```


The evaluation function takes the test data, converts it into tensors and takes 500 samples from $q$ to estimate the performance of our model. We can get a 95% interval for the F1 score by simply looking up the 2.5th and 97.5th percentiles of the scores of the 500 samples. For the point estimate we average the predicted probabilities of the 500 samples and score this mean prediction. The function also returns the score of each sample and the samples themselves, which we use below.

```python fold-imports
def evaluate(x_test, y_test):
    x_test_tensor = torch.as_tensor(x_test).float()
    y_test_tensor = torch.as_tensor(y_test).float().detach().numpy()

    predictive = Predictive(model, guide=guide, num_samples=500)(
        x_test_tensor, None
    )


    y_pred_scores = np.array([
        score(y_pred_p, y_test_tensor) for y_pred_p in predictive["p"]
    ])

    ci_lower = np.percentile(y_pred_scores, 2.5)
    ci_upper = np.percentile(y_pred_scores, 97.5)

    mean_score = score(predictive["p"].mean(dim=0), y_test_tensor)
    return (
        mean_score,
        (ci_lower, ci_upper),
        y_pred_scores,
        predictive["p"].numpy(),
    )
```

### Scoring the Samples

For scoring, we simply use the sklearn F1 score implementation with a macro average. This means we average over classes, not samples, such that
predicting the presence or absence of diabetes has equal weight, although one might be more common than the other.

```python fold-imports
def score(y_pred_p: torch.Tensor, y_test_tensor):
    y_pred = y_pred_p > 0.5
    return f1_score(y_test_tensor, y_pred.detach().numpy(), average='macro')
```

Running the complete example should look something like this:

```
F1 score before: 0.45794361635324055
95% interval: [0.40310077519379844, 0.6540397352937872]
Loss in step 0: 371.58817249536514
Loss in step 1000: 309.52813082933426
Loss in step 2000: 303.9488263130188
Loss in step 3000: 288.8465698957443
Loss in step 4000: 289.50128918886185
Loss in step 5000: 290.956376850605
Loss in step 6000: 286.553258895874
Loss in step 7000: 295.89102125167847
Loss in step 8000: 295.5764134526253
Loss in step 9000: 291.2791359424591
F1 score after: 0.6866111526946108
95% interval: [0.6417559575201259, 0.6996432633583067]
P(after > before): 0.98318
```

As we can guess from the numbers, the model learns something, but the performance is not great, which is to be expected 
when only using two features. The 95% intervals of the untrained and the trained model overlap, so the intervals alone do not tell us 
how clearly training improved the model. However, we can answer this question directly with the samples: 
if we draw one network from $q$ before training and one after training, how often does the trained network score higher? 
For this, the main function compares every pair of the 500 samples before and the 500 samples after training:

```python
p_superior = (scores_after[:, None] > scores_before[None, :]).mean()
```

The `None` adds an axis to the array, so (500,) becomes (500, 1) for the scores after training and (1, 500) for the scores before training.
Comparing them, NumPy broadcasts both to (500, 500) giving $500 \times 500$ comparisons. This results in $P(\text{F1}_\text{after} > \text{F1}_\text{before}) \approx 0.98$. In 98% of the before and after network pairs, 
the trained network is better. A value of 0.5 would mean that training made no difference, and a value of 1 that every trained network beats every untrained network.

### Comparing Posterior Samples
An intuitive way to see this is by plotting the macro F1 scores of the networks sampled from $q$ before and after training.
In the plot we can clearly see that the distributions are different.

![Macro F1 of the 500 samples from q before and after training. The dashed lines show the 95% intervals.](images/bnn_f1_before_after.svg)


To get an understanding of what decision boundaries our model learns, we can plot them (left), since our features are only two-dimensional. Thin lines indicate the decision boundaries of networks sampled from $q$. The
thick line indicates the decision boundary of the mean prediction. This way we can visually see the uncertainty of the boundary. Looking at the plot on the right, we can see that uncertainty increases in some regions with little data, but not in all. The model can be confident where it has no data.

![Left: mean of p over the glucose and age grid, with the decision boundary of the mean (thick) and of 40 samples from q (thin). Right: standard deviation of p over the samples from q.](images/bnn_uncertainty_grid.svg)


## Conclusion
We looked at Pyro fundamentals using the example of a BNN on the Diabetes dataset and saw that the Bayesian version of a neural network allows us to easily express the uncertainty of our model by sampling from the approximate posterior $q$.
However, doing so requires more forward passes than point estimates which can become expensive. Additionally, we need more parameters to express an approximate posterior than a point estimate NN, since we need a mean and standard deviation for each weight and bias.


### Complete Code
```python fold-imports collapsed
{% include "bnn.py" %}
```
