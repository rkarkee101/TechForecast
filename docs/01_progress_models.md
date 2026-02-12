# Progress models

This toolkit forecasts technology competition by combining:

1. **Progress models** for a small set of measurable technical/economic metrics
2. A **techno-economic mapping (TEA)** that turns metrics into an effective segment cost
3. An **adoption model** that maps relative cost to market share

This doc describes step (1).

## 1.1 Data model for metrics

Each technology (incumbent and newtech) provides a long-format table of observed metrics:

- `year`: time coordinate
- `metric`: metric name (string)
- `value`: observed value
- `cum_output` (optional but recommended): cumulative production / deployed capacity / shipments

The toolkit does **not** assume that every metric is driven by cumulative output. Some are better modeled as time trends (e.g., efficiency improvements) or saturating curves (logistics).

### Guardrails: spec-level bounds on metric values

This toolkit is designed to be used with **Monte Carlo sampling** (Bayesian coefficient
uncertainty) and **multi-year extrapolation**. Both are realistic, and both can push
simple trend models into regions where they are no longer physically meaningful.

To prevent that, every `MetricModelSpec` can optionally include:

- `value_min`: hard lower bound applied during simulation
- `value_max`: hard upper bound applied during simulation

These bounds are **not used in fitting** (they do not "force" the regression). They are
applied after prediction, before TEA, as a safety rail. For example:

- annual PV degradation cannot become negative
- electrolyzer kWh/kg cannot go below a practical thermodynamic floor
- cycle life cannot become infinite

If you provide physically grounded bounds, the toolkit will behave better under
parameter sampling and long horizons.

## 1.2 Model classes implemented

Every metric is assigned a model class via `MetricModelSpec.model_type`.

### (A) Constant model

Use when a parameter is essentially fixed over the horizon (or when you choose not to forecast it).

- Model: y(t) = c
- Fit: sample mean (and sample standard deviation for uncertainty)

### (B) Linear trend

Use when the metric is expected to change approximately linearly over the observation window.

- Model: y(t) = a + b t + eps
- eps is treated as Gaussian noise

Many physical and economic quantities are positive and improve multiplicatively; for those, use the same model in log space (below).

### (C) Log-linear (exponential) trend

Use for positive metrics that improve roughly exponentially with time.

- Model in log space: log(y(t)) = a + b t + eps
- Prediction: y(t) = exp(a + b t)

This model is used, for example, for:

- Error rates that drop by a roughly constant factor per year
- Throughput that grows by a roughly constant factor per year

### (D) Logistic (saturating) trend

Use for quantities with hard physical or practical ceilings, such as efficiencies.

- Model: y(t) = p_min + (p_max - p_min) / (1 + exp(-k (t - t0)))

Parameters:

- p_min: lower asymptote
- p_max: upper asymptote
- k: growth rate
- t0: midpoint year

In practice, logistic fitting is sensitive to limited data. The toolkit uses constrained nonlinear least squares with user-supplied bounds and an initial guess. If there are too few points, the toolkit automatically falls back to a linear model.

### (E) Wright learning curve (single-factor)

Use for costs (or other positive quantities) that primarily improve with cumulative output.

- Model: log(y) = a + b log(Q)

Where:

- y is the metric (often a cost)
- Q is cumulative output

If y is a cost, b is typically negative.

A convenient interpretation is the **learning rate**, defined as the fractional reduction in y when Q doubles:

- progress ratio PR = 2^b
- learning rate LR = 1 - PR = 1 - 2^b

Example: b = -0.32 implies PR ≈ 0.80, LR ≈ 20% (a 20% cost drop per doubling).

### (F) Two-factor learning (time + cumulative output)

Many technologies show both:

- learning-by-doing (cumulative output)
- residual improvements with time (R&D, process improvements, supply-chain maturation not strictly tied to Q)

The toolkit implements a two-factor model:

- log(y) = a + b log(Q) + c (t - t0)

Where:

- b captures learning-by-doing
- c captures time-driven improvement holding Q fixed
- t0 is a centering constant (mean training year) used only for numerical stability

This is the default for most cost metrics in the included examples (PV module price, battery pack cost, electrolyzer CAPEX, etc.).

## 1.3 Bayesian fitting (regression models)

For linearizable models (linear, log-linear, learning curve, two-factor learning), the toolkit uses Bayesian linear regression.

### Likelihood

Let:

- y be the dependent vector (either y itself, or log(y) depending on model)
- X be the design matrix (e.g., [1, t], [1, log(Q)], or [1, log(Q), t - t0])

Assume:

- y | theta ~ Normal(X theta, sigma^2 I)

### Prior

The coefficient vector theta has a Gaussian prior:

- theta ~ Normal(mu0, Sigma0)

If no prior is provided, the fit reduces to OLS-like behavior (with uncertainty from sigma).

### Posterior

The posterior is Gaussian:

- Sigma_post = (Sigma0^{-1} + X^T X / sigma^2)^{-1}
- mu_post = Sigma_post (Sigma0^{-1} mu0 + X^T y / sigma^2)

The toolkit estimates sigma from residuals. For small datasets (or when n is close to the number of parameters), sigma estimation can be ill-conditioned; the implementation includes safeguards to avoid unrealistically small sigma.

### Forecast-time sampling

In `run`, we treat coefficient uncertainty explicitly by sampling:

- theta_s ~ Normal(mu_post, Sigma_post)

Each Monte Carlo sample then produces a full future trajectory for each metric.

## 1.4 Model selection guidance

This toolkit intentionally keeps the model menu small. A practical mapping is:

- **Costs** with a scaling variable: two-factor learning (time + cumulative output)
- **Efficiencies** with physical bounds: logistic
- **Failure/defect rates**: log-linear
- **Slowly varying** parameters: constant

If you need more expressive models (e.g., piecewise learning curves, regime switches, diffusion-limited saturation), treat those as extensions, but keep the state vector minimal and test your out-of-sample performance.
