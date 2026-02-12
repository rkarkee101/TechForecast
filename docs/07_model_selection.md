# Data-driven model selection

This toolkit can **automatically select the progress model for each metric** (efficiency, cost, lifetime, degradation, throughput, etc.) using:

* **rolling-origin (time-series) cross-validation** with a **proper scoring rule** (predictive negative log likelihood)
* a **small-sample information criterion fallback** (AICc) when the series is too short
* **physics-bound guardrails** so the selected model does not win by extrapolating into impossible regimes
* the same **Bayesian analogue priors** used elsewhere (so selection prefers models that are robust under shrinkage)

Model selection runs in **`prerun`** and produces two additional artifacts:

* `model_selection_incumbent.json`
* `model_selection_newtech.json`

These sit next to the fitted model files:

* `models_incumbent.json`
* `models_newtech.json`

The later stages (`run`, `postrun`) only need `models_*.json`.

---

## 1) How to enable it

In any technology module (or override file), set:

* `model_type="auto"`

Optionally provide a candidate set:

* `candidate_models=["logistic","two_factor_learning", ...]`

If you do not provide `candidate_models`, `prerun` derives a sensible default based on:

* whether the metric has `value_min/value_max` bounds
* whether the dataset contains `cum_output` for learning curves
* whether all values are positive (required for log-scale candidates)

You can also set `auto_min_train` (default 5) to control the minimum history required before CV splits are used.

---

## 2) Candidate model families

Each candidate implies a predictive distribution for the metric value y.

### 2.1 constant

* Mean: y = mu
* Likelihood: Normal(y | mu, sigma^2)
* Use: conservative baseline, or metrics that do not trend.

### 2.2 linear

* Mean: y(t) = a + b * (t - t0)
* Likelihood: Normal(y | yhat, sigma^2)
* Use: approximately linear improvement or degradation over time.

### 2.3 log_linear

* Latent: log(y) = a + b * (t - t0) + eps
* Likelihood: log(y) Normal(mu_log, sigma_log^2)  (equivalently: y is lognormal)
* Use: multiplicative growth/decline ("X% per year" effects), throughput scaling, some cost declines.

### 2.4 learning_curve (single-factor Wright learning)

* Latent: log(y) = a + b * log(Q) + eps
* Q is cumulative production or deployment.
* Use: cost-like metrics dominated by learning-by-doing.

### 2.5 two_factor_learning (multi-factor learning)

* Latent: log(y) = a + b * log(Q) + c * (t - t0) + eps
* Interpretation:
  * b: learning-by-doing with cumulative output
  * c: time-driven improvement (R&D, better tools, supply chains, manufacturing methods)
* Use: costs where both deployment and time matter (the requested multi-factor learning extension).

### 2.6 logistic (bounded saturation)

* Mean: y(t) = ymin + (ymax - ymin) / (1 + exp(-k*(t - t_mid)))
* Likelihood: Normal(y | yhat, sigma^2)
* Use: metrics with a plausible floor/ceiling or saturation (efficiency, lifetime, degradation, error rate).
* Decreasing trajectories are represented by k < 0 and/or choosing bounds appropriately.

---

## 3) Scoring: out-of-sample predictive performance

### 3.1 Rolling-origin (time-series) cross-validation

For observations ordered by time (t1,y1),...,(tn,yn), we use an expanding window:

* choose a minimum train size m (default: `auto_min_train=5`)
* for split s = m, m+1, ..., n-1:
  * fit the model on points 1..s
  * score the one-step-ahead prediction on point s+1

This avoids "peeking" into the future (a common mistake when standard K-fold CV is used on time-series).

### 3.2 Predictive log likelihood (proper scoring rule)

Each held-out point is scored using a predictive negative log likelihood (NLL).

* For `linear`, `logistic`, `constant`: y is modeled directly with a Gaussian residual.
* For `log_linear`, `learning_curve`, `two_factor_learning`: log(y) is modeled with a Gaussian residual, which implies a lognormal predictive density on y.

Using likelihood-based scoring makes candidates comparable even if they are fitted in different latent spaces.

### 3.3 Candidate selection criterion

If CV splits are available:

* score(candidate) = mean one-step-ahead NLL over all splits
* choose the candidate with the lowest score

The selection report records:

* how many splits were used
* per-candidate mean NLL and RMSE
* any fit failures (treated as effectively infinite score)

---

## 3.4 Model averaging via Bayesian stacking (recommended)

Classic selection returns **one** model family (e.g., `two_factor_learning`),
but early-stage technologies often have **insufficient data to confidently
choose a single extrapolation law**.

This toolkit therefore supports **model averaging** in `auto` mode using
**Bayesian stacking**:

* let candidate models be \(M_1,\dots,M_K\)
* for each held-out point \(i\) in rolling-origin CV, compute the log
  predictive densities \(\ell_{k,i} = \log p_{M_k}(y_i)\)
* choose weights \(w_k\ge 0\), \(\sum_k w_k = 1\) that maximize the
  out-of-sample log score of the mixture:

\[
\max_{w \in \Delta^{K-1}} \sum_i \log\Big(\sum_{k=1}^K w_k\,\exp(\ell_{k,i})\Big)
\]

Intuition:

* the mixture \(\sum_k w_k p_{M_k}(\cdot)\) should assign high probability to
  the held-out observations
* the optimizer tends to put most weight on the best candidates, but **will
  keep multiple models** when the data cannot distinguish them
* this propagates **model-form uncertainty** into forward forecasts (not just
  parameter uncertainty)

### What changes in the pipeline?

When stacking is enabled, `prerun` produces an **ensemble fit** per metric.
At `run` time, each Monte Carlo draw samples:

1) a candidate model index according to \(w\)
2) a parameter vector from that candidate's coefficient posterior

This produces coherent trajectories while accounting for uncertainty about the
correct functional form.

### Fallback when CV is unavailable

If the metric series is too short for rolling-origin CV, stacking is not
identifiable. In that case we fall back to **Akaike weights** computed from
AICc:

\[
w_k \propto \exp\big(-\tfrac12(\text{AICc}_k - \min_j \text{AICc}_j)\big)
\]

### How to control stacking

In `MetricModelSpec`:

* `auto_strategy="stacking"` (default in this toolkit)
* `auto_stack_top_k` : restrict to the best \(k\) candidates before weighting
* `auto_stack_min_weight` : drop tiny weights and renormalize
* `auto_stack_entropy_reg` : optional entropy regularization for very short/noisy series

To disable averaging and revert to single-model selection, set:

* `auto_strategy="select"`

---

## 4) AICc fallback when data are scarce

If there are too few points to do time-series CV (for example, fewer than about 6 points after dropping missing values), we fall back to AICc:

* AIC = 2k - 2*logL
* AICc = AIC + (2k(k+1)) / (n - k - 1)

where:

* n = number of points
* k = number of fitted parameters (including sigma)
* logL = full-data log likelihood under the candidate model

This penalizes over-parameterized candidates when n is small.

---

## 5) Physics-bound guardrails

Bounds are specified via `value_min` and `value_max` in `MetricModelSpec`.

Two guardrail layers exist:

### 5.1 During selection scoring

If a candidate predicts a held-out mean outside `[value_min, value_max]`, its score is penalized strongly. This prevents selection from "winning" by extrapolating into impossible values.

### 5.2 During forward simulation

Independently of selection, the `run` stage clamps simulated metric trajectories to `[value_min, value_max]`. This prevents physically impossible draws from destabilizing TEA calculations.

---

## 6) Interaction with Bayesian analogue priors

For these model families:

* `linear`, `log_linear`, `learning_curve`, `two_factor_learning`

`prerun` can learn a Gaussian prior over coefficients from the analogue library (`analogue_library.csv`).

In auto-selection:

* each CV split is fitted using the same prior mechanism
* selection therefore prefers candidates that perform well under shrinkage

This matters most in early-stage technologies with short or noisy series.

---

## 7) What you get in `model_selection_*.json`

For each metric, the report includes:

* the candidate list actually evaluated
* the selected model
* the primary selection criterion used (`cv_nll` or `aicc`)
* per-candidate diagnostics:
  * mean CV NLL and RMSE (if CV was feasible)
  * AICc on full data
  * parameter count
  * fit status (ok / failed)
* (if applicable) analogue prior metadata (class, metric coverage, sample size)

---

## 8) Practical guidance

1. Use `model_type="auto"` when you are not sure which extrapolation family is most defensible.
2. For bounded metrics (efficiency, degradation, defect rates), provide conservative bounds and include `logistic` in candidates.
3. For cost-like metrics, include `two_factor_learning` if you have a credible `cum_output` trajectory.
4. If selection is unstable or low-confidence:
   * you may need more recent points (pilot/manufacturing vs lab-only)
   * your `cum_output` may be inconsistent or non-monotone
   * bounds may be too tight or too loose
   * the metric may be missing a critical driver (for example, degradation rate, utilization, yield)
5. You can always narrow `candidate_models` to only physically meaningful families for your domain.

---

## 9) Code locations

* Selection engine: `techforecast/models/model_selection.py`
* Trigger point: `techforecast/pipeline/prerun.py`
* Candidate fitters: `techforecast/models/fitters.py`
* Analogue prior builder: `techforecast/models/analogue_prior.py`
