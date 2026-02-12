# Bayesian hierarchical analogue priors

## 4.1 Problem

Many new technologies have very limited historical data in the regime that matters for commercial competitiveness (pilot → first commercial). Fitting a learning curve or trend model on 3–6 points typically gives:

- unstable slopes (a single outlier can flip sign)
- implausible uncertainty (if the regression noise estimate collapses)

A common workaround is to hand-specify priors on slopes. That is better than nothing, but it is also opaque and hard to audit.

## 4.2 Approach

The toolkit supports **hierarchical analogue priors**:

1. Build a library of analogue technologies for a given metric (e.g., historical cost learning curves for similar products)
2. Fit the same progress model to each analogue
3. Treat the analogue coefficient vectors as draws from a shared distribution
4. Use that learned distribution as the prior for the target technology

This produces a data-driven prior rather than a hand-tuned one.

## 4.3 Data format

The analogue library is a long-format CSV with columns:

- `analogue_class`
- `analogue_id`
- `metric`
- `year`
- `value`
- `cum_output` (needed for learning models)

The toolkit filters by (analogue_class, metric) and then fits each analogue_id separately.

## 4.4 Hierarchical model

Let theta_i be the regression coefficient vector for analogue i (for example, for two-factor learning theta = [a, b, c]).

Assume a Gaussian population model:

- theta_i | (mu, Sigma) ~ Normal(mu, Sigma)

We place a conjugate Normal–Inverse–Wishart (NIW) prior on (mu, Sigma):

- Sigma ~ InverseWishart(Psi0, nu0)
- mu | Sigma ~ Normal(mu0, Sigma / kappa0)

Where:

- mu0 is a prior mean for coefficients
- Psi0 and nu0 set the prior scale of coefficient covariance
- kappa0 sets how strongly mu0 is trusted

The toolkit uses a *weak* NIW prior (kappa0 very small) so the library dominates.

### Posterior update

Given K analogue coefficient vectors, define:

- theta_bar = mean(theta_i)
- S = sum_i (theta_i - theta_bar)(theta_i - theta_bar)^T

Then the NIW posterior hyperparameters are:

- kappa_n = kappa0 + K
- nu_n = nu0 + K
- mu_n = (kappa0 * mu0 + K * theta_bar) / kappa_n
- Psi_n = Psi0 + S + (kappa0 * K / kappa_n) (theta_bar - mu0)(theta_bar - mu0)^T

### Predictive prior for a new technology

The coefficient vector for a new technology theta_new has a multivariate t distribution under the NIW posterior. The toolkit approximates this as a Gaussian prior:

- theta_new ~ Normal(mu_n, Sigma_pred)

with covariance (the predictive covariance of the t distribution):

- Sigma_pred = ((kappa_n + 1) / kappa_n) * Psi_n / (nu_n - p - 1)

where p is the coefficient dimension.

In addition, the toolkit inflates Sigma_pred by the average within-analogue coefficient covariance to avoid overconfidence when individual analogue fits are noisy.

## 4.5 How it is applied in `prerun`

For each metric spec:

- If `spec.prior` is provided: use it (hand prior)
- Else if `spec.analogue_class` is set and an analogue library is available: learn the hierarchical prior and use it
- Else: use an uninformative prior (OLS-like)

The fitted model metadata records:

- `prior_source`: one of `hand`, `analogue`, or `none`
- `analogue_prior_meta`: how many analogues were used, which ids, and any warnings

## 4.6 Practical guidance for building good analogue classes

Analogue priors are only as good as the analogue class.

Good analogue classes share:

- the same underlying cost drivers (materials vs manufacturing vs yield)
- similar regulatory / qualification constraints
- similar scaling variables for learning (cumulative output that actually tracks experience)

Examples:

- PV module price learning curves should use other PV module technologies, not unrelated electronics
- Battery pack cost analogues can include Li-ion chemistries and pack formats, but should be careful mixing cell-level and pack-level series

Finally, keep units consistent within a class. If one series uses cumulative capacity in GW and another uses cumulative shipments in units, the learned priors will be meaningless.
