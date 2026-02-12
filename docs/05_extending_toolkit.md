# Extending the toolkit: adding a new technology

The toolkit is designed so new technologies are added by writing a **technology module** that provides:

1. A minimal metric state vector and progress model specs (`MetricModelSpec`)
2. A TEA mapping from metrics to segment generalized cost
3. A maturity gate and optional adoption penalty
4. A requirement inversion function that computes metric thresholds for success

This doc describes the recommended workflow.

## 5.1 Step 1: define the segment and the success definition

Be explicit about:

- Segment definition (what is the “buyer” choosing?)
- Unit of generalized cost (e.g., $/MWh, $/kg, $/km)
- Success metric (usually market share >= S_star)

A good segment definition is narrow enough that a single TEA model is meaningful.

## 5.2 Step 2: choose a minimum state vector

The toolkit strongly prefers a **small state vector**. A good rule of thumb is 2–4 metrics that dominate TEA.

Examples:

- Utility PV: efficiency, module price, degradation, life
- EV batteries: pack cost, cycle life
- Electrolyzer for ammonia: CAPEX/kW, kWh/kg, stack life

If you find yourself needing 30–50 metrics, you should likely refactor into a smaller set of “effective” parameters.

## 5.3 Step 3: specify progress models

For each metric define a `MetricModelSpec`:

- `model_type`: one of constant, linear, logistic, learning_curve, two_factor_learning
- `x_col`: usually year
- `cum_col`: the cumulative output column (only for learning models)
- `log_y`: whether to fit in log space (recommended for positive metrics with multiplicative progress)
- `analogue_class`: optional, to enable hierarchical analogue priors

Costs typically use `two_factor_learning`.

## 5.4 Step 4: implement TEA, penalty, maturity, requirements

Create `techforecast/technologies/<yourtech>.py` with:

- `tea_cost(metrics, exog, config, which)` -> float generalized cost
- `penalty(metrics, exog, config, which)` -> float extra cost (optional)
- `maturity(metrics, config, which)` -> bool
- `requirements(targets, exog, config)` -> dict of metric thresholds
- `make_spec()` returning `TechSpec`

### Requirements inversion

The `requirements()` function is where “thresholds for success” are made explicit.

You typically implement:

1. A parity target: cost_target = G_inc
2. A success target: cost_target = G_inc + Delta(S_star, beta)

Then solve for the metric threshold(s) that achieve cost_target.

## 5.5 Step 5: register the technology

Add the module to the registry in `techforecast/technologies/registry.py`.

## 5.6 Step 6: create a data folder

Create `data/<yourtech>/` containing:

- `incumbent_metrics.csv`
- `newtech_metrics.csv`
- `market.csv`
- `exogenous.csv`

Run:

- `python prerun.py --tech <yourtech> --input_dir data/<yourtech> --out_dir artifacts/<yourtech>`

## 5.7 Step 7: validate

Do not trust a forecast until you have validated:

- Are fitted progress models sensible (signs, magnitudes)?
- Does the TEA behave sensibly under perturbations?
- Are success predictions stable under small data changes?
- Does the analogue prior class make sense?

A practical test is to hold out the last few years of incumbent data and check whether your progress models give reasonable predictive intervals.
