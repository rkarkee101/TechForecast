# Analogue library

This folder contains an **analogue library** used by `techforecast prerun` to learn **Bayesian hierarchical coefficient priors** for progress models.

## File: `analogue_library.csv`

The analogue library is a **long-format** table. Each row is one observation (typically one year) for one analogue technology.

Required columns:

- `analogue_class`: string grouping similar analogue datasets (e.g., `pv_module_price`, `battery_pack_cost`)
- `analogue_id`: unique id per analogue trajectory within a class (e.g., `cSi`, `CdTe`, `LFP_EV`)
- `metric`: metric name; should match the `MetricModelSpec.metric` used by the target technology (e.g., `module_price_per_W`)
- `year`: time coordinate
- `value`: the metric value

Optional columns:

- `cum_output`: cumulative production / capacity / shipments. This is required if the model type is `learning_curve` or `two_factor_learning`.

## How the toolkit uses the library

If a metric spec sets `analogue_class` and leaves `prior=None`, `prerun` will:

1. Filter `analogue_library.csv` to rows matching `(analogue_class, metric)`
2. Fit the requested progress model independently to each `analogue_id`
3. Pool the fitted coefficient vectors using a **Normal–Inverse–Wishart** hierarchical model
4. Use the resulting posterior predictive distribution as a **Gaussian prior** on coefficients for the target technology

If there are no usable analogue fits, `prerun` falls back to an uninformative prior (equivalent to OLS) and stores a warning in the fitted model metadata.

## Extending the library

1. Add new rows (additional `analogue_id` trajectories) under an existing `analogue_class`, or create a new `analogue_class`.
2. Keep `metric` names consistent with your technology spec.
3. For learning models, ensure `cum_output` is in consistent units within an `analogue_class`.

## Important

The bundled `analogue_library.csv` is **synthetic** and only intended to make the example pipeline run end-to-end. Replace it with real historical analogue data for decision-grade forecasts.
