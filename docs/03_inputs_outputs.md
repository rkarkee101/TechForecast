# Pipeline inputs and outputs

This toolkit enforces a three-stage pipeline:

1. **prerun** — fit progress models and write reusable artifacts
2. **run** — Monte Carlo simulation of progress + economics + adoption
3. **postrun** — reporting, plotting, sensitivity, threshold inversion

The point of splitting the pipeline is to keep the interface clean:

- `prerun` consumes **raw domain data** (historic trajectories)
- `run` consumes **fitted models** (not raw data)
- `postrun` consumes **simulation results**

## 3.1 Input files for `prerun`

Each technology example folder (e.g., `data/pv_utility/`) contains four CSVs:

### (A) `incumbent_metrics.csv`

Long-format historical series for the incumbent technology.

Columns:

- `year` (int)
- `metric` (string)
- `value` (float)
- `cum_output` (float, optional but recommended)

`cum_output` is interpreted as the cumulative deployment scale that drives learning models.

### (B) `newtech_metrics.csv`

Same schema as `incumbent_metrics.csv`, for the new technology.

This can be very sparse. If you have only lab data, you can still provide early points; hierarchical analogue priors reduce slope instability.

### (C) `market.csv`

Market size over time.

Columns:

- `year` (int)
- `demand_total` (float)

Units are arbitrary but must be consistent with the `cum_output` units used for learning.

### (D) `exogenous.csv`

Exogenous variables used in TEA (electricity price, discount rate, etc.).

Columns:

- `year`
- one column per exogenous variable (e.g., `electricity_price_per_kWh`)

If a variable is missing for a year, the toolkit falls back to the segment configuration defaults.

### (Optional) `config_override.yaml`

Override any technology config values without editing the code.

### (Optional) `analogue_library.csv`

If present in `input_dir`, `prerun` will use it to learn hierarchical analogue priors.

If not present, `prerun` will fall back to the packaged file `analogues/analogue_library.csv`.

You can also provide an explicit path via the CLI flag:

- `--analogue_library path/to/analogue_library.csv`

## 3.2 Outputs of `prerun`

`prerun` writes a technology-specific artifacts folder. Main files:

- `summary.json` — config, data ranges, and initial cumulative outputs
- `models_incumbent.json` — fitted progress models for incumbent metrics
- `models_newtech.json` — fitted progress models for newtech metrics
- `clean_incumbent_metrics.csv`, `clean_newtech_metrics.csv` — cleaned versions of the input
- copies of `market.csv` and `exogenous.csv`

Each fitted model JSON contains:

- `model_type`
- coefficient posterior mean and covariance
- metadata including whether the prior came from the analogue library

## 3.3 Inputs for `run`

`run` consumes the `prerun` artifacts folder.

Key runtime parameters:

- `n_samples`: number of Monte Carlo samples
- `seed`: RNG seed for reproducibility

## 3.4 Outputs of `run`

`run` writes:

- `yearly_summary.csv`: mean and quantiles of share and costs by year, plus P(parity) and P(success)
- `samples.csv`: one-row-per-sample summary (parity_year, success_year, baseline metric values)
- `draws.npz`: full simulation arrays for plots (cost trajectories, share trajectories, etc.)

## 3.5 Outputs of `postrun`

`postrun` produces a human-readable report bundle:

- plots (`.png`)
- a PDF report (optional output of the current implementation)
- `requirements.json` showing threshold requirements at the target year
- sensitivity tables showing which baseline uncertainties drive parity/success timing

If you prefer not to generate a PDF, you can ignore it and use the plots and JSON artifacts.
