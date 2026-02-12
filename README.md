# Technology Forecasting Toolkit

This repository implements a repeatable **technology forecasting** workflow with an explicit pipeline:

- **prerun**: fit progress models from historical / lab-to-pilot trajectories
- **run**: Monte Carlo simulation coupling progress → techno-economics → adoption
- **postrun**: reporting, uncertainty attribution, and threshold inversion

The toolkit is meant to support questions like:

- When does a technology become **competitive** (parity) in a defined segment?
- What is P(reaching **S* market share**) by a deadline?
- Which variables dominate uncertainty, and what measurements would most improve the forecast?

## Included example technologies

These examples are intentionally simplified, but the pipeline structure generalizes:

- Utility PV (Si-perovskite tandem vs incumbent Si)
- Passenger EV batteries (solid-state vs incumbent Li-ion)
- Electrolyzers (green H2 for ammonia)
- Cement CCS (post-combustion capture)
- AI accelerators (hyperscaler inference)
- Quantum computing (fault-tolerant task economics; simplified)
- HTS conductors (high-field magnets)

## What is new in this version

- **Two-factor learning (time + cumulative output)** for cost metrics: log(y) = a + b log(Q) + c(t - t0)
- **Bayesian hierarchical analogue priors**: coefficient priors are learned from `analogues/analogue_library.csv` instead of being hand-specified
- **Data-driven model tuning**: each metric can use `model_type="auto"` to score multiple candidate model families out-of-sample
- **Model averaging / stacking**: in `auto` mode the default strategy is Bayesian stacking (mixture weights learned from rolling-origin CV), propagating model-form uncertainty into forecasts
- **Guardrails**: optional `value_min`/`value_max` constraints prevent physically impossible extrapolations during Monte Carlo

See `docs/` for the full theory.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

# Conda Environment
```
conda create -n techforecast python=3.11 -y
conda activate techforecast

pip install -r requirements.txt
pip install -e .
```


## Quick start: run one technology

Example (utility PV):

```bash
techforecast prerun  --tech pv_utility --input_dir data/pv_utility --out_dir artifacts/pv_utility
techforecast run     --tech pv_utility --artifacts_dir artifacts/pv_utility --out_dir results/pv_utility --n_samples 3000
techforecast postrun --tech pv_utility --results_dir results/pv_utility --out_dir reports/pv_utility
```

### Run the other built-in examples

Battery EV:

```bash
techforecast prerun  --tech battery_ev --input_dir data/battery_ev --out_dir artifacts/battery_ev
techforecast run     --tech battery_ev --artifacts_dir artifacts/battery_ev --out_dir results/battery_ev --n_samples 3000
techforecast postrun --tech battery_ev --results_dir results/battery_ev --out_dir reports/battery_ev
```

Electrolyzer ammonia:

```bash
techforecast prerun  --tech electrolyzer_ammonia --input_dir data/electrolyzer_ammonia --out_dir artifacts/electrolyzer_ammonia
techforecast run     --tech electrolyzer_ammonia --artifacts_dir artifacts/electrolyzer_ammonia --out_dir results/electrolyzer_ammonia --n_samples 3000
techforecast postrun --tech electrolyzer_ammonia --results_dir results/electrolyzer_ammonia --out_dir reports/electrolyzer_ammonia
```

Cement CCS:

```bash
techforecast prerun  --tech ccs_cement --input_dir data/ccs_cement --out_dir artifacts/ccs_cement
techforecast run     --tech ccs_cement --artifacts_dir artifacts/ccs_cement --out_dir results/ccs_cement --n_samples 3000
techforecast postrun --tech ccs_cement --results_dir results/ccs_cement --out_dir reports/ccs_cement
```

AI inference:

```bash
techforecast prerun  --tech ai_inference --input_dir data/ai_inference --out_dir artifacts/ai_inference
techforecast run     --tech ai_inference --artifacts_dir artifacts/ai_inference --out_dir results/ai_inference --n_samples 3000
techforecast postrun --tech ai_inference --results_dir results/ai_inference --out_dir reports/ai_inference
```

Quantum FT:

```bash
techforecast prerun  --tech quantum_ft --input_dir data/quantum_ft --out_dir artifacts/quantum_ft
techforecast run     --tech quantum_ft --artifacts_dir artifacts/quantum_ft --out_dir results/quantum_ft --n_samples 3000
techforecast postrun --tech quantum_ft --results_dir results/quantum_ft --out_dir reports/quantum_ft
```

HTS magnets:

```bash
techforecast prerun  --tech hts_magnet --input_dir data/hts_magnet --out_dir artifacts/hts_magnet
techforecast run     --tech hts_magnet --artifacts_dir artifacts/hts_magnet --out_dir results/hts_magnet --n_samples 3000
techforecast postrun --tech hts_magnet --results_dir results/hts_magnet --out_dir reports/hts_magnet
```

## Run all examples

```bash
bash examples/run_all.sh
```

## Inputs

Each `data/<tech>/` directory contains (minimum):

- `incumbent_metrics.csv`
- `newtech_metrics.csv`
- `market.csv`
- `exogenous.csv`

See `docs/03_inputs_outputs.md` for schemas and definitions.

## Analogue priors

By default, `prerun` loads the packaged analogue library:

- `analogues/analogue_library.csv`

To use your own analogue library, either:

1. Place `analogue_library.csv` inside your `--input_dir`, or
2. Pass an explicit path:

```bash
techforecast prerun --tech pv_utility --input_dir data/pv_utility --out_dir artifacts/pv_utility --analogue_library /path/to/analogue_library.csv
```

## Outputs

For each technology:

- `artifacts/<tech>/` — fitted models + cleaned inputs
- `results/<tech>/` — Monte Carlo draws and summary tables
- `reports/<tech>/` — plots, threshold requirements, and a PDF report

## Documentation

All math and modeling choices are documented in `docs/`.

## Important

The included datasets are **synthetic placeholders** so the pipeline runs end-to-end. Replace them with your own datasets and analogue library for decision-grade forecasts.

## Config templates and scripts

- `configs/` contains templates for `data/<tech>/config_override.yaml`.
- `scripts/` contains convenience wrappers (`run_one.sh`, `run_all.sh`) that optionally copy the config template into `data/<tech>/` if you haven't created one.

Example:

```bash
bash scripts/run_one.sh pv_utility 2000 123
```
