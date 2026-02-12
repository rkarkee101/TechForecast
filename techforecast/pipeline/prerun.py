from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from techforecast.models.fits import ModelFit
from techforecast.models.analogue_prior import build_analogue_prior, default_analogue_library_path, load_analogue_library
from techforecast.models.fitters import fit_learning_curve, fit_two_factor_learning_curve, fit_linear, fit_logistic
from techforecast.models.model_selection import select_and_fit_metric
from techforecast.pipeline.config import apply_override, load_config_override
from techforecast.pipeline.io import ensure_dir, json_dump, read_csv_required, write_df
from techforecast.technologies.registry import get_tech_spec
from techforecast.technologies.spec_base import MetricModelSpec, TechConfig


def _fit_one_metric(df: pd.DataFrame, spec: MetricModelSpec, *, analogue_df: pd.DataFrame | None = None) -> ModelFit:
    d = df[df["metric"] == spec.metric].copy()
    if d.empty:
        raise ValueError(f"Missing metric '{spec.metric}' in input data")

    if spec.model_type == "auto":
        fit, _report = select_and_fit_metric(df, spec, analogue_df=analogue_df)
        # Mark prior source (if any)
        fit.meta = fit.meta or {}
        fit.meta["prior_source"] = "analogue" if fit.meta.get("analogue_prior_meta") is not None else "none"
        return fit

    # Determine which coefficient prior to use.
    prior = spec.prior
    prior_meta: Dict[str, object] | None = None
    if prior is None and spec.use_analogue_prior and spec.analogue_class and analogue_df is not None and not analogue_df.empty:
        try:
            prior, prior_meta = build_analogue_prior(
                analogue_df,
                analogue_class=spec.analogue_class,
                metric=spec.metric,
                model_type=spec.model_type,
                value_col=spec.value_col,
                x_col=spec.x_col,
                cum_col=spec.cum_col,
                log_y=spec.log_y,
            )
        except Exception as e:
            prior = None
            prior_meta = {"status": "error", "error": str(e)}

    if spec.model_type == "constant":
        vals = d[spec.value_col].astype(float).dropna().values
        if len(vals) < 1:
            raise ValueError(f"No valid values for constant metric '{spec.metric}'")
        mu = float(np.mean(vals))
        sigma = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cov = [[sigma ** 2]]
        fit = ModelFit(model_type="constant", params_mean=[mu], params_cov=cov, sigma=sigma, meta={"name": spec.metric})
        fit.meta["prior_source"] = "none"
        return fit

    if spec.model_type == "learning_curve":
        fit = fit_learning_curve(d, value_col=spec.value_col, cum_col=spec.cum_col, prior=prior, name=spec.metric)
        fit.meta["prior_source"] = "analogue" if (spec.prior is None and prior is not None) else ("hand" if spec.prior is not None else "none")
        if prior_meta is not None:
            fit.meta["analogue_prior_meta"] = prior_meta
        return fit

    if spec.model_type == "two_factor_learning":
        fit = fit_two_factor_learning_curve(
            d,
            value_col=spec.value_col,
            cum_col=spec.cum_col,
            time_col=spec.x_col,
            prior=prior,
            name=spec.metric,
        )
        fit.meta["prior_source"] = "analogue" if (spec.prior is None and prior is not None) else ("hand" if spec.prior is not None else "none")
        if prior_meta is not None:
            fit.meta["analogue_prior_meta"] = prior_meta
        return fit

    if spec.model_type == "linear":
        fit = fit_linear(d, value_col=spec.value_col, x_col=spec.x_col, prior=prior, log_y=spec.log_y, name=spec.metric)
        fit.meta["prior_source"] = "analogue" if (spec.prior is None and prior is not None) else ("hand" if spec.prior is not None else "none")
        if prior_meta is not None:
            fit.meta["analogue_prior_meta"] = prior_meta
        return fit

    if spec.model_type == "logistic":
        if spec.logistic_bounds is None or spec.logistic_p0 is None:
            raise ValueError(f"Logistic model for {spec.metric} requires bounds and p0")
        return fit_logistic(d, value_col=spec.value_col, x_col=spec.x_col, bounds=spec.logistic_bounds, p0=spec.logistic_p0, name=spec.metric)

    raise ValueError(f"Unknown model_type in MetricModelSpec: {spec.model_type}")


def _extract_last_cum_output(df: pd.DataFrame) -> float:
    if "cum_output" not in df.columns:
        return float("nan")
    d = df[["year", "cum_output"]].dropna()
    if d.empty:
        return float("nan")
    d = d.sort_values("year")
    return float(d["cum_output"].iloc[-1])


def prerun_main(*, tech: str, input_dir: Path, out_dir: Path, analogue_library: Path | None = None) -> None:
    spec = get_tech_spec(tech)
    ensure_dir(out_dir)

    # Load basic inputs
    incumbent_path = input_dir / "incumbent_metrics.csv"
    newtech_path = input_dir / "newtech_metrics.csv"
    market_path = input_dir / "market.csv"
    exog_path = input_dir / "exogenous.csv"

    df_inc = read_csv_required(incumbent_path)
    df_new = read_csv_required(newtech_path)
    df_market = read_csv_required(market_path)
    df_exog = read_csv_required(exog_path)

    # Validate required columns
    for name, df in [("incumbent_metrics", df_inc), ("newtech_metrics", df_new)]:
        for col in ["metric", "value", "year"]:
            if col not in df.columns:
                raise ValueError(f"{name}.csv must contain column '{col}'")

    # Apply optional config override
    cfg = spec.default_config
    override = load_config_override(input_dir / "config_override.yaml")
    if override:
        cfg = apply_override(cfg, override)

    # Load analogue library if available (for hierarchical priors)
    analogue_df: pd.DataFrame | None = None
    lib_path: Path | None = None
    if analogue_library is not None:
        lib_path = analogue_library
    else:
        candidate = input_dir / "analogue_library.csv"
        if candidate.exists():
            lib_path = candidate
        else:
            default_path = default_analogue_library_path(Path(__file__).resolve().parents[2])
            if default_path.exists():
                lib_path = default_path

    if lib_path is not None and lib_path.exists():
        try:
            analogue_df = load_analogue_library(lib_path)
        except Exception as e:
            print(f"[prerun] WARNING: failed to load analogue library at {lib_path}: {e}")
            analogue_df = None

    # Fit models
    models_inc: Dict[str, Dict[str, object]] = {}
    models_new: Dict[str, Dict[str, object]] = {}
    sel_inc: Dict[str, object] = {}
    sel_new: Dict[str, object] = {}

    for m, mspec in spec.metric_specs_incumbent.items():
        fit = _fit_one_metric(df_inc, mspec, analogue_df=analogue_df)
        models_inc[m] = fit.to_dict()
        if fit.meta and isinstance(fit.meta.get("model_selection"), dict):
            sel_inc[m] = fit.meta["model_selection"]

    for m, mspec in spec.metric_specs_newtech.items():
        fit = _fit_one_metric(df_new, mspec, analogue_df=analogue_df)
        models_new[m] = fit.to_dict()
        if fit.meta and isinstance(fit.meta.get("model_selection"), dict):
            sel_new[m] = fit.meta["model_selection"]

    # Store initial cumulative outputs for learning curves
    Q0_inc = _extract_last_cum_output(df_inc)
    Q0_new = _extract_last_cum_output(df_new)

    # Store a compact data summary
    def summarize(df: pd.DataFrame) -> Dict[str, object]:
        out: Dict[str, object] = {}
        out["years_min"] = int(np.nanmin(df["year"]))
        out["years_max"] = int(np.nanmax(df["year"]))
        out["metrics"] = sorted(df["metric"].dropna().unique().tolist())
        return out

    summary = {
        "tech": tech,
        "name": spec.name,
        "segment": spec.segment,
        "config": {
            "beta": cfg.beta,
            "S_star": cfg.S_star,
            "horizon_years": cfg.horizon_years,
            "start_year": cfg.start_year,
            "inertia": cfg.inertia,
            "pre_maturity_share_cap": cfg.pre_maturity_share_cap,
            "discount_rate": cfg.discount_rate,
            "params": cfg.params,
        },
        "data_summary": {
            "incumbent": summarize(df_inc),
            "newtech": summarize(df_new),
        },
        "Q0": {"incumbent": Q0_inc, "newtech": Q0_new},
    }

    # Write artifacts
    json_dump(summary, out_dir / "summary.json")
    json_dump(models_inc, out_dir / "models_incumbent.json")
    json_dump(models_new, out_dir / "models_newtech.json")

    if sel_inc:
        json_dump(sel_inc, out_dir / "model_selection_incumbent.json")
    if sel_new:
        json_dump(sel_new, out_dir / "model_selection_newtech.json")

    # Optional: store auto-selection diagnostics
    if sel_inc:
        json_dump(sel_inc, out_dir / "model_selection_incumbent.json")
    if sel_new:
        json_dump(sel_new, out_dir / "model_selection_newtech.json")

    write_df(df_inc, out_dir / "clean_incumbent_metrics.csv")
    write_df(df_new, out_dir / "clean_newtech_metrics.csv")
    write_df(df_market, out_dir / "market.csv")
    write_df(df_exog, out_dir / "exogenous.csv")

    print(f"[prerun] Wrote artifacts for {tech} to {out_dir}")
