from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from techforecast.core.adoption import logit_share
from techforecast.models.fits import ModelFit
from techforecast.models.predict import predict_with_params
from techforecast.pipeline.io import ensure_dir, json_load, json_dump, read_csv_required, write_df
from techforecast.technologies.registry import get_tech_spec
from techforecast.technologies.spec_base import TechConfig


def _value_at_year(df: pd.DataFrame, year: int, col: str, default: float | None = None) -> float:
    if col not in df.columns:
        if default is None:
            raise KeyError(f"Missing column '{col}' in exogenous/market file")
        return float(default)
    sub = df[df["year"] == year]
    if not sub.empty:
        v = sub[col].iloc[0]
        if pd.isna(v):
            return float(default) if default is not None else float("nan")
        return float(v)
    # if exact year missing, use last observation <= year
    sub2 = df[df["year"] <= year].sort_values("year")
    if not sub2.empty:
        v = sub2[col].iloc[-1]
        if pd.isna(v):
            return float(default) if default is not None else float("nan")
        return float(v)
    # otherwise first observation
    sub3 = df.sort_values("year")
    if not sub3.empty:
        v = sub3[col].iloc[0]
        if pd.isna(v):
            return float(default) if default is not None else float("nan")
        return float(v)
    return float(default) if default is not None else float("nan")


def _sanitize(metric: str, v: float, *, vmin: float | None = None, vmax: float | None = None) -> float:
    """Basic guardrails on simulated metric values.

    1) Replace non-finite values with NaN (which will typically propagate to inf costs).
    2) Apply generic positivity constraints for "obviously positive" metrics.
    3) Apply per-metric hard bounds (vmin/vmax) when provided by the TechSpec.
    """

    if not math.isfinite(v):
        return float("nan")

    # Generic physical constraints
    if metric in {"eta"}:
        v = float(min(max(v, 0.01), 0.99))
    if any(
        k in metric
        for k in [
            "cost",
            "price",
            "capex",
            "kWh",
            "GJ",
            "life",
            "N_",
            "cycle",
            "power",
            "throughput",
            "annual",
            "conductor",
            "J_e",
            "tau",
            "p_phys",
        ]
    ):
        v = float(max(v, 1e-12))

    # Spec-level clipping
    if vmin is not None and math.isfinite(float(vmin)):
        v = float(max(v, float(vmin)))
    if vmax is not None and math.isfinite(float(vmax)):
        v = float(min(v, float(vmax)))

    return float(v)


def _load_models(path: Path) -> Dict[str, ModelFit]:
    raw = json_load(path)
    out: Dict[str, ModelFit] = {}
    for metric, d in raw.items():
        out[str(metric)] = ModelFit.from_dict(d)
    return out


@dataclass
class ParamDraw:
    """A per-metric draw that can include model-form uncertainty.

    For ordinary fits, `fit` is the metric's ModelFit.
    For ensemble fits, `fit` is the sampled component ModelFit.
    """

    fit: ModelFit
    params: np.ndarray
    component_candidate: str | None = None
    component_weight: float | None = None


def _sample_params(models: Dict[str, ModelFit], rng: np.random.Generator) -> Dict[str, ParamDraw]:
    out: Dict[str, ParamDraw] = {}
    for metric, fit in models.items():
        if fit.model_type == "ensemble":
            comps = fit.meta.get("ensemble_components") if isinstance(fit.meta, dict) else None
            if not isinstance(comps, list) or len(comps) == 0:
                # Fall back to a degenerate constant NaN; this will surface clearly downstream.
                p = np.array([float("nan")])
                out[metric] = ParamDraw(fit=ModelFit("constant", [float("nan")], [[0.0]], 0.0, meta={"name": metric}), params=p)
                continue

            weights = []
            candidates = []
            comp_fits: List[ModelFit] = []
            for c in comps:
                if not isinstance(c, dict):
                    continue
                w = c.get("weight")
                cand = c.get("candidate")
                fd = c.get("fit")
                if fd is None:
                    continue
                try:
                    cf = ModelFit.from_dict(fd)
                except Exception:
                    continue
                if w is None or not math.isfinite(float(w)) or float(w) < 0:
                    continue
                weights.append(float(w))
                candidates.append(str(cand) if cand is not None else None)
                comp_fits.append(cf)

            if len(comp_fits) == 0:
                p = np.array([float("nan")])
                out[metric] = ParamDraw(fit=ModelFit("constant", [float("nan")], [[0.0]], 0.0, meta={"name": metric}), params=p)
                continue

            w_arr = np.asarray(weights, dtype=float)
            w_sum = float(np.sum(w_arr))
            if not math.isfinite(w_sum) or w_sum <= 0:
                w_arr = np.ones(len(comp_fits), dtype=float) / float(len(comp_fits))
            else:
                w_arr = w_arr / w_sum

            idx = int(rng.choice(len(comp_fits), p=w_arr))
            chosen_fit = comp_fits[idx]
            params = chosen_fit.sample_params(rng)
            out[metric] = ParamDraw(
                fit=chosen_fit,
                params=params,
                component_candidate=candidates[idx] if idx < len(candidates) else None,
                component_weight=float(w_arr[idx]),
            )
        else:
            out[metric] = ParamDraw(fit=fit, params=fit.sample_params(rng))
    return out


def _eval_metrics(
    params: Dict[str, ParamDraw],
    year: int,
    Q: float,
    *,
    bounds: Dict[str, tuple[float | None, float | None]] | None = None,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    bounds = bounds or {}
    for metric, draw in params.items():
        fit = draw.fit
        p = draw.params
        if fit.model_type == "learning_curve":
            v = predict_with_params(fit, x=0.0, params=p, extra={"Q": Q})
        elif fit.model_type == "two_factor_learning":
            v = predict_with_params(fit, x=float(year), params=p, extra={"Q": Q})
        else:
            v = predict_with_params(fit, x=float(year), params=p)
        vmin, vmax = bounds.get(metric, (None, None))
        out[metric] = _sanitize(metric, v, vmin=vmin, vmax=vmax)
    return out


def run_main(*, tech: str, artifacts_dir: Path, out_dir: Path, n_samples: int, seed: int) -> None:
    spec = get_tech_spec(tech)
    ensure_dir(out_dir)

    # Spec-level hard bounds for guardrails during simulation.
    bounds_inc = {m: (ms.value_min, ms.value_max) for m, ms in spec.metric_specs_incumbent.items()}
    bounds_new = {m: (ms.value_min, ms.value_max) for m, ms in spec.metric_specs_newtech.items()}

    summary = json_load(artifacts_dir / "summary.json")
    cfg_dict = summary["config"]
    cfg = TechConfig(
        beta=float(cfg_dict["beta"]),
        S_star=float(cfg_dict["S_star"]),
        horizon_years=int(cfg_dict["horizon_years"]),
        start_year=int(cfg_dict["start_year"]),
        inertia=float(cfg_dict.get("inertia", 1.0)),
        pre_maturity_share_cap=float(cfg_dict.get("pre_maturity_share_cap", 0.0)),
        discount_rate=float(cfg_dict.get("discount_rate", 0.08)),
        params=dict(cfg_dict.get("params", {})),
    )

    models_inc = _load_models(artifacts_dir / "models_incumbent.json")
    models_new = _load_models(artifacts_dir / "models_newtech.json")

    df_market = read_csv_required(artifacts_dir / "market.csv")
    df_exog = read_csv_required(artifacts_dir / "exogenous.csv")

    # Persist scenario tables into results for reproducibility (postrun can read exact exog)
    write_df(df_market, out_dir / "market.csv")
    write_df(df_exog, out_dir / "exogenous.csv")

    for df, name in [(df_market, "market"), (df_exog, "exogenous")]:
        if "year" not in df.columns:
            raise ValueError(f"{name}.csv must contain 'year' column")

    start_year = cfg.start_year
    years = list(range(start_year, start_year + cfg.horizon_years + 1))
    n_years = len(years)

    # Arrays to store trajectories
    share = np.zeros((n_samples, n_years), dtype=float)
    G_inc = np.full((n_samples, n_years), np.nan, dtype=float)
    G_new = np.full((n_samples, n_years), np.nan, dtype=float)
    matured = np.zeros((n_samples, n_years), dtype=bool)

    # Store key metric trajectories (for thresholds + diagnostics)
    metrics_inc_ts: Dict[str, np.ndarray] = {}
    metrics_new_ts: Dict[str, np.ndarray] = {}
    for m in spec.key_uncertainties:
        if m in models_inc:
            metrics_inc_ts[m] = np.full((n_samples, n_years), np.nan, dtype=float)
        if m in models_new:
            metrics_new_ts[m] = np.full((n_samples, n_years), np.nan, dtype=float)

    # Sample-level outputs
    parity_year = np.full(n_samples, np.nan)
    success_year = np.full(n_samples, np.nan)

    # Store baseline metrics at start year for sensitivity
    baseline_rows: List[Dict[str, float]] = []

    rng = np.random.default_rng(seed)

    Q0_inc = float(summary.get("Q0", {}).get("incumbent", np.nan))
    Q0_new = float(summary.get("Q0", {}).get("newtech", np.nan))
    if not math.isfinite(Q0_inc) or Q0_inc <= 0:
        Q0_inc = 1.0
    if not math.isfinite(Q0_new) or Q0_new <= 0:
        Q0_new = 1.0

    for s in range(n_samples):
        params_inc = _sample_params(models_inc, rng)
        params_new = _sample_params(models_new, rng)

        Q_inc = Q0_inc
        Q_new = Q0_new

        share_prev = 0.0

        # Baseline at start year (for sensitivity)
        m_inc0 = _eval_metrics(params_inc, start_year, Q_inc, bounds=bounds_inc)
        m_new0 = _eval_metrics(params_new, start_year, Q_new, bounds=bounds_new)
        row = {"sample": float(s)}
        for k in spec.key_uncertainties:
            if k in m_new0:
                row[f"new_{k}"] = float(m_new0[k])
            if k in m_inc0:
                row[f"inc_{k}"] = float(m_inc0[k])
        baseline_rows.append(row)

        # Simulate year by year
        sample_parity_year = np.nan
        sample_success_year = np.nan

        for yi, year in enumerate(years):
            demand_total = _value_at_year(df_market, year, "demand_total", default=1.0)
            exog = {
                "discount_rate": _value_at_year(df_exog, year, "discount_rate", default=cfg.discount_rate),
                "electricity_price_per_kWh": _value_at_year(df_exog, year, "electricity_price_per_kWh", default=float(cfg.params.get("electricity_price_per_kWh", 0.10))),
                "heat_price_per_GJ": _value_at_year(df_exog, year, "heat_price_per_GJ", default=float(cfg.params.get("heat_price_per_GJ", 6.0))),
                "utilization": _value_at_year(df_exog, year, "utilization", default=float(cfg.params.get("utilization", 0.5))),
                "uptime": _value_at_year(df_exog, year, "uptime", default=float(cfg.params.get("uptime", 0.9))),
                "transport_storage_per_t": _value_at_year(df_exog, year, "transport_storage_per_t", default=float(cfg.params.get("transport_storage_per_t", 15.0))),
            }

            m_inc = _eval_metrics(params_inc, year, Q_inc, bounds=bounds_inc)
            m_new = _eval_metrics(params_new, year, Q_new, bounds=bounds_new)

            # Record key metrics for later threshold and uncertainty attribution
            for m in metrics_inc_ts:
                metrics_inc_ts[m][s, yi] = float(m_inc.get(m, np.nan))
            for m in metrics_new_ts:
                metrics_new_ts[m][s, yi] = float(m_new.get(m, np.nan))

            cost_inc = spec.tea_cost(m_inc, exog, cfg, "incumbent") + spec.penalty(m_inc, exog, cfg, "incumbent")
            cost_new = spec.tea_cost(m_new, exog, cfg, "newtech") + spec.penalty(m_new, exog, cfg, "newtech")

            G_inc[s, yi] = cost_inc
            G_new[s, yi] = cost_new

            is_mature = spec.maturity(m_new, cfg, "newtech")
            matured[s, yi] = is_mature

            share_logit = logit_share(cost_new - cost_inc, beta=cfg.beta)

            if not is_mature:
                share_target = min(share_logit, cfg.pre_maturity_share_cap)
            else:
                share_target = share_logit

            # inertia
            share_t = share_prev + cfg.inertia * (share_target - share_prev)
            share_t = float(min(max(share_t, 0.0), 1.0))

            share[s, yi] = share_t
            share_prev = share_t

            # update cumulative outputs (for learning curves)
            q_new = share_t * demand_total
            q_inc = (1.0 - share_t) * demand_total
            Q_new += q_new
            Q_inc += q_inc

            # parity/success timing
            if math.isnan(sample_parity_year) and is_mature and cost_new <= cost_inc:
                sample_parity_year = float(year)
            if math.isnan(sample_success_year) and is_mature and share_t >= cfg.S_star:
                sample_success_year = float(year)

        parity_year[s] = sample_parity_year
        success_year[s] = sample_success_year

    # Summaries per year
    def qtile(a: np.ndarray, q: float) -> np.ndarray:
        return np.nanquantile(a, q, axis=0)

    out_rows = []
    for yi, year in enumerate(years):
        sh = share[:, yi]
        ci = G_inc[:, yi]
        cn = G_new[:, yi]

        out_rows.append(
            {
                "year": year,
                "share_mean": float(np.nanmean(sh)),
                "share_p05": float(np.nanquantile(sh, 0.05)),
                "share_p50": float(np.nanquantile(sh, 0.50)),
                "share_p95": float(np.nanquantile(sh, 0.95)),
                "G_inc_mean": float(np.nanmean(ci)),
                "G_new_mean": float(np.nanmean(cn)),
                "G_diff_mean": float(np.nanmean(cn - ci)),
                "p_parity": float(np.nanmean((cn <= ci) & matured[:, yi])),
                "p_success": float(np.nanmean((sh >= cfg.S_star) & matured[:, yi])),
            }
        )

    df_yearly = pd.DataFrame(out_rows)

    # Save draw arrays for postrun plotting
    npz_dict: Dict[str, np.ndarray] = {
        "years": np.array(years),
        "share": share,
        "G_inc": G_inc,
        "G_new": G_new,
        "matured": matured,
        "parity_year": parity_year,
        "success_year": success_year,
    }
    for m, arr in metrics_inc_ts.items():
        npz_dict[f"inc_{m}"] = arr
    for m, arr in metrics_new_ts.items():
        npz_dict[f"new_{m}"] = arr
    np.savez_compressed(out_dir / "draws.npz", **npz_dict)

    write_df(df_yearly, out_dir / "yearly_summary.csv")

    df_samples = pd.DataFrame(baseline_rows)
    df_samples["parity_year"] = parity_year
    df_samples["success_year"] = success_year
    write_df(df_samples, out_dir / "sample_outputs.csv")

    json_dump(
        {
            "tech": tech,
            "name": spec.name,
            "segment": spec.segment,
            "n_samples": n_samples,
            "seed": seed,
            "config": cfg_dict,
        },
        out_dir / "run_metadata.json",
    )

    print(f"[run] Completed {tech}. Results in {out_dir}")
