from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from techforecast.models.fitters import GaussianPrior, fit_learning_curve, fit_two_factor_learning_curve, fit_linear


REQUIRED_COLUMNS = {"analogue_class", "analogue_id", "metric", "year", "value"}


def load_analogue_library(path: Path) -> pd.DataFrame:
    """Load an analogue library table.

    Expected schema (minimum):
      - analogue_class: string grouping related analogue datasets (e.g. 'pv_module_price')
      - analogue_id: unique id per analogue dataset (e.g. 'cSi', 'CdTe')
      - metric: metric name compatible with MetricModelSpec.metric
      - year: integer or float time axis
      - value: numeric value (metric units)

    Optional:
      - cum_output: cumulative output/capacity/production for learning-curve models

    Notes:
      - This table is intended to be user-extendable.
      - Hierarchical priors are computed per (analogue_class, metric, model_type).
    """
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Analogue library missing required columns: {sorted(missing)}")

    # normalize dtypes
    df = df.copy()
    df["analogue_class"] = df["analogue_class"].astype(str)
    df["analogue_id"] = df["analogue_id"].astype(str)
    df["metric"] = df["metric"].astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "cum_output" in df.columns:
        df["cum_output"] = pd.to_numeric(df["cum_output"], errors="coerce")
    return df


def _niw_predictive_gaussian(
    thetas: np.ndarray,
    covs: Optional[np.ndarray] = None,
    *,
    kappa0: float = 1e-6,
    nu0_extra: float = 2.0,
    prior_mean_scale: float = 10.0,
) -> GaussianPrior:
    """Empirical Bayes Normal-Inverse-Wishart (NIW) hierarchical prior.

    We assume analogue coefficients theta_i are drawn from a population:
        theta_i ~ N(mu, Sigma)
        (mu, Sigma) ~ NIW(mu0, kappa0, Psi0, nu0)

    We then use the NIW posterior predictive for a new coefficient vector theta_new,
    and approximate it as a Gaussian with mean mu_n and covariance Cov_pred.

    Args:
        thetas: array of shape (K, p)
        covs: optional array of shape (K, p, p) representing estimation covariance
              of each theta_i (used as a conservative inflation term).
        kappa0: NIW prior strength on mean.
        nu0_extra: nu0 = p + nu0_extra (must be > p+1 for a finite mean).
        prior_mean_scale: how broad the NIW prior mean covariance is relative to
                          the observed analogue covariance scale.

    Returns:
        GaussianPrior(mu, cov)
    """
    thetas = np.asarray(thetas, dtype=float)
    if thetas.ndim != 2:
        raise ValueError("thetas must be 2D")
    K, p = thetas.shape
    if K < 1:
        raise ValueError("Need at least 1 analogue")

    # Sample moments
    theta_bar = np.mean(thetas, axis=0)
    if K >= 2:
        S = (thetas - theta_bar).T @ (thetas - theta_bar)  # scatter (p,p)
        sample_cov = S / max(K - 1, 1)
    else:
        S = np.zeros((p, p), dtype=float)
        sample_cov = np.eye(p, dtype=float)

    # Measurement covariance (estimation uncertainty) inflation term
    if covs is not None:
        covs = np.asarray(covs, dtype=float)
        if covs.shape != (K, p, p):
            raise ValueError("covs must have shape (K,p,p)")
        meas_cov = np.nanmean(covs, axis=0)
        if not np.all(np.isfinite(meas_cov)):
            meas_cov = np.zeros((p, p), dtype=float)
    else:
        meas_cov = np.zeros((p, p), dtype=float)

    # Set a weak NIW prior using the observed scale to avoid unit issues.
    nu0 = float(p + nu0_extra)
    if nu0 <= p + 1:
        nu0 = float(p + 2)

    # Robust scale estimate
    scale = float(np.trace(sample_cov) / p) if p > 0 else 1.0
    if not math.isfinite(scale) or scale <= 0:
        scale = 1.0

    # NIW hyperparameters
    mu0 = np.zeros(p, dtype=float)
    Psi0 = np.eye(p, dtype=float) * (nu0 - p - 1.0) * (prior_mean_scale * scale)

    # Posterior update
    kappa_n = float(kappa0 + K)
    nu_n = float(nu0 + K)

    mu_n = (kappa0 * mu0 + K * theta_bar) / kappa_n

    diff = (theta_bar - mu0).reshape(p, 1)
    Psi_n = Psi0 + S + (kappa0 * K / kappa_n) * (diff @ diff.T)

    denom = nu_n - p - 1.0
    if denom <= 0:
        denom = 1.0

    # E[Sigma | data]
    Sigma_mean = Psi_n / denom

    # Predictive covariance for theta_new (Gaussian approx to multivariate-t)
    Sigma_pred = ((kappa_n + 1.0) / kappa_n) * Sigma_mean

    # Conservative inflation for coefficient estimation noise
    Sigma_pred = Sigma_pred + meas_cov

    # Symmetrize and jitter for numerical stability
    Sigma_pred = 0.5 * (Sigma_pred + Sigma_pred.T)
    Sigma_pred = Sigma_pred + 1e-10 * np.eye(p)

    return GaussianPrior(mu=mu_n, cov=Sigma_pred)


def build_analogue_prior(
    df_lib: pd.DataFrame,
    *,
    analogue_class: str,
    metric: str,
    model_type: str,
    value_col: str = "value",
    x_col: str = "year",
    cum_col: str = "cum_output",
    log_y: bool = False,
    min_analogues: int = 3,
) -> Tuple[Optional[GaussianPrior], Dict[str, object]]:
    """Build a Gaussian coefficient prior from an analogue library using a hierarchical model.

    The analogue library is filtered by (analogue_class, metric). Each analogue_id
    is fitted independently to obtain a coefficient vector. These coefficient
    vectors are then pooled with an NIW hierarchical model to obtain a prior.

    Returns:
        (prior_or_None, metadata)
    """
    meta: Dict[str, object] = {
        "analogue_class": analogue_class,
        "metric": metric,
        "requested_model_type": model_type,
        "n_analogues_used": 0,
        "analogue_ids": [],
        "status": "no_data",
    }

    if df_lib is None or df_lib.empty:
        meta["status"] = "empty_library"
        return None, meta

    d = df_lib[(df_lib["analogue_class"] == analogue_class) & (df_lib["metric"] == metric)].copy()
    if d.empty:
        meta["status"] = "no_rows_for_class_metric"
        return None, meta

    thetas = []
    covs = []
    ids = []

    for aid, g in d.groupby("analogue_id"):
        try:
            if model_type == "learning_curve":
                if cum_col not in g.columns:
                    continue
                fit = fit_learning_curve(g, value_col=value_col, cum_col=cum_col, prior=None, name=f"{analogue_class}:{metric}:{aid}")
            elif model_type == "two_factor_learning":
                if cum_col not in g.columns:
                    continue
                fit = fit_two_factor_learning_curve(
                    g,
                    value_col=value_col,
                    cum_col=cum_col,
                    time_col=x_col,
                    prior=None,
                    name=f"{analogue_class}:{metric}:{aid}",
                )
                # Ensure the requested model was actually fit (avoid fallback contamination)
                if fit.model_type != "two_factor_learning":
                    continue
            elif model_type in {"linear", "log_linear"}:
                fit = fit_linear(g, value_col=value_col, x_col=x_col, prior=None, log_y=log_y, name=f"{analogue_class}:{metric}:{aid}")
            else:
                # Logistic and other nonlinear models are not handled here.
                continue

            theta = np.asarray(fit.params_mean, dtype=float)
            cov = np.asarray(fit.params_cov, dtype=float)
            if theta.ndim != 1:
                continue
            if cov.shape != (theta.size, theta.size):
                continue

            if not np.all(np.isfinite(theta)):
                continue

            thetas.append(theta)
            covs.append(cov)
            ids.append(str(aid))
        except Exception:
            # Skip failed analogue fits
            continue

    meta["n_analogues_used"] = int(len(thetas))
    meta["analogue_ids"] = ids

    if len(thetas) == 0:
        meta["status"] = "no_successful_analogue_fits"
        return None, meta

    theta_mat = np.vstack(thetas)
    cov_arr = np.stack(covs, axis=0) if len(covs) == len(thetas) else None

    # Even with < min_analogues, we can still form a conservative prior; it will be broad.
    prior = _niw_predictive_gaussian(theta_mat, cov_arr)

    meta["status"] = "ok" if len(thetas) >= min_analogues else "ok_but_few_analogues"
    meta["coef_dim"] = int(theta_mat.shape[1])
    return prior, meta


def default_analogue_library_path(repo_root: Path) -> Path:
    """Default analogue library packaged with this repository."""
    return repo_root / "analogues" / "analogue_library.csv"
