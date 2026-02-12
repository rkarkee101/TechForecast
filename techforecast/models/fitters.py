from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from techforecast.models.fits import ModelFit


@dataclass
class GaussianPrior:
    mu: np.ndarray
    cov: np.ndarray


def _ensure_1d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != 1:
        raise ValueError("Expected 1D array")
    return a


def bayesian_linear_regression(X: np.ndarray, y: np.ndarray, prior: Optional[GaussianPrior] = None) -> Tuple[np.ndarray, np.ndarray, float]:
    """Bayesian linear regression with Gaussian prior on coefficients and unknown noise estimated from residuals.

    Model: y = X theta + eps, eps ~ N(0, sigma^2 I)

    If prior is None, reduces to OLS.

    Returns:
        theta_mean, theta_cov, sigma
    """
    X = np.asarray(X, dtype=float)
    y = _ensure_1d(y)
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    n, p = X.shape
    if y.shape[0] != n:
        raise ValueError("X and y length mismatch")

    # OLS estimate
    XtX = X.T @ X
    Xty = X.T @ y
    # Use pseudo-inverse for safety
    XtX_inv = np.linalg.pinv(XtX)
    theta_ols = XtX_inv @ Xty
    # Estimate noise scale.
    #
    # In small-data regimes (common for lab-to-pilot trajectories), the classical
    # OLS residual-based sigma estimate can become unrealistically small (or even
    # zero) when n <= p or when the design matrix is ill-conditioned. That leads
    # to overconfident posteriors.
    #
    # We therefore lower-bound the residual estimate using a fraction of the
    # sample variance of y.
    residuals = y - X @ theta_ols
    dof = max(n - p, 1)
    sigma2_resid = float((residuals @ residuals) / dof)
    sigma2_y = float(np.nanvar(y, ddof=1)) if n > 1 else float(np.nanvar(y))
    if not math.isfinite(sigma2_y) or sigma2_y <= 0:
        sigma2_y = 1.0
    sigma2 = max(sigma2_resid, 0.05 * sigma2_y, 1e-6)
    sigma = math.sqrt(sigma2)

    if prior is None:
        theta_cov = sigma2 * XtX_inv
        return theta_ols, theta_cov, sigma

    mu0 = np.asarray(prior.mu, dtype=float).reshape(-1)
    Sigma0 = np.asarray(prior.cov, dtype=float)
    if mu0.shape[0] != p or Sigma0.shape != (p, p):
        raise ValueError("Prior dimension mismatch")

    Sigma0_inv = np.linalg.pinv(Sigma0)
    Sigma_post = np.linalg.pinv(Sigma0_inv + (1.0 / sigma2) * XtX)
    mu_post = Sigma_post @ (Sigma0_inv @ mu0 + (1.0 / sigma2) * Xty)
    return mu_post, Sigma_post, sigma


def fit_learning_curve(df: pd.DataFrame, value_col: str, cum_col: str, prior: Optional[GaussianPrior] = None, name: str = "") -> ModelFit:
    """Fit Wright learning curve: log(cost) = a + b * log(Q) + eps.

    Note: b is expected negative if cost declines with Q. Some literature uses -b; here we keep the sign explicit.
    """
    if cum_col not in df.columns:
        raise ValueError(f"Learning curve requires column '{cum_col}'")

    d = df[[value_col, cum_col]].dropna()
    if len(d) < 3:
        raise ValueError(f"Not enough data points to fit learning curve for {name} (need >=3)")

    y = np.log(d[value_col].astype(float).values)
    x = np.log(d[cum_col].astype(float).values)
    X = np.column_stack([np.ones_like(x), x])

    mu, cov, sigma = bayesian_linear_regression(X, y, prior=prior)
    return ModelFit(
        model_type="learning_curve",
        params_mean=[float(mu[0]), float(mu[1])],
        params_cov=cov.tolist(),
        sigma=float(sigma),
        meta={"value_col": value_col, "cum_col": cum_col, "name": name},
    )


def fit_two_factor_learning_curve(
    df: pd.DataFrame,
    *,
    value_col: str,
    cum_col: str,
    time_col: str,
    prior: Optional[GaussianPrior] = None,
    name: str = "",
) -> ModelFit:
    """Fit a two-factor learning model: log(y) = a + b*log(Q) + c*(t - t0) + eps.

    This is a common extension of Wright learning curves when cost reductions are
    driven by both cumulative production (learning-by-doing) and exogenous time
    trends (R&D, process innovations, supply chain improvements not directly tied
    to Q).

    Args:
        df: Input dataframe.
        value_col: Dependent variable column (positive).
        cum_col: Cumulative output column (positive).
        time_col: Time column (e.g., year).
        prior: Optional Gaussian prior on [a, b, c].
        name: Metric name for error messages.

    Returns:
        ModelFit with model_type='two_factor_learning'.

    Notes:
        - b is typically negative when y is a cost.
        - c captures residual improvement with time holding Q constant.
    """
    if cum_col not in df.columns:
        raise ValueError(f"Two-factor learning requires column '{cum_col}'")
    if time_col not in df.columns:
        raise ValueError(f"Two-factor learning requires column '{time_col}'")

    d = df[[value_col, cum_col, time_col]].dropna().copy()
    if len(d) < 4:
        # Not enough data to reliably identify 3 parameters.
        # Fall back to a single-factor learning curve when possible.
        return fit_learning_curve(df=df, value_col=value_col, cum_col=cum_col, prior=prior, name=f"{name} (fallback learning_curve)")

    y_raw = d[value_col].astype(float).values
    if np.any(y_raw <= 0):
        raise ValueError(f"Two-factor learning requires positive values for log(y): {name}")

    y = np.log(y_raw)
    logQ = np.log(d[cum_col].astype(float).values)
    t = d[time_col].astype(float).values

    # Center time to reduce collinearity.
    t0 = float(np.nanmean(t))
    dt = t - t0

    X = np.column_stack([np.ones_like(logQ), logQ, dt])
    mu, cov, sigma = bayesian_linear_regression(X, y, prior=prior)

    return ModelFit(
        model_type="two_factor_learning",
        params_mean=[float(mu[0]), float(mu[1]), float(mu[2])],
        params_cov=cov.tolist(),
        sigma=float(sigma),
        meta={"value_col": value_col, "cum_col": cum_col, "time_col": time_col, "t0": t0, "name": name},
    )


def fit_linear(df: pd.DataFrame, value_col: str, x_col: str, prior: Optional[GaussianPrior] = None, log_y: bool = False, name: str = "") -> ModelFit:
    """Fit linear trend: y = a + b*x + eps. If log_y, fit log(y)."""
    d = df[[value_col, x_col]].dropna()
    if len(d) < 3:
        raise ValueError(f"Not enough data points to fit linear trend for {name} (need >=3)")

    x = d[x_col].astype(float).values
    y_raw = d[value_col].astype(float).values
    if log_y:
        if np.any(y_raw <= 0):
            raise ValueError(f"log_y requested but non-positive values found for {name}")
        y = np.log(y_raw)
    else:
        y = y_raw

    X = np.column_stack([np.ones_like(x), x])
    mu, cov, sigma = bayesian_linear_regression(X, y, prior=prior)
    return ModelFit(
        model_type="log_linear" if log_y else "linear",
        params_mean=[float(mu[0]), float(mu[1])],
        params_cov=cov.tolist(),
        sigma=float(sigma),
        meta={"value_col": value_col, "x_col": x_col, "log_y": log_y, "name": name},
    )


def _logistic(t: np.ndarray, p_min: float, p_max: float, k: float, t0: float) -> np.ndarray:
    return p_min + (p_max - p_min) / (1.0 + np.exp(-k * (t - t0)))


def fit_logistic(
    df: pd.DataFrame,
    value_col: str,
    x_col: str,
    bounds: Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float]],
    p0: Tuple[float, float, float, float],
    name: str = "",
    *,
    strict: bool = False,
) -> ModelFit:
    """Fit logistic curve: p(t) = p_min + (p_max - p_min)/(1 + exp(-k(t-t0)))."""
    d = df[[value_col, x_col]].dropna()
    if len(d) < 5:
        # Logistic needs more points
        if strict:
            raise ValueError(f"Not enough data to fit logistic for {name} (need >=5)")
        return fit_linear(df=df, value_col=value_col, x_col=x_col, log_y=False, name=f"{name} (fallback linear)")

    t = d[x_col].astype(float).values
    y = d[value_col].astype(float).values

    try:
        popt, pcov = curve_fit(
            _logistic,
            t,
            y,
            p0=p0,
            bounds=bounds,
            maxfev=20000,
        )

        # Estimate sigma from residuals
        resid = y - _logistic(t, *popt)
        dof = max(len(y) - len(popt), 1)
        sigma = float(np.sqrt((resid @ resid) / dof))

        return ModelFit(
            model_type="logistic",
            params_mean=[float(x) for x in popt],
            params_cov=pcov.tolist(),
            sigma=sigma,
            meta={"value_col": value_col, "x_col": x_col, "name": name},
        )
    except Exception as e:
        # Nonlinear fitting can fail for small/noisy datasets or poor initialization.
        # Fall back to a linear trend fit to keep the pipeline running.
        if strict:
            raise
        return fit_linear(df=df, value_col=value_col, x_col=x_col, log_y=False, name=f"{name} (fallback linear from logistic)")
