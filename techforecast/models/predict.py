from __future__ import annotations

import math
from typing import Dict

import numpy as np

from techforecast.models.fits import ModelFit


def predict(model: ModelFit, x: float, *, extra: Dict[str, float] | None = None) -> float:
    """Predict a scalar metric from a fitted model.

    Args:
        model: Fitted model.
        x: Primary independent variable (year or log cumulative etc depending on model).
        extra: Additional variables if needed (e.g., Q for learning curve). If model uses learning curve, provide extra['Q'].
    """
    extra = extra or {}

    if model.model_type == "constant":
        return float(model.params_mean[0])

    if model.model_type == "ensemble":
        # Predictive mean of a mixture: weighted sum of component means.
        meta = model.meta or {}
        comps = meta.get("ensemble_components")
        if not isinstance(comps, list) or len(comps) == 0:
            return float("nan")

        mu = 0.0
        wsum = 0.0
        for c in comps:
            if not isinstance(c, dict):
                continue
            w = c.get("weight")
            fd = c.get("fit")
            if w is None or fd is None:
                continue
            try:
                wf = float(w)
            except Exception:
                continue
            if wf <= 0 or not math.isfinite(wf):
                continue
            try:
                comp_fit = ModelFit.from_dict(fd)
                mui = predict(comp_fit, x, extra=extra)
            except Exception:
                continue
            mu += wf * float(mui)
            wsum += wf

        return float(mu / wsum) if wsum > 0 else float("nan")

    if model.model_type == "linear":
        a, b = model.params_mean
        return float(a + b * x)

    if model.model_type == "log_linear":
        a, b = model.params_mean
        return float(math.exp(a + b * x))

    if model.model_type == "learning_curve":
        # log(y) = a + b log(Q)
        a, b = model.params_mean
        Q = float(extra.get("Q", np.nan))
        if not np.isfinite(Q) or Q <= 0:
            raise ValueError("Learning curve prediction requires extra['Q'] > 0")
        return float(math.exp(a + b * math.log(Q)))

    if model.model_type == "two_factor_learning":
        # log(y) = a + b log(Q) + c (t - t0)
        a, b, c = model.params_mean
        Q = float(extra.get("Q", np.nan))
        if not np.isfinite(Q) or Q <= 0:
            raise ValueError("Two-factor learning prediction requires extra['Q'] > 0")
        t0 = float(model.meta.get("t0", 0.0))
        return float(math.exp(a + b * math.log(Q) + c * (x - t0)))

    if model.model_type == "logistic":
        p_min, p_max, k, t0 = model.params_mean
        return float(p_min + (p_max - p_min) / (1.0 + math.exp(-k * (x - t0))))

    raise ValueError(f"Unknown model_type: {model.model_type}")


def predict_with_params(model: ModelFit, x: float, params: np.ndarray, *, extra: Dict[str, float] | None = None) -> float:
    """Predict using an explicit parameter draw."""
    extra = extra or {}

    mt = model.model_type
    if mt == "ensemble":
        raise ValueError("predict_with_params does not support 'ensemble' fits. Sample a component fit first.")
    if mt == "constant":
        return float(params[0])
    if mt == "linear":
        a, b = params
        return float(a + b * x)
    if mt == "log_linear":
        a, b = params
        return float(math.exp(a + b * x))
    if mt == "learning_curve":
        a, b = params
        Q = float(extra.get("Q", np.nan))
        if not np.isfinite(Q) or Q <= 0:
            raise ValueError("Learning curve prediction requires extra['Q'] > 0")
        return float(math.exp(a + b * math.log(Q)))
    if mt == "two_factor_learning":
        a, b, c = params
        Q = float(extra.get("Q", np.nan))
        if not np.isfinite(Q) or Q <= 0:
            raise ValueError("Two-factor learning prediction requires extra['Q'] > 0")
        t0 = float(model.meta.get("t0", 0.0))
        return float(math.exp(a + b * math.log(Q) + c * (x - t0)))
    if mt == "logistic":
        p_min, p_max, k, t0 = params
        return float(p_min + (p_max - p_min) / (1.0 + math.exp(-k * (x - t0))))
    raise ValueError(f"Unknown model_type: {mt}")
