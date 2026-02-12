from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.special import logsumexp

from techforecast.models.analogue_prior import build_analogue_prior
from techforecast.models.fits import ModelFit
from techforecast.models.fitters import (
    GaussianPrior,
    fit_learning_curve,
    fit_two_factor_learning_curve,
    fit_linear,
    fit_logistic,
)


def _is_positive_series(x: np.ndarray) -> bool:
    x = np.asarray(x, dtype=float)
    return np.all(np.isfinite(x)) and np.all(x > 0)


def _default_candidates(spec, df_metric: pd.DataFrame) -> List[str]:
    """Derive a reasonable candidate set when spec.candidate_models is None."""
    y = df_metric[spec.value_col].astype(float).dropna().values
    has_bounds = (spec.value_min is not None) and (spec.value_max is not None)
    has_logistic = (spec.logistic_bounds is not None) and (spec.logistic_p0 is not None)
    has_cum = (spec.cum_col in df_metric.columns) and _is_positive_series(df_metric[spec.cum_col].astype(float).dropna().values)

    cands: List[str] = []
    # Bounded metrics: prefer logistic family when bounds provided.
    if has_bounds and has_logistic:
        cands += ["logistic", "linear", "constant"]
        return list(dict.fromkeys(cands))

    # Cost-like metrics: if cum_output exists, include learning.
    if has_cum and _is_positive_series(y):
        cands += ["two_factor_learning", "learning_curve", "log_linear", "linear", "constant"]
        return list(dict.fromkeys(cands))

    # Generic: if positive, allow log-linear; else linear.
    if _is_positive_series(y):
        cands += ["log_linear", "linear", "constant"]
    else:
        cands += ["linear", "constant"]
    # If logistic is possible (bounds/p0 provided) but bounds not specified, still allow it.
    if has_logistic:
        cands = ["logistic"] + cands
    return list(dict.fromkeys(cands))


def _gaussian_logpdf(y: float, mu: float, sigma: float) -> float:
    sigma = max(float(sigma), 1e-9)
    z = (y - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def _lognormal_logpdf(y: float, mu_log: float, sigma_log: float) -> float:
    # log(y) ~ Normal(mu_log, sigma_log^2)
    if y <= 0:
        return -1e12
    sigma_log = max(float(sigma_log), 1e-9)
    ly = math.log(y)
    z = (ly - mu_log) / sigma_log
    return -0.5 * z * z - math.log(y) - math.log(sigma_log) - 0.5 * math.log(2.0 * math.pi)


def _predict_mean_for_row(model: ModelFit, spec, row: pd.Series) -> float:
    x = float(row[spec.x_col])
    extra: Dict[str, float] = {}
    if model.model_type in {"learning_curve", "two_factor_learning"}:
        q = float(row.get(spec.cum_col, np.nan))
        extra["Q"] = q
    from techforecast.models.predict import predict

    return float(predict(model, x, extra=extra))


def _loglik_for_row(model: ModelFit, spec, row: pd.Series) -> float:
    y = float(row[spec.value_col])
    mu = _predict_mean_for_row(model, spec, row)

    # Bounds penalty for selection (hard-ish): if predicted mean is outside bounds, penalize.
    if spec.enforce_bounds_in_selection and (spec.value_min is not None or spec.value_max is not None):
        vmin = -float("inf") if spec.value_min is None else float(spec.value_min)
        vmax = float("inf") if spec.value_max is None else float(spec.value_max)
        if not (vmin <= mu <= vmax):
            return -1e6  # huge penalty

    if model.model_type in {"log_linear", "learning_curve", "two_factor_learning"}:
        # sigma is in log-space; mu is exp(mu_log)
        if mu <= 0:
            return -1e6
        mu_log = math.log(mu)
        return _lognormal_logpdf(y, mu_log, float(model.sigma))

    # Linear/logistic/constant: sigma is in y-space
    return _gaussian_logpdf(y, mu, float(model.sigma))


def _aicc(model: ModelFit, spec, df_metric: pd.DataFrame) -> float:
    """AICc computed from full-data log-likelihood."""
    d = df_metric[[spec.value_col, spec.x_col] + ([spec.cum_col] if spec.cum_col in df_metric.columns else [])].dropna().copy()
    if d.empty:
        return float("inf")

    ll = 0.0
    for _, row in d.iterrows():
        ll += _loglik_for_row(model, spec, row)
    n = int(len(d))
    k = int(len(model.params_mean)) + 1  # +1 for sigma
    aic = 2.0 * k - 2.0 * ll
    if n <= k + 1:
        return float(aic)
    return float(aic + (2.0 * k * (k + 1)) / (n - k - 1))


def _akaike_weights(aiccs: Dict[str, float]) -> Dict[str, float]:
    """Akaike weights from AICc (fallback when CV stacking is unavailable)."""
    items = [(k, float(v)) for k, v in aiccs.items() if math.isfinite(float(v))]
    if not items:
        return {}
    amin = min(v for _, v in items)
    rel = {k: math.exp(-0.5 * (v - amin)) for k, v in items}
    z = sum(rel.values())
    if z <= 0:
        return {k: 1.0 / len(items) for k, _ in items}
    return {k: float(v / z) for k, v in rel.items()}


def _stacking_weights(lpd: np.ndarray, *, entropy_reg: float = 0.0) -> np.ndarray:
    """Compute stacking weights.

    Args:
        lpd: array shape (K, M) where lpd[k,i] = log p_k(y_i) for held-out points.
        entropy_reg: optional entropy regularization (>=0). Small positive values
            encourage weight diversity when data are scarce.

    Returns:
        w: array shape (K,) on the probability simplex.
    """

    lpd = np.asarray(lpd, dtype=float)
    if lpd.ndim != 2:
        raise ValueError("lpd must be a 2D array")
    K, M = lpd.shape
    if K == 1:
        return np.ones(1, dtype=float)

    def obj(u: np.ndarray) -> float:
        # u are unconstrained logits; w = softmax(u)
        u = np.asarray(u, dtype=float)
        logw = u - logsumexp(u)
        # log mixture predictive density per held-out point
        lmix = logsumexp(logw[:, None] + lpd, axis=0)
        nll = -float(np.sum(lmix))
        if entropy_reg and entropy_reg > 0:
            w = np.exp(logw)
            ent = -float(np.sum(w * logw))
            # maximize log score - reg*entropy  <=> minimize NLL + reg*(-entropy)
            # Here we *subtract* entropy to encourage diversity => nll - reg*ent.
            nll = float(nll - entropy_reg * ent)
        return nll

    u0 = np.zeros(K, dtype=float)
    res = minimize(obj, u0, method="BFGS")
    uhat = res.x if res.success else u0
    w = np.exp(uhat - logsumexp(uhat))
    w = np.clip(w, 0.0, 1.0)
    s = float(np.sum(w))
    if not math.isfinite(s) or s <= 0:
        return np.ones(K, dtype=float) / float(K)
    return w / s


def _fit_candidate(
    df_metric: pd.DataFrame,
    spec,
    candidate: str,
    *,
    analogue_df: Optional[pd.DataFrame],
) -> Tuple[ModelFit, Dict[str, object]]:
    """Fit a single candidate model for a metric."""
    d = df_metric[df_metric["metric"] == spec.metric].copy()
    if d.empty:
        raise ValueError(f"Missing metric '{spec.metric}'")

    # Build a prior only for models where it is supported.
    prior: Optional[GaussianPrior] = None
    prior_meta: Dict[str, object] | None = None
    if spec.prior is not None:
        prior = spec.prior
        prior_meta = {"status": "hand"}
    elif spec.use_analogue_prior and spec.analogue_class and analogue_df is not None and not analogue_df.empty:
        # Map candidate to analogue_prior model_type and log_y flag
        prior_model_type = candidate
        prior_log_y = False
        if candidate == "log_linear":
            prior_model_type = "log_linear"
            prior_log_y = True
        if candidate == "linear":
            prior_model_type = "linear"
            prior_log_y = False
        if candidate in {"learning_curve", "two_factor_learning", "linear", "log_linear"}:
            try:
                prior, prior_meta = build_analogue_prior(
                    analogue_df,
                    analogue_class=spec.analogue_class,
                    metric=spec.metric,
                    model_type=prior_model_type,
                    value_col=spec.value_col,
                    x_col=spec.x_col,
                    cum_col=spec.cum_col,
                    log_y=prior_log_y,
                )
            except Exception as e:
                prior = None
                prior_meta = {"status": "error", "error": str(e)}

    meta: Dict[str, object] = {"candidate": candidate, "prior_meta": prior_meta}

    if candidate == "constant":
        vals = d[spec.value_col].astype(float).dropna().values
        mu = float(np.mean(vals))
        sigma = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cov = [[sigma**2]]
        fit = ModelFit(model_type="constant", params_mean=[mu], params_cov=cov, sigma=sigma, meta={"name": spec.metric})
        return fit, meta

    if candidate == "learning_curve":
        fit = fit_learning_curve(d, value_col=spec.value_col, cum_col=spec.cum_col, prior=prior, name=spec.metric)
        return fit, meta

    if candidate == "two_factor_learning":
        fit = fit_two_factor_learning_curve(
            d,
            value_col=spec.value_col,
            cum_col=spec.cum_col,
            time_col=spec.x_col,
            prior=prior,
            name=spec.metric,
        )
        # Avoid fallback contamination: if it fell back to learning_curve, treat as that.
        return fit, meta

    if candidate == "linear":
        fit = fit_linear(d, value_col=spec.value_col, x_col=spec.x_col, prior=prior, log_y=False, name=spec.metric)
        return fit, meta

    if candidate == "log_linear":
        fit = fit_linear(d, value_col=spec.value_col, x_col=spec.x_col, prior=prior, log_y=True, name=spec.metric)
        # fit_linear encodes this as model_type='log_linear'
        return fit, meta

    if candidate == "logistic":
        if spec.logistic_bounds is None or spec.logistic_p0 is None:
            raise ValueError(f"Logistic candidate requires bounds and p0 for metric {spec.metric}")
        # strict=True: if logistic can't be fit, fail rather than silently falling back.
        fit = fit_logistic(
            d,
            value_col=spec.value_col,
            x_col=spec.x_col,
            bounds=spec.logistic_bounds,
            p0=spec.logistic_p0,
            name=spec.metric,
            strict=True,
        )
        return fit, meta

    raise ValueError(f"Unknown candidate model: {candidate}")


def select_and_fit_metric(
    df: pd.DataFrame,
    spec,
    *,
    analogue_df: Optional[pd.DataFrame] = None,
) -> Tuple[ModelFit, Dict[str, object]]:
    """Select the best model for a metric using rolling-origin CV (NLL) with AICc fallback.

    Returns:
        (best_fit, selection_report)
    """
    df_metric = df[df["metric"] == spec.metric].copy()
    if df_metric.empty:
        raise ValueError(f"Missing metric '{spec.metric}'")

    df_metric = df_metric.sort_values(spec.x_col)
    # Use only rows with required columns for scoring.
    cols = [spec.x_col, spec.value_col]
    if spec.cum_col in df_metric.columns:
        cols.append(spec.cum_col)
    df_metric = df_metric[cols + ["metric"]].dropna().copy()

    candidates = spec.candidate_models or _default_candidates(spec, df_metric)

    report: Dict[str, object] = {
        "metric": spec.metric,
        "candidates": candidates,
        "auto_strategy": getattr(spec, "auto_strategy", "select"),
        "scoring": {
            "method": "rolling_origin_cv_nll",
            "min_train": int(spec.auto_min_train),
            "fallback": "AICc" if spec.auto_use_aicc_fallback else "none",
        },
        "candidate_scores": {},
        "selected": None,
        "ensemble": None,
    }

    n = int(len(df_metric))
    # If too few points for CV, use AICc only.
    can_cv = n >= max(int(spec.auto_min_train) + 1, 6)

    best = None
    best_score = float("inf")
    best_fit: Optional[ModelFit] = None
    best_meta: Optional[Dict[str, object]] = None

    # Keep full-data fits for potential stacking/averaging.
    full_fits: Dict[str, ModelFit] = {}
    full_meta: Dict[str, Dict[str, object]] = {}
    cv_lpd: Dict[str, List[float]] = {}
    aicc_map: Dict[str, float] = {}

    for cand in candidates:
        cand_info: Dict[str, object] = {"status": "ok"}
        try:
            # CV scoring
            if can_cv:
                nlls: List[float] = []
                lpd_list: List[float] = []
                for split in range(int(spec.auto_min_train), n):
                    train = df_metric.iloc[:split].copy()
                    test = df_metric.iloc[split : split + 1].copy()
                    # Fit candidate on train
                    fit, meta = _fit_candidate(train, spec, cand, analogue_df=analogue_df)

                    # Penalize fallback (e.g., two_factor -> learning_curve), because the candidate isn't actually fit.
                    if cand == "two_factor_learning" and fit.model_type != "two_factor_learning":
                        # Not enough data to identify c, or numerical fallback.
                        raise ValueError("two_factor_learning fell back")

                    ll = 0.0
                    for _, row in test.iterrows():
                        ll += _loglik_for_row(fit, spec, row)
                    lpd_list.append(float(ll))
                    nlls.append(float(-ll))

                score = float(np.mean(nlls)) if nlls else float("inf")
                cand_info["cv_mean_nll"] = score
                cand_info["cv_n_splits"] = int(len(nlls))
                # Store per-split log predictive densities for stacking.
                cv_lpd[cand] = lpd_list

            else:
                fit, meta = _fit_candidate(df_metric, spec, cand, analogue_df=analogue_df)
                score = float("nan")
                cand_info["cv_mean_nll"] = None
                cand_info["cv_n_splits"] = 0

            # Always compute AICc on full fit (for transparency and fallback)
            fit_full, meta_full = _fit_candidate(df_metric, spec, cand, analogue_df=analogue_df)
            aicc = _aicc(fit_full, spec, df_metric)
            aicc_map[cand] = float(aicc)
            cand_info["aicc"] = float(aicc)
            cand_info["fit_model_type"] = str(fit_full.model_type)
            if meta_full.get("prior_meta") is not None:
                cand_info["prior_meta"] = meta_full.get("prior_meta")

            full_fits[cand] = fit_full
            full_meta[cand] = meta_full

            # Choose score
            if can_cv:
                chosen_score = float(cand_info["cv_mean_nll"])
            else:
                chosen_score = float(aicc) if spec.auto_use_aicc_fallback else float("inf")

            cand_info["selected_score"] = float(chosen_score)

            # Track best
            if chosen_score < best_score:
                best_score = chosen_score
                best = cand
                best_fit = fit_full
                best_meta = meta_full

        except Exception as e:
            cand_info["status"] = "error"
            cand_info["error"] = str(e)
            cand_info["selected_score"] = float("inf")

        report["candidate_scores"][cand] = cand_info

    if best_fit is None or best is None:
        raise ValueError(f"Auto-selection failed for metric {spec.metric}: all candidates errored")

    report["selected"] = {
        "candidate": best,
        "selected_score": float(best_score),
        "fit_model_type": str(best_fit.model_type),
    }

    # Optionally build an ensemble model (stacking / averaging).
    strategy = str(getattr(spec, "auto_strategy", "select") or "select").lower()
    if strategy not in {"select", "stacking"}:
        strategy = "select"

    if strategy == "stacking":
        # Determine candidate subset for ensemble
        top_k = int(getattr(spec, "auto_stack_top_k", 5) or 5)
        min_w = float(getattr(spec, "auto_stack_min_weight", 0.0) or 0.0)
        ent_reg = float(getattr(spec, "auto_stack_entropy_reg", 0.0) or 0.0)

        ok_cands = []
        for cand in candidates:
            info = report["candidate_scores"].get(cand, {})
            if info.get("status") == "ok" and cand in full_fits:
                ok_cands.append(cand)

        # Rank by the selection score used.
        def score_of(c: str) -> float:
            info = report["candidate_scores"].get(c, {})
            return float(info.get("selected_score", float("inf")))

        ok_cands = sorted(ok_cands, key=score_of)
        if top_k > 0:
            ok_cands = ok_cands[: min(top_k, len(ok_cands))]

        weights: Dict[str, float] = {}
        if len(ok_cands) == 0:
            weights = {}
        elif len(ok_cands) == 1:
            weights = {ok_cands[0]: 1.0}
        else:
            if can_cv:
                # Build lpd matrix (K x M). Require same M across candidates.
                Ms = [len(cv_lpd.get(c, [])) for c in ok_cands]
                M = min(Ms) if Ms else 0
                if M <= 0 or any(m != M for m in Ms):
                    # If inconsistent CV traces, fall back to Akaike weights.
                    weights = _akaike_weights({c: aicc_map.get(c, float("inf")) for c in ok_cands})
                else:
                    lpd_mat = np.vstack([np.asarray(cv_lpd[c], dtype=float) for c in ok_cands])
                    w = _stacking_weights(lpd_mat, entropy_reg=ent_reg)
                    weights = {c: float(wi) for c, wi in zip(ok_cands, w)}
            else:
                weights = _akaike_weights({c: aicc_map.get(c, float("inf")) for c in ok_cands})

        # Optional pruning
        if weights and min_w > 0:
            weights = {c: w for c, w in weights.items() if w >= min_w}
            z = sum(weights.values())
            if z > 0:
                weights = {c: float(w / z) for c, w in weights.items()}

        if weights:
            # Build ensemble fit that samples from component fits according to weights.
            components = []
            for c, w in weights.items():
                fit_c = full_fits[c]
                # Avoid recursive selection metadata in components.
                fit_dict = fit_c.to_dict()
                if isinstance(fit_dict.get("meta"), dict):
                    fit_dict["meta"].pop("model_selection", None)
                components.append({"candidate": c, "weight": float(w), "fit": fit_dict})

            ensemble_fit = ModelFit(
                model_type="ensemble",
                params_mean=[0.0],
                params_cov=[[0.0]],
                sigma=0.0,
                meta={
                    "name": spec.metric,
                    "ensemble_method": "stacking" if can_cv else "akaike_weights",
                    "ensemble_components": components,
                    "ensemble_strategy": strategy,
                },
            )

            report["ensemble"] = {
                "method": "stacking" if can_cv else "akaike_weights",
                "entropy_reg": ent_reg,
                "top_k": top_k,
                "min_weight": min_w,
                "weights": weights,
            }
        else:
            ensemble_fit = None

        if ensemble_fit is not None:
            # Attach selection info to ensemble fit (and return it).
            ensemble_fit.meta = ensemble_fit.meta or {}
            ensemble_fit.meta["model_selection"] = report
            ensemble_fit.meta["auto_selected_from"] = candidates
            ensemble_fit.meta["auto_selected_candidate"] = best
            return ensemble_fit, report

    # Attach selection info to the fitted model.
    best_fit.meta = best_fit.meta or {}
    best_fit.meta["model_selection"] = report
    if best_meta and best_meta.get("prior_meta") is not None:
        best_fit.meta["analogue_prior_meta"] = best_meta.get("prior_meta")
    best_fit.meta["auto_selected_from"] = candidates
    best_fit.meta["auto_selected_candidate"] = best

    return best_fit, report
