from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def parity_stats(parity_year: np.ndarray, end_year: int) -> Dict[str, float]:
    finite = parity_year[np.isfinite(parity_year)]
    out: Dict[str, float] = {}
    out["p_parity_by_end"] = float(len(finite) / len(parity_year)) if len(parity_year) > 0 else float("nan")
    if len(finite) == 0:
        out["parity_year_p50"] = float("nan")
        out["parity_year_p05"] = float("nan")
        out["parity_year_p95"] = float("nan")
        out["parity_year_mean"] = float("nan")
        return out
    out["parity_year_p50"] = float(np.nanquantile(finite, 0.50))
    out["parity_year_p05"] = float(np.nanquantile(finite, 0.05))
    out["parity_year_p95"] = float(np.nanquantile(finite, 0.95))
    out["parity_year_mean"] = float(np.nanmean(finite))
    return out


def success_stats(success_year: np.ndarray) -> Dict[str, float]:
    finite = success_year[np.isfinite(success_year)]
    out: Dict[str, float] = {}
    out["p_success_by_end"] = float(len(finite) / len(success_year)) if len(success_year) > 0 else float("nan")
    if len(finite) == 0:
        out["success_year_p50"] = float("nan")
        out["success_year_p05"] = float("nan")
        out["success_year_p95"] = float("nan")
        out["success_year_mean"] = float("nan")
        return out
    out["success_year_p50"] = float(np.nanquantile(finite, 0.50))
    out["success_year_p05"] = float(np.nanquantile(finite, 0.05))
    out["success_year_p95"] = float(np.nanquantile(finite, 0.95))
    out["success_year_mean"] = float(np.nanmean(finite))
    return out


def compute_sensitivity(df_samples: pd.DataFrame, target_col: str, predictor_cols: List[str]) -> pd.DataFrame:
    """Spearman sensitivity of target_col to each predictor in predictor_cols.

    Returns a dataframe with columns: predictor, spearman_r, p_value, n
    """
    rows = []
    y_all = df_samples[target_col].astype(float).values

    for col in predictor_cols:
        if col not in df_samples.columns:
            continue
        x_all = df_samples[col].astype(float).values
        mask = np.isfinite(x_all) & np.isfinite(y_all)
        if mask.sum() < 30:
            continue
        r, p = spearmanr(x_all[mask], y_all[mask])
        rows.append({"predictor": col, "spearman_r": float(r), "p_value": float(p), "n": int(mask.sum())})

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["abs_r"] = out["spearman_r"].abs()
    out = out.sort_values("abs_r", ascending=False)
    return out
