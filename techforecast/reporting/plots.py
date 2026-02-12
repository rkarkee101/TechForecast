from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import matplotlib.pyplot as plt


def _bands(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p05 = np.nanquantile(a, 0.05, axis=0)
    p50 = np.nanquantile(a, 0.50, axis=0)
    p95 = np.nanquantile(a, 0.95, axis=0)
    return p05, p50, p95


def plot_cost_trajectory(years: np.ndarray, G_inc: np.ndarray, G_new: np.ndarray, ylabel: str, outpath: Path) -> None:
    p05_i, p50_i, p95_i = _bands(G_inc)
    p05_n, p50_n, p95_n = _bands(G_new)

    plt.figure()
    plt.fill_between(years, p05_i, p95_i, alpha=0.2)
    plt.plot(years, p50_i, label="Incumbent (median)")
    plt.fill_between(years, p05_n, p95_n, alpha=0.2)
    plt.plot(years, p50_n, label="New tech (median)")
    plt.xlabel("Year")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_share_trajectory(years: np.ndarray, share: np.ndarray, S_star: float, outpath: Path) -> None:
    p05, p50, p95 = _bands(share)
    plt.figure()
    plt.fill_between(years, p05, p95, alpha=0.2)
    plt.plot(years, p50, label="Share (median)")
    plt.axhline(S_star, linestyle="--", label="S* threshold")
    plt.xlabel("Year")
    plt.ylabel("Market share (new tech)")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_probability_curve(years: np.ndarray, p: np.ndarray, ylabel: str, outpath: Path) -> None:
    plt.figure()
    plt.plot(years, p)
    plt.xlabel("Year")
    plt.ylabel(ylabel)
    plt.ylim(0, 1)
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_histogram(values: np.ndarray, xlabel: str, outpath: Path) -> None:
    finite = values[np.isfinite(values)]
    plt.figure()
    plt.hist(finite, bins=20)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_sensitivity_bar(df_sens, outpath: Path, top_n: int = 10) -> None:
    import pandas as pd

    if df_sens is None or len(df_sens) == 0:
        return
    df = df_sens.head(top_n).copy()
    labels = df["predictor"].tolist()
    vals = df["abs_r"].astype(float).values

    plt.figure(figsize=(6, 0.4 * len(df) + 2))
    plt.barh(range(len(df)), vals)
    plt.yticks(range(len(df)), labels)
    plt.xlabel("|Spearman r|")
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()


def plot_metric_threshold(years: np.ndarray, metric_med: np.ndarray, threshold: float, ylabel: str, outpath: Path) -> None:
    plt.figure()
    plt.plot(years, metric_med, label="Median")
    plt.axhline(threshold, linestyle="--", label="Threshold")
    plt.xlabel("Year")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=200)
    plt.close()
