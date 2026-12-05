"""Shared evaluation metrics.

Metric definitions: RMSEP, the prediction coefficient of determination, RPD, and a
three-term error decomposition.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def evaluate(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, RPD, bias, slope, Spearman rho and R^2 of `pred` against `truth`."""
    pred = np.asarray(pred, dtype=float).ravel()
    truth = np.asarray(truth, dtype=float).ravel()
    err = pred - truth
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    sd_truth = float(np.std(truth, ddof=1)) if truth.size > 1 else 0.0
    rpd = float(sd_truth / rmse) if rmse > 1e-12 else float("inf")
    bias = float(np.mean(err))

    if np.std(pred) < 1e-12 or np.std(truth) < 1e-12:
        slope = float("nan")
        corr = float("nan")
        spearman = float("nan")
    else:
        slope = float(np.cov(pred, truth, ddof=1)[0, 1] / np.var(truth, ddof=1))
        corr = float(np.corrcoef(pred, truth)[0, 1])
        spearman = float(stats.spearmanr(pred, truth).statistic)

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((truth - truth.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")

    return {
        "RMSE": rmse,
        "MAE": mae,
        "RPD": rpd,
        "bias": bias,
        "slope": slope,
        "corr": corr,
        "spearman": spearman,
        "R2": r2,
    }


def error_decomposition(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Split prediction error into a constant offset, a scale error and a residual.

    Fits ``pred = intercept + slope * truth`` by ordinary least squares and reports the
    three interpretable pieces:

    * ``bias``        -- mean(pred - truth), the constant part of the error
    * ``slope``       -- scale error, 1.0 means the scale is correct
    * ``residual_sd`` -- spread left after removing bias and slope
    """
    pred = np.asarray(pred, dtype=float).ravel()
    truth = np.asarray(truth, dtype=float).ravel()
    slope, intercept = np.polyfit(truth, pred, 1)
    resid = pred - (intercept + slope * truth)
    return {
        "bias": float(np.mean(pred - truth)),
        "slope": float(slope),
        "intercept": float(intercept),
        "residual_sd": float(np.std(resid, ddof=1)) if resid.size > 1 else 0.0,
    }
