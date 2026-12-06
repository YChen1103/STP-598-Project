"""Forecast scores: MSE, CRPS (Gaussian closed form and quantile approximation), coverage."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def mse(pred: np.ndarray, y: np.ndarray, axis=0) -> np.ndarray:
    return np.mean((pred - y) ** 2, axis=axis)


def gaussian_crps(mu: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS of N(mu, sigma^2) at y (elementwise)."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def quantile_mass(levels) -> np.ndarray:
    """Trapezoid probability mass per quantile level (same rule as Chronos-2's pipeline)."""
    q = np.asarray(levels, dtype=float)
    b = np.concatenate([[0.0], q, [1.0]])
    w = (b[2:] - b[:-2]) / 2
    return w / w.sum()


def quantile_crps(qpred: np.ndarray, levels, y: np.ndarray) -> np.ndarray:
    """CRPS approximated by 2 * weighted mean pinball loss over the quantile levels.

    qpred: (..., Q) quantile forecasts; y: (...). Returns (...).
    """
    tau = np.asarray(levels, dtype=float)
    w = quantile_mass(tau)
    diff = y[..., None] - qpred
    pinball = np.maximum(tau * diff, (tau - 1) * diff)
    return 2.0 * np.sum(w * pinball, axis=-1)


def coverage(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, axis=0) -> np.ndarray:
    return np.mean((y >= lo) & (y <= hi), axis=axis)
