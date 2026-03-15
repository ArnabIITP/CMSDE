"""
Rolling KL-divergence based change-point detection.

Flags time steps where the local return distribution diverges significantly
from the historical baseline, indicating a potential regime boundary.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _gaussian_kl(
    mu1: float, sigma1: float, mu2: float, sigma2: float
) -> float:
    """
    Computes the KL divergence KL(N(mu1,sigma1²) || N(mu2,sigma2²)).

    Args:
        mu1: Mean of the reference distribution.
        sigma1: Std of the reference distribution.
        mu2: Mean of the comparison distribution.
        sigma2: Std of the comparison distribution.

    Returns:
        KL divergence (non-negative float).
    """
    s1_sq = sigma1 ** 2 + 1e-10
    s2_sq = sigma2 ** 2 + 1e-10
    kl = (
        np.log(np.sqrt(s2_sq / s1_sq))
        + (s1_sq + (mu1 - mu2) ** 2) / (2 * s2_sq)
        - 0.5
    )
    return max(float(kl), 0.0)


def rolling_kl_divergence(
    series: np.ndarray | pd.Series,
    window: int = 30,
) -> np.ndarray:
    """
    Computes a rolling KL divergence between adjacent non-overlapping windows.

    At each time step ``t``, the KL divergence is computed between the Gaussian
    approximated distributions of the segment ``[t-window, t)`` (reference)
    and ``[t-2*window, t-window)`` (historical baseline).

    Args:
        series: 1-D return series.
        window: Length of each window segment (default: 30).

    Returns:
        1-D array of KL divergence values (length = len(series)); values for
        the first ``2 * window`` positions are set to 0.
    """
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    kl_vals = np.zeros(n)

    for t in range(2 * window, n):
        hist = arr[t - 2 * window : t - window]
        curr = arr[t - window : t]
        kl_vals[t] = _gaussian_kl(
            hist.mean(), hist.std(), curr.mean(), curr.std()
        )

    return kl_vals


def detect_changepoints(
    series: np.ndarray | pd.Series,
    window: int = 30,
    threshold: float = 0.5,
    min_segment_length: int = 10,
) -> np.ndarray:
    """
    Detects change-points in a return series using rolling KL divergence.

    A change-point is flagged when the rolling KL divergence exceeds
    ``threshold`` and is at least ``min_segment_length`` steps from the
    previous flagged point.

    Args:
        series: 1-D return series.
        window: Rolling window size for each distributional segment.
        threshold: KL divergence threshold to declare a change-point.
        min_segment_length: Minimum spacing between consecutive change-points.

    Returns:
        Boolean array of shape ``(len(series),)`` where ``True`` marks a
        detected change-point.
    """
    kl = rolling_kl_divergence(series, window=window)
    changepoints = np.zeros(len(kl), dtype=bool)
    last_cp = -min_segment_length  # Allow detection from the start

    for t in range(len(kl)):
        if kl[t] > threshold and (t - last_cp) >= min_segment_length:
            changepoints[t] = True
            last_cp = t

    n_detected = int(changepoints.sum())
    if n_detected:
        logger.info("Detected %d changepoint(s) in series of length %d.", n_detected, len(series))

    return changepoints
