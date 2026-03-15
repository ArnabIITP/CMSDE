"""
Stationarity testing utilities using the Augmented Dickey-Fuller (ADF) test.

Ensures that the return series passed to spectral analysis is stationary,
which is a prerequisite for meaningful Fourier and wavelet decomposition.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger(__name__)


class ADFResult(NamedTuple):
    """Container for ADF test output."""

    statistic: float
    p_value: float
    n_lags: int
    n_obs: int
    critical_values: dict[str, float]
    is_stationary: bool


def adf_test(
    series: pd.Series | np.ndarray,
    significance: float = 0.05,
    max_lags: int | None = None,
    regression: str = "c",
) -> ADFResult:
    """
    Runs the Augmented Dickey-Fuller test on a time series.

    The null hypothesis is that the series contains a unit root (is
    non-stationary). Rejection of H₀ (p < significance) implies stationarity.

    Args:
        series: 1-D numeric time series.
        significance: Significance level for the stationarity decision
            (default: 0.05).
        max_lags: Maximum number of lags to include; if None statsmodels
            selects the optimal lag automatically via AIC.
        regression: Constant/trend specification (``"c"``, ``"ct"``,
            ``"ctt"``, ``"n"``); default ``"c"`` (constant only).

    Returns:
        ADFResult named-tuple with test statistic, p-value, lag count,
        observation count, critical values, and a boolean ``is_stationary``.
    """
    arr = np.asarray(series, dtype=float)
    arr = arr[~np.isnan(arr)]

    if len(arr) < 10:
        raise ValueError(
            f"Series too short for ADF test (length={len(arr)}). "
            "Provide at least 10 non-NaN observations."
        )

    result = adfuller(arr, maxlag=max_lags, regression=regression, autolag="AIC")
    stat, p_value, n_lags, n_obs = result[0], result[1], result[2], result[3]
    critical_values: dict[str, float] = result[4]
    is_stationary = bool(p_value < significance)

    logger.debug(
        "ADF test: stat=%.4f  p=%.4f  n_lags=%d  stationary=%s",
        stat,
        p_value,
        n_lags,
        is_stationary,
    )

    return ADFResult(
        statistic=float(stat),
        p_value=float(p_value),
        n_lags=int(n_lags),
        n_obs=int(n_obs),
        critical_values=critical_values,
        is_stationary=is_stationary,
    )


def ensure_stationary(
    series: pd.Series | np.ndarray,
    max_differences: int = 2,
    significance: float = 0.05,
) -> tuple[np.ndarray, int]:
    """
    Differences the series until it passes the ADF stationarity test.

    Args:
        series: Input time series.
        max_differences: Maximum number of differencing operations to apply
            before raising an error (default: 2).
        significance: ADF significance level.

    Returns:
        Tuple of (stationary_array, n_differences_applied).

    Raises:
        ValueError: If the series cannot be made stationary within
            ``max_differences`` attempts.
    """
    arr = np.asarray(series, dtype=float)
    for d in range(max_differences + 1):
        result = adf_test(arr, significance=significance)
        if result.is_stationary:
            if d > 0:
                logger.info("Series made stationary after %d difference(s).", d)
            return arr, d
        arr = np.diff(arr)

    raise ValueError(
        f"Series is not stationary after {max_differences} differencing operations "
        f"(final p-value={result.p_value:.4f})."
    )
