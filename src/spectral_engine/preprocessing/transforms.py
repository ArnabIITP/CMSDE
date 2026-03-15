"""
Feature transformations for OHLCV data: log-returns, scaling, and normalisation.

These functions are the canonical preprocessing layer before spectral analysis
and regime detection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes log-returns from the ``close`` column and appends them as
    ``log_return``.

    Args:
        df: OHLCV DataFrame with a ``close`` column.

    Returns:
        DataFrame with an additional ``log_return`` column (NaN for first row).
    """
    df = df.copy()
    df["log_return"] = np.log(df["close"]).diff()
    return df


def rolling_normalized_returns(
    df: pd.DataFrame,
    window: int = 128,
    return_col: str = "log_return",
) -> pd.Series:
    """
    Computes z-score normalised rolling returns.

    Args:
        df: DataFrame that already contains ``return_col``.
        window: Look-back window for rolling mean and std (default: 128).
        return_col: Column name of the return series (default: ``"log_return"``).

    Returns:
        Series of rolling z-scored returns, NaN before the first full window.
    """
    returns = df[return_col].fillna(0)
    rolling_mean = returns.rolling(window).mean()
    rolling_std = returns.rolling(window).std()
    return (returns - rolling_mean) / (rolling_std + 1e-8)


def standardize(series: pd.Series | np.ndarray) -> np.ndarray:
    """
    Zero-mean, unit-variance standardisation.

    Args:
        series: 1-D numeric series or array.

    Returns:
        Standardised numpy array with mean≈0 and std≈1.
    """
    arr = np.asarray(series, dtype=float)
    mean = arr.mean()
    std = arr.std()
    return (arr - mean) / (std + 1e-8)


def minmax_normalize(
    series: pd.Series | np.ndarray,
    feature_range: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """
    Scales values to a fixed range using min-max normalisation.

    Args:
        series: 1-D numeric series or array.
        feature_range: Desired output range (default: ``(0.0, 1.0)``).

    Returns:
        Normalised numpy array within ``feature_range``.
    """
    arr = np.asarray(series, dtype=float).reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=feature_range)
    return scaler.fit_transform(arr).flatten()


def log_transform(
    series: pd.Series | np.ndarray,
    shift: float = 1.0,
) -> np.ndarray:
    """
    Applies ``log(x + shift)`` to stabilise variance in right-skewed data.

    Args:
        series: 1-D numeric series or array (all values must be >= 0).
        shift: Additive constant before log to avoid log(0) (default: 1.0).

    Returns:
        Log-transformed numpy array.
    """
    arr = np.asarray(series, dtype=float)
    if (arr + shift <= 0).any():
        raise ValueError("All values must satisfy x + shift > 0 for log transform.")
    return np.log(arr + shift)


def compute_rolling_volatility(
    df: pd.DataFrame,
    window: int = 128,
    return_col: str = "log_return",
) -> pd.Series:
    """
    Computes rolling annualised volatility from log-returns.

    For hourly data the annualisation factor is sqrt(8760) (hours per year).

    Args:
        df: DataFrame with ``return_col`` column.
        window: Rolling window size (default: 128).
        return_col: Column name of the return series.

    Returns:
        Series of rolling annualised volatility estimates.
    """
    returns = df[return_col].fillna(0)
    annual_factor = np.sqrt(8760)  # hourly → annualised
    return returns.rolling(window).std() * annual_factor
