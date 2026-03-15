"""
Missing data imputation and cleaning utilities for OHLCV DataFrames.

Handles:
- Forward/backward fill for isolated missing candles
- Linear interpolation for short gaps
- Duplicate row removal
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes duplicate rows based on the ``date`` timestamp column.

    The first occurrence of each timestamp is kept; duplicates are dropped
    and a warning is logged.

    Args:
        df: OHLCV DataFrame with a ``date`` column.

    Returns:
        DataFrame with duplicate timestamps removed, sorted ascending by date.
    """
    n_before = len(df)
    df = df.drop_duplicates(subset=["date"], keep="first")
    n_dropped = n_before - len(df)
    if n_dropped:
        logger.warning("Removed %d duplicate timestamp(s)", n_dropped)
    return df.sort_values("date").reset_index(drop=True)


def fill_missing_candles(
    df: pd.DataFrame,
    freq: str = "1h",
    method: str = "ffill",
    max_gap: int = 5,
) -> pd.DataFrame:
    """
    Fills missing OHLCV candles in a time-indexed DataFrame.

    Reindexes the DataFrame to a complete time grid and imputes missing rows
    using the chosen strategy.

    Args:
        df: OHLCV DataFrame with a ``date`` column.
        freq: Expected candle frequency (default ``"1h"``).
        method: Imputation strategy – ``"ffill"`` (forward-fill),
            ``"bfill"`` (backward-fill), or ``"interpolate"`` (linear).
        max_gap: Maximum consecutive missing candles to fill; larger gaps
            are left as NaN to avoid distorting statistics.

    Returns:
        DataFrame reindexed to a complete grid with missing rows imputed.
    """
    df = remove_duplicates(df)
    df = df.set_index("date")
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq=freq)
    df = df.reindex(full_index)

    n_missing = df["close"].isna().sum()
    if n_missing:
        logger.info("Imputing %d missing candle(s) using method='%s'", n_missing, method)

    if method == "ffill":
        df = df.ffill(limit=max_gap)
    elif method == "bfill":
        df = df.bfill(limit=max_gap)
    elif method == "interpolate":
        df = df.interpolate(method="linear", limit=max_gap)
    else:
        raise ValueError(f"Unknown imputation method: '{method}'. Choose 'ffill', 'bfill', or 'interpolate'.")

    df = df.reset_index().rename(columns={"index": "date"})
    return df


def clip_price_spikes(
    df: pd.DataFrame,
    z_score_threshold: float = 5.0,
    column: str = "close",
) -> pd.DataFrame:
    """
    Clips extreme price values that exceed a z-score threshold.

    Prices beyond ``z_score_threshold`` standard deviations from the rolling
    mean are clamped to the nearest boundary, preserving the overall series
    shape while removing clear data errors.

    Args:
        df: OHLCV DataFrame with the target column.
        z_score_threshold: Number of standard deviations used to identify
            outliers (default: 5.0).
        column: Column to clip (default: ``"close"``).

    Returns:
        DataFrame with extreme values clipped in the specified column.
    """
    prices = df[column].copy()
    mean = prices.mean()
    std = prices.std()
    lower = mean - z_score_threshold * std
    upper = mean + z_score_threshold * std
    clipped = prices.clip(lower=lower, upper=upper)
    n_clipped = (prices != clipped).sum()
    if n_clipped:
        logger.warning("Clipped %d extreme value(s) in column '%s'", n_clipped, column)
    df = df.copy()
    df[column] = clipped
    return df


def clean_ohlcv(
    df: pd.DataFrame,
    freq: str = "1h",
    fill_method: str = "ffill",
    max_gap: int = 5,
    spike_z_threshold: float = 5.0,
) -> pd.DataFrame:
    """
    Full cleaning pipeline for a raw OHLCV DataFrame.

    Steps applied in order:
    1. Remove duplicate timestamps
    2. Fill missing candles (reindex + impute)
    3. Clip extreme close prices

    Args:
        df: Raw OHLCV DataFrame with columns ``date``, ``open``, ``high``,
            ``low``, ``close``, ``volume``.
        freq: Expected candle frequency (default ``"1h"``).
        fill_method: Imputation strategy for missing candles.
        max_gap: Maximum consecutive gaps to fill.
        spike_z_threshold: Z-score threshold for price spike clipping.

    Returns:
        Cleaned OHLCV DataFrame.
    """
    df = fill_missing_candles(df, freq=freq, method=fill_method, max_gap=max_gap)
    df = clip_price_spikes(df, z_score_threshold=spike_z_threshold)
    return df
