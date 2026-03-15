"""
Feature builder: orchestrates FFT-based spectral feature computation for
a given OHLCV DataFrame and returns a flat feature dictionary or Series.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from spectral_engine.preprocessing.transforms import (
    compute_log_returns,
    rolling_normalized_returns,
    compute_rolling_volatility,
)
from spectral_engine.spectral.fft import latest_fft, rolling_fft
from spectral_engine.features.spectral_features import (
    band_power_ratio,
    spectral_entropy,
)


def build_latest_features(
    df: pd.DataFrame,
    window: int = 128,
    smoothing: bool = True,
) -> dict[str, Any]:
    """
    Computes the complete set of spectral features for the latest window
    of an OHLCV DataFrame.

    Args:
        df: Cleaned OHLCV DataFrame with a ``date`` column and ``close`` column.
        window: Rolling window length for FFT computation (default: 128).
        smoothing: Whether to apply Gaussian smoothing before FFT.

    Returns:
        Dictionary of feature name → value mappings, including:
        - ``timestamp``: UTC timestamp of the last candle
        - ``dominant_frequency``, ``dominant_amplitude``
        - ``band_power_low``, ``band_power_mid``, ``band_power_high``
        - ``spectral_entropy``
        - ``volatility``
    """
    if "log_return" not in df.columns:
        df = compute_log_returns(df)

    freq_grid, power = latest_fft(df, window=window, smoothing=smoothing)
    dom_idx = int(np.argmax(power))
    dom_freq = float(freq_grid[dom_idx])
    dom_amp = float(power[dom_idx])

    bp = band_power_ratio(power, freq_grid)
    s_entropy = spectral_entropy(power, normalize=True)
    volatility = float(compute_rolling_volatility(df, window=window).iloc[-1])
    timestamp = df["date"].iloc[-1]
    if hasattr(timestamp, "to_pydatetime"):
        timestamp = timestamp.to_pydatetime()

    return {
        "timestamp": timestamp,
        "dominant_frequency": dom_freq,
        "dominant_amplitude": dom_amp,
        "band_power_low": bp["low"],
        "band_power_mid": bp["mid"],
        "band_power_high": bp["high"],
        "spectral_entropy": s_entropy,
        "volatility": volatility,
    }


def build_rolling_features(
    df: pd.DataFrame,
    window: int = 128,
    smoothing: bool = True,
    fft_res: int = 128,
) -> pd.DataFrame:
    """
    Computes spectral features for every rolling window in the DataFrame.

    Args:
        df: Cleaned OHLCV DataFrame.
        window: Rolling window length.
        smoothing: Whether to apply Gaussian smoothing.
        fft_res: FFT resolution parameter (passed to ``rolling_fft``).

    Returns:
        DataFrame indexed by timestamp with one row per window containing
        ``dominant_frequency``, ``dominant_amplitude``, ``spectral_entropy``,
        ``band_power_low``, ``band_power_mid``, ``band_power_high``, and
        ``volatility``.
    """
    if "log_return" not in df.columns:
        df = compute_log_returns(df)

    spectral_surface, freq_grid, dom_freqs, dom_amps, times = rolling_fft(
        df, window=window, fft_res=fft_res, smoothing=smoothing
    )

    records = []
    volatilities = compute_rolling_volatility(df, window=window)

    for i in range(len(dom_freqs)):
        power = spectral_surface[i]
        bp = band_power_ratio(power, freq_grid)
        s_entropy = spectral_entropy(power, normalize=True)
        vol_idx = window - 1 + i
        vol = float(volatilities.iloc[vol_idx]) if vol_idx < len(volatilities) else np.nan

        records.append(
            {
                "timestamp": pd.to_datetime(times[i]),
                "dominant_frequency": float(dom_freqs[i]),
                "dominant_amplitude": float(dom_amps[i]),
                "spectral_entropy": s_entropy,
                "band_power_low": bp["low"],
                "band_power_mid": bp["mid"],
                "band_power_high": bp["high"],
                "volatility": vol,
            }
        )

    return pd.DataFrame(records).set_index("timestamp")
