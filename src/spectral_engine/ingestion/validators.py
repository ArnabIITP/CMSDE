"""
Pydantic validators for incoming OHLCV candle data.

Checks for:
- Missing required fields
- Duplicate timestamps within a batch
- Price spikes (log-return exceeds a configurable z-score threshold)
- Missing candles (gaps in expected hourly sequence)
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, field_validator, model_validator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic schema
# ---------------------------------------------------------------------------

class OHLCVRecord(BaseModel):
    """Single OHLCV candle record with field-level validation."""

    date: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def price_must_be_positive(cls, v: float) -> float:
        """Ensures all price fields are strictly positive."""
        if v <= 0:
            raise ValueError(f"Price must be positive, got {v}")
        return v

    @field_validator("volume", mode="before")
    @classmethod
    def volume_must_be_non_negative(cls, v: float) -> float:
        """Ensures volume is non-negative."""
        if v < 0:
            raise ValueError(f"Volume must be non-negative, got {v}")
        return v

    @model_validator(mode="after")
    def high_low_consistency(self) -> "OHLCVRecord":
        """Validates that high >= max(open, close) and low <= min(open, close)."""
        if self.high < max(self.open, self.close):
            raise ValueError(
                f"high ({self.high}) must be >= max(open, close) "
                f"({max(self.open, self.close)})"
            )
        if self.low > min(self.open, self.close):
            raise ValueError(
                f"low ({self.low}) must be <= min(open, close) "
                f"({min(self.open, self.close)})"
            )
        return self


# ---------------------------------------------------------------------------
# Batch-level validators
# ---------------------------------------------------------------------------

def check_duplicate_timestamps(df: pd.DataFrame) -> list[str]:
    """
    Detects duplicate timestamps in an OHLCV DataFrame.

    Args:
        df: DataFrame with a ``date`` column.

    Returns:
        List of warning messages for any duplicate timestamps found.
    """
    dupes = df[df.duplicated(subset=["date"], keep=False)]
    warnings: list[str] = []
    if not dupes.empty:
        for ts in dupes["date"].unique():
            warnings.append(f"Duplicate timestamp detected: {ts}")
    return warnings


def check_missing_candles(
    df: pd.DataFrame,
    expected_freq: str = "1h",
) -> list[str]:
    """
    Identifies gaps in the candle sequence for an expected frequency.

    Args:
        df: DataFrame with a ``date`` column, sorted ascending.
        expected_freq: Pandas frequency string (default ``"1h"``).

    Returns:
        List of warning messages describing each detected gap.
    """
    if len(df) < 2:
        return []
    df = df.sort_values("date").reset_index(drop=True)
    expected_delta = pd.Timedelta(expected_freq)
    warnings: list[str] = []
    for i in range(1, len(df)):
        delta = df["date"].iloc[i] - df["date"].iloc[i - 1]
        # Allow ±1 minute tolerance
        if delta > expected_delta + pd.Timedelta(minutes=1):
            n_missing = int(delta / expected_delta) - 1
            warnings.append(
                f"Gap detected between {df['date'].iloc[i-1]} and "
                f"{df['date'].iloc[i]}: ~{n_missing} missing candle(s)"
            )
    return warnings


def check_price_spikes(
    df: pd.DataFrame,
    z_score_threshold: float = 5.0,
) -> list[str]:
    """
    Flags candles where the log-return magnitude exceeds the given z-score.

    Args:
        df: DataFrame with a ``close`` column.
        z_score_threshold: Number of standard deviations beyond which a
            return is considered a spike (default: 5.0).

    Returns:
        List of warning messages for each detected spike.
    """
    if len(df) < 3:
        return []
    log_returns = np.log(df["close"]).diff().dropna()
    mean = log_returns.mean()
    std = log_returns.std()
    if std < 1e-10:
        return []
    z_scores = (log_returns - mean) / std
    spikes = z_scores[np.abs(z_scores) > z_score_threshold]
    warnings: list[str] = []
    for idx in spikes.index:
        ts = df["date"].iloc[idx] if idx < len(df) else idx
        warnings.append(
            f"Price spike detected at index {idx} (ts={ts}): "
            f"z-score={z_scores[idx]:.2f}"
        )
    return warnings


def validate_ohlcv_batch(
    df: pd.DataFrame,
    expected_freq: str = "1h",
    spike_z_threshold: float = 5.0,
    raise_on_error: bool = False,
) -> dict[str, list[str]]:
    """
    Runs all OHLCV batch validations and returns a structured report.

    Args:
        df: Raw OHLCV DataFrame with columns ``date``, ``open``, ``high``,
            ``low``, ``close``, ``volume``.
        expected_freq: Expected candle frequency (e.g. ``"1h"``).
        spike_z_threshold: Z-score threshold for price spike detection.
        raise_on_error: If True, raises ValueError when any issues are found.

    Returns:
        Dictionary with keys ``"duplicates"``, ``"gaps"``, ``"spikes"``,
        each containing a list of warning strings (empty if no issues).
    """
    report: dict[str, list[str]] = {
        "duplicates": check_duplicate_timestamps(df),
        "gaps": check_missing_candles(df, expected_freq=expected_freq),
        "spikes": check_price_spikes(df, z_score_threshold=spike_z_threshold),
    }

    total_issues = sum(len(v) for v in report.values())
    if total_issues:
        for category, messages in report.items():
            for msg in messages:
                logger.warning("[validator:%s] %s", category, msg)

    if raise_on_error and total_issues:
        raise ValueError(
            f"OHLCV batch validation failed with {total_issues} issue(s). "
            "Check logs for details."
        )

    return report
