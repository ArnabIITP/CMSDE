"""
Signal rules: translate regime labels and spectral features into
actionable trading context.

Each rule maps a regime + spectral condition to a named signal type
with a human-readable description.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

SignalType = Literal[
    "Trend Alignment",
    "Mean-Reversion Fading",
    "Volatility Breakout",
    "No Signal",
]

REGIME_SIGNAL_MAP: dict[int, SignalType] = {
    0: "Trend Alignment",
    1: "Mean-Reversion Fading",
    2: "Volatility Breakout",
}

SIGNAL_DESCRIPTIONS: dict[SignalType, str] = {
    "Trend Alignment": (
        "Price is in a sustained directional trend. "
        "Momentum strategies (trend-following) are favored."
    ),
    "Mean-Reversion Fading": (
        "Price is oscillating around its mean with low spectral entropy. "
        "Mean-reversion strategies are favored."
    ),
    "Volatility Breakout": (
        "A regime transition is in progress with high spectral entropy. "
        "Exercise caution or trade the breakout with tight risk controls."
    ),
    "No Signal": (
        "Confidence is below the minimum threshold. "
        "No actionable context is available at this time."
    ),
}


@dataclass
class TradingSignal:
    """Represents a single actionable trading signal."""

    timestamp: datetime
    symbol: str
    signal_type: SignalType
    regime_label: int
    regime_name: str
    confidence: float
    description: str
    changepoint_detected: bool


def evaluate_signal(
    timestamp: datetime,
    symbol: str,
    regime_label: int,
    regime_name: str,
    confidence: float,
    changepoint_detected: bool,
    spectral_entropy: float | None = None,
    band_power_low: float | None = None,
    min_confidence: float = 0.65,
) -> TradingSignal:
    """
    Evaluates the current market state and produces a TradingSignal.

    Rules:
    - Confidence below ``min_confidence`` → ``"No Signal"``
    - Regime 0 (Trend) → ``"Trend Alignment"``
    - Regime 1 (Mean-Reverting) → ``"Mean-Reversion Fading"``
    - Regime 2 (High-Volatility Transition) → ``"Volatility Breakout"``

    Args:
        timestamp: UTC timestamp of the latest observation.
        symbol: Trading pair (e.g. ``"BTC/USDT"``).
        regime_label: Integer regime label (0, 1, or 2).
        regime_name: Human-readable regime name.
        confidence: Regime confidence score in [0, 1].
        changepoint_detected: Whether a changepoint was flagged.
        spectral_entropy: Optional spectral entropy (used for future rules).
        band_power_low: Optional low-band power ratio (used for future rules).
        min_confidence: Minimum confidence to emit a non-null signal.

    Returns:
        TradingSignal with all fields populated.
    """
    if confidence < min_confidence:
        signal_type: SignalType = "No Signal"
    else:
        signal_type = REGIME_SIGNAL_MAP.get(regime_label, "No Signal")

    description = SIGNAL_DESCRIPTIONS[signal_type]

    return TradingSignal(
        timestamp=timestamp,
        symbol=symbol,
        signal_type=signal_type,
        regime_label=regime_label,
        regime_name=regime_name,
        confidence=confidence,
        description=description,
        changepoint_detected=changepoint_detected,
    )
