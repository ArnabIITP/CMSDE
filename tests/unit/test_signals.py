"""
Unit tests for signal generation modules.
"""
from datetime import datetime, timezone

import numpy as np
import pytest

from spectral_engine.signals.signal_rules import (
    evaluate_signal,
    TradingSignal,
    SIGNAL_DESCRIPTIONS,
)
from spectral_engine.signals.confidence import (
    softmax_confidence,
    distance_to_confidence,
    hmm_posterior_confidence,
    aggregate_confidence,
)


class TestSignalRules:
    def _ts(self) -> datetime:
        return datetime(2024, 1, 15, tzinfo=timezone.utc)

    def test_trend_signal(self):
        signal = evaluate_signal(
            timestamp=self._ts(),
            symbol="BTC/USDT",
            regime_label=0,
            regime_name="Trend",
            confidence=0.9,
            changepoint_detected=False,
        )
        assert signal.signal_type == "Trend Alignment"

    def test_mean_reversion_signal(self):
        signal = evaluate_signal(
            timestamp=self._ts(),
            symbol="ETH/USDT",
            regime_label=1,
            regime_name="Mean-Reverting",
            confidence=0.75,
            changepoint_detected=False,
        )
        assert signal.signal_type == "Mean-Reversion Fading"

    def test_volatility_breakout_signal(self):
        signal = evaluate_signal(
            timestamp=self._ts(),
            symbol="SOL/USDT",
            regime_label=2,
            regime_name="High-Volatility Transition",
            confidence=0.8,
            changepoint_detected=True,
        )
        assert signal.signal_type == "Volatility Breakout"

    def test_low_confidence_gives_no_signal(self):
        signal = evaluate_signal(
            timestamp=self._ts(),
            symbol="BTC/USDT",
            regime_label=0,
            regime_name="Trend",
            confidence=0.3,  # Below threshold
            changepoint_detected=False,
            min_confidence=0.65,
        )
        assert signal.signal_type == "No Signal"

    def test_description_is_non_empty(self):
        signal = evaluate_signal(
            timestamp=self._ts(),
            symbol="BTC/USDT",
            regime_label=0,
            regime_name="Trend",
            confidence=0.9,
            changepoint_detected=False,
        )
        assert len(signal.description) > 0


class TestConfidence:
    def test_softmax_confidence_argmax(self):
        label, conf = softmax_confidence(np.array([1.0, 3.0, 2.0]))
        assert label == 1
        assert 0.0 < conf <= 1.0

    def test_distance_to_confidence(self):
        distances = np.array([1.0, 0.2, 2.0])
        label, conf = distance_to_confidence(distances)
        assert label == 1  # Closest centroid
        assert 0.0 < conf <= 1.0

    def test_hmm_posterior_confidence(self):
        posterior = np.array([0.1, 0.7, 0.2])
        label, conf = hmm_posterior_confidence(posterior)
        assert label == 1
        assert conf == pytest.approx(0.7)

    def test_aggregate_confidence_clamped(self):
        conf = aggregate_confidence(0.95, changepoint_boost=0.2)
        assert conf == pytest.approx(1.0)

    def test_aggregate_confidence_entropy_penalty(self):
        conf = aggregate_confidence(
            0.8, spectral_entropy=0.95, entropy_penalty_threshold=0.85, entropy_penalty=0.1
        )
        assert conf == pytest.approx(0.7)
