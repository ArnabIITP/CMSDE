"""
Unit tests for regime detection modules.
"""
import numpy as np
import pandas as pd
import pytest

from spectral_engine.regimes.changepoint import (
    rolling_kl_divergence,
    detect_changepoints,
)
from spectral_engine.regimes.regime_service import RegimeService
from spectral_engine.preprocessing.transforms import compute_log_returns
from spectral_engine.preprocessing.cleaning import clean_ohlcv


class TestChangepoint:
    def test_kl_divergence_shape(self, sample_returns):
        kl = rolling_kl_divergence(sample_returns.values, window=20)
        assert len(kl) == len(sample_returns)

    def test_kl_divergence_non_negative(self, sample_returns):
        kl = rolling_kl_divergence(sample_returns.values, window=20)
        assert (kl >= 0).all()

    def test_detect_changepoints_returns_bool_array(self, sample_returns):
        flags = detect_changepoints(sample_returns.values, window=20, threshold=0.5)
        assert flags.dtype == bool
        assert len(flags) == len(sample_returns)


class TestRegimeService:
    def test_kmeans_fit_predict(self, sample_ohlcv_df):
        df = clean_ohlcv(sample_ohlcv_df)
        df = compute_log_returns(df)
        svc = RegimeService(model_type="kmeans", window=64, n_regimes=3)
        result = svc.fit_predict(df)
        assert result.regime_label in (0, 1, 2)
        assert 0.0 <= result.confidence <= 1.0
        assert result.regime_name != ""

    def test_hmm_fit_predict(self, sample_ohlcv_df):
        df = clean_ohlcv(sample_ohlcv_df)
        df = compute_log_returns(df)
        svc = RegimeService(model_type="hmm", window=64, n_regimes=3)
        result = svc.fit_predict(df)
        assert result.regime_label in (0, 1, 2)

    def test_invalid_model_type_raises(self):
        with pytest.raises(ValueError):
            RegimeService(model_type="invalid")  # type: ignore[arg-type]
