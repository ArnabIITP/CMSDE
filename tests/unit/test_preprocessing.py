"""
Unit tests for preprocessing modules.
"""
import numpy as np
import pandas as pd
import pytest

from spectral_engine.preprocessing.cleaning import (
    remove_duplicates,
    fill_missing_candles,
    clip_price_spikes,
    clean_ohlcv,
)
from spectral_engine.preprocessing.transforms import (
    compute_log_returns,
    rolling_normalized_returns,
    standardize,
    minmax_normalize,
)
from spectral_engine.preprocessing.stationarity import adf_test, ensure_stationary


class TestCleaning:
    def test_remove_duplicates(self, sample_ohlcv_df):
        df_dupe = pd.concat([sample_ohlcv_df, sample_ohlcv_df.iloc[:5]], ignore_index=True)
        result = remove_duplicates(df_dupe)
        assert len(result) == len(sample_ohlcv_df)

    def test_fill_missing_candles(self, sample_ohlcv_df):
        df = sample_ohlcv_df.copy()
        # Drop a row to create a gap
        df = df.drop(index=10).reset_index(drop=True)
        result = fill_missing_candles(df, freq="1h", method="ffill")
        assert len(result) == len(sample_ohlcv_df)

    def test_clip_price_spikes(self, sample_ohlcv_df):
        df = sample_ohlcv_df.copy()
        df.loc[0, "close"] = df["close"].mean() * 50
        result = clip_price_spikes(df, z_score_threshold=5.0)
        assert result["close"].max() < df["close"].max()

    def test_clean_ohlcv(self, sample_ohlcv_df):
        result = clean_ohlcv(sample_ohlcv_df)
        assert "date" in result.columns
        assert "close" in result.columns
        assert not result["close"].isna().any()


class TestTransforms:
    def test_compute_log_returns(self, sample_ohlcv_df):
        result = compute_log_returns(sample_ohlcv_df)
        assert "log_return" in result.columns
        assert pd.isna(result["log_return"].iloc[0])  # First row has no prior price

    def test_rolling_normalized_returns(self, sample_ohlcv_df):
        df = compute_log_returns(sample_ohlcv_df)
        result = rolling_normalized_returns(df, window=32)
        assert len(result) == len(df)

    def test_standardize(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = standardize(arr)
        assert abs(result.mean()) < 1e-10
        assert abs(result.std() - 1.0) < 1e-6  # Relax tolerance for floating-point

    def test_minmax_normalize(self):
        arr = np.array([0.0, 5.0, 10.0])
        result = minmax_normalize(arr)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)


class TestStationarity:
    def test_adf_stationary_series(self, sample_returns):
        result = adf_test(sample_returns.values)
        assert isinstance(result.is_stationary, bool)
        assert isinstance(result.p_value, float)
        assert 0.0 <= result.p_value <= 1.0

    def test_ensure_stationary_white_noise(self):
        np.random.seed(99)
        series = np.random.randn(200)
        result, n_diffs = ensure_stationary(series)
        assert n_diffs == 0
        assert isinstance(result, np.ndarray)
