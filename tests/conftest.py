"""
Shared pytest fixtures for the CMSDE test suite.
Available to all tests in unit/ and integration/ subdirectories.
"""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """Returns a synthetic OHLCV DataFrame with 200 hourly candles."""
    np.random.seed(42)
    n = 200
    timestamps = pd.date_range("2024-01-01", periods=n, freq="1h")
    close = 40000 + np.cumsum(np.random.randn(n) * 200)
    open_ = close + np.random.randn(n) * 50
    high = np.maximum(close, open_) + np.abs(np.random.randn(n) * 100)
    low = np.minimum(close, open_) - np.abs(np.random.randn(n) * 100)
    volume = np.abs(np.random.randn(n) * 1e6) + 5e5

    return pd.DataFrame(
        {
            "date": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


@pytest.fixture
def sample_returns(sample_ohlcv_df: pd.DataFrame) -> pd.Series:
    """Returns log-returns computed from the sample OHLCV fixture."""
    return np.log(sample_ohlcv_df["close"]).diff().dropna()


@pytest.fixture
def sample_dom_freqs(sample_ohlcv_df: pd.DataFrame) -> np.ndarray:
    """Returns a synthetic array of dominant frequencies (one per window)."""
    np.random.seed(0)
    n = len(sample_ohlcv_df) - 128
    return np.abs(np.random.randn(n) * 0.05) + 0.01


@pytest.fixture
def sample_dom_amps(sample_dom_freqs: np.ndarray) -> np.ndarray:
    """Returns a synthetic array of dominant amplitudes matching dom_freqs length."""
    np.random.seed(1)
    return np.abs(np.random.randn(len(sample_dom_freqs)) * 1000) + 500
