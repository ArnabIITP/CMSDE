"""
Unit tests for ingestion validators.
"""
import pandas as pd
import pytest
from datetime import datetime, timedelta

from spectral_engine.ingestion.validators import (
    OHLCVRecord,
    check_duplicate_timestamps,
    check_missing_candles,
    check_price_spikes,
    validate_ohlcv_batch,
)


def test_ohlcv_record_valid():
    record = OHLCVRecord(
        date=datetime(2024, 1, 1),
        open=100.0,
        high=110.0,
        low=90.0,
        close=105.0,
        volume=1000.0,
    )
    assert record.close == 105.0


def test_ohlcv_record_invalid_price():
    with pytest.raises(ValueError):
        OHLCVRecord(
            date=datetime(2024, 1, 1),
            open=-1.0,  # negative price
            high=110.0,
            low=90.0,
            close=105.0,
            volume=1000.0,
        )


def test_check_duplicate_timestamps(sample_ohlcv_df):
    df_dupe = pd.concat([sample_ohlcv_df, sample_ohlcv_df.iloc[:3]], ignore_index=True)
    warnings = check_duplicate_timestamps(df_dupe)
    assert len(warnings) > 0


def test_check_no_duplicates(sample_ohlcv_df):
    warnings = check_duplicate_timestamps(sample_ohlcv_df)
    assert len(warnings) == 0


def test_check_missing_candles():
    dates = pd.date_range("2024-01-01", periods=10, freq="1h").tolist()
    dates.pop(5)  # Remove one candle to create a gap
    df = pd.DataFrame({"date": dates, "close": 100.0})
    warnings = check_missing_candles(df, expected_freq="1h")
    assert len(warnings) == 1
    assert "missing" in warnings[0].lower()


def test_check_price_spikes(sample_ohlcv_df):
    df = sample_ohlcv_df.copy()
    df.loc[50, "close"] = df["close"].mean() * 100  # Huge spike
    warnings = check_price_spikes(df, z_score_threshold=5.0)
    assert len(warnings) > 0


def test_validate_ohlcv_batch_clean(sample_ohlcv_df):
    report = validate_ohlcv_batch(sample_ohlcv_df)
    assert "duplicates" in report
    assert "gaps" in report
    assert "spikes" in report
    assert len(report["duplicates"]) == 0
