"""
Pipeline job definitions for the Crypto Market Spectral Decomposition Engine.

Each function is a self-contained job that can be triggered manually,
scheduled via a cron runner, or dispatched through a task queue.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from spectral_engine.ingestion.exchange_clients import fetch_ccxt, fetch_yfinance
from spectral_engine.ingestion.validators import validate_ohlcv_batch
from spectral_engine.preprocessing.cleaning import clean_ohlcv
from spectral_engine.preprocessing.transforms import compute_log_returns
from spectral_engine.features.feature_builder import build_latest_features
from spectral_engine.features.feature_store import FeatureStore
from spectral_engine.regimes.regime_service import RegimeService, RegimeResult
from spectral_engine.signals.signal_rules import evaluate_signal, TradingSignal

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Individual job steps
# ---------------------------------------------------------------------------

def ingest_ohlcv(
    symbol: str,
    exchange_name: str = "binance",
    limit: int = 1000,
    use_yfinance: bool = False,
) -> pd.DataFrame:
    """
    Ingests raw OHLCV data from the configured exchange.

    Args:
        symbol: Trading pair (e.g. ``"BTC/USDT"``).
        exchange_name: ccxt exchange id (ignored when ``use_yfinance=True``).
        limit: Maximum number of candles to fetch.
        use_yfinance: If True, use yfinance instead of ccxt.

    Returns:
        Raw OHLCV DataFrame.
    """
    logger.info("Ingesting OHLCV for %s (yfinance=%s)", symbol, use_yfinance)
    if use_yfinance:
        yf_symbol = symbol.replace("/", "-")
        df = fetch_yfinance(yf_symbol, period="90d", interval="1h")
    else:
        df = fetch_ccxt(symbol, exchange_name, limit=limit)
    return df


def validate_and_clean(
    df: pd.DataFrame,
    freq: str = "1h",
) -> pd.DataFrame:
    """
    Validates and cleans a raw OHLCV DataFrame.

    Args:
        df: Raw OHLCV DataFrame.
        freq: Expected candle frequency.

    Returns:
        Cleaned OHLCV DataFrame.
    """
    report = validate_ohlcv_batch(df, expected_freq=freq)
    total_issues = sum(len(v) for v in report.values())
    if total_issues:
        logger.warning("Validation found %d issue(s); proceeding with cleaning.", total_issues)
    return clean_ohlcv(df, freq=freq)


def compute_and_store_features(
    df: pd.DataFrame,
    symbol: str,
    window: int = 128,
    feature_store: FeatureStore | None = None,
) -> dict[str, Any]:
    """
    Computes the latest spectral features and optionally persists them.

    Args:
        df: Cleaned OHLCV DataFrame.
        symbol: Trading pair identifier (used as the feature store key).
        window: FFT window size.
        feature_store: Optional FeatureStore instance for persistence.

    Returns:
        Dictionary of computed features.
    """
    features = build_latest_features(df, window=window)
    if feature_store is not None:
        features_df = pd.DataFrame([features]).set_index("timestamp")
        feature_store.save(symbol, features_df)
    return features


def run_regime_inference(
    df: pd.DataFrame,
    model_type: str = "kmeans",
    n_regimes: int = 3,
    window: int = 128,
) -> RegimeResult:
    """
    Runs the regime detection pipeline on the provided OHLCV data.

    Args:
        df: Cleaned OHLCV DataFrame.
        model_type: ``"kmeans"`` or ``"hmm"``.
        n_regimes: Number of regimes.
        window: FFT rolling window.

    Returns:
        RegimeResult for the latest observation.
    """
    service = RegimeService(
        model_type=model_type,  # type: ignore[arg-type]
        n_regimes=n_regimes,
        window=window,
    )
    return service.fit_predict(df)


def generate_signal(
    regime: RegimeResult,
    symbol: str,
    spectral_entropy: float | None = None,
    min_confidence: float = 0.65,
) -> TradingSignal:
    """
    Generates a TradingSignal from a regime prediction.

    Args:
        regime: Output from ``run_regime_inference``.
        symbol: Trading pair.
        spectral_entropy: Optional spectral entropy for rule evaluation.
        min_confidence: Minimum confidence to emit a non-null signal.

    Returns:
        TradingSignal object.
    """
    return evaluate_signal(
        timestamp=regime.timestamp,
        symbol=symbol,
        regime_label=regime.regime_label,
        regime_name=regime.regime_name,
        confidence=regime.confidence,
        changepoint_detected=regime.changepoint_detected,
        spectral_entropy=spectral_entropy,
        min_confidence=min_confidence,
    )


# ---------------------------------------------------------------------------
# Composite pipeline jobs
# ---------------------------------------------------------------------------

def run_hourly_pipeline(
    symbol: str = "BTC/USDT",
    exchange_name: str = "binance",
    use_yfinance: bool = False,
    window: int = 128,
    model_type: str = "kmeans",
    feature_store: FeatureStore | None = None,
) -> dict[str, Any]:
    """
    Full hourly pipeline: ingest → validate/clean → features → regimes → signals.

    Designed to be called by the scheduler once per hour.

    Args:
        symbol: Trading pair.
        exchange_name: ccxt exchange id.
        use_yfinance: Whether to use yfinance for ingestion.
        window: FFT rolling window size.
        model_type: Regime model type (``"kmeans"`` or ``"hmm"``).
        feature_store: Optional FeatureStore for feature persistence.

    Returns:
        Dictionary with keys ``"features"``, ``"regime"``, and ``"signal"``.
    """
    logger.info(
        "Starting hourly pipeline for %s at %s",
        symbol,
        datetime.now(tz=timezone.utc).isoformat(),
    )

    df = ingest_ohlcv(symbol, exchange_name=exchange_name, use_yfinance=use_yfinance)
    df = validate_and_clean(df)
    df = compute_log_returns(df)

    features = compute_and_store_features(
        df, symbol=symbol, window=window, feature_store=feature_store
    )
    regime = run_regime_inference(df, model_type=model_type, window=window)
    signal = generate_signal(
        regime,
        symbol=symbol,
        spectral_entropy=features.get("spectral_entropy"),
    )

    logger.info(
        "Pipeline complete: regime=%s confidence=%.2f signal=%s",
        regime.regime_name,
        regime.confidence,
        signal.signal_type,
    )

    return {
        "features": features,
        "regime": regime,
        "signal": signal,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = run_hourly_pipeline(symbol="BTC/USDT", use_yfinance=True)
    print(result["signal"])
