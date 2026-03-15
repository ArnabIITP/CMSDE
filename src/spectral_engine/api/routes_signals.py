"""
Signals API routes for the CMSDE.

Exposes endpoints for actionable trading signals derived from regime
detection and spectral analysis.
"""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter(prefix="/signals", tags=["Signals"])


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class SignalResponse(BaseModel):
    symbol: str
    timestamp: datetime
    signal_type: str
    regime_label: int
    regime_name: str
    confidence: float
    description: str
    changepoint_detected: bool


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@router.get("/latest", response_model=SignalResponse)
async def get_latest_signal(
    symbol: str = Query("BTC/USDT", description="Trading pair symbol (e.g., BTC/USDT)"),
    timeframe: str = Query("1h", description="Candle timeframe (e.g., 1h, 4h, 1d)"),
) -> SignalResponse:
    """
    Returns the latest actionable trading signal derived from regime
    detection and spectral analysis for the specified asset.

    The signal is computed on-the-fly using the full pipeline:
    data fetch → preprocessing → FFT → KMeans regime detection → signal rules.
    """
    try:
        import numpy as np
        import pandas as pd
        from spectral_engine.ingestion.exchange_clients import fetch_yfinance
        from spectral_engine.preprocessing.cleaning import clean_ohlcv
        from spectral_engine.preprocessing.transforms import compute_log_returns
        from spectral_engine.regimes.regime_service import RegimeService
        from spectral_engine.features.feature_builder import build_latest_features
        from spectral_engine.signals.signal_rules import evaluate_signal

        yf_symbol = symbol.replace("/", "-")
        df = fetch_yfinance(yf_symbol, period="60d", interval="1h")
        df = clean_ohlcv(df)
        df = compute_log_returns(df)

        if len(df) < 130:
            raise HTTPException(
                status_code=503,
                detail=f"Insufficient data for {symbol}: only {len(df)} candles available.",
            )

        service = RegimeService(model_type="kmeans", window=128)
        regime = service.fit_predict(df)
        features = build_latest_features(df, window=128)
        signal = evaluate_signal(
            timestamp=regime.timestamp,
            symbol=symbol,
            regime_label=regime.regime_label,
            regime_name=regime.regime_name,
            confidence=regime.confidence,
            changepoint_detected=regime.changepoint_detected,
            spectral_entropy=features.get("spectral_entropy"),
        )

        return SignalResponse(
            symbol=symbol,
            timestamp=signal.timestamp,
            signal_type=signal.signal_type,
            regime_label=signal.regime_label,
            regime_name=signal.regime_name,
            confidence=signal.confidence,
            description=signal.description,
            changepoint_detected=signal.changepoint_detected,
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Signal computation failed: {exc}",
        ) from exc
