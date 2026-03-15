import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

from spectral_engine.api.routes_signals import router as signals_router

# Initialize FastAPI application
app = FastAPI(
    title="Crypto Spectral Decomposition Engine API",
    description="API for accessing spectral features and market regimes derived from crypto OHLCV data.",
    version="1.0.0"
)

# Register routers
app.include_router(signals_router)

# =====================================================================
# Pydantic Schemas (Request/Response Models)
# =====================================================================

class HealthCheckResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str

class SpectralFeatureResponse(BaseModel):
    symbol: str
    timestamp: datetime
    dominant_frequency: float
    dominant_amplitude: float
    volatility: float
    band_power_low: Optional[float] = None
    band_power_mid: Optional[float] = None
    band_power_high: Optional[float] = None
    spectral_entropy: Optional[float] = None
    
class RegimePredictionResponse(BaseModel):
    symbol: str
    timestamp: datetime
    regime_label: int
    regime_name: str
    confidence: float
    
class HistoricalRegimeResponse(BaseModel):
    symbol: str
    timeline: List[RegimePredictionResponse]

# =====================================================================
# API Endpoints
# =====================================================================

@app.get("/health", response_model=HealthCheckResponse, tags=["System"])
async def health_check():
    """Returns the health status of the API."""
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.utcnow(),
        version="1.0.0"
    )

@app.get("/features/spectral", response_model=SpectralFeatureResponse, tags=["Features"])
async def get_latest_spectral_features(
    symbol: str = Query("BTC/USDT", description="Trading pair symbol (e.g., BTC/USDT)"),
    timeframe: str = Query("1h", description="Candle timeframe (e.g., 1h, 4h, 1d)")
):
    """
    Retrieves the latest spectral features (dominant frequency, amplitude, etc.) 
    for the specified asset and timeframe.
    
    Computes features on-the-fly using the FFT engine and real market data.
    """
    try:
        from spectral_engine.ingestion.exchange_clients import fetch_yfinance
        from spectral_engine.preprocessing.cleaning import clean_ohlcv
        from spectral_engine.preprocessing.transforms import compute_log_returns
        from spectral_engine.features.feature_builder import build_latest_features

        yf_symbol = symbol.replace("/", "-")
        df = fetch_yfinance(yf_symbol, period="60d", interval="1h")
        df = clean_ohlcv(df)
        df = compute_log_returns(df)

        if len(df) < 130:
            raise HTTPException(
                status_code=503,
                detail=f"Insufficient data for {symbol}: only {len(df)} candles available.",
            )

        features = build_latest_features(df, window=128)
        return SpectralFeatureResponse(
            symbol=symbol,
            timestamp=features["timestamp"],
            dominant_frequency=features["dominant_frequency"],
            dominant_amplitude=features["dominant_amplitude"],
            volatility=features["volatility"],
            band_power_low=features.get("band_power_low"),
            band_power_mid=features.get("band_power_mid"),
            band_power_high=features.get("band_power_high"),
            spectral_entropy=features.get("spectral_entropy"),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Spectral feature computation failed: {exc}",
        ) from exc

@app.get("/regimes/current", response_model=RegimePredictionResponse, tags=["Regimes"])
async def get_current_regime(
    symbol: str = Query("BTC/USDT", description="Trading pair symbol (e.g., BTC/USDT)"),
    timeframe: str = Query("1h", description="Candle timeframe (e.g., 1h, 4h, 1d)")
):
    """
    Retrieves the current market regime prediction (e.g., Trend, Mean-Reverting) 
    using real spectral features and the KMeans/HMM regime models.
    """
    try:
        from spectral_engine.ingestion.exchange_clients import fetch_yfinance
        from spectral_engine.preprocessing.cleaning import clean_ohlcv
        from spectral_engine.preprocessing.transforms import compute_log_returns
        from spectral_engine.regimes.regime_service import RegimeService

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

        return RegimePredictionResponse(
            symbol=symbol,
            timestamp=regime.timestamp,
            regime_label=regime.regime_label,
            regime_name=regime.regime_name,
            confidence=regime.confidence,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Regime inference failed: {exc}",
        ) from exc

@app.get("/regimes/historical", response_model=HistoricalRegimeResponse, tags=["Regimes"])
async def get_historical_regimes(
    symbol: str = Query("BTC/USDT", description="Trading pair symbol (e.g., BTC/USDT)"),
    limit: int = Query(100, description="Number of historical periods to return")
):
    """
    Retrieves a timeline of historical regime transitions for backtesting or dashboard rendering.
    """
    # TODO: Fetch historical regime predictions from the data store.
    
    # Returning a mock response for now
    return HistoricalRegimeResponse(
        symbol=symbol,
        timeline=[]
    )

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
