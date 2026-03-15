import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

# Initialize FastAPI application
app = FastAPI(
    title="Crypto Spectral Decomposition Engine API",
    description="API for accessing spectral features and market regimes derived from crypto OHLCV data.",
    version="1.0.0"
)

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
    """
    # TODO: Connect to Feature Store or compute on the fly using src/spectral_engine/spectral/fft.py
    
    # Returning a mock response for now
    return SpectralFeatureResponse(
        symbol=symbol,
        timestamp=datetime.utcnow(),
        dominant_frequency=0.045, # e.g., ~22 hours cycle length
        dominant_amplitude=15200.5,
        volatility=0.025
    )

@app.get("/regimes/current", response_model=RegimePredictionResponse, tags=["Regimes"])
async def get_current_regime(
    symbol: str = Query("BTC/USDT", description="Trading pair symbol (e.g., BTC/USDT)"),
    timeframe: str = Query("1h", description="Candle timeframe (e.g., 1h, 4h, 1d)")
):
    """
    Retrieves the current market regime prediction (e.g., Trend, Mean-Reverting) 
    using the latest spectral features.
    """
    # TODO: Query the latest features and put them through src/spectral_engine/regimes/clustering.py
    
    # Returning a mock response for now
    regime_map = {0: "Trend", 1: "Mean-Reverting", 2: "High-Volatility Transition"}
    mock_regime = 0
    
    return RegimePredictionResponse(
        symbol=symbol,
        timestamp=datetime.utcnow(),
        regime_label=mock_regime,
        regime_name=regime_map[mock_regime],
        confidence=0.87
    )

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
