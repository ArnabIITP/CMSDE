# API Contract

## Crypto Market Spectral Decomposition Engine – REST API

**Base URL:** `http://localhost:8000`  
**Version:** `1.0.0`  
**Content-Type:** `application/json`

---

## Endpoints

### `GET /health`
Returns the current health status of the API service.

**Response** `200 OK`
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T12:00:00Z",
  "version": "1.0.0"
}
```

---

### `GET /features/spectral`
Retrieves the latest spectral features for a given symbol and timeframe.

**Query Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `symbol` | string | `BTC/USDT` | Trading pair (e.g. `BTC/USDT`) |
| `timeframe` | string | `1h` | Candle timeframe (e.g. `1h`, `4h`, `1d`) |

**Response** `200 OK`
```json
{
  "symbol": "BTC/USDT",
  "timestamp": "2024-01-15T12:00:00Z",
  "dominant_frequency": 0.045,
  "dominant_amplitude": 15200.5,
  "volatility": 0.025,
  "band_power_low": 0.12,
  "band_power_mid": 0.35,
  "band_power_high": 0.53,
  "spectral_entropy": 0.68
}
```

**Error Responses**
- `400 Bad Request` – invalid symbol or timeframe
- `503 Service Unavailable` – upstream data source unavailable

---

### `GET /regimes/current`
Returns the current market regime prediction for a given symbol.

**Query Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `symbol` | string | `BTC/USDT` | Trading pair |
| `timeframe` | string | `1h` | Candle timeframe |

**Response** `200 OK`
```json
{
  "symbol": "BTC/USDT",
  "timestamp": "2024-01-15T12:00:00Z",
  "regime_label": 0,
  "regime_name": "Trend",
  "confidence": 0.87
}
```

**Regime Labels**

| Label | Name | Description |
|-------|------|-------------|
| `0` | Trend | Sustained directional price movement |
| `1` | Mean-Reverting | Price oscillates around a mean |
| `2` | High-Volatility Transition | Rapid regime change in progress |

---

### `GET /regimes/historical`
Returns a timeline of historical regime labels for backtesting or charting.

**Query Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `symbol` | string | `BTC/USDT` | Trading pair |
| `limit` | integer | `100` | Max number of historical periods to return |

**Response** `200 OK`
```json
{
  "symbol": "BTC/USDT",
  "timeline": [
    {
      "symbol": "BTC/USDT",
      "timestamp": "2024-01-15T11:00:00Z",
      "regime_label": 1,
      "regime_name": "Mean-Reverting",
      "confidence": 0.74
    }
  ]
}
```

---

### `GET /signals/latest`
Returns the latest actionable trading signal derived from regime and spectral analysis.

**Query Parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `symbol` | string | `BTC/USDT` | Trading pair |
| `timeframe` | string | `1h` | Candle timeframe |

**Response** `200 OK`
```json
{
  "symbol": "BTC/USDT",
  "timestamp": "2024-01-15T12:00:00Z",
  "signal_type": "Trend Alignment",
  "regime_label": 0,
  "regime_name": "Trend",
  "confidence": 0.82,
  "description": "Price is in sustained directional trend; momentum strategies favored.",
  "changepoint_detected": false
}
```

**Signal Types**

| Signal | Regime | Description |
|--------|--------|-------------|
| `Trend Alignment` | 0 | Momentum strategies favored |
| `Mean-Reversion Fading` | 1 | Mean-reversion strategies favored |
| `Volatility Breakout` | 2 | Exercise caution or trade breakout |
| `No Signal` | any | Confidence below threshold |

---

## Error Format

All errors follow this structure:
```json
{
  "detail": "Human-readable error message"
}
```
