# Architecture Overview

## Crypto Market Spectral Decomposition Engine (CMSDE)

### System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Data Ingestion                        │
│  exchange_clients.py  │  stream_consumer.py  │ validators.py │
└───────────────────────────────┬─────────────────────────────┘
                                │ raw OHLCV
┌───────────────────────────────▼─────────────────────────────┐
│                      Preprocessing                           │
│        cleaning.py    │   transforms.py  │ stationarity.py   │
└───────────────────────────────┬─────────────────────────────┘
                                │ clean, stationary returns
┌───────────────────────────────▼─────────────────────────────┐
│                   Spectral Analysis                          │
│              fft.py          │          wavelet.py           │
└───────────────────────────────┬─────────────────────────────┘
                                │ spectral features
┌───────────────────────────────▼─────────────────────────────┐
│                   Feature Engineering                        │
│  feature_builder.py │ spectral_features.py │ feature_store.py│
└───────────────────────────────┬─────────────────────────────┘
                                │ derived signals
┌───────────────────────────────▼─────────────────────────────┐
│                   Regime Detection                           │
│   hmm.py │ clustering.py │ changepoint.py │ regime_service.py│
└───────────────────────────────┬─────────────────────────────┘
                                │ regime labels
┌───────────────────────────────▼─────────────────────────────┐
│                   Signal Generation                          │
│              signal_rules.py  │  confidence.py               │
└───────────────────────────────┬─────────────────────────────┘
                                │ actionable signals
┌───────────────────────────────▼─────────────────────────────┐
│                   API / Dashboard                            │
│     FastAPI (main.py, routes_signals.py) │ Streamlit (app.py)│
└─────────────────────────────────────────────────────────────┘
```

### Component Descriptions

| Component | File | Description |
|-----------|------|-------------|
| Exchange Clients | `ingestion/exchange_clients.py` | Fetches OHLCV from ccxt/yfinance |
| Stream Consumer | `ingestion/stream_consumer.py` | WebSocket mock for real-time OHLCV |
| Validators | `ingestion/validators.py` | Pydantic validators for OHLCV data quality |
| Cleaning | `preprocessing/cleaning.py` | Missing candle imputation and outlier handling |
| Transforms | `preprocessing/transforms.py` | Log-returns, scaling, normalization |
| Stationarity | `preprocessing/stationarity.py` | ADF tests before spectral analysis |
| FFT | `spectral/fft.py` | Rolling FFT and spectral surface computation |
| Wavelet | `spectral/wavelet.py` | Continuous Wavelet Transform (CWT) |
| Feature Builder | `features/feature_builder.py` | Orchestrates feature computation |
| Spectral Features | `features/spectral_features.py` | Band power, spectral entropy, phase coherence |
| Feature Store | `features/feature_store.py` | Parquet/SQLite persistence for features |
| HMM | `regimes/hmm.py` | Gaussian HMM for regime detection |
| Clustering | `regimes/clustering.py` | KMeans regime clustering |
| Changepoint | `regimes/changepoint.py` | KL-divergence based changepoint detection |
| Regime Service | `regimes/regime_service.py` | Orchestrates regime inference pipeline |
| Signal Rules | `signals/signal_rules.py` | Translates regimes to trading context |
| Confidence | `signals/confidence.py` | Computes signal confidence scores |
| Jobs | `orchestration/jobs.py` | Pipeline job definitions |
| Schedules | `orchestration/schedules.py` | Cron-like job scheduling |
| Logging | `utils/logging.py` | Structured JSON logging |
| Metrics | `utils/metrics.py` | Prometheus metric wrappers |

### Data Flow

1. **Ingestion**: OHLCV candles are fetched from exchanges or streamed via WebSocket.
2. **Validation**: Each batch is validated for missing candles, duplicate timestamps, and price spikes.
3. **Preprocessing**: Raw OHLCV is cleaned, log-returns are computed, and stationarity is verified.
4. **Spectral Analysis**: Rolling FFT and CWT are computed on stationary return series.
5. **Feature Extraction**: Band power ratios, spectral entropy, and phase coherence are derived.
6. **Regime Detection**: Features are fed to HMM or KMeans to assign a regime label.
7. **Changepoint Detection**: KL-divergence flags regime boundaries to boost confidence.
8. **Signal Generation**: Regime labels + spectral phases → actionable trading context.
9. **API/Dashboard**: Results exposed via FastAPI REST endpoints and Streamlit visualizations.

### Configuration

All configuration is stored in YAML files in the `configs/` directory:
- `configs/data_sources.yaml` – exchange and storage settings
- `configs/features.yaml` – FFT, wavelet, and feature parameters
- `configs/regimes.yaml` – HMM/KMeans model parameters
- `configs/alerts.yaml` – signal rules and notification settings

### Deployment

See `docker/docker-compose.yml` for a full-stack deployment including:
- FastAPI service (port 8000)
- Celery worker for scheduled pipeline jobs
- PostgreSQL database
