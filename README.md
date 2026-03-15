# Crypto Market Spectral Decomposition Engine

A production-grade Python analytics engine that performs robust spectral decomposition and regime clustering on cryptocurrency markets. This repository discovers hidden cyclic behaviors, decodes dominant period lengths, and extracts market regimes to aid quant strategies and systematic traders.

## Key Features

- **Multi-Exchange Ingestion**: Seamless robust data retrieval from Binance, etc. (via `ccxt`) and traditional markets (via `yfinance`).
- **Rolling Spectral Analysis**: Computes the FFT over rolling windows of normalized log returns to track how cycle frequencies evolve over time.
- **Regime Detection**: Unsupervised machine learning models (K-Means & Hidden Markov Models) natively classify market states (e.g., trend, mean-reversion, transition) using spectral features.
- **Analytics Dashboard**: Lightweight, interactive Streamlit frontend with Cinematic 3D Plotly surfaces showing time-frequency-power relationships.
- **REST APIs**: FastAPI backend logic serving spectral features and regime predictions for external quant infrastructure integrations.

## 🏗 Repository Structure

```text
crypto-spectral-engine/
├── .gitignore
├── README.md
├── requirements.txt
└── src/
    └── spectral_engine/
        ├── api/                # FastAPI Endpoints for signal generation
        ├── dashboard/          # Streamlit Interactive UI
        ├── ingestion/          # Data fetchers and stream consumers
        ├── regimes/            # Unsupervised HMM / Clustering models
        ├── spectral/           # FFT and signal processing mathematics
        ├── features/           # Spectral feature engineering
        └── utils/              # Application-wide utilities
```

## 🚀 Quickstart

**1. Create virtual environment and install dependencies**
```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Unix/macOS
source venv/bin/activate

pip install -r requirements.txt
```

**2. Launch the Visual Analytics Dashboard**
Visualize rolling spectral surfaces, logs, and dominant frequencies.
```bash
streamlit run src/spectral_engine/dashboard/app.py
```

**3. Launch the API Server**
Serve the regime models and features via REST endpoints.
```bash
uvicorn src.spectral_engine.api.main:app --reload
```
You can view the interactive swagger docs at `http://127.0.0.1:8000/docs`.

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
