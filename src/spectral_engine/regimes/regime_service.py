"""
Regime service: orchestrates feature fetching, model inference, and label generation.

Provides a single ``RegimeService`` class that ties together the KMeans/HMM
models with the feature pipeline to produce regime labels and confidence scores.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd

from spectral_engine.features.feature_builder import build_rolling_features
from spectral_engine.preprocessing.transforms import compute_log_returns, rolling_normalized_returns
from spectral_engine.spectral.fft import rolling_fft
from spectral_engine.regimes.clustering import RegimeClusterer
from spectral_engine.regimes.hmm import RegimeHMM
from spectral_engine.regimes.changepoint import detect_changepoints

logger = logging.getLogger(__name__)

REGIME_NAMES: dict[int, str] = {
    0: "Trend",
    1: "Mean-Reverting",
    2: "High-Volatility Transition",
}


@dataclass
class RegimeResult:
    """Holds the output of a single regime inference call."""

    timestamp: datetime
    regime_label: int
    regime_name: str
    confidence: float
    changepoint_detected: bool
    all_labels: np.ndarray = field(repr=False)
    all_confidences: np.ndarray = field(repr=False)


class RegimeService:
    """
    Orchestrates the full regime detection pipeline.

    Args:
        model_type: Which model to use for regime inference
            (``"kmeans"`` or ``"hmm"``).
        n_regimes: Number of regimes to detect.
        window: Rolling FFT window size.
        smoothing: Whether to apply Gaussian smoothing in the FFT step.
        cp_window: Change-point detection window.
        cp_threshold: KL-divergence threshold for change-point flagging.
        changepoint_confidence_boost: Confidence added when a changepoint
            is detected at the latest observation.
    """

    def __init__(
        self,
        model_type: Literal["kmeans", "hmm"] = "kmeans",
        n_regimes: int = 3,
        window: int = 128,
        smoothing: bool = True,
        cp_window: int = 30,
        cp_threshold: float = 0.5,
        changepoint_confidence_boost: float = 0.15,
    ) -> None:
        self.model_type = model_type
        self.n_regimes = n_regimes
        self.window = window
        self.smoothing = smoothing
        self.cp_window = cp_window
        self.cp_threshold = cp_threshold
        self.changepoint_confidence_boost = changepoint_confidence_boost
        self._is_fitted = False

        if model_type == "kmeans":
            self._model = RegimeClusterer(n_clusters=n_regimes)
        elif model_type == "hmm":
            self._model = RegimeHMM(n_components=n_regimes)
        else:
            raise ValueError(f"Unknown model_type: '{model_type}'. Choose 'kmeans' or 'hmm'.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_predict(self, df: pd.DataFrame) -> RegimeResult:
        """
        Fits the regime model on the full OHLCV history and returns the
        latest regime prediction.

        Args:
            df: Cleaned OHLCV DataFrame (must have at least ``window + 1`` rows).

        Returns:
            RegimeResult for the most recent observation.
        """
        dom_freqs, rolling_rets, dom_amps = self._extract_features(df)
        labels, confidences = self._fit_and_predict(dom_freqs, rolling_rets, dom_amps)
        return self._build_result(df, labels, confidences, rolling_rets)

    def predict_latest(self, df: pd.DataFrame) -> RegimeResult:
        """
        Predicts the regime for the latest observation using a pre-fitted model.

        Falls back to ``fit_predict`` if the model has not been fitted yet.

        Args:
            df: OHLCV DataFrame containing at least ``window`` rows.

        Returns:
            RegimeResult for the most recent observation.
        """
        if not self._is_fitted:
            logger.warning("Model not fitted. Running fit_predict instead.")
            return self.fit_predict(df)

        dom_freqs, rolling_rets, dom_amps = self._extract_features(df)
        if self.model_type == "kmeans":
            labels = self._model.predict(dom_freqs[-1:], rolling_rets[-1:], dom_amps[-1:])
            confidences = np.array([[1.0 if i == labels[0] else 0.0 for i in range(self.n_regimes)]])
        else:
            labels, confidences = self._model.predict(dom_freqs[-1:], rolling_rets[-1:])
        return self._build_result(df, labels, confidences, rolling_rets)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_features(
        self, df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if "log_return" not in df.columns:
            df = compute_log_returns(df)
        _, _, dom_freqs, dom_amps, _ = rolling_fft(
            df, window=self.window, fft_res=self.window, smoothing=self.smoothing
        )
        normed = rolling_normalized_returns(df, window=self.window)
        rolling_rets = normed.values[self.window - 1 :]

        dom_freqs_arr = np.array(dom_freqs)
        dom_amps_arr = np.array(dom_amps)
        min_len = min(len(dom_freqs_arr), len(rolling_rets))
        dom_freqs_arr = dom_freqs_arr[:min_len]
        rolling_rets = rolling_rets[:min_len]
        dom_amps_arr = dom_amps_arr[:min_len]

        # Drop rows with NaN values to ensure model compatibility
        valid = (
            ~np.isnan(dom_freqs_arr)
            & ~np.isnan(rolling_rets)
            & ~np.isnan(dom_amps_arr)
        )
        return dom_freqs_arr[valid], rolling_rets[valid], dom_amps_arr[valid]

    def _fit_and_predict(
        self,
        dom_freqs: np.ndarray,
        rolling_rets: np.ndarray,
        dom_amps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.model_type == "kmeans":
            labels = self._model.fit_predict(dom_freqs, rolling_rets, dom_amps)
            n = len(labels)
            # Use inverse-distance-to-centroid as a meaningful confidence measure
            features = self._model._prepare_features(dom_freqs, rolling_rets, dom_amps)
            X_scaled = self._model.scaler.transform(features)
            centers = self._model.model.cluster_centers_
            confidences = np.zeros((n, self.n_regimes))
            for i in range(n):
                dists = np.linalg.norm(X_scaled[i] - centers, axis=1)
                # Softmax over negative distances: closer = higher confidence
                neg_dists = -dists
                exp = np.exp(neg_dists - neg_dists.max())
                confidences[i] = exp / exp.sum()
        else:
            labels, confidences = self._model.fit_predict(dom_freqs, rolling_rets)
        self._is_fitted = True
        return labels, confidences

    def _build_result(
        self,
        df: pd.DataFrame,
        labels: np.ndarray,
        confidences: np.ndarray,
        rolling_rets: np.ndarray,
    ) -> RegimeResult:
        latest_label = int(labels[-1])
        latest_conf = float(confidences[-1].max())
        ts = df["date"].iloc[-1]
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()

        # Change-point boost
        cp_flags = detect_changepoints(
            rolling_rets, window=self.cp_window, threshold=self.cp_threshold
        )
        cp_detected = bool(cp_flags[-1]) if len(cp_flags) > 0 else False
        if cp_detected:
            latest_conf = min(1.0, latest_conf + self.changepoint_confidence_boost)
            logger.info("Changepoint detected at latest observation; confidence boosted.")

        return RegimeResult(
            timestamp=ts,
            regime_label=latest_label,
            regime_name=REGIME_NAMES.get(latest_label, str(latest_label)),
            confidence=latest_conf,
            changepoint_detected=cp_detected,
            all_labels=labels,
            all_confidences=confidences,
        )
