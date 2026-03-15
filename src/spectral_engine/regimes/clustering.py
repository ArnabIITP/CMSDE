import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple

class RegimeClusterer:
    """
    Unsupervised KMeans-based clusterer to detect market regimes 
    using spectral features (dominant frequencies) and price momentum (rolling returns).
    """
    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        """
        Initializes the RegimeClusterer.
        
        Args:
            n_clusters: Number of market regimes to detect (e.g., trend, mean-reverting, transition).
            random_state: Random state for KMeans reproducibility.
        """
        self.n_clusters = n_clusters
        # Using n_init='auto' to silence warnings in recent sklearn versions
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init='auto')
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _prepare_features(self, dom_freqs: np.ndarray, rolling_returns: np.ndarray, dom_amps: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Combines and reformats input series into a 2D feature array.
        """
        features = np.column_stack((dom_freqs, rolling_returns))
        if dom_amps is not None:
             features = np.column_stack((features, dom_amps))
        return features

    def fit_predict(self, dom_freqs: np.ndarray, rolling_returns: np.ndarray, dom_amps: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Fits the clustering model and predicts regime labels for the provided historical data.

        Args:
            dom_freqs: Array of dominant frequencies from the FFT module.
            rolling_returns: Array of rolling normalized returns.
            dom_amps: Optional array of dominant amplitudes.

        Returns:
            Regime labels (array of ints, 0 to n_clusters - 1)
        """
        features = self._prepare_features(dom_freqs, rolling_returns, dom_amps)
        
        # Scale features to zero mean and unit variance for standardized clustering
        X_scaled = self.scaler.fit_transform(features)
        
        # Fit model and predict
        labels = self.model.fit_predict(X_scaled)
        self.is_fitted = True
        
        return labels

    def predict(self, dom_freqs: np.ndarray, rolling_returns: np.ndarray, dom_amps: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predicts regime labels for new incoming streaming data.

        Args:
            dom_freqs: Unseen incoming dominant frequencies
            rolling_returns: Unseen incoming rolling normalized returns
            dom_amps: Unseen incoming dominant amplitudes

        Returns:
            Predicted regime labels using the pre-fitted cluster centroids.
        """
        if not self.is_fitted:
            raise ValueError("RegimeClusterer must be fitted with historical data before calling predict().")
            
        features = self._prepare_features(dom_freqs, rolling_returns, dom_amps)
        
        X_scaled = self.scaler.transform(features)
        return self.model.predict(X_scaled)

    def get_cluster_centers(self) -> np.ndarray:
        """Returns the unscaled centroids of the clusters for interpretability."""
        if not self.is_fitted:
            raise ValueError("RegimeClusterer must be fitted before fetching centers.")
        # Inverse transform the scaled centers to get them in original feature space
        return self.scaler.inverse_transform(self.model.cluster_centers_)
