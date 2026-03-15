import numpy as np
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple

class RegimeHMM:
    """
    Hidden Markov Model (HMM) for detecting and transitioning between market regimes
    based on spectral features and momentum indicators.
    """
    def __init__(self, n_components: int = 3, random_state: int = 42, n_iter: int = 100):
        """
        Initializes the Gaussian HMM.

        Args:
            n_components: Number of hidden states (regimes).
            random_state: Random seed for reproducibility.
            n_iter: Maximum number of iterations to perform for EM algorithm.
        """
        self.n_components = n_components
        self.model = hmm.GaussianHMM(n_components=n_components, covariance_type="full", 
                                     n_iter=n_iter, random_state=random_state)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _prepare_features(self, dom_freqs: np.ndarray, rolling_returns: np.ndarray) -> np.ndarray:
        """
        Combines and reformats input series into a 2D feature array.
        """
        return np.column_stack((dom_freqs, rolling_returns))

    def fit_predict(self, dom_freqs: np.ndarray, rolling_returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fits the HMM model and decodes the most likely sequence of regimes.

        Args:
            dom_freqs: Array of dominant frequencies.
            rolling_returns: Array of rolling normalized returns.

        Returns:
            Tuple of:
                - Regime labels (array of ints, 0 to n_components - 1)
                - State probabilities for each observation
        """
        features = self._prepare_features(dom_freqs, rolling_returns)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(features)
        
        # Fit the model
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        # Decode the most likely sequence of hidden states
        labels = self.model.predict(X_scaled)
        # Posterior probabilities of the states
        probs = self.model.predict_proba(X_scaled)
        
        return labels, probs

    def predict(self, dom_freqs: np.ndarray, rolling_returns: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predicts regimes for new sequence of data based on fitted model.

        Args:
            dom_freqs: Hidden observation sequence (dominant frequencies)
            rolling_returns: Hidden observation sequence (returns)

        Returns:
            Tuple of predicted regime labels and probabilities.
        """
        if not self.is_fitted:
            raise ValueError("RegimeHMM must be fitted before calling predict().")
            
        features = self._prepare_features(dom_freqs, rolling_returns)
        X_scaled = self.scaler.transform(features)
        
        labels = self.model.predict(X_scaled)
        probs = self.model.predict_proba(X_scaled)
        
        return labels, probs

    def get_transition_matrix(self) -> np.ndarray:
        """
        Returns the transition probability matrix between regimes.
        """
        if not self.is_fitted:
            raise ValueError("RegimeHMM must be fitted to retrieve transition matrix.")
        return self.model.transmat_
