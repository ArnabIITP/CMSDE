"""
Confidence scoring for regime predictions and trading signals.

Provides utilities to calibrate raw model outputs (e.g. KMeans distances,
HMM posterior probabilities) into interpretable confidence scores.
"""
from __future__ import annotations

import numpy as np


def softmax_confidence(logits: np.ndarray) -> tuple[int, float]:
    """
    Converts raw logits (or distances negated) into a softmax probability
    and returns the argmax label and its confidence.

    Args:
        logits: 1-D array of raw scores per class (higher = more likely).

    Returns:
        Tuple of (predicted_label, confidence) where confidence is the
        softmax probability of the top class.
    """
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    label = int(np.argmax(probs))
    return label, float(probs[label])


def distance_to_confidence(
    distances: np.ndarray,
    temperature: float = 1.0,
) -> tuple[int, float]:
    """
    Converts cluster distances into a confidence score.

    Closer distances yield higher confidence.  The distance vector is
    negated and passed through a softmax with a temperature parameter
    for sharpness control.

    Args:
        distances: 1-D array of Euclidean distances to each cluster centroid.
        temperature: Controls sharpness; lower = sharper (default: 1.0).

    Returns:
        Tuple of (predicted_label, confidence).
    """
    logits = -distances / (temperature + 1e-10)
    return softmax_confidence(logits)


def hmm_posterior_confidence(posterior: np.ndarray) -> tuple[int, float]:
    """
    Extracts the predicted regime and confidence from HMM posterior probabilities.

    Args:
        posterior: 1-D array of posterior state probabilities (must sum to ~1).

    Returns:
        Tuple of (predicted_label, confidence).
    """
    label = int(np.argmax(posterior))
    return label, float(posterior[label])


def aggregate_confidence(
    model_confidence: float,
    spectral_entropy: float | None = None,
    changepoint_boost: float = 0.0,
    entropy_penalty_threshold: float = 0.85,
    entropy_penalty: float = 0.1,
) -> float:
    """
    Aggregates multiple confidence signals into a final score.

    Applies optional penalties for high spectral entropy (noisy market) and
    a boost when a changepoint has been recently detected.

    Args:
        model_confidence: Base confidence from the regime model [0, 1].
        spectral_entropy: Normalised spectral entropy [0, 1]; high values
            reduce confidence (default: None → no penalty applied).
        changepoint_boost: Additive boost if a changepoint was detected
            (default: 0.0).
        entropy_penalty_threshold: Entropy above which a penalty is applied.
        entropy_penalty: Fixed penalty subtracted when entropy is high.

    Returns:
        Final confidence score clamped to [0.0, 1.0].
    """
    conf = model_confidence + changepoint_boost

    if spectral_entropy is not None and spectral_entropy > entropy_penalty_threshold:
        conf -= entropy_penalty

    return float(np.clip(conf, 0.0, 1.0))
