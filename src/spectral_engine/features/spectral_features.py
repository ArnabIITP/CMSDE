"""
Computation of spectral features: band power ratios, spectral entropy,
and phase coherence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Band Power Ratios
# ---------------------------------------------------------------------------

def band_power_ratio(
    power: np.ndarray,
    freq_grid: np.ndarray,
    low_band: tuple[float, float] = (0.0, 0.05),
    mid_band: tuple[float, float] = (0.05, 0.15),
    high_band: tuple[float, float] = (0.15, 0.5),
) -> dict[str, float]:
    """
    Computes the fractional power in each frequency band relative to total power.

    Args:
        power: 1-D array of spectral power values (length ``n_freqs``).
        freq_grid: 1-D array of frequencies corresponding to ``power``.
        low_band: (min, max) frequency for the low band (default: long cycles).
        mid_band: (min, max) frequency for the mid band.
        high_band: (min, max) frequency for the high band (default: short cycles).

    Returns:
        Dictionary with keys ``"low"``, ``"mid"``, ``"high"`` each containing
        the fraction of total power in that band.
    """
    total = power.sum() + 1e-12

    def band_sum(band: tuple[float, float]) -> float:
        mask = (freq_grid >= band[0]) & (freq_grid <= band[1])
        return float(power[mask].sum())

    return {
        "low": band_sum(low_band) / total,
        "mid": band_sum(mid_band) / total,
        "high": band_sum(high_band) / total,
    }


# ---------------------------------------------------------------------------
# Spectral Entropy
# ---------------------------------------------------------------------------

def spectral_entropy(
    power: np.ndarray,
    normalize: bool = True,
) -> float:
    """
    Computes the Shannon entropy of the normalised power spectrum.

    High entropy → power spread across many frequencies (noisy / mean-reverting).
    Low entropy  → power concentrated in few frequencies (trend / cyclical).

    Args:
        power: 1-D array of spectral power values.
        normalize: If True, divides by ``log(N)`` so the result is in [0, 1].

    Returns:
        Spectral entropy as a float in [0, 1] (if normalised) or in [0, log N].
    """
    p = power + 1e-12
    p = p / p.sum()
    entropy = -np.sum(p * np.log(p))
    if normalize:
        entropy /= np.log(len(p))
    return float(entropy)


# ---------------------------------------------------------------------------
# Phase Coherence
# ---------------------------------------------------------------------------

def phase_coherence(
    signal_a: np.ndarray,
    signal_b: np.ndarray,
    window: int = 64,
) -> float:
    """
    Estimates the mean phase coherence between two return series using a
    sliding window FFT approach.

    Phase coherence measures how consistently the two signals share the same
    dominant frequency phase across time. A value close to 1 indicates the
    signals move in phase (co-movement); close to 0 indicates de-coupling.

    Args:
        signal_a: 1-D return series (e.g. BTC log-returns).
        signal_b: 1-D return series of the same length (e.g. ETH log-returns).
        window: Window length for each FFT segment (default: 64).

    Returns:
        Mean phase coherence in [0, 1].
    """
    n = min(len(signal_a), len(signal_b))
    signal_a = np.asarray(signal_a[:n], dtype=float)
    signal_b = np.asarray(signal_b[:n], dtype=float)

    coherences: list[float] = []
    for start in range(0, n - window + 1, window // 2):
        seg_a = signal_a[start : start + window]
        seg_b = signal_b[start : start + window]
        fft_a = np.fft.rfft(seg_a)
        fft_b = np.fft.rfft(seg_b)
        cross = fft_a * np.conj(fft_b)
        coherence = np.abs(cross.mean()) / (
            np.sqrt(np.abs(fft_a ** 2).mean() * np.abs(fft_b ** 2).mean()) + 1e-12
        )
        coherences.append(float(coherence))

    return float(np.mean(coherences)) if coherences else 0.0
