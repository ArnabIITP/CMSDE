"""
Continuous Wavelet Transform (CWT) for time-frequency analysis of crypto returns.

Uses PyWavelets (pywt) to compute the scalogram, instantaneous power, and
ridge (dominant scale) for a given return series.
"""
from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
import pywt

logger = logging.getLogger(__name__)


class WaveletResult(NamedTuple):
    """Container for CWT output."""

    coefficients: np.ndarray   # Complex coefficient matrix (n_scales × n_time)
    power: np.ndarray          # |coefficients|² (n_scales × n_time)
    scales: np.ndarray         # Array of scale values used
    frequencies: np.ndarray    # Pseudo-frequencies corresponding to each scale (Hz)
    ridge_scale: np.ndarray    # Dominant scale at each time step
    ridge_frequency: np.ndarray  # Dominant frequency at each time step


def compute_cwt(
    signal: np.ndarray,
    wavelet: str = "cmor1.5-1.0",
    num_scales: int = 64,
    dt: float = 1.0,
    min_scale: float = 1.0,
    max_scale: float = 128.0,
) -> WaveletResult:
    """
    Computes the Continuous Wavelet Transform of a 1-D signal.

    Scales are distributed logarithmically between ``min_scale`` and
    ``max_scale`` for uniform resolution across frequency bands.

    Args:
        signal: 1-D array of (normalised) returns or prices.
        wavelet: PyWavelets CWT-compatible wavelet name
            (default: ``"cmor1.5-1.0"`` – complex Morlet).
        num_scales: Number of scales to use (default: 64).
        dt: Sampling interval in the signal's native time unit (default: 1.0).
        min_scale: Minimum wavelet scale (default: 1.0).
        max_scale: Maximum wavelet scale (default: 128.0).

    Returns:
        WaveletResult named-tuple with coefficients, power, scales,
        frequencies, and ridge information.
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1:
        raise ValueError("signal must be 1-D.")

    scales = np.geomspace(min_scale, max_scale, num=num_scales)

    coefs, frequencies = pywt.cwt(signal, scales=scales, wavelet=wavelet, sampling_period=dt)
    power = np.abs(coefs) ** 2

    # Ridge: dominant scale at each time step
    ridge_idx = np.argmax(power, axis=0)
    ridge_scale = scales[ridge_idx]
    ridge_frequency = frequencies[ridge_idx]

    return WaveletResult(
        coefficients=coefs,
        power=power,
        scales=scales,
        frequencies=frequencies,
        ridge_scale=ridge_scale,
        ridge_frequency=ridge_frequency,
    )


def wavelet_band_power(
    power: np.ndarray,
    frequencies: np.ndarray,
    band: tuple[float, float],
) -> np.ndarray:
    """
    Computes the summed wavelet power within a frequency band over time.

    Args:
        power: Power matrix of shape ``(n_scales, n_time)`` from ``compute_cwt``.
        frequencies: 1-D array of pseudo-frequencies (length ``n_scales``).
        band: ``(min_freq, max_freq)`` tuple (inclusive).

    Returns:
        1-D array of length ``n_time`` containing the summed band power.
    """
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not mask.any():
        return np.zeros(power.shape[1])
    return power[mask, :].sum(axis=0)


def wavelet_scalogram_summary(
    signal: np.ndarray,
    wavelet: str = "cmor1.5-1.0",
    num_scales: int = 64,
    dt: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Convenience wrapper that returns a dictionary of scalogram summaries.

    Includes low/mid/high band powers and the dominant instantaneous frequency.

    Args:
        signal: 1-D stationary return series.
        wavelet: PyWavelets wavelet name.
        num_scales: Number of CWT scales.
        dt: Sampling interval.

    Returns:
        Dictionary with keys ``"power"``, ``"ridge_frequency"``,
        ``"band_low"``, ``"band_mid"``, ``"band_high"``.
    """
    result = compute_cwt(signal, wavelet=wavelet, num_scales=num_scales, dt=dt)
    return {
        "power": result.power,
        "ridge_frequency": result.ridge_frequency,
        "band_low": wavelet_band_power(result.power, result.frequencies, (0.0, 0.05)),
        "band_mid": wavelet_band_power(result.power, result.frequencies, (0.05, 0.15)),
        "band_high": wavelet_band_power(result.power, result.frequencies, (0.15, 0.5)),
    }
