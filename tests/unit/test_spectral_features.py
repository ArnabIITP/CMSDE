"""
Unit tests for spectral feature modules.
"""
import numpy as np
import pytest

from spectral_engine.features.spectral_features import (
    band_power_ratio,
    spectral_entropy,
    phase_coherence,
)
from spectral_engine.spectral.wavelet import compute_cwt, wavelet_band_power


class TestSpectralFeatures:
    def test_band_power_ratio_sums_to_approx_one(self):
        np.random.seed(0)
        power = np.abs(np.random.randn(65))
        freq_grid = np.linspace(0.0, 0.5, 65)
        ratios = band_power_ratio(power, freq_grid)
        total = ratios["low"] + ratios["mid"] + ratios["high"]
        assert 0.99 <= total <= 1.01

    def test_spectral_entropy_range(self):
        np.random.seed(0)
        power = np.abs(np.random.randn(65)) + 1.0
        s_ent = spectral_entropy(power, normalize=True)
        assert 0.0 <= s_ent <= 1.0

    def test_spectral_entropy_uniform_is_high(self):
        power = np.ones(64)
        s_ent = spectral_entropy(power, normalize=True)
        assert s_ent > 0.95  # Uniform distribution → max entropy

    def test_spectral_entropy_concentrated_is_low(self):
        power = np.zeros(64)
        power[10] = 1.0  # Only one frequency has power
        s_ent = spectral_entropy(power, normalize=True)
        assert s_ent < 0.2

    def test_phase_coherence_identical_signals(self):
        np.random.seed(42)
        signal = np.random.randn(200)
        coh = phase_coherence(signal, signal, window=64)
        assert coh > 0.9  # Identical signals → high coherence

    def test_phase_coherence_independent_signals(self):
        np.random.seed(42)
        a = np.random.randn(200)
        b = np.random.randn(200)
        coh = phase_coherence(a, b, window=64)
        assert 0.0 <= coh <= 1.0


class TestWavelet:
    def test_cwt_shape(self):
        np.random.seed(0)
        signal = np.random.randn(128)
        result = compute_cwt(signal, num_scales=32)
        assert result.power.shape == (32, 128)
        assert len(result.scales) == 32
        assert len(result.frequencies) == 32

    def test_cwt_ridge_frequency_in_range(self):
        np.random.seed(0)
        signal = np.random.randn(128)
        result = compute_cwt(signal, num_scales=32)
        assert result.ridge_frequency.min() >= 0.0

    def test_wavelet_band_power_shape(self):
        np.random.seed(0)
        signal = np.random.randn(128)
        result = compute_cwt(signal, num_scales=32)
        bp = wavelet_band_power(result.power, result.frequencies, band=(0.0, 0.15))
        assert bp.shape == (128,)
