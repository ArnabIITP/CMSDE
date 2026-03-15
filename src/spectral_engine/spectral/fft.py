import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    df['log_return'] = np.log(df['close']).diff()
    return df

def rolling_normalized_returns(df: pd.DataFrame, window: int) -> pd.Series:
    returns = df['log_return'].fillna(0)
    normed = (returns - returns.rolling(window).mean()) / (returns.rolling(window).std() + 1e-8)
    return normed

def rolling_fft(df: pd.DataFrame, window: int, fft_res: int, smoothing: bool):
    times = df['date'].values
    normed = rolling_normalized_returns(df, window)
    n_windows = len(normed) - window + 1
    freq_grid = np.fft.rfftfreq(window, d=1)
    spectral_surface = np.zeros((n_windows, len(freq_grid)))
    dom_freqs = []
    dom_amps = []
    for i in range(n_windows):
        segment = normed.iloc[i:i+window].values
        if smoothing:
            segment = gaussian_filter1d(segment, sigma=2)
        fft_vals = np.fft.rfft(segment, n=window)
        power = np.abs(fft_vals)**2
        spectral_surface[i, :] = power
        dom_idx = np.argmax(power)
        dom_freqs.append(freq_grid[dom_idx])
        dom_amps.append(power[dom_idx])
    return spectral_surface, freq_grid, dom_freqs, dom_amps, times[window-1:]

def latest_fft(df: pd.DataFrame, window: int, smoothing: bool):
    normed = rolling_normalized_returns(df, window)
    segment = normed.iloc[-window:].values
    if smoothing:
        segment = gaussian_filter1d(segment, sigma=2)
    fft_vals = np.fft.rfft(segment, n=window)
    power = np.abs(fft_vals)**2
    freq_grid = np.fft.rfftfreq(window, d=1)
    return freq_grid, power
