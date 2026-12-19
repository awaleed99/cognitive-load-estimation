"""Pupillometric feature extraction module.

Computes physically grounded pupil-dilation, variability, dynamic change,
and high-frequency oscillation proxy features from cleaned eye-tracking
pupil series. Note that when sourced from an RGB webcam proxy, all metrics
reflect relative iris/pupil-ratio proxies rather than physical millimeters.
"""

from __future__ import annotations

from typing import Dict
import numpy as np


def _safe_slope(values: np.ndarray, dt: float) -> float:
    n = values.size
    if n < 2:
        return 0.0
    t = np.arange(n, dtype=np.float64) * dt
    t_centered = t - t.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(t_centered, values - values.mean()) / denom)


def _oscillation_ratio(values: np.ndarray, fs_hz: float) -> float:
    """Compute ratio of low-to-high frequency pupil spectral power (LHIPA-inspired proxy).

    True LHIPA (Duchowski et al., 2020) uses db16/sym16 wavelet modulus maxima;
    this lightweight spectral band-ratio captures low-frequency (0.1–0.6 Hz) vs
    high-frequency (0.6–4.0 Hz) pupillary oscillation energy in real time.
    """
    n = values.size
    if n < 16 or fs_hz <= 8.0:
        return 0.0
    sig = values - values.mean()
    if np.std(sig) < 1e-9:
        return 0.0
    window = np.hanning(n)
    fft_vals = np.abs(np.fft.rfft(sig * window)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    low = fft_vals[(freqs >= 0.1) & (freqs < 0.6)].sum()
    high = fft_vals[(freqs >= 0.6) & (freqs <= min(4.0, fs_hz / 2.0))].sum()
    return float(np.log1p(low / (high + 1e-9)))


def extract_pupil_features(
    pupil: np.ndarray,
    fs_hz: float,
    baseline_mean: float | None = None,
    baseline_std: float | None = None,
) -> Dict[str, float]:
    """Extract pupil-related features from a 1D pupil diameter/proxy window.

    Parameters
    ----------
    pupil : np.ndarray
        Cleaned (blink-interpolated) 1D pupil signal.
    fs_hz : float
        Sampling frequency in Hz.
    baseline_mean : float, optional
        Causal subject fixation baseline mean (for TEPR dilation calculation).
    baseline_std : float, optional
        Causal subject fixation baseline std (for z-scored dilation).
    """
    arr = np.asarray(pupil, dtype=np.float64)
    valid = arr[np.isfinite(arr) & (arr > 0)]
    if valid.size < 2:
        return {
            "pupil_mean": 0.0,
            "pupil_dilation": 0.0,
            "pupil_dilation_z": 0.0,
            "pupil_std": 0.0,
            "pupil_iqr": 0.0,
            "pupil_range": 0.0,
            "pupil_cv": 0.0,
            "pupil_slope": 0.0,
            "pupil_vel_mean_abs": 0.0,
            "pupil_vel_std": 0.0,
            "pupil_osc_ratio": 0.0,
        }

    mean_val = float(np.mean(valid))
    std_val = float(np.std(valid))
    q75, q25 = np.percentile(valid, [75, 25])
    iqr_val = float(q75 - q25)
    p95, p5 = np.percentile(valid, [95, 5])
    range_val = float(p95 - p5)
    cv_val = float(std_val / (abs(mean_val) + 1e-9))

    # Relative dilation: TEPR relative to subject baseline if provided, else window baseline
    if baseline_mean is not None and np.isfinite(baseline_mean) and baseline_mean > 0:
        dilation = float((mean_val - baseline_mean) / (baseline_mean + 1e-9))
    else:
        dilation = 0.0

    if (
        baseline_mean is not None
        and baseline_std is not None
        and np.isfinite(baseline_mean)
        and np.isfinite(baseline_std)
        and baseline_std > 1e-6
    ):
        dilation_z = float((mean_val - baseline_mean) / baseline_std)
    else:
        dilation_z = 0.0

    dt = 1.0 / max(fs_hz, 1.0)
    slope = _safe_slope(valid, dt)
    vel = np.diff(valid) * fs_hz
    vel_abs_mean = float(np.mean(np.abs(vel))) if vel.size > 0 else 0.0
    vel_std = float(np.std(vel)) if vel.size > 0 else 0.0
    osc_ratio = _oscillation_ratio(valid, fs_hz)

    return {
        "pupil_mean": mean_val,
        "pupil_dilation": dilation,
        "pupil_dilation_z": dilation_z,
        "pupil_std": std_val,
        "pupil_iqr": iqr_val,
        "pupil_range": range_val,
        "pupil_cv": cv_val,
        "pupil_slope": slope,
        "pupil_vel_mean_abs": vel_abs_mean,
        "pupil_vel_std": vel_std,
        "pupil_osc_ratio": osc_ratio,
    }
