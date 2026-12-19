"""Unified eye-tracking feature extraction pipeline and documented dictionary.

Separates feature extraction cleanly from capture and model inference:
- extract_window_features(): tabular feature vector per window (used by GBDT
  baseline and dashboard analytics).
- build_sequence_tensor(): uniformly sampled multivariate time-series channels
  (T, C) suitable for PatchTST sub-series patch tokenization.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from src.features.pupil_features import extract_pupil_features
from src.features.fixation_saccade import (
    compute_gaze_velocity_deg_s,
    extract_fixation_saccade_features,
)
from src.features.gaze_features import extract_gaze_and_blink_features

# Multivariate channel names passed directly to PatchTST (C = 9 channels)
SEQUENCE_CHANNELS: List[str] = [
    "pupil_rel",         # Baseline-relative pupil dilation (Δp / p0)
    "pupil_z",           # Causal baseline z-scored pupil size
    "pupil_vel",         # Pupil rate of change (dp/dt)
    "gaze_x",            # Cleaned normalized gaze X in [0, 1]
    "gaze_y",            # Cleaned normalized gaze Y in [0, 1]
    "gaze_vel_deg_s",    # Instantaneous angular gaze speed (deg/s, clipped)
    "gaze_accel_deg_s2", # Angular acceleration magnitude proxy
    "blink_flag",        # Binary blink / dropout indicator (0/1)
    "confidence",        # Sensor tracking confidence (0..1)
]

# Complete feature dictionary documenting name, mathematical formula, unit, source, preprocessing
FEATURE_DICTIONARY: List[Dict[str, str]] = [
    # Pupil features
    {"name": "pupil_mean", "group": "pupil", "unit": "au (or proxy)", "source": "pupil_size", "definition": "Mean valid pupil diameter in window", "preprocessing": "Blink masking + linear interp + SavGol"},
    {"name": "pupil_dilation", "group": "pupil", "unit": "ratio", "source": "pupil_size", "definition": "(mean(p) - p_base) / p_base (TEPR)", "preprocessing": "Causal subject fixation baseline"},
    {"name": "pupil_dilation_z", "group": "pupil", "unit": "z-score", "source": "pupil_size", "definition": "(mean(p) - p_base) / std_base", "preprocessing": "Causal subject fixation baseline"},
    {"name": "pupil_std", "group": "pupil", "unit": "au", "source": "pupil_size", "definition": "Standard deviation of valid pupil size", "preprocessing": "Blink masking + interp"},
    {"name": "pupil_iqr", "group": "pupil", "unit": "au", "source": "pupil_size", "definition": "Q75(p) - Q25(p)", "preprocessing": "Blink masking + interp"},
    {"name": "pupil_range", "group": "pupil", "unit": "au", "source": "pupil_size", "definition": "P95(p) - P5(p)", "preprocessing": "Blink masking + interp"},
    {"name": "pupil_cv", "group": "pupil", "unit": "ratio", "source": "pupil_size", "definition": "std(p) / (|mean(p)| + eps)", "preprocessing": "Blink masking + interp"},
    {"name": "pupil_slope", "group": "pupil", "unit": "au/s", "source": "pupil_size", "definition": "OLS linear trend slope dp/dt over window", "preprocessing": "Blink masking + interp"},
    {"name": "pupil_vel_mean_abs", "group": "pupil", "unit": "au/s", "source": "pupil_size", "definition": "Mean(|dp/dt|)", "preprocessing": "Smoothed finite difference"},
    {"name": "pupil_vel_std", "group": "pupil", "unit": "au/s", "source": "pupil_size", "definition": "Std(dp/dt)", "preprocessing": "Smoothed finite difference"},
    {"name": "pupil_osc_ratio", "group": "pupil", "unit": "log-ratio", "source": "pupil_size", "definition": "log(1 + E[0.1-0.6 Hz] / E[0.6-4.0 Hz]) (LHIPA proxy)", "preprocessing": "Hann-windowed rFFT"},
    # Fixation & Saccade features
    {"name": "fix_count", "group": "fixation", "unit": "count", "source": "gaze_x, gaze_y", "definition": "Number of I-VT fixations >= 80 ms", "preprocessing": "Gaze cleaning + I-VT (30 deg/s)"},
    {"name": "fix_rate_hz", "group": "fixation", "unit": "Hz", "source": "gaze_x, gaze_y", "definition": "fix_count / window_duration", "preprocessing": "I-VT"},
    {"name": "fix_dur_mean_s", "group": "fixation", "unit": "s", "source": "gaze_x, gaze_y", "definition": "Mean fixation duration", "preprocessing": "I-VT"},
    {"name": "fix_dur_std_s", "group": "fixation", "unit": "s", "source": "gaze_x, gaze_y", "definition": "Std of fixation durations", "preprocessing": "I-VT"},
    {"name": "fix_dispersion_deg", "group": "fixation", "unit": "deg", "source": "gaze_x, gaze_y", "definition": "Mean (range_x + range_y) during fixations", "preprocessing": "I-VT"},
    {"name": "fix_stability", "group": "fixation", "unit": "[0, 1]", "source": "gaze_x, gaze_y", "definition": "1 / (1 + fix_dispersion_deg)", "preprocessing": "I-VT"},
    {"name": "fix_time_fraction", "group": "fixation", "unit": "ratio", "source": "gaze_x, gaze_y", "definition": "Total fixation time / window duration", "preprocessing": "I-VT"},
    {"name": "saccade_count", "group": "saccade", "unit": "count", "source": "gaze_x, gaze_y", "definition": "I-VT saccades in [12, 150] ms", "preprocessing": "I-VT"},
    {"name": "saccade_freq_hz", "group": "saccade", "unit": "Hz", "source": "gaze_x, gaze_y", "definition": "saccade_count / window_duration", "preprocessing": "I-VT"},
    {"name": "saccade_dur_mean_s", "group": "saccade", "unit": "s", "source": "gaze_x, gaze_y", "definition": "Mean saccade duration", "preprocessing": "I-VT"},
    {"name": "saccade_amp_mean_deg", "group": "saccade", "unit": "deg", "source": "gaze_x, gaze_y", "definition": "Mean Euclidean saccade amplitude", "preprocessing": "I-VT"},
    {"name": "saccade_vel_mean_deg_s", "group": "saccade", "unit": "deg/s", "source": "gaze_x, gaze_y", "definition": "Mean angular velocity during saccades", "preprocessing": "I-VT"},
    {"name": "saccade_vel_peak_deg_s", "group": "saccade", "unit": "deg/s", "source": "gaze_x, gaze_y", "definition": "Peak angular velocity across saccades", "preprocessing": "I-VT"},
    {"name": "saccade_total_amp_deg", "group": "saccade", "unit": "deg", "source": "gaze_x, gaze_y", "definition": "Sum of saccade amplitudes in window", "preprocessing": "I-VT"},
    {"name": "movement_magnitude_deg", "group": "saccade", "unit": "deg", "source": "gaze_x, gaze_y", "definition": "Total scanpath length sum(hypot(dx, dy))", "preprocessing": "Cleaned gaze"},
    # Gaze & Blink features
    {"name": "gaze_x_mean", "group": "gaze", "unit": "norm [0,1]", "source": "gaze_x", "definition": "Mean normalized horizontal gaze", "preprocessing": "Clip/clean"},
    {"name": "gaze_y_mean", "group": "gaze", "unit": "norm [0,1]", "source": "gaze_y", "definition": "Mean normalized vertical gaze", "preprocessing": "Clip/clean"},
    {"name": "gaze_x_std", "group": "gaze", "unit": "norm", "source": "gaze_x", "definition": "Horizontal gaze std", "preprocessing": "Clip/clean"},
    {"name": "gaze_y_std", "group": "gaze", "unit": "norm", "source": "gaze_y", "definition": "Vertical gaze std", "preprocessing": "Clip/clean"},
    {"name": "gaze_dispersion_deg", "group": "gaze", "unit": "deg", "source": "gaze_x, gaze_y", "definition": "hypot(std_x*FOV_h, std_y*FOV_v)", "preprocessing": "Clip/clean"},
    {"name": "gaze_bcea_deg2", "group": "gaze", "unit": "deg^2", "source": "gaze_x, gaze_y", "definition": "pi * std_x_deg * std_y_deg (BCEA proxy)", "preprocessing": "Clip/clean"},
    {"name": "gaze_vel_mean_deg_s", "group": "gaze", "unit": "deg/s", "source": "gaze_x, gaze_y", "definition": "Mean angular gaze velocity (clipped 1500 deg/s)", "preprocessing": "Finite diff"},
    {"name": "gaze_vel_std_deg_s", "group": "gaze", "unit": "deg/s", "source": "gaze_x, gaze_y", "definition": "Std of angular gaze velocity", "preprocessing": "Finite diff"},
    {"name": "gaze_vel_p90_deg_s", "group": "gaze", "unit": "deg/s", "source": "gaze_x, gaze_y", "definition": "90th percentile angular gaze velocity", "preprocessing": "Finite diff"},
    {"name": "eye_movement_variability", "group": "gaze", "unit": "norm", "source": "gaze_x, gaze_y", "definition": "sqrt(std_x^2 + std_y^2)", "preprocessing": "Clip/clean"},
    {"name": "blink_count", "group": "blink", "unit": "count", "source": "confidence/EAR", "definition": "Contiguous blink events [50, 600] ms", "preprocessing": "Confidence/pupil drop mask"},
    {"name": "blink_rate_bpm", "group": "blink", "unit": "blinks/min", "source": "confidence/EAR", "definition": "(blink_count / dur_s) * 60", "preprocessing": "Masking"},
    {"name": "blink_fraction", "group": "blink", "unit": "ratio", "source": "confidence/EAR", "definition": "Fraction of window marked as blink/dropout", "preprocessing": "Masking"},
    {"name": "blink_dur_total_s", "group": "blink", "unit": "s", "source": "confidence/EAR", "definition": "Cumulative duration of valid blink events", "preprocessing": "Masking"},
    {"name": "confidence_mean", "group": "quality", "unit": "[0, 1]", "source": "confidence", "definition": "Mean tracking confidence across window", "preprocessing": "None"},
]


def extract_window_features(
    pupil: np.ndarray,
    gaze_x: np.ndarray,
    gaze_y: np.ndarray,
    blink_mask: np.ndarray,
    confidence: np.ndarray,
    fs_hz: float,
    baseline_pupil_mean: float | None = None,
    baseline_pupil_std: float | None = None,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
    velocity_threshold_deg_s: float = 30.0,
) -> Dict[str, float]:
    """Extract all 41 tabular eye-tracking features from a synchronized window."""
    valid_gaze = (~np.asarray(blink_mask, dtype=bool)) & np.isfinite(gaze_x) & np.isfinite(gaze_y)
    feats: Dict[str, float] = {}
    feats.update(
        extract_pupil_features(
            pupil=pupil,
            fs_hz=fs_hz,
            baseline_mean=baseline_pupil_mean,
            baseline_std=baseline_pupil_std,
        )
    )
    feats.update(
        extract_fixation_saccade_features(
            x=gaze_x,
            y=gaze_y,
            fs_hz=fs_hz,
            valid_mask=valid_gaze,
            fov_deg_h=fov_deg_h,
            fov_deg_v=fov_deg_v,
            velocity_threshold_deg_s=velocity_threshold_deg_s,
        )
    )
    feats.update(
        extract_gaze_and_blink_features(
            x=gaze_x,
            y=gaze_y,
            blink_mask=blink_mask,
            confidence=confidence,
            fs_hz=fs_hz,
            fov_deg_h=fov_deg_h,
            fov_deg_v=fov_deg_v,
        )
    )
    return feats


def build_sequence_tensor(
    pupil: np.ndarray,
    gaze_x: np.ndarray,
    gaze_y: np.ndarray,
    blink_mask: np.ndarray,
    confidence: np.ndarray,
    fs_hz: float,
    baseline_pupil_mean: float | None = None,
    baseline_pupil_std: float | None = None,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
) -> np.ndarray:
    """Build multivariate (T, C=9) sequence matrix for PatchTST input."""
    p = np.asarray(pupil, dtype=np.float32)
    gx = np.asarray(gaze_x, dtype=np.float32)
    gy = np.asarray(gaze_y, dtype=np.float32)
    bm = np.asarray(blink_mask, dtype=np.float32)
    cf = np.asarray(confidence, dtype=np.float32)

    p_mean = baseline_pupil_mean if (baseline_pupil_mean and np.isfinite(baseline_pupil_mean) and baseline_pupil_mean > 0) else float(np.nanmedian(p[p > 0]) if np.any(p > 0) else 1.0)
    p_std = baseline_pupil_std if (baseline_pupil_std and np.isfinite(baseline_pupil_std) and baseline_pupil_std > 1e-6) else float(np.nanstd(p) + 1e-6)

    pupil_rel = np.clip((p - p_mean) / (p_mean + 1e-6), -2.0, 2.0)
    pupil_z = np.clip((p - p_mean) / (p_std + 1e-6), -10.0, 10.0)
    pupil_vel = np.zeros_like(p)
    if p.size >= 2:
        pupil_vel[1:] = np.clip(np.diff(pupil_z) * fs_hz, -50.0, 50.0)

    gvel = np.clip(
        compute_gaze_velocity_deg_s(gx, gy, fs_hz, fov_deg_h, fov_deg_v).astype(np.float32),
        0.0,
        1500.0,
    )
    gacc = np.zeros_like(gvel)
    if gvel.size >= 2:
        gacc[1:] = np.clip(np.abs(np.diff(gvel)) * fs_hz, 0.0, 50000.0)

    # Log-compress heavy-tailed velocity/acceleration for better neural conditioning
    gvel_log = np.log1p(gvel)
    gacc_log = np.log1p(gacc)

    seq = np.stack([pupil_rel, pupil_z, pupil_vel, gx, gy, gvel_log, gacc_log, bm, cf], axis=-1)
    seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return seq
