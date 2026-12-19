"""Gaze dynamics and blink feature extraction module."""

from __future__ import annotations

from typing import Dict
import numpy as np


def count_blink_events(blink_mask: np.ndarray, fs_hz: float, min_blink_ms: float = 50.0, max_blink_ms: float = 600.0) -> tuple[int, float]:
    """Count contiguous blink events within physiologically plausible duration bounds."""
    mask = np.asarray(blink_mask, dtype=bool)
    n = mask.size
    if n == 0:
        return 0, 0.0
    dt = 1.0 / max(fs_hz, 1.0)
    min_s = min_blink_ms / 1000.0
    max_s = max_blink_ms / 1000.0
    count = 0
    total_dur = 0.0
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            dur = (j - i) * dt
            if min_s <= dur <= max_s:
                count += 1
                total_dur += dur
            i = j
        else:
            i += 1
    return count, total_dur


def extract_gaze_and_blink_features(
    x: np.ndarray,
    y: np.ndarray,
    blink_mask: np.ndarray,
    confidence: np.ndarray,
    fs_hz: float,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
) -> Dict[str, float]:
    """Extract gaze coordinate, velocity, dispersion, variability, and blink metrics."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    bmask = np.asarray(blink_mask, dtype=bool)
    conf = np.asarray(confidence, dtype=np.float64)
    n = x.size
    dur_s = max(n / max(fs_hz, 1.0), 1e-6)

    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() >= 2:
        xv = x[valid]
        yv = y[valid]
        gx_mean = float(np.mean(xv))
        gy_mean = float(np.mean(yv))
        gx_std = float(np.std(xv))
        gy_std = float(np.std(yv))
        gaze_disp_deg = float(np.hypot(gx_std * fov_deg_h, gy_std * fov_deg_v))
        # Bivariate Contour Ellipse Area proxy (68% ~ pi * std_x * std_y in deg^2)
        bcea_deg2 = float(np.pi * (gx_std * fov_deg_h) * (gy_std * fov_deg_v))
        dx = np.diff(xv) * fov_deg_h
        dy = np.diff(yv) * fov_deg_v
        vel = np.sqrt(dx * dx + dy * dy) * fs_hz
        vel = np.clip(vel, 0.0, 1500.0)
        gvel_mean = float(np.mean(vel)) if vel.size > 0 else 0.0
        gvel_std = float(np.std(vel)) if vel.size > 0 else 0.0
        gvel_p90 = float(np.percentile(vel, 90)) if vel.size > 0 else 0.0
        eye_variability = float(np.sqrt(gx_std * gx_std + gy_std * gy_std))
    else:
        gx_mean = gy_mean = gx_std = gy_std = 0.0
        gaze_disp_deg = bcea_deg2 = gvel_mean = gvel_std = gvel_p90 = eye_variability = 0.0

    blink_count, blink_dur_s = count_blink_events(bmask, fs_hz)
    blink_rate_hz = float(blink_count / dur_s)
    blink_rate_bpm = float(blink_rate_hz * 60.0)
    blink_fraction = float(np.mean(bmask)) if n > 0 else 0.0
    conf_mean = float(np.nanmean(conf)) if conf.size > 0 else 0.0

    return {
        "gaze_x_mean": gx_mean,
        "gaze_y_mean": gy_mean,
        "gaze_x_std": gx_std,
        "gaze_y_std": gy_std,
        "gaze_dispersion_deg": gaze_disp_deg,
        "gaze_bcea_deg2": bcea_deg2,
        "gaze_vel_mean_deg_s": gvel_mean,
        "gaze_vel_std_deg_s": gvel_std,
        "gaze_vel_p90_deg_s": gvel_p90,
        "eye_movement_variability": eye_variability,
        "blink_count": float(blink_count),
        "blink_rate_bpm": blink_rate_bpm,
        "blink_fraction": blink_fraction,
        "blink_dur_total_s": float(blink_dur_s),
        "confidence_mean": conf_mean,
    }
