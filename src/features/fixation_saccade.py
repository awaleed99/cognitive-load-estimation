"""Fixation and saccade detection via Velocity-Threshold Identification (I-VT).

Converts normalized gaze coordinate trajectories [0, 1] x [0, 1] into visual-angle
velocities using configured horizontal/vertical field-of-view approximations,
then identifies contiguous fixation and saccade events to extract temporal and
spatial oculomotor metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class OculomotorEvent:
    kind: str  # "fixation" or "saccade"
    start_idx: int
    end_idx: int  # exclusive
    duration_s: float
    amplitude_deg: float
    peak_velocity_deg_s: float
    mean_velocity_deg_s: float
    dispersion_deg: float


def compute_gaze_velocity_deg_s(
    x: np.ndarray,
    y: np.ndarray,
    fs_hz: float,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
) -> np.ndarray:
    """Compute instantaneous angular gaze velocity in deg/s (same length as input)."""
    n = x.size
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    dx = np.diff(x) * fov_deg_h
    dy = np.diff(y) * fov_deg_v
    dist = np.sqrt(dx * dx + dy * dy)
    vel = np.empty(n, dtype=np.float64)
    vel[0] = 0.0
    vel[1:] = dist * fs_hz
    vel[~np.isfinite(vel)] = 0.0
    return vel


def detect_fixations_saccades(
    x: np.ndarray,
    y: np.ndarray,
    fs_hz: float,
    valid_mask: np.ndarray | None = None,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
    velocity_threshold_deg_s: float = 30.0,
    min_fixation_duration_ms: float = 80.0,
    min_saccade_duration_ms: float = 12.0,
    max_saccade_duration_ms: float = 150.0,
) -> tuple[List[OculomotorEvent], List[OculomotorEvent], np.ndarray]:
    """Run I-VT classification to return (fixations, saccades, velocity_deg_s)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if valid_mask is None:
        mask = np.isfinite(x) & np.isfinite(y)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.isfinite(x) & np.isfinite(y)

    vel = compute_gaze_velocity_deg_s(x, y, fs_hz, fov_deg_h, fov_deg_v)
    dt = 1.0 / max(fs_hz, 1.0)
    min_fix_s = min_fixation_duration_ms / 1000.0
    min_sac_s = min_saccade_duration_ms / 1000.0
    max_sac_s = max_saccade_duration_ms / 1000.0

    # State array: 0=invalid, 1=fixation, 2=saccade
    state = np.zeros(n, dtype=np.int8)
    state[mask & (vel < velocity_threshold_deg_s)] = 1
    state[mask & (vel >= velocity_threshold_deg_s)] = 2

    fixations: List[OculomotorEvent] = []
    saccades: List[OculomotorEvent] = []

    if n == 0:
        return fixations, saccades, vel

    start = 0
    while start < n:
        st = state[start]
        end = start + 1
        while end < n and state[end] == st:
            end += 1
        if st in (1, 2):
            dur_s = (end - start) * dt
            xs = x[start:end] * fov_deg_h
            ys = y[start:end] * fov_deg_v
            vs = vel[start:end]
            amp = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0])) if (end - start) >= 2 else 0.0
            disp = float((xs.max() - xs.min()) + (ys.max() - ys.min()))
            peak_v = float(np.max(vs)) if vs.size > 0 else 0.0
            mean_v = float(np.mean(vs)) if vs.size > 0 else 0.0
            if st == 1 and dur_s >= min_fix_s:
                fixations.append(
                    OculomotorEvent("fixation", start, end, dur_s, amp, peak_v, mean_v, disp)
                )
            elif st == 2 and (min_sac_s <= dur_s <= max_sac_s):
                saccades.append(
                    OculomotorEvent("saccade", start, end, dur_s, amp, peak_v, mean_v, disp)
                )
        start = end

    return fixations, saccades, vel


def extract_fixation_saccade_features(
    x: np.ndarray,
    y: np.ndarray,
    fs_hz: float,
    valid_mask: np.ndarray | None = None,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
    velocity_threshold_deg_s: float = 30.0,
    min_fixation_duration_ms: float = 80.0,
    min_saccade_duration_ms: float = 12.0,
    max_saccade_duration_ms: float = 150.0,
) -> Dict[str, float]:
    """Extract summary fixation and saccade features over a temporal window."""
    n = x.size
    window_dur_s = max(n / max(fs_hz, 1.0), 1e-6)
    fixations, saccades, vel = detect_fixations_saccades(
        x=x,
        y=y,
        fs_hz=fs_hz,
        valid_mask=valid_mask,
        fov_deg_h=fov_deg_h,
        fov_deg_v=fov_deg_v,
        velocity_threshold_deg_s=velocity_threshold_deg_s,
        min_fixation_duration_ms=min_fixation_duration_ms,
        min_saccade_duration_ms=min_saccade_duration_ms,
        max_saccade_duration_ms=max_saccade_duration_ms,
    )

    if fixations:
        fix_durs = np.array([f.duration_s for f in fixations], dtype=np.float64)
        fix_disps = np.array([f.dispersion_deg for f in fixations], dtype=np.float64)
        fix_dur_mean = float(np.mean(fix_durs))
        fix_dur_std = float(np.std(fix_durs))
        fix_disp_mean = float(np.mean(fix_disps))
        fix_fraction = float(np.sum(fix_durs) / window_dur_s)
        # Stability: inverse dispersion normalized cleanly
        fix_stability = float(1.0 / (1.0 + fix_disp_mean))
    else:
        fix_dur_mean = 0.0
        fix_dur_std = 0.0
        fix_disp_mean = 0.0
        fix_fraction = 0.0
        fix_stability = 0.0

    if saccades:
        sac_durs = np.array([s.duration_s for s in saccades], dtype=np.float64)
        sac_amps = np.array([s.amplitude_deg for s in saccades], dtype=np.float64)
        sac_pvels = np.array([s.peak_velocity_deg_s for s in saccades], dtype=np.float64)
        sac_mvels = np.array([s.mean_velocity_deg_s for s in saccades], dtype=np.float64)
        sac_dur_mean = float(np.mean(sac_durs))
        sac_amp_mean = float(np.mean(sac_amps))
        sac_vel_mean = float(np.mean(sac_mvels))
        sac_vel_peak = float(np.max(sac_pvels))
        sac_magnitude = float(np.sum(sac_amps))
    else:
        sac_dur_mean = 0.0
        sac_amp_mean = 0.0
        sac_vel_mean = 0.0
        sac_vel_peak = 0.0
        sac_magnitude = 0.0

    # Movement magnitude across entire window (total angular scanpath)
    if n >= 2:
        dx = np.diff(np.asarray(x, dtype=np.float64)) * fov_deg_h
        dy = np.diff(np.asarray(y, dtype=np.float64)) * fov_deg_v
        step_mag = np.sqrt(dx * dx + dy * dy)
        step_mag[~np.isfinite(step_mag)] = 0.0
        total_movement_deg = float(np.sum(step_mag))
    else:
        total_movement_deg = 0.0

    return {
        "fix_count": float(len(fixations)),
        "fix_rate_hz": float(len(fixations) / window_dur_s),
        "fix_dur_mean_s": fix_dur_mean,
        "fix_dur_std_s": fix_dur_std,
        "fix_dispersion_deg": fix_disp_mean,
        "fix_stability": fix_stability,
        "fix_time_fraction": min(fix_fraction, 1.0),
        "saccade_count": float(len(saccades)),
        "saccade_freq_hz": float(len(saccades) / window_dur_s),
        "saccade_dur_mean_s": sac_dur_mean,
        "saccade_amp_mean_deg": sac_amp_mean,
        "saccade_vel_mean_deg_s": sac_vel_mean,
        "saccade_vel_peak_deg_s": sac_vel_peak,
        "saccade_total_amp_deg": sac_magnitude,
        "movement_magnitude_deg": total_movement_deg,
    }
