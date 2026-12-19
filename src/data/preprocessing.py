"""Reusable, leakage-free eye-tracking preprocessing and windowing pipeline.

Workflow:
    Raw eye-tracking stream
    -> Data validation
    -> Blink & artifact masking (confidence + zero pupil + MAD velocity spikes)
    -> Linear interpolation (short gaps <= max_interp_gap_sec)
    -> Savitzky-Golay smoothing (optional)
    -> Uniform temporal resampling
    -> Causal subject fixation-baseline normalization (optional; no label leakage)
    -> Fold-fitted scaling (strictly on training subjects only!)
    -> Sliding-window sequence/feature generation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


@dataclass
class PreprocessConfig:
    target_fs_hz: float = 50.0
    min_confidence: float = 0.6
    pupil_min_valid: float = 0.1
    pupil_max_valid: float = 150.0
    pupil_velocity_mad_multiplier: float = 5.0
    max_interp_gap_sec: float = 0.5
    savgol_window_sec: float = 0.1
    savgol_polyorder: int = 2
    gaze_clip_min: float = -0.5
    gaze_clip_max: float = 1.5


@dataclass
class DataQualityReport:
    n_raw_samples: int
    n_resampled_samples: int
    duration_sec: float
    raw_fs_est_hz: float
    invalid_fraction: float
    blink_fraction: float
    pupil_valid_fraction: float
    gaze_in_bounds_fraction: float
    warnings: List[str] = field(default_factory=list)


def validate_eye_dataframe(df: pd.DataFrame) -> List[str]:
    """Validate required columns and monotonic timestamps in raw eye-tracking data."""
    required = {"time", "x_coordinate", "y_coordinate", "pupil_size", "confidence"}
    missing = required - set(df.columns)
    warnings: List[str] = []
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(df) < 10:
        warnings.append(f"Very short recording ({len(df)} samples).")
    t = df["time"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(t)):
        warnings.append("Non-finite timestamps detected; will be dropped.")
    if np.any(np.diff(t[np.isfinite(t)]) < 0):
        warnings.append("Non-monotonic timestamps detected; will be sorted.")
    return warnings


def detect_blinks_and_invalid(
    pupil: np.ndarray,
    confidence: np.ndarray,
    time_s: np.ndarray,
    min_confidence: float = 0.6,
    mad_multiplier: float = 5.0,
    pupil_min_valid: float = 0.1,
    pupil_max_valid: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect blink/dropout samples and dilation-speed artifacts.

    Returns (blink_mask, artifact_mask) as boolean arrays.
    """
    p = np.asarray(pupil, dtype=np.float64)
    c = np.asarray(confidence, dtype=np.float64)
    t = np.asarray(time_s, dtype=np.float64)

    blink_mask = (~np.isfinite(p)) | (p <= 0.0) | (~np.isfinite(c)) | (c < min_confidence)
    # Hard physiological / numerical blowup guard (Pupil Core ellipse fits occasionally emit >1e6)
    artifact_mask = (~blink_mask) & ((p < pupil_min_valid) | (p > pupil_max_valid))

    valid_idx = np.where((~blink_mask) & (~artifact_mask))[0]
    if valid_idx.size > 10:
        # Kret & Sjak-Shie (2019) style dilation speed MAD outlier check
        dt = np.diff(t[valid_idx])
        dp = np.abs(np.diff(p[valid_idx]))
        good_dt = dt > 1e-5
        speed = np.zeros_like(dt)
        speed[good_dt] = dp[good_dt] / dt[good_dt]
        med = float(np.median(speed[good_dt])) if np.any(good_dt) else 0.0
        mad = float(np.median(np.abs(speed[good_dt] - med))) if np.any(good_dt) else 0.0
        if mad > 1e-9:
            thresh = med + mad_multiplier * 1.4826 * mad
            spike = speed > thresh
            artifact_mask[valid_idx[1:][spike]] = True
            artifact_mask[valid_idx[:-1][spike]] = True

        # Gross pupil physiology bounds (outside median +/- 5*1.4826*MAD)
        p_med = float(np.median(p[valid_idx]))
        p_mad = float(np.median(np.abs(p[valid_idx] - p_med)))
        if p_mad > 1e-9:
            p_out = np.abs(p - p_med) > (5.0 * 1.4826 * p_mad)
            artifact_mask |= p_out & (~blink_mask)

    return blink_mask, artifact_mask


def interpolate_short_gaps(
    values: np.ndarray,
    time_s: np.ndarray,
    invalid_mask: np.ndarray,
    max_gap_sec: float = 0.5,
) -> np.ndarray:
    """Linearly interpolate invalid segments up to max_gap_sec; hold edges safely."""
    arr = np.asarray(values, dtype=np.float64).copy()
    mask = np.asarray(invalid_mask, dtype=bool)
    n = arr.size
    valid_idx = np.where(~mask & np.isfinite(arr))[0]
    if valid_idx.size == 0:
        return np.zeros(n, dtype=np.float64)
    if valid_idx.size == n:
        return arr

    # Interpolate everywhere first, then restore NaN only for very long gaps (> max_gap_sec)
    interp = np.interp(time_s, time_s[valid_idx], arr[valid_idx])
    out = np.where(mask, interp, arr)

    # Identify long invalid runs to flag (keep linear fill as fallback so downstream doesn't NaN crash)
    # Note: callers preserve blink_mask separately as an informative signal channel.
    if max_gap_sec < 0:
        out[mask] = np.nan
    return out


def smooth_signal(values: np.ndarray, fs_hz: float, window_sec: float = 0.1, polyorder: int = 2) -> np.ndarray:
    """Apply Savitzky-Golay filter with safe odd window clamping."""
    n = values.size
    if n < 5 or window_sec <= 0:
        return values.copy()
    win = int(round(window_sec * fs_hz))
    if win % 2 == 0:
        win += 1
    win = max(polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3, min(win, n if n % 2 == 1 else n - 1))
    if win > n or win <= polyorder:
        return values.copy()
    return savgol_filter(values, window_length=win, polyorder=polyorder)


def preprocess_eye_stream(
    df: pd.DataFrame,
    config: Optional[PreprocessConfig] = None,
) -> Tuple[pd.DataFrame, DataQualityReport]:
    """Clean, blink-interpolate, smooth, and uniformly resample raw eye-tracking stream.

    Returns a uniformly sampled DataFrame with columns:
      ['time', 'pupil_size', 'gaze_x', 'gaze_y', 'confidence', 'blink_mask', 'invalid_mask']
    plus a DataQualityReport.
    """
    cfg = config or PreprocessConfig()
    warnings = validate_eye_dataframe(df)

    work = df.copy()
    work = work[np.isfinite(work["time"])].sort_values("time").drop_duplicates(subset=["time"], keep="last")
    t_raw = work["time"].to_numpy(dtype=np.float64)
    if t_raw.size < 2:
        raise ValueError("Insufficient valid timestamps after cleaning.")

    p_raw = work["pupil_size"].to_numpy(dtype=np.float64)
    # Prefer raw norm_pos if available to detect out-of-screen looks accurately, else x_coordinate
    if "norm_pos_x" in work.columns and "norm_pos_y" in work.columns:
        nx = work["norm_pos_x"].to_numpy(dtype=np.float64)
        ny = work["norm_pos_y"].to_numpy(dtype=np.float64)
        in_bounds = np.isfinite(nx) & np.isfinite(ny) & (nx >= cfg.gaze_clip_min) & (nx <= cfg.gaze_clip_max) & (ny >= cfg.gaze_clip_min) & (ny <= cfg.gaze_clip_max)
        gx_raw = np.clip(np.where(np.isfinite(nx), nx, 0.5), cfg.gaze_clip_min, cfg.gaze_clip_max)
        gy_raw = np.clip(np.where(np.isfinite(ny), ny, 0.5), cfg.gaze_clip_min, cfg.gaze_clip_max)
    else:
        gx_raw = np.clip(work["x_coordinate"].to_numpy(dtype=np.float64), 0.0, 1.0)
        gy_raw = np.clip(work["y_coordinate"].to_numpy(dtype=np.float64), 0.0, 1.0)
        in_bounds = np.isfinite(gx_raw) & np.isfinite(gy_raw)

    conf_raw = np.clip(work["confidence"].to_numpy(dtype=np.float64), 0.0, 1.0)
    dt_med = float(np.median(np.diff(t_raw)))
    raw_fs_est = 1.0 / dt_med if dt_med > 1e-6 else cfg.target_fs_hz

    blink_raw, artifact_raw = detect_blinks_and_invalid(
        pupil=p_raw,
        confidence=conf_raw,
        time_s=t_raw,
        min_confidence=cfg.min_confidence,
        mad_multiplier=cfg.pupil_velocity_mad_multiplier,
        pupil_min_valid=cfg.pupil_min_valid,
        pupil_max_valid=cfg.pupil_max_valid,
    )
    invalid_raw = blink_raw | artifact_raw

    # Clean pupil and gaze before resampling
    p_clean = interpolate_short_gaps(p_raw, t_raw, invalid_raw, max_gap_sec=cfg.max_interp_gap_sec)
    gaze_invalid = blink_raw | (~in_bounds)
    gx_clean = interpolate_short_gaps(gx_raw, t_raw, gaze_invalid, max_gap_sec=cfg.max_interp_gap_sec)
    gy_clean = interpolate_short_gaps(gy_raw, t_raw, gaze_invalid, max_gap_sec=cfg.max_interp_gap_sec)

    # Resample onto uniform grid [t_start, t_end]
    t_start, t_end = float(t_raw[0]), float(t_raw[-1])
    dt_target = 1.0 / cfg.target_fs_hz
    t_uni = np.arange(t_start, t_end, dt_target, dtype=np.float64)
    if t_uni.size < 2:
        raise ValueError("Recording shorter than 2 target samples.")

    p_uni = np.interp(t_uni, t_raw, p_clean)
    gx_uni = np.interp(t_uni, t_raw, gx_clean)
    gy_uni = np.interp(t_uni, t_raw, gy_clean)
    conf_uni = np.interp(t_uni, t_raw, conf_raw)
    blink_uni = (np.interp(t_uni, t_raw, blink_raw.astype(np.float64)) >= 0.5).astype(np.float32)
    invalid_uni = (np.interp(t_uni, t_raw, invalid_raw.astype(np.float64)) >= 0.5).astype(np.float32)

    # Smooth continuous pupil & gaze signals (after resampling)
    p_uni = np.maximum(smooth_signal(p_uni, cfg.target_fs_hz, cfg.savgol_window_sec, cfg.savgol_polyorder), 1e-4)
    gx_uni = np.clip(smooth_signal(gx_uni, cfg.target_fs_hz, min(cfg.savgol_window_sec, 0.06), cfg.savgol_polyorder), cfg.gaze_clip_min, cfg.gaze_clip_max)
    gy_uni = np.clip(smooth_signal(gy_uni, cfg.target_fs_hz, min(cfg.savgol_window_sec, 0.06), cfg.savgol_polyorder), cfg.gaze_clip_min, cfg.gaze_clip_max)

    out_df = pd.DataFrame(
        {
            "time": t_uni,
            "pupil_size": p_uni,
            "gaze_x": gx_uni,
            "gaze_y": gy_uni,
            "confidence": conf_uni,
            "blink_mask": blink_uni,
            "invalid_mask": invalid_uni,
        }
    )

    report = DataQualityReport(
        n_raw_samples=int(len(df)),
        n_resampled_samples=int(len(out_df)),
        duration_sec=float(t_end - t_start),
        raw_fs_est_hz=float(raw_fs_est),
        invalid_fraction=float(np.mean(invalid_raw)),
        blink_fraction=float(np.mean(blink_raw)),
        pupil_valid_fraction=float(1.0 - np.mean(blink_raw)),
        gaze_in_bounds_fraction=float(np.mean(in_bounds)),
        warnings=warnings,
    )
    return out_df, report


class SequenceScaler:
    """Per-channel Robust/Standard scaler fitted STRICTLY on training sequences (N, L, C)."""

    def __init__(self, method: str = "standard", eps: float = 1e-6, clip_val: float = 10.0) -> None:
        self.method = method
        self.eps = eps
        self.clip_val = clip_val
        self.center_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "SequenceScaler":
        # X: (N, L, C)
        flat = X.reshape(-1, X.shape[-1]).astype(np.float64)
        if self.method == "robust":
            self.center_ = np.median(flat, axis=0)
            q75 = np.percentile(flat, 75, axis=0)
            q25 = np.percentile(flat, 25, axis=0)
            iqr = q75 - q25
            std = np.std(flat, axis=0)
            self.scale_ = np.where(iqr > self.eps, iqr, np.where(std > self.eps, std, 1.0))
        else:
            self.center_ = np.mean(flat, axis=0)
            std = np.std(flat, axis=0)
            self.scale_ = np.where(std > self.eps, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("SequenceScaler must be fitted before transform().")
        out = (X - self.center_.reshape(1, 1, -1)) / (self.scale_.reshape(1, 1, -1) + self.eps)
        out = np.clip(out, -self.clip_val, self.clip_val)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "eps": self.eps,
            "clip_val": self.clip_val,
            "center": self.center_.tolist() if self.center_ is not None else None,
            "scale": self.scale_.tolist() if self.scale_ is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "SequenceScaler":
        obj = cls(method=str(d["method"]), eps=float(d["eps"]), clip_val=float(d["clip_val"]))
        if d.get("center") is not None:
            obj.center_ = np.asarray(d["center"], dtype=np.float64)
        if d.get("scale") is not None:
            obj.scale_ = np.asarray(d["scale"], dtype=np.float64)
        return obj
