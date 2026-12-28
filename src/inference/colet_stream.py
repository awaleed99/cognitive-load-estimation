"""Unified COLET v2 9-channel / 44-feature streaming & calibrated inference engine.

Supports two scientifically valid normalization modes:
1. 'subject_session': Unsupervised per-subject stream & tabular z-scoring across a
   full multi-task recording (identical to `scripts/extract_colet_v2.py`). Supports
   filtering/replaying either the full 4-task session or an individual task block
   ('task-1' Low, 'task-2' Medium, 'task-3' High, 'task-4' High) while preserving
   the subject's full unlabeled calibration profile.
2. 'reference_calibrated': Anchors pupil scale to a user's resting baseline
   (`CalibrationResult` or initial calm fixation) and normalizes sensor-independent
   oculomotor/blink dynamics against empirical COLET v3 population priors
   (`models/configs/colet_v2_reference_priors.json`). Prevents single-state short
   clips (e.g., 10-20s live webcam captures) from collapsing to z=0 ('High').
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from src.data.dataset_loader import CLASS_NAMES, TaskBlock
from src.data.preprocessing import PreprocessConfig, preprocess_eye_stream
from src.features.extraction import extract_window_features
from src.features.fixation_saccade import compute_gaze_velocity_deg_s
from src.inference.predictor import CognitiveLoadPredictor, PredictionResult
from src.sensors.calibration import CalibrationResult

ROOT = Path(__file__).resolve().parents[2]
# Windows with less usable eye data than this are never classified (same rule as training extraction).
MIN_VALID_FRACTION = 0.4
PRIORS_PATH = ROOT / "models" / "configs" / "colet_v2_reference_priors.json"
NOT_HIGH = "Not high"
DROP_TAB_COLS = {"pupil_dilation", "pupil_dilation_z", "confidence_mean", "gaze_x_mean", "gaze_y_mean"}


@functools.lru_cache(maxsize=1)
def load_reference_priors(path: Optional[str] = None) -> Dict:
    p = Path(path) if path else PRIORS_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _robust_z_stream(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    vals = arr[valid_mask & np.isfinite(arr)]
    if vals.size < 10:
        return np.zeros_like(arr, dtype=np.float32)
    mu, sd = float(np.mean(vals)), float(np.std(vals))
    return np.clip((arr - mu) / (sd if sd > 1e-6 else 1.0), -6.0, 6.0).astype(np.float32)


def _nearest_window_key(window_sec: float, available_keys: List[str]) -> str:
    best_k = available_keys[0]
    best_d = abs(float(best_k) - window_sec)
    for k in available_keys[1:]:
        d = abs(float(k) - window_sec)
        if d < best_d:
            best_k, best_d = k, d
    return best_k


def run_colet_stream_inference(
    eye_df: pd.DataFrame,
    blocks: List[TaskBlock],
    predictor: CognitiveLoadPredictor,
    window_sec: float,
    ema_alpha: float = 0.25,
    hysteresis: int = 2,
    stride_sec: float = 1.0,
    is_proxy: bool = False,
    normalization_mode: str = "auto",
    target_block_name: Optional[str] = None,
    calibration: Optional[CalibrationResult] = None,
    gaze_gain: float = 3.0,
) -> Tuple[pd.DataFrame, Dict]:
    """Run COLET v2 9-channel / 44-feature inference on prerecorded, uploaded, or webcam streams."""
    priors = load_reference_priors()
    tab_col_order: List[str] = list(priors["tab_col_order"])

    if not blocks:
        # Uploads and live capture: reject unusable input instead of returning a confident wrong label
        if eye_df.empty:
            raise ValueError("The recording contains no samples.")
        if not is_proxy and "pupil_size" in eye_df.columns:
            seen = pd.to_numeric(eye_df["pupil_size"], errors="coerce").to_numpy(dtype=np.float64)
            seen = seen[np.isfinite(seen) & (seen > 0)]
            if seen.size and not 1.2 <= float(np.median(seen)) <= 10.0:
                raise ValueError(
                    f"pupil_size must be the pupil diameter in millimetres (1.2-10); the median here is {np.median(seen):.3g}."
                )

    work_df = eye_df.copy()
    if is_proxy and calibration is not None and calibration.n_samples >= 5:
        gx_arr = work_df["x_coordinate"].to_numpy(dtype=np.float64)
        gy_arr = work_df["y_coordinate"].to_numpy(dtype=np.float64)
        work_df["x_coordinate"] = np.clip(0.5 + (gx_arr - calibration.gaze_center_x) * gaze_gain, 0.0, 1.0)
        work_df["y_coordinate"] = np.clip(0.5 + (gy_arr - calibration.gaze_center_y) * gaze_gain, 0.0, 1.0)

    fs_hz = 50.0
    pcfg = PreprocessConfig(
        target_fs_hz=fs_hz,
        min_confidence=0.5,
        pupil_min_valid=0.04 if is_proxy else 1.2,
        pupil_max_valid=10.0,
        savgol_window_sec=0.14 if is_proxy else 0.10,
    )
    clean_df, _ = preprocess_eye_stream(work_df, pcfg)
    t = clean_df["time"].to_numpy(dtype=np.float64)
    p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
    gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
    gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
    bm = clean_df["blink_mask"].to_numpy(dtype=np.float64)
    cf = clean_df["confidence"].to_numpy(dtype=np.float64)

    dur_total = float(t[-1] - t[0]) if len(t) >= 2 else 0.0
    if normalization_mode == "auto":
        if is_proxy or (len(blocks) == 0 and dur_total < 90.0):
            use_mode = "reference_calibrated"
        else:
            use_mode = "subject_session"
    else:
        use_mode = normalization_mode

    disp_win = int(round(1.0 * fs_hz))
    p_vel = np.zeros_like(p)
    if p.size >= 2:
        p_vel[1:] = np.clip(np.diff(p) * fs_hz, -15.0, 15.0)
    gvel = np.clip(compute_gaze_velocity_deg_s(gx, gy, fs_hz, 50.0, 30.0), 0.0, 1500.0)
    gacc = np.zeros_like(gvel)
    if gvel.size >= 2:
        gacc[1:] = np.clip(np.abs(np.diff(gvel)) * fs_hz, 0.0, 50000.0)
    gdisp = np.hypot(
        pd.Series(gx).rolling(disp_win, min_periods=1, center=True).std().fillna(0).to_numpy() * 50.0,
        pd.Series(gy).rolling(disp_win, min_periods=1, center=True).std().fillna(0).to_numpy() * 30.0,
    )
    fix_st = ((bm < 0.5) & (gvel < 30.0)).astype(np.float64)
    sac_st = ((bm < 0.5) & (gvel >= 30.0)).astype(np.float64)
    blink_dens = pd.Series(bm).rolling(int(round(5.0 * fs_hz)), min_periods=1).mean().to_numpy(dtype=np.float64)

    valid_p = (bm < 0.5) & (p > (0.04 if is_proxy else 1.2)) & (p < 10.0)
    p_for_tab = p

    if use_mode == "subject_session":
        if blocks:
            ref_mask = np.zeros(len(t), dtype=bool)
            for blk in blocks:
                ref_mask |= (t >= blk.start_time_s) & (t <= blk.end_time_s)
        else:
            ref_mask = np.ones(len(t), dtype=bool)

        c0 = _robust_z_stream(p, valid_p & ref_mask)
        c1 = _robust_z_stream(p_vel, valid_p & ref_mask)
        c2 = _robust_z_stream(np.log1p(gvel), (bm < 0.5) & ref_mask)
        c3 = _robust_z_stream(np.log1p(gacc), (bm < 0.5) & ref_mask)
        c4 = _robust_z_stream(gdisp, (bm < 0.5) & ref_mask)
        c5 = _robust_z_stream(fix_st, ref_mask)
        c6 = _robust_z_stream(sac_st, ref_mask)
        c7 = bm.astype(np.float32)
        c8 = _robust_z_stream(blink_dens, ref_mask)
    else:
        sm_mu = priors["stream_mean"]
        sm_sd = priors["stream_std"]
        if calibration is not None and calibration.n_samples >= 5 and calibration.pupil_baseline_mean > 0:
            p_base = float(calibration.pupil_baseline_mean)
        else:
            init_m = valid_p & (t <= (t[0] + 3.0))
            if int(np.sum(init_m)) >= 15:
                p_base = float(np.median(p[init_m]))
            elif np.any(valid_p):
                p_base = float(np.percentile(p[valid_p], 35))
            else:
                p_base = 1.0

        p_mu_ref = p_base * (1.0 + float(sm_mu["p_shift_rel"]))
        p_sd_ref = max(p_base * float(sm_sd["p_rel_sd"]), 1e-4)
        p_vel_rel = p_vel / max(p_base, 1e-4)
        ref_pupil_mm = float(priors.get("reference_pupil_mm", 3.5))
        p_for_tab = p * (ref_pupil_mm / max(p_base, 1e-4))

        def _z_prior(arr: np.ndarray, mu: float, sd: float) -> np.ndarray:
            return np.clip((arr - mu) / max(sd, 1e-6), -6.0, 6.0).astype(np.float32)

        c0 = _z_prior(p, p_mu_ref, p_sd_ref)
        c1 = _z_prior(p_vel_rel, float(sm_mu["p_vel_rel_mu"]), float(sm_sd["p_vel_rel_sd"]))
        c2 = _z_prior(np.log1p(gvel), float(sm_mu["gvel_log"]), float(sm_sd["gvel_log"]))
        c3 = _z_prior(np.log1p(gacc), float(sm_mu["gacc_log"]), float(sm_sd["gacc_log"]))
        c4 = _z_prior(gdisp, float(sm_mu["gdisp"]), float(sm_sd["gdisp"]))
        c5 = _z_prior(fix_st, float(sm_mu["fix_st"]), float(sm_sd["fix_st"]))
        c6 = _z_prior(sac_st, float(sm_mu["sac_st"]), float(sm_sd["sac_st"]))
        c7 = bm.astype(np.float32)
        c8 = _z_prior(blink_dens, float(sm_mu["blink_dens"]), float(sm_sd["blink_dens"]))

    full_seq = np.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8], axis=-1).astype(np.float32)

    win_len = int(round(window_sec * fs_hz))
    stride_len = max(1, int(round(stride_sec * fs_hz)))
    seq_ds = 5 if window_sec >= 10.0 else 1

    tab_rows: List[Dict[str, float]] = []
    meta_rows: List[Tuple[float, str, str, float, np.ndarray, float, float]] = []

    def _append_window(pos_idx: int, blk_label: str, gt_label: str) -> None:
        t_w0 = time.perf_counter()
        sl = slice(pos_idx, pos_idx + win_len)
        sw = full_seq[sl]
        if seq_ds > 1:
            ln = win_len // seq_ds
            sw = sw[: ln * seq_ds].reshape(ln, seq_ds, -1).mean(axis=1)

        feats = extract_window_features(p_for_tab[sl], gx[sl], gy[sl], bm[sl], cf[sl], fs_hz=fs_hz)
        feats = {k: v for k, v in feats.items() if k not in DROP_TAB_COLS}
        pz_w = c0[sl]
        feats["pupil_z_mean"] = float(np.mean(pz_w))
        feats["pupil_z_std"] = float(np.std(pz_w))
        feats["pupil_z_q90"] = float(np.percentile(pz_w, 90))
        feats["pupil_z_q10"] = float(np.percentile(pz_w, 10))
        feats["pupil_z_slope"] = float(np.polyfit(np.linspace(0, 1, len(pz_w)), pz_w, 1)[0]) if len(pz_w) >= 3 else 0.0
        feats["blink_dens_mean"] = float(np.mean(blink_dens[sl]))
        feats["blink_dens_max"] = float(np.max(blink_dens[sl]))
        feats["fix_st_frac"] = float(np.mean(fix_st[sl]))
        feats["sac_st_frac"] = float(np.mean(sac_st[sl]))
        feats.pop("pupil_mean", None)
        pre_ms = (time.perf_counter() - t_w0) * 1000.0

        tab_rows.append(feats)
        meta_rows.append((
            float(0.5 * (t[pos_idx] + t[pos_idx + win_len - 1])),
            gt_label,
            blk_label,
            pre_ms,
            sw,
            float(np.mean(gx[sl])),
            float(np.mean(gy[sl])),
        ))

    rejected_windows = 0
    last_window_valid = False

    def _is_usable(pos_idx: int) -> bool:
        return float(1.0 - np.mean(bm[pos_idx:pos_idx + win_len])) >= MIN_VALID_FRACTION

    if blocks:
        # Extract pure within-task windows (never straddling synthetic 2.0s inter-task concatenation gaps)
        for blk in blocks:
            idx_b = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
            if idx_b.size < win_len:
                continue
            pos, i1 = int(idx_b[0]), int(idx_b[-1]) + 1
            gt_lbl_b = CLASS_NAMES[blk.label]
            while pos + win_len <= i1:
                last_window_valid = _is_usable(pos)
                if last_window_valid:
                    _append_window(pos, blk.block_name, gt_lbl_b)
                else:
                    rejected_windows += 1
                pos += stride_len
    else:
        pos = 0
        while pos + win_len <= len(t):
            # No face / closed eyes / tracker dropout must yield "no estimate", not a class label
            last_window_valid = _is_usable(pos)
            if last_window_valid:
                _append_window(pos, "live", "Unlabeled")
            else:
                rejected_windows += 1
            pos += stride_len

    if not tab_rows:
        return pd.DataFrame(), {
            "frames": int(len(t)),
            "valid_windows": 0,
            "invalid_samples": int(np.sum(bm > 0.5)),
            "is_proxy": is_proxy,
            "window_sec": window_sec,
            "normalization_mode": use_mode,
            "duration_s": dur_total,
            "rejected_windows": rejected_windows,
            "last_window_valid": last_window_valid,
        }

    tab_df = pd.DataFrame(tab_rows).reindex(columns=tab_col_order, fill_value=0.0).fillna(0.0).astype(np.float32)
    tab_z = tab_df.copy()

    if use_mode == "subject_session":
        # Fit unsupervised per-subject tabular z-score across task windows (matching extract_colet_v2.py)
        in_task_idx = [idx for idx, m in enumerate(meta_rows) if m[2] != "unlabeled"]
        fit_df = tab_df.iloc[in_task_idx] if len(in_task_idx) >= 5 else tab_df
        for col in tab_col_order:
            mu = float(fit_df[col].mean())
            sd = float(fit_df[col].std())
            tab_z[col] = ((tab_df[col] - mu) / (sd if sd > 1e-6 else 1.0)).clip(-6.0, 6.0)
    else:
        w_key = _nearest_window_key(window_sec, list(priors["tabular_by_window_sec"].keys()))
        tb_mu = priors["tabular_by_window_sec"][w_key]["mean"]
        tb_sd = priors["tabular_by_window_sec"][w_key]["std"]
        for col in tab_col_order:
            mu = float(tb_mu[col])
            sd = float(tb_sd[col])
            tab_z[col] = ((tab_df[col] - mu) / (sd if sd > 1e-6 else 1.0)).clip(-6.0, 6.0)

    # Filter to target_block_name AFTER subject normalization so single-task replay keeps valid subject baseline!
    indices_to_emit = list(range(len(meta_rows)))
    if target_block_name and target_block_name != "all":
        indices_to_emit = [idx for idx in indices_to_emit if meta_rows[idx][2] == target_block_name]

    ema_p: Optional[np.ndarray] = None
    stable_idx = 0
    cand_idx = 0
    cand_cnt = 0
    out_rows = []

    for idx in indices_to_emit:
        ts_c, gt_lbl, blk_lbl, pre_ms, sw, gx_m, gy_m = meta_rows[idx]
        feat_vec = tab_z.iloc[idx].to_numpy(dtype=np.float32)
        if predictor.model_type == "gbdt":
            pred = predictor.predict_tabular(feat_vec)
        elif predictor.model_type == "hybrid_ensemble":
            pred = predictor.predict_hybrid(sw, feat_vec)
        else:
            pred = predictor.predict_sequence(sw)

        rp = np.array([pred.probabilities[n] for n in CLASS_NAMES], dtype=np.float64)
        if ema_p is None:
            ema_p = rp.copy()
            stable_idx = pred.label_idx
        else:
            ema_p = ema_alpha * rp + (1.0 - ema_alpha) * ema_p
        cand = int(np.argmax(ema_p))
        if cand == stable_idx:
            cand_cnt = 0
        else:
            if cand == cand_idx:
                cand_cnt += 1
            else:
                cand_idx = cand
                cand_cnt = 1
            if cand_cnt >= hysteresis:
                stable_idx = cand
                cand_cnt = 0

        raw_feats = tab_rows[idx]
        out_rows.append({
            "timestamp_s": ts_c,
            "task_block": blk_lbl,
            "ground_truth": gt_lbl,
            "raw_state": pred.label_name,
            "smoothed_state": CLASS_NAMES[stable_idx],
            "confidence": float(ema_p[stable_idx]),
            "raw_confidence": pred.confidence,
            "prob_low": float(ema_p[0]),
            "prob_medium": float(ema_p[1]),
            "prob_high": float(ema_p[2]),
            "raw_prob_low": pred.probabilities["Low"],
            "raw_prob_medium": pred.probabilities["Medium"],
            "raw_prob_high": pred.probabilities["High"],
            "preprocessing_ms": pre_ms,
            "model_ms": pred.model_latency_ms,
            "total_ms": pre_ms + pred.model_latency_ms,
            "valid_window": True,
            "pupil_dilation_z": raw_feats["pupil_z_mean"],
            "saccade_freq_hz": raw_feats["saccade_freq_hz"],
            "fix_dur_mean_s": raw_feats["fix_dur_mean_s"],
            "blink_rate_bpm": raw_feats["blink_rate_bpm"],
            "gaze_vel_mean_deg_s": raw_feats["gaze_vel_mean_deg_s"],
            "gaze_x_mean": gx_m,
            "gaze_y_mean": gy_m,
        })

    stats = {
        "frames": int(len(t)),
        "valid_windows": len(out_rows),
        "invalid_samples": int(np.sum(bm > 0.5)),
        "is_proxy": is_proxy,
        "window_sec": window_sec,
        "normalization_mode": use_mode,
        "target_block": target_block_name or "all",
        "duration_s": dur_total,
        "rejected_windows": rejected_windows,
        "last_window_valid": last_window_valid,
    }
    return pd.DataFrame(out_rows), stats


class WebcamHighPredictor:
    """High / Not high model for webcams (scripts/train_webcam_two_level.py). Use together with `to_two_levels`."""

    model_type = "gbdt"  # tells the engine to pass one row of tabular features per window
    window_sec = 10.0

    def __init__(self, path: Path) -> None:
        saved = joblib.load(path)
        columns = list(load_reference_priors()["tab_col_order"])
        self._model, self._cols = saved["model"], [columns.index(c) for c in saved["features"]]

    def predict_tabular(self, features: np.ndarray) -> PredictionResult:
        t0 = time.perf_counter()
        p = float(self._model.predict_proba(np.asarray(features)[self._cols].reshape(1, -1))[0, 1])
        ms = (time.perf_counter() - t0) * 1000.0
        # The model knows only "not High"; the engine needs three names, and `to_two_levels` merges them again
        probs = {"Low": 1.0 - p, "Medium": 0.0, "High": p}
        return PredictionResult(2 if p > 0.5 else 0, "High" if p > 0.5 else "Low", probs, max(p, 1.0 - p), ms, "webcam_two_level")


def to_two_levels(sdf: pd.DataFrame, hysteresis: int = 2) -> pd.DataFrame:
    """Reduce Low / Medium / High output to High / Not high, for sensors that cannot see the pupil.

    High means that P(High) is above 0.5. The Low and Medium probabilities are dropped, since they are not known.
    """
    if sdf.empty:
        return sdf
    out = sdf.copy()
    raw_high = (out["raw_prob_high"] > 0.5).to_numpy()
    ema_high = (out["prob_high"] > 0.5).to_numpy()
    stable, streak, states = bool(ema_high[0]), 0, []
    for is_high in ema_high:
        streak = streak + 1 if is_high != stable else 0
        if streak >= hysteresis:
            stable, streak = bool(is_high), 0
        states.append(stable)
    smoothed = np.array(states)
    out["raw_state"] = np.where(raw_high, "High", NOT_HIGH)
    out["smoothed_state"] = np.where(smoothed, "High", NOT_HIGH)
    out["raw_confidence"] = np.where(raw_high, out["raw_prob_high"], 1.0 - out["raw_prob_high"])
    out["confidence"] = np.where(smoothed, out["prob_high"], 1.0 - out["prob_high"])
    out["prob_not_high"], out["raw_prob_not_high"] = 1.0 - out["prob_high"], 1.0 - out["raw_prob_high"]
    return out.drop(columns=["prob_low", "prob_medium", "raw_prob_low", "raw_prob_medium"], errors="ignore")


def samples_to_webcam_dataframe(samples: list) -> pd.DataFrame:
    """Convert `StreamingSample` webcam readings into a clean eye_df preserving EAR blinks.

    Only measured frames are returned: a window is never filled up with artificial "calm" data.
    """
    rows = []
    for s in samples:
        is_b = bool(getattr(s, "is_blink", False))
        p_val = 0.0 if is_b else max(float(s.pupil_size), 1e-4)
        c_val = 0.1 if is_b else float(s.confidence)
        rows.append({
            "time": float(s.timestamp_s),
            "pupil_size": p_val,
            "x_coordinate": float(s.gaze_x),
            "y_coordinate": float(s.gaze_y),
            "confidence": c_val,
        })
    if not rows:
        return pd.DataFrame(columns=["time", "pupil_size", "x_coordinate", "y_coordinate", "confidence"])

    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
