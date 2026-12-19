"""Enhanced zero-leakage COLET v3 extractor (v2): ALL-channel unsupervised subject z-scoring.

Key upgrade over v1:
- Normalizes ALL continuous oculomotor channels (not just pupil!) per subject
  using ONLY the subject's unlabeled stream statistics (ZERO label leakage!).
- Adds explicit I-VT fixation flag, saccade flag, local gaze dispersion, and
  explicit blink indicator -> 9 pure physiological channels for PatchTST!
- Still ZERO task-1 baseline leakage, ZERO tracker confidence shortcut,
  ZERO raw absolute (x, y) coordinates, ZERO duration shortcut!
- Also includes a 15 s fixed-duration window (`stride=1.0 s`) alongside 1 s, 3 s, and 10 s!
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.colet_adapter import load_colet_recordings
from src.data.preprocessing import PreprocessConfig, preprocess_eye_stream
from src.features.extraction import extract_window_features
from src.features.fixation_saccade import compute_gaze_velocity_deg_s

COLET_V2_CHANNELS = [
    "pupil_mm_z",        # 3D pupil diameter (mm), subject-normalized
    "pupil_vel_z",       # Pupil dilation velocity, subject-normalized
    "gaze_vel_log_z",    # Log angular gaze velocity, subject-normalized
    "gaze_acc_log_z",    # Log angular acceleration, subject-normalized
    "gaze_disp_local_z", # Rolling 1s gaze dispersion (deg), subject-normalized
    "fix_state_z",       # Soft/binary I-VT fixation state (<30 deg/s), subject-normalized
    "sac_state_z",       # Soft/binary I-VT saccade state (>=30 deg/s), subject-normalized
    "blink_flag",        # Explicit Pupil Core blink indicator (raw 0/1)
    "blink_z",           # Explicit blink density proxy, subject-normalized
]

DROP_TAB_COLS = {"pupil_dilation", "pupil_dilation_z", "confidence_mean", "gaze_x_mean", "gaze_y_mean"}


def _robust_z(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    vals = arr[valid_mask & np.isfinite(arr)]
    if vals.size < 10:
        return np.zeros_like(arr, dtype=np.float32)
    mu = float(np.mean(vals))
    sd = float(np.std(vals))
    if sd < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - mu) / sd, -6.0, 6.0).astype(np.float32)


def _rolling_std(arr: np.ndarray, win: int) -> np.ndarray:
    s = pd.Series(arr)
    return s.rolling(win, min_periods=1, center=True).std().fillna(0.0).to_numpy(dtype=np.float64)


def extract_v2_window(
    recs,
    window_sec: float,
    stride_sec: float,
    fs_hz: float = 50.0,
    seq_downsample: int = 1,
    min_valid_fraction: float = 0.4,
    tag: str = "v2_10s",
    raw_label_mode: str = "task_3class",
) -> None:
    pcfg = PreprocessConfig(target_fs_hz=fs_hz, min_confidence=0.5, pupil_min_valid=1.2, pupil_max_valid=10.0)
    win_len = int(round(window_sec * fs_hz))
    stride_len = max(1, int(round(stride_sec * fs_hz)))
    out_dir = ROOT / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    seqs, tabs, labels, subs, tss, lvls = [], [], [], [], [], []
    disp_win = max(5, int(round(1.0 * fs_hz)))

    for rec in recs:
        clean_df, _ = preprocess_eye_stream(rec.eye_df, pcfg)
        t = clean_df["time"].to_numpy(dtype=np.float64)
        p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
        gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
        gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
        bm = clean_df["blink_mask"].to_numpy(dtype=np.float64)
        cf = clean_df["confidence"].to_numpy(dtype=np.float64)

        # Build continuous stream signals across subject's ENTIRE unlabeled recording
        valid_m = (bm < 0.5) & (p > 1.2) & (p < 10.0)
        p_vel = np.zeros_like(p)
        if p.size >= 2:
            p_vel[1:] = np.clip(np.diff(p) * fs_hz, -15.0, 15.0)
        gvel = np.clip(compute_gaze_velocity_deg_s(gx, gy, fs_hz, 50.0, 30.0), 0.0, 1500.0)
        gacc = np.zeros_like(gvel)
        if gvel.size >= 2:
            gacc[1:] = np.clip(np.abs(np.diff(gvel)) * fs_hz, 0.0, 50000.0)
        gdisp = np.hypot(_rolling_std(gx, disp_win) * 50.0, _rolling_std(gy, disp_win) * 30.0)
        fix_st = ((bm < 0.5) & (gvel < 30.0)).astype(np.float64)
        sac_st = ((bm < 0.5) & (gvel >= 30.0)).astype(np.float64)
        # Smooth causal blink density (~5s rolling mean) for temporal sequence channel
        blink_dens = pd.Series(bm).rolling(int(round(5.0 * fs_hz)), min_periods=1).mean().to_numpy(dtype=np.float64)

        # Unsupervised per-subject z-score on ALL task samples (zero labels touched!)
        all_task_mask = np.zeros(len(t), dtype=bool)
        for blk in rec.blocks:
            all_task_mask |= (t >= blk.start_time_s) & (t <= blk.end_time_s)

        c0 = _robust_z(p, valid_m & all_task_mask)
        c1 = _robust_z(p_vel, valid_m & all_task_mask)
        c2 = _robust_z(np.log1p(gvel), (bm < 0.5) & all_task_mask)
        c3 = _robust_z(np.log1p(gacc), (bm < 0.5) & all_task_mask)
        c4 = _robust_z(gdisp, (bm < 0.5) & all_task_mask)
        c5 = _robust_z(fix_st, all_task_mask)
        c6 = _robust_z(sac_st, all_task_mask)
        c7 = bm.astype(np.float32)
        c8 = _robust_z(blink_dens, all_task_mask)
        full_seq = np.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8], axis=-1).astype(np.float32)

        for blk in rec.blocks:
            idx = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
            if idx.size < win_len:
                continue
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            pos = i0
            while pos + win_len <= i1:
                sl = slice(pos, pos + win_len)
                if float(1.0 - np.mean(bm[sl])) >= min_valid_fraction:
                    sw = full_seq[sl]
                    if seq_downsample > 1:
                        L_new = win_len // seq_downsample
                        sw = sw[: L_new * seq_downsample].reshape(L_new, seq_downsample, -1).mean(axis=1)

                    feats = extract_window_features(
                        pupil=p[sl], gaze_x=gx[sl], gaze_y=gy[sl], blink_mask=bm[sl],
                        confidence=cf[sl], fs_hz=fs_hz,
                        baseline_pupil_mean=None, baseline_pupil_std=None,
                    )
                    feats = {k: v for k, v in feats.items() if k not in DROP_TAB_COLS}
                    # Add unsupervised quantile stats of normalized pupil & blink density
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

                    seqs.append(sw)
                    tabs.append(feats)
                    labels.append(int(blk.label))
                    subs.append(rec.subject_id)
                    tss.append(float(0.5 * (t[pos] + t[pos + win_len - 1])))
                    lvls.append(blk.raw_level)
                pos += stride_len

    X_seq = np.stack(seqs, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    sub_arr = np.asarray(subs, dtype=str)
    ts_arr = np.asarray(tss, dtype=np.float64)
    lvl_arr = np.asarray(lvls, dtype=str)

    # Unsupervised per-subject z-score of tabular features (zero labels touched!)
    df_t = pd.DataFrame(tabs).fillna(0.0).astype(np.float32)
    fcols = list(df_t.columns)
    df_t["subject_id"] = sub_arr
    for c in fcols:
        mu = df_t.groupby("subject_id")[c].transform("mean")
        sd = df_t.groupby("subject_id")[c].transform("std").replace(0, 1.0).fillna(1.0)
        df_t[c] = ((df_t[c] - mu) / sd).clip(-6.0, 6.0)
    df_t = df_t[fcols].fillna(0.0).astype(np.float32)

    np.savez_compressed(
        out_dir / f"colet_v3_{tag}_z_sequences.npz",
        X_seq=X_seq, y=y, subjects=sub_arr, timestamps=ts_arr, raw_levels=lvl_arr,
        window_sec=np.array([window_sec]), stride_sec=np.array([stride_sec]),
        fs_hz=np.array([fs_hz / seq_downsample]), channels=np.array(COLET_V2_CHANNELS), is_synthetic=np.array([False]),
    )
    meta = df_t.copy()
    meta.insert(0, "subject_id", sub_arr); meta.insert(1, "timestamp_s", ts_arr); meta.insert(2, "raw_level", lvl_arr); meta.insert(3, "label", y)
    meta.to_csv(out_dir / f"colet_v3_{tag}_z_features.csv", index=False)
    counts = pd.Series(y).value_counts().sort_index().to_dict()
    print(f"[{tag}] win={window_sec}s stride={stride_sec}s | X_seq={X_seq.shape} X_tab={df_t.shape} | counts={counts}", flush=True)


def main() -> None:
    recs, _ = load_colet_recordings(ROOT / "data" / "processed" / "colet", label_mode="task_3class")
    print(f"Loaded {len(recs)} COLET v3 subjects (v2 ALL-channel unsupervised z-score, zero label leakage).", flush=True)
    extract_v2_window(recs, window_sec=1.0, stride_sec=1.0, fs_hz=50.0, seq_downsample=1, tag="v2_1s")
    extract_v2_window(recs, window_sec=3.0, stride_sec=1.0, fs_hz=50.0, seq_downsample=1, tag="v2_3s")
    extract_v2_window(recs, window_sec=10.0, stride_sec=1.0, fs_hz=50.0, seq_downsample=5, tag="v2_10s")
    extract_v2_window(recs, window_sec=15.0, stride_sec=1.0, fs_hz=50.0, seq_downsample=5, tag="v2_15s")


if __name__ == "__main__":
    main()
