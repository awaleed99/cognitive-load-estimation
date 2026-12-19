"""Leakage-free COLET v3 feature extraction & multi-window pipeline (1s, 3s, 10s, 20s).

Strictly eliminates:
- Task-1 baseline referencing (zero baseline leakage!)
- Raw absolute gaze x/y coordinates (translation-invariant velocities/deltas only)
- Tracker confidence shortcuts (optional flag; pure oculomotor mode drops confidence)
- Variable-length trial duration shortcuts (fixed-duration sliding windows!)

Produces aligned sequence tensors (for PatchTST) and tabular features (for GBDT)
under BOTH raw zero-calibration and unsupervised per-subject z-score normalization.
"""

from __future__ import annotations

import argparse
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
from src.utils.visualization import plot_feature_distributions

# Pure, translation-invariant, zero-task1-leakage channels for PatchTST (C = 7)
COLET_PURE_CHANNELS = [
    "pupil_mm",           # 3D spherical pupil diameter in mm (or subject-normalized mm)
    "pupil_vel_mm_s",     # Rate of pupil dilation/constriction
    "gaze_dx_deg",        # Relative horizontal gaze displacement per step (deg)
    "gaze_dy_deg",        # Relative vertical gaze displacement per step (deg)
    "gaze_vel_log",       # Log-compressed angular gaze velocity log1p(deg/s)
    "gaze_acc_log",       # Log-compressed angular acceleration log1p(deg/s^2)
    "blink_flag",         # Explicit Pupil Core blink indicator (0/1)
]

# Tabular features strictly independent of task-1 baseline, confidence, and raw x/y position
DROP_TAB_COLS = {
    "pupil_dilation",
    "pupil_dilation_z",
    "confidence_mean",
    "gaze_x_mean",
    "gaze_y_mean",
}


def build_pure_sequence(
    pupil: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    bm: np.ndarray,
    fs_hz: float,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
) -> np.ndarray:
    p = np.asarray(pupil, dtype=np.float32)
    x = np.asarray(gx, dtype=np.float32)
    y = np.asarray(gy, dtype=np.float32)
    b = np.asarray(bm, dtype=np.float32)

    p_vel = np.zeros_like(p)
    dx = np.zeros_like(x)
    dy = np.zeros_like(y)
    if p.size >= 2:
        p_vel[1:] = np.clip(np.diff(p) * fs_hz, -15.0, 15.0)
        dx[1:] = np.clip(np.diff(x) * fov_deg_h, -30.0, 30.0)
        dy[1:] = np.clip(np.diff(y) * fov_deg_v, -30.0, 30.0)

    gvel = np.clip(compute_gaze_velocity_deg_s(x, y, fs_hz, fov_deg_h, fov_deg_v).astype(np.float32), 0.0, 1500.0)
    gacc = np.zeros_like(gvel)
    if gvel.size >= 2:
        gacc[1:] = np.clip(np.abs(np.diff(gvel)) * fs_hz, 0.0, 50000.0)

    seq = np.stack([p, p_vel, dx, dy, np.log1p(gvel), np.log1p(gacc), b], axis=-1)
    return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_for_window(
    recs,
    window_sec: float,
    stride_sec: float,
    fs_hz: float,
    seq_downsample: int = 1,
    min_valid_fraction: float = 0.4,
    out_dir: Path = Path("data/features"),
    tag: str = "colet_pure",
    make_eda_plot: bool = False,
) -> dict:
    pcfg = PreprocessConfig(target_fs_hz=fs_hz, min_confidence=0.5, pupil_min_valid=1.2, pupil_max_valid=10.0)
    win_len = int(round(window_sec * fs_hz))
    stride_len = max(1, int(round(stride_sec * fs_hz)))

    seq_raw_list = []
    seq_z_list = []
    tab_raw_rows = []
    tab_z_rows = []
    labels = []
    subjects = []
    timestamps = []
    raw_levels = []

    for rec in recs:
        clean_df, _ = preprocess_eye_stream(rec.eye_df, pcfg)
        t = clean_df["time"].to_numpy(dtype=np.float64)
        p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
        gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
        gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
        bm = clean_df["blink_mask"].to_numpy(dtype=np.float32)
        cf = clean_df["confidence"].to_numpy(dtype=np.float64)

        # Unsupervised per-subject pupil stats across the subject's valid stream (NO labels ever touched!)
        valid_p = p[(bm < 0.5) & (p > 1.2) & (p < 10.0)]
        sub_p_med = float(np.median(valid_p)) if valid_p.size > 10 else float(np.median(p))
        sub_p_std = max(float(np.std(valid_p)) if valid_p.size > 10 else float(np.std(p)), 1e-3)
        p_z_stream = np.clip((p - sub_p_med) / sub_p_std, -8.0, 8.0)

        for blk in rec.blocks:
            idx = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
            if idx.size < win_len:
                continue
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            pos = i0
            while pos + win_len <= i1:
                sl = slice(pos, pos + win_len)
                if float(1.0 - np.mean(bm[sl])) >= min_valid_fraction:
                    sr = build_pure_sequence(p[sl], gx[sl], gy[sl], bm[sl], fs_hz=fs_hz)
                    sz = build_pure_sequence(p_z_stream[sl], gx[sl], gy[sl], bm[sl], fs_hz=fs_hz)
                    if seq_downsample > 1:
                        # Average-pool non-overlapping bins to keep sequence compact & fast for PatchTST!
                        L_new = win_len // seq_downsample
                        sr = sr[: L_new * seq_downsample].reshape(L_new, seq_downsample, -1).mean(axis=1)
                        sz = sz[: L_new * seq_downsample].reshape(L_new, seq_downsample, -1).mean(axis=1)

                    feats_r = extract_window_features(
                        pupil=p[sl], gaze_x=gx[sl], gaze_y=gy[sl], blink_mask=bm[sl],
                        confidence=cf[sl], fs_hz=fs_hz,
                        baseline_pupil_mean=None, baseline_pupil_std=None,
                    )
                    feats_r = {k: v for k, v in feats_r.items() if k not in DROP_TAB_COLS}
                    # Also add sub-z pupil summary (unsupervised, NO task-1 label used!)
                    feats_z = dict(feats_r)
                    pz_w = p_z_stream[sl]
                    feats_z["pupil_sub_z_mean"] = float(np.mean(pz_w))
                    feats_z["pupil_sub_z_std"] = float(np.std(pz_w))
                    feats_z["pupil_sub_z_q90"] = float(np.percentile(pz_w, 90))
                    feats_z["pupil_sub_z_q10"] = float(np.percentile(pz_w, 10))
                    # Replace raw pupil_mean in z-version with normalized pupil_sub_z_mean
                    feats_z.pop("pupil_mean", None)

                    seq_raw_list.append(sr)
                    seq_z_list.append(sz)
                    tab_raw_rows.append(feats_r)
                    tab_z_rows.append(feats_z)
                    labels.append(int(blk.label))
                    subjects.append(rec.subject_id)
                    timestamps.append(float(0.5 * (t[pos] + t[pos + win_len - 1])))
                    raw_levels.append(blk.raw_level)
                pos += stride_len

    X_seq_raw = np.stack(seq_raw_list, axis=0).astype(np.float32)
    X_seq_z = np.stack(seq_z_list, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    subs = np.asarray(subjects, dtype=str)
    ts = np.asarray(timestamps, dtype=np.float64)
    lvls = np.asarray(raw_levels, dtype=str)

    # Full unsupervised per-subject z-score of tabular features (zero labels touched!)
    df_raw = pd.DataFrame(tab_raw_rows).fillna(0.0).astype(np.float32)
    df_z = pd.DataFrame(tab_z_rows).fillna(0.0).astype(np.float32)
    z_cols = list(df_z.columns)
    df_z_full = df_z.copy()
    df_z_full["subject_id"] = subs
    for c in z_cols:
        mu = df_z_full.groupby("subject_id")[c].transform("mean")
        sd = df_z_full.groupby("subject_id")[c].transform("std").replace(0, 1.0).fillna(1.0)
        df_z_full[c] = ((df_z_full[c] - mu) / sd).clip(-6.0, 6.0)
    df_z_full = df_z_full[z_cols].fillna(0.0).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Save RAW (zero-calibration)
    np.savez_compressed(
        out_dir / f"colet_v3_{tag}_raw_sequences.npz",
        X_seq=X_seq_raw, y=y, subjects=subs, timestamps=ts, raw_levels=lvls,
        window_sec=np.array([window_sec]), stride_sec=np.array([stride_sec]),
        fs_hz=np.array([fs_hz / seq_downsample]), channels=np.array(COLET_PURE_CHANNELS), is_synthetic=np.array([False]),
    )
    meta_raw = df_raw.copy()
    meta_raw.insert(0, "subject_id", subs); meta_raw.insert(1, "timestamp_s", ts); meta_raw.insert(2, "raw_level", lvls); meta_raw.insert(3, "label", y)
    meta_raw.to_csv(out_dir / f"colet_v3_{tag}_raw_features.csv", index=False)

    # Save Z_SUBJ (unsupervised subject-normalized — ZERO label leakage!)
    np.savez_compressed(
        out_dir / f"colet_v3_{tag}_z_sequences.npz",
        X_seq=X_seq_z, y=y, subjects=subs, timestamps=ts, raw_levels=lvls,
        window_sec=np.array([window_sec]), stride_sec=np.array([stride_sec]),
        fs_hz=np.array([fs_hz / seq_downsample]), channels=np.array(COLET_PURE_CHANNELS), is_synthetic=np.array([False]),
    )
    meta_z = df_z_full.copy()
    meta_z.insert(0, "subject_id", subs); meta_z.insert(1, "timestamp_s", ts); meta_z.insert(2, "raw_level", lvls); meta_z.insert(3, "label", y)
    meta_z.to_csv(out_dir / f"colet_v3_{tag}_z_features.csv", index=False)

    if make_eda_plot:
        plot_df = meta_z.rename(columns={"pupil_sub_z_mean": "pupil_dilation_z"})
        plot_df["pupil_std"] = meta_raw["pupil_std"]
        plot_feature_distributions(plot_df, ROOT / "results" / "figures" / "eda_colet_distributions.png")

    counts = pd.Series(y).value_counts().sort_index().to_dict()
    print(f"[{tag}] win={window_sec}s stride={stride_sec}s | X_seq={X_seq_raw.shape} X_tab_raw={df_raw.shape} X_tab_z={df_z_full.shape} | counts={counts}", flush=True)
    return {"tag": tag, "n": len(y), "seq_shape": list(X_seq_raw.shape), "counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label-mode", default="task_3class")
    args = parser.parse_args()

    recs, _ = load_colet_recordings(ROOT / "data" / "processed" / "colet", label_mode=args.label_mode)
    print(f"Loaded {len(recs)} COLET v3 subjects (label_mode={args.label_mode}, ZERO task-1 baseline).", flush=True)
    out_dir = ROOT / "data" / "features"

    # 1s & 3s at full 50 Hz (required Pack 8 ablation: L=50 and L=150!)
    extract_for_window(recs, window_sec=1.0, stride_sec=1.0, fs_hz=50.0, seq_downsample=1, out_dir=out_dir, tag=f"{args.label_mode}_1s")
    extract_for_window(recs, window_sec=3.0, stride_sec=1.0, fs_hz=50.0, seq_downsample=1, out_dir=out_dir, tag=f"{args.label_mode}_3s", make_eda_plot=True)
    # 10s & 20s fixed-duration sliding windows (pooled to 10 Hz -> L=100, L=200!) — captures full blink & pupil dynamics!
    extract_for_window(recs, window_sec=10.0, stride_sec=2.0, fs_hz=50.0, seq_downsample=5, out_dir=out_dir, tag=f"{args.label_mode}_10s")
    extract_for_window(recs, window_sec=20.0, stride_sec=2.0, fs_hz=50.0, seq_downsample=5, out_dir=out_dir, tag=f"{args.label_mode}_20s")


if __name__ == "__main__":
    main()
