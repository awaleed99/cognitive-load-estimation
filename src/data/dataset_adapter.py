"""Dataset adapter abstraction for building windowed datasets cleanly.

Supports:
- OpenNeuroDS007169Adapter (primary real infrared Pupil Core n-back dataset)
- GenericCSVAdapter (for prerecorded session CSV files uploaded in the dashboard)
- SyntheticSmokeTestAdapter (EXPLICITLY labeled synthetic data strictly for
  unit/CI smoke tests — NEVER for scientific evaluation or manuscript claims!)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.data.dataset_loader import SubjectRecording, load_ds007169
from src.data.preprocessing import PreprocessConfig, DataQualityReport, preprocess_eye_stream
from src.features.extraction import (
    FEATURE_DICTIONARY,
    SEQUENCE_CHANNELS,
    build_sequence_tensor,
    extract_window_features,
)


@dataclass
class WindowedDataset:
    X_seq: np.ndarray            # (N, L, C) float32 tensor for PatchTST
    X_tab: pd.DataFrame          # (N, F) tabular features for GBDT & analytics
    y: np.ndarray                # (N,) int64 labels in {0, 1, 2}
    subjects: np.ndarray         # (N,) string subject IDs
    timestamps: np.ndarray       # (N,) window center timestamps (s)
    raw_levels: np.ndarray       # (N,) original task level strings
    window_sec: float
    stride_sec: float
    fs_hz: float
    quality_reports: Dict[str, DataQualityReport]
    is_synthetic: bool = False
    dataset_name: str = "openneuro_ds007169"


def _compute_subject_baseline(
    clean_df: pd.DataFrame,
    baseline_interval: Optional[Tuple[float, float]],
    fallback_first_sec: float = 30.0,
) -> Tuple[float, float]:
    """Compute causal subject baseline pupil mean & std from fixation interval ONLY."""
    t = clean_df["time"].to_numpy(dtype=np.float64)
    p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
    bmask = clean_df["blink_mask"].to_numpy(dtype=np.float64) > 0.5

    if baseline_interval is not None:
        sel = (t >= baseline_interval[0]) & (t <= baseline_interval[1]) & (~bmask) & (p > 0)
    else:
        sel = (t <= t[0] + fallback_first_sec) & (~bmask) & (p > 0)

    if sel.sum() < 20:
        # Safe fallback: all non-blink samples of the recording (documented if triggered)
        sel = (~bmask) & (p > 0)
    vals = p[sel]
    if vals.size < 2:
        return 1.0, 1.0
    # Use robust median and MAD-scaled std for outlier resistance
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    std = mad if mad > 1e-4 else float(np.std(vals))
    return med, max(std, 1e-4)


def build_windowed_dataset_from_recordings(
    recordings: List[SubjectRecording],
    window_sec: float = 3.0,
    stride_sec: float = 1.0,
    preprocess_cfg: Optional[PreprocessConfig] = None,
    min_valid_fraction: float = 0.5,
    subject_baseline_norm: bool = True,
    fov_deg_h: float = 50.0,
    fov_deg_v: float = 30.0,
    velocity_threshold_deg_s: float = 30.0,
    dataset_name: str = "openneuro_ds007169",
    is_synthetic: bool = False,
) -> WindowedDataset:
    """Convert loaded SubjectRecordings into aligned sequence tensors and tabular features."""
    pcfg = preprocess_cfg or PreprocessConfig()
    fs_hz = pcfg.target_fs_hz
    win_len = int(round(window_sec * fs_hz))
    stride_len = max(1, int(round(stride_sec * fs_hz)))

    seq_list: List[np.ndarray] = []
    tab_rows: List[Dict[str, float]] = []
    labels: List[int] = []
    sub_ids: List[str] = []
    ts_list: List[float] = []
    raw_lvls: List[str] = []
    q_reports: Dict[str, DataQualityReport] = {}

    feat_names = [f["name"] for f in FEATURE_DICTIONARY]

    for rec in recordings:
        clean_df, qrep = preprocess_eye_stream(rec.eye_df, pcfg)
        q_reports[rec.subject_id] = qrep

        if subject_baseline_norm:
            b_mean, b_std = _compute_subject_baseline(clean_df, rec.baseline_interval)
        else:
            b_mean, b_std = None, None

        t = clean_df["time"].to_numpy(dtype=np.float64)
        p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
        gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
        gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
        bm = clean_df["blink_mask"].to_numpy(dtype=np.float32)
        cf = clean_df["confidence"].to_numpy(dtype=np.float64)

        for blk in rec.blocks:
            idx = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
            if idx.size < win_len:
                continue
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            pos = i0
            while pos + win_len <= i1:
                sl = slice(pos, pos + win_len)
                valid_frac = float(1.0 - np.mean(bm[sl]))
                if valid_frac >= min_valid_fraction:
                    seq = build_sequence_tensor(
                        pupil=p[sl],
                        gaze_x=gx[sl],
                        gaze_y=gy[sl],
                        blink_mask=bm[sl],
                        confidence=cf[sl],
                        fs_hz=fs_hz,
                        baseline_pupil_mean=b_mean,
                        baseline_pupil_std=b_std,
                        fov_deg_h=fov_deg_h,
                        fov_deg_v=fov_deg_v,
                    )
                    feats = extract_window_features(
                        pupil=p[sl],
                        gaze_x=gx[sl],
                        gaze_y=gy[sl],
                        blink_mask=bm[sl],
                        confidence=cf[sl],
                        fs_hz=fs_hz,
                        baseline_pupil_mean=b_mean,
                        baseline_pupil_std=b_std,
                        fov_deg_h=fov_deg_h,
                        fov_deg_v=fov_deg_v,
                        velocity_threshold_deg_s=velocity_threshold_deg_s,
                    )
                    seq_list.append(seq)
                    tab_rows.append(feats)
                    labels.append(int(blk.label))
                    sub_ids.append(rec.subject_id)
                    ts_list.append(float(0.5 * (t[pos] + t[pos + win_len - 1])))
                    raw_lvls.append(blk.raw_level)
                pos += stride_len

    if not seq_list:
        raise RuntimeError("No valid windows extracted. Check timestamps, block labels, and min_valid_fraction.")

    X_seq = np.stack(seq_list, axis=0).astype(np.float32)
    X_tab = pd.DataFrame(tab_rows)[feat_names].fillna(0.0).astype(np.float32)
    return WindowedDataset(
        X_seq=X_seq,
        X_tab=X_tab,
        y=np.asarray(labels, dtype=np.int64),
        subjects=np.asarray(sub_ids, dtype=object),
        timestamps=np.asarray(ts_list, dtype=np.float64),
        raw_levels=np.asarray(raw_lvls, dtype=object),
        window_sec=window_sec,
        stride_sec=stride_sec,
        fs_hz=fs_hz,
        quality_reports=q_reports,
        is_synthetic=is_synthetic,
        dataset_name=dataset_name,
    )


def save_windowed_dataset(ds: WindowedDataset, out_dir: str | Path, tag: str) -> Dict[str, Path]:
    """Persist sequence tensor (.npz) and tabular features (.csv) cleanly."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seq_path = out / f"{ds.dataset_name}_{tag}_sequences.npz"
    csv_path = out / f"{ds.dataset_name}_{tag}_features.csv"

    np.savez_compressed(
        seq_path,
        X_seq=ds.X_seq,
        y=ds.y,
        subjects=ds.subjects.astype(str),
        timestamps=ds.timestamps,
        raw_levels=ds.raw_levels.astype(str),
        window_sec=np.array([ds.window_sec]),
        stride_sec=np.array([ds.stride_sec]),
        fs_hz=np.array([ds.fs_hz]),
        channels=np.array(SEQUENCE_CHANNELS),
        is_synthetic=np.array([ds.is_synthetic]),
    )

    meta_df = ds.X_tab.copy()
    meta_df.insert(0, "subject_id", ds.subjects)
    meta_df.insert(1, "timestamp_s", ds.timestamps)
    meta_df.insert(2, "raw_level", ds.raw_levels)
    meta_df.insert(3, "label", ds.y)
    meta_df.to_csv(csv_path, index=False)
    return {"sequences": seq_path, "features_csv": csv_path}


def load_windowed_dataset(seq_path: str | Path, csv_path: str | Path, dataset_name: str = "openneuro_ds007169") -> WindowedDataset:
    npz = np.load(seq_path, allow_pickle=False)
    df = pd.read_csv(csv_path)
    feat_cols = [f["name"] for f in FEATURE_DICTIONARY if f["name"] in df.columns]
    return WindowedDataset(
        X_seq=npz["X_seq"].astype(np.float32),
        X_tab=df[feat_cols].astype(np.float32),
        y=npz["y"].astype(np.int64),
        subjects=npz["subjects"].astype(object),
        timestamps=npz["timestamps"].astype(np.float64),
        raw_levels=npz["raw_levels"].astype(object),
        window_sec=float(npz["window_sec"][0]),
        stride_sec=float(npz["stride_sec"][0]),
        fs_hz=float(npz["fs_hz"][0]),
        quality_reports={},
        is_synthetic=bool(npz["is_synthetic"][0]) if "is_synthetic" in npz else False,
        dataset_name=dataset_name,
    )


def create_synthetic_smoke_recordings(
    n_subjects: int = 4,
    block_dur_sec: float = 12.0,
    fs_hz: float = 50.0,
    seed: int = 42,
) -> List[SubjectRecording]:
    """Generate explicitly-labeled SYNTHETIC recordings for CI/unit smoke tests ONLY.

    NEVER use these recordings as scientific evidence or reported benchmark results.
    """
    from src.data.dataset_loader import TaskBlock

    rng = np.random.default_rng(seed)
    recordings: List[SubjectRecording] = []
    dt = 1.0 / fs_hz

    for s_idx in range(n_subjects):
        sub = f"SYNTH-{s_idx+1:02d}"
        base_pupil = rng.uniform(3.8, 5.2)
        segments = []
        blocks: List[TaskBlock] = []
        t_cur = 0.0

        # 10s baseline fixation
        n_b = int(10.0 * fs_hz)
        tb = t_cur + np.arange(n_b) * dt
        pb = base_pupil + rng.normal(0, 0.08, size=n_b)
        gxb = np.clip(0.5 + rng.normal(0, 0.01, size=n_b), 0.0, 1.0)
        gyb = np.clip(0.5 + rng.normal(0, 0.01, size=n_b), 0.0, 1.0)
        cf_b = np.clip(rng.normal(0.95, 0.03, size=n_b), 0.7, 1.0)
        segments.append(pd.DataFrame({"time": tb, "pupil_size": pb, "x_coordinate": gxb, "y_coordinate": gyb, "norm_pos_x": gxb, "norm_pos_y": gyb, "confidence": cf_b}))
        baseline_iv = (t_cur, t_cur + 10.0)
        t_cur += 10.0

        for lbl, lvl_name, dilation, gaze_jitter in [(0, "1-back", 0.02, 0.015), (1, "2-back", 0.14, 0.035), (2, "3-back", 0.28, 0.065)]:
            n_t = int(block_dur_sec * fs_hz)
            tt = t_cur + np.arange(n_t) * dt
            pt = base_pupil * (1.0 + dilation + 0.03 * np.sin(2 * np.pi * 0.25 * (tt - t_cur))) + rng.normal(0, 0.07, size=n_t)
            gx = np.clip(0.5 + np.cumsum(rng.normal(0, gaze_jitter * 0.25, size=n_t)) % 0.6 - 0.3, 0.0, 1.0)
            gy = np.clip(0.5 + np.cumsum(rng.normal(0, gaze_jitter * 0.25, size=n_t)) % 0.6 - 0.3, 0.0, 1.0)
            cf = np.clip(rng.normal(0.93, 0.05, size=n_t), 0.7, 1.0)
            # Inject 2 synthetic blinks per block
            for b_pos in (int(0.25 * n_t), int(0.75 * n_t)):
                pt[b_pos:b_pos + 6] = 0.0
                cf[b_pos:b_pos + 6] = 0.1
            segments.append(pd.DataFrame({"time": tt, "pupil_size": pt, "x_coordinate": gx, "y_coordinate": gy, "norm_pos_x": gx, "norm_pos_y": gy, "confidence": cf}))
            blocks.append(TaskBlock(sub, f"synth_{lvl_name}", lvl_name, lbl, t_cur, t_cur + block_dur_sec))
            t_cur += block_dur_sec

        eye_df = pd.concat(segments, ignore_index=True)
        recordings.append(SubjectRecording(sub, eye_df, pd.DataFrame(), blocks, baseline_iv, fs_hz, {"synthetic": True}))

    return recordings
