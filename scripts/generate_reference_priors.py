"""Generate empirical COLET v3 population reference priors (1s, 3s, 10s) for single-clip & live webcam inference.

Why this exists:
- Full multi-task sessions (~3-4 min covering Low, Medium, and High tasks) can be
  unsupervisedly self-normalized per subject across the whole recording.
- Short single-state clips (e.g., a 10-20s live webcam capture or a single uploaded task CSV)
  CANNOT be self-normalized to zero mean without collapsing every physiological state to z=0
  (which maps to High in COLET v3 because 67.5% of COLET windows are High workload).
- Anchoring pupil features to a short calm resting baseline (`SessionCalibrator`) while
  normalizing sensor-independent oculomotor/blink features against the empirical COLET v3
  population subject priors preserves real Low, Medium, and High separation without label leakage.
"""

from __future__ import annotations

import json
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

DROP_TAB_COLS = {"pupil_dilation", "pupil_dilation_z", "confidence_mean", "gaze_x_mean", "gaze_y_mean"}


def main() -> None:
    recs, _ = load_colet_recordings(ROOT / "data" / "processed" / "colet", label_mode="task_3class")
    fs_hz = 50.0
    pcfg = PreprocessConfig(target_fs_hz=fs_hz, min_confidence=0.5, pupil_min_valid=1.2, pupil_max_valid=10.0)
    disp_win = int(round(1.0 * fs_hz))

    df_train = pd.read_csv(ROOT / "data" / "features" / "colet_v3_v2_10s_z_features.csv", nrows=2)
    tab_col_order = [c for c in df_train.columns if c not in ("subject_id", "timestamp_s", "raw_level", "label")]

    stream_means, stream_stds = [], []
    per_win_tabs: dict[str, tuple[list[dict], list[dict]]] = {
        "1": ([], []),
        "3": ([], []),
        "10": ([], []),
    }

    for rec in recs:
        clean_df, _ = preprocess_eye_stream(rec.eye_df, pcfg)
        t = clean_df["time"].to_numpy(dtype=np.float64)
        p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
        gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
        gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
        bm = clean_df["blink_mask"].to_numpy(dtype=np.float64)
        cf = clean_df["confidence"].to_numpy(dtype=np.float64)

        valid_m = (bm < 0.5) & (p > 1.2) & (p < 10.0)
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

        all_m = np.zeros(len(t), dtype=bool)
        t1_m = np.zeros(len(t), dtype=bool)
        for b in rec.blocks:
            m = (t >= b.start_time_s) & (t <= b.end_time_s)
            all_m |= m
            if b.label == 0:
                t1_m |= m

        p_mu_all = float(np.mean(p[valid_m & all_m]))
        p_sd_all = float(np.std(p[valid_m & all_m]))
        p_mu_t1 = float(np.mean(p[valid_m & t1_m])) if np.any(valid_m & t1_m) else p_mu_all
        p_vel_rel = p_vel / max(p_mu_t1, 1e-6)

        stream_means.append({
            "p_shift_rel": (p_mu_all - p_mu_t1) / max(p_mu_t1, 1e-6),
            "p_vel_rel_mu": float(np.mean(p_vel_rel[valid_m & all_m])),
            "gvel_log": float(np.mean(np.log1p(gvel[(bm < 0.5) & all_m]))),
            "gacc_log": float(np.mean(np.log1p(gacc[(bm < 0.5) & all_m]))),
            "gdisp": float(np.mean(gdisp[(bm < 0.5) & all_m])),
            "fix_st": float(np.mean(fix_st[all_m])),
            "sac_st": float(np.mean(sac_st[all_m])),
            "blink_dens": float(np.mean(blink_dens[all_m])),
        })
        stream_stds.append({
            "p_rel_sd": p_sd_all / max(p_mu_t1, 1e-6),
            "p_vel_rel_sd": float(np.std(p_vel_rel[valid_m & all_m])),
            "gvel_log": float(np.std(np.log1p(gvel[(bm < 0.5) & all_m]))),
            "gacc_log": float(np.std(np.log1p(gacc[(bm < 0.5) & all_m]))),
            "gdisp": float(np.std(gdisp[(bm < 0.5) & all_m])),
            "fix_st": float(np.std(fix_st[all_m])),
            "sac_st": float(np.std(sac_st[all_m])),
            "blink_dens": float(np.std(blink_dens[all_m])),
        })

        c0 = np.clip((p - p_mu_all) / max(p_sd_all, 1e-6), -6.0, 6.0)
        p_scaled_full = p * (3.5 / max(p_mu_t1, 1e-4))

        for w_key, w_sec in [("1", 1.0), ("3", 3.0), ("10", 10.0)]:
            win_len = int(round(w_sec * fs_hz))
            stride_len = int(round(1.0 * fs_hz))
            sub_tabs = []
            for blk in rec.blocks:
                idx = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
                if idx.size < win_len:
                    continue
                pos, i1 = int(idx[0]), int(idx[-1]) + 1
                while pos + win_len <= i1:
                    sl = slice(pos, pos + win_len)
                    if float(1.0 - np.mean(bm[sl])) >= 0.4:
                        feats = extract_window_features(p_scaled_full[sl], gx[sl], gy[sl], bm[sl], cf[sl], fs_hz=fs_hz)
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
                        sub_tabs.append(feats)
                    pos += stride_len
            if sub_tabs:
                sdf_t = pd.DataFrame(sub_tabs)[tab_col_order]
                per_win_tabs[w_key][0].append(sdf_t.mean().to_dict())
                per_win_tabs[w_key][1].append(sdf_t.std().replace(0, 1.0).fillna(1.0).to_dict())

    out_payload = {
        "source": "COLET v3 (47 subjects, empirical median of per-subject unsupervised statistics)",
        "reference_pupil_mm": 3.5,
        "tab_col_order": tab_col_order,
        "stream_mean": {k: round(float(v), 6) for k, v in pd.DataFrame(stream_means).median().to_dict().items()},
        "stream_std": {k: round(float(v), 6) for k, v in pd.DataFrame(stream_stds).median().to_dict().items()},
        "tabular_by_window_sec": {
            w_key: {
                "mean": {k: round(float(v), 6) for k, v in pd.DataFrame(m_list).median().to_dict().items()},
                "std": {k: round(float(v), 6) for k, v in pd.DataFrame(s_list).median().to_dict().items()},
            }
            for w_key, (m_list, s_list) in per_win_tabs.items()
        },
    }
    out_path = ROOT / "models" / "configs" / "colet_v2_reference_priors.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved empirical reference priors to {out_path} ({len(tab_col_order)} tabular features, windows=1s/3s/10s).")


if __name__ == "__main__":
    main()
