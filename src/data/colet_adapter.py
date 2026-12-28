"""COLET v3 dataset adapter (47 subjects x 4 visual-search tasks, 240 Hz Pupil Core).

Citation:
    Ktistakis, E., Skaramagkas, V., Manousos, D., Tachos, N. S., Tripoliti, E.,
    Fotiadis, D. I., & Tsiknakis, M. (2022). COLET: A dataset for cognitive
    workload estimation based on eye-tracking. Computer Methods and Programs
    in Biomedicine, 106989. https://doi.org/10.1016/j.cmpb.2022.106989

License: CC-BY-4.0 (Zenodo DOI: 10.5281/zenodo.7766785).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.data.dataset_loader import SubjectRecording, TaskBlock


def _align_colet_trial(npz_path: Path) -> Tuple[pd.DataFrame, float]:
    """Convert one COLET .npz trial (gaze + 3D pupil + explicit blinks) to a unified eye DataFrame."""
    z = np.load(npz_path)
    g_ts = z["g_ts"].astype(np.float64)
    g_nx = z["g_nx"].astype(np.float64)
    g_ny = z["g_ny"].astype(np.float64)
    g_cf = z["g_conf"].astype(np.float64)

    p_ts = z["p_ts"].astype(np.float64)
    p_d3 = z["p_diam3d"].astype(np.float64)
    p_cf = z["p_conf"].astype(np.float64)
    p_d2 = z["p_diam"].astype(np.float64)

    b_start = z["b_start"].astype(np.float64)
    b_end = z["b_end"].astype(np.float64)

    # Prefer 3D spherical pupil diameter in millimeters (immune to camera distance / angle slip!)
    good_d3 = np.isfinite(p_d3) & (p_d3 > 1.2) & (p_d3 < 10.0) & (p_cf >= 0.5)
    if good_d3.sum() >= 50:
        pt_use, pv_use = p_ts[good_d3], p_d3[good_d3]
    else:
        good_d2 = np.isfinite(p_d2) & (p_d2 > 5.0) & (p_d2 < 120.0) & (p_cf >= 0.5)
        pt_use, pv_use = p_ts[good_d2], p_d2[good_d2]

    # Sort & deduplicate timestamps (binocular samples share timestamps -> average)
    if pt_use.size > 0:
        pdf = pd.DataFrame({"t": np.round(pt_use, 4), "p": pv_use}).groupby("t", as_index=False)["p"].mean()
        p_t_u, p_v_u = pdf["t"].to_numpy(), pdf["p"].to_numpy()
    else:
        p_t_u, p_v_u = np.array([g_ts[0], g_ts[-1]]), np.array([3.5, 3.5])

    # Sort gaze stream
    ord_g = np.argsort(g_ts)
    g_ts, g_nx, g_ny, g_cf = g_ts[ord_g], g_nx[ord_g], g_ny[ord_g], g_cf[ord_g]
    t0 = float(g_ts[0])
    pupil_interp = np.interp(g_ts, p_t_u, p_v_u)

    # Mark explicit Pupil Core blink intervals + confidence dropouts
    blink_flag = np.zeros(g_ts.size, dtype=bool)
    for bs, be in zip(b_start, b_end):
        blink_flag |= (g_ts >= bs) & (g_ts <= be)
    # Zero out pupil during explicit blinks so downstream blink detector preserves them cleanly
    pupil_out = np.where(blink_flag, 0.0, pupil_interp)
    conf_out = np.where(blink_flag, 0.1, g_cf)

    dt_med = float(np.median(np.diff(g_ts))) if g_ts.size > 2 else (1.0 / 240.0)
    fs_hz = 1.0 / dt_med if dt_med > 1e-6 else 240.0

    df = pd.DataFrame(
        {
            "time": g_ts - t0,  # relative seconds starting at 0 for each trial
            "x_coordinate": np.clip(g_nx, 0.0, 1.0),
            "y_coordinate": np.clip(g_ny, 0.0, 1.0),
            "norm_pos_x": g_nx,
            "norm_pos_y": g_ny,
            "pupil_size": pupil_out,
            "confidence": np.clip(conf_out, 0.0, 1.0),
        }
    )
    return df, fs_hz


def load_colet_recordings(
    colet_dir: str | Path = "data/processed/colet",
    label_mode: str = "task_3class",
    subject_filter: Optional[str] = None,
) -> Tuple[List[SubjectRecording], pd.DataFrame]:
    """Load COLET v3 subjects into SubjectRecordings (one recording per subject).

    label_mode options:
      - 'task_3class': Task 1=Low (0), Task 2=Medium (1), Task 3&4=High (2)
      - 'task_1_2_4':  Task 1=Low (0), Task 2=Medium (1), Task 4=High (2)
      - 'nasa_mean_tertile': Tertiles of NASA-RTLX mean score (Low/Medium/High)
      - 'nasa_mental_tertile': Tertiles of NASA-RTLX mental demand score
    """
    cdir = Path(colet_dir)
    mdf = pd.read_csv(cdir / "colet_metadata.csv")

    if label_mode == "nasa_mean_tertile":
        q1, q2 = np.percentile(mdf["mean"].dropna(), [33.33, 66.67])
        mdf["label"] = mdf["mean"].apply(lambda v: 0 if v <= q1 else (1 if v <= q2 else 2))
    elif label_mode == "nasa_mental_tertile":
        q1, q2 = np.percentile(mdf["mental"].dropna(), [33.33, 66.67])
        mdf["label"] = mdf["mental"].apply(lambda v: 0 if v <= q1 else (1 if v <= q2 else 2))
    elif label_mode == "task_3class":
        mdf["label"] = mdf["task_num"].map({1: 0, 2: 1, 3: 2, 4: 2})
    elif label_mode == "task_1_2_4":
        mdf["label"] = mdf["task_num"].map({1: 0, 2: 1, 4: 2})
        mdf = mdf[mdf["label"].notna()].copy()
        mdf["label"] = mdf["label"].astype(int)
    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")

    if subject_filter is not None:
        mdf = mdf[mdf["subject_id"] == subject_filter].copy()

    recordings: List[SubjectRecording] = []
    for sub_id, grp in mdf.groupby("subject_id"):
        grp = grp.sort_values("task_num")
        dfs = []
        blocks: List[TaskBlock] = []
        t_offset = 0.0
        fs_last = 240.0
        baseline_iv = None

        for _, row in grp.iterrows():
            tnum = int(row["task_num"])
            npz_path = cdir / f"{sub_id}_task{tnum}.npz"
            if not npz_path.exists():
                continue
            tdf, fs_hz = _align_colet_trial(npz_path)
            fs_last = fs_hz
            dur = float(tdf["time"].max())
            tdf["time"] = tdf["time"] + t_offset
            dfs.append(tdf)
            lbl = int(row["label"])
            blocks.append(
                TaskBlock(
                    subject_id=str(sub_id),
                    block_name=f"task-{tnum}",
                    raw_level=f"task-{tnum}",
                    label=lbl,
                    start_time_s=t_offset,
                    end_time_s=t_offset + dur,
                    is_tutorial=False,
                    mean_accuracy=float(row["mean"]) if "mean" in row else None,
                )
            )
            # Do NOT use Task 1 as baseline during training/evaluation (avoids zero-variance Task 1 leakage!)
            t_offset += dur + 2.0  # 2 s gap between concatenated tasks

        if not dfs:
            continue
        eye_df = pd.concat(dfs, ignore_index=True)
        recordings.append(
            SubjectRecording(
                subject_id=str(sub_id),
                eye_df=eye_df,
                events_df=pd.DataFrame(),
                blocks=blocks,
                baseline_interval=baseline_iv,
                sampling_freq_hz=fs_last,
                demographics={"dataset": "COLET_v3", "label_mode": label_mode},
            )
        )
    return recordings, mdf
