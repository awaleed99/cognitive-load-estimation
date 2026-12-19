"""Verify OpenNeuro ds007169 dataset integrity, schema, QC counts, and label balance."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_loader import CLASS_NAMES, load_ds007169


def main() -> None:
    ds_root = ROOT / "data" / "raw" / "ds007169"
    desc_path = ds_root / "dataset_description.json"
    with open(desc_path, "r", encoding="utf-8") as f:
        desc = json.load(f)

    print(f"Dataset: {desc['Name']}")
    print(f"DOI:     {desc.get('DatasetDOI')}")
    print(f"License: {desc.get('License')}")
    print(f"Authors: {', '.join(desc.get('Authors', []))}")

    recs = load_ds007169(ds_root, class_mapping_mode="nback_3class_v1", include_tutorial=False)
    print(f"\nLoaded QC-passed subjects: {len(recs)}")

    rows = []
    for r in recs:
        p = r.eye_df["pupil_size"].to_numpy(dtype=np.float64)
        c = r.eye_df["confidence"].to_numpy(dtype=np.float64)
        nx = r.eye_df["norm_pos_x"].to_numpy(dtype=np.float64)
        ny = r.eye_df["norm_pos_y"].to_numpy(dtype=np.float64)
        valid_pupil = np.mean((p > 0) & (p < 150) & (c >= 0.6))
        in_bounds = np.mean((nx >= -0.5) & (nx <= 1.5) & (ny >= -0.5) & (ny <= 1.5))
        block_summary = {b.raw_level: round(b.end_time_s - b.start_time_s, 1) for b in r.blocks}
        rows.append(
            {
                "subject_id": r.subject_id,
                "n_samples": len(r.eye_df),
                "duration_s": round(float(r.eye_df["time"].max() - r.eye_df["time"].min()), 1),
                "fs_hz": round(r.sampling_freq_hz, 2),
                "valid_pupil_pct": round(float(valid_pupil * 100), 1),
                "gaze_in_bounds_pct": round(float(in_bounds * 100), 1),
                "baseline_iv": f"{r.baseline_interval[0]:.1f}-{r.baseline_interval[1]:.1f}" if r.baseline_interval else "None",
                "n_blocks": len(r.blocks),
                "levels_dur_s": str(block_summary),
                "age": r.demographics.get("age"),
                "sex": r.demographics.get("sex"),
            }
        )

    df = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "tables" / "dataset_qc_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))

    # Print per-level stats (pupil z-score & behavioral accuracy!)
    lvl_rows = []
    for r in recs:
        t = r.eye_df["time"].to_numpy(dtype=np.float64)
        p = r.eye_df["pupil_size"].to_numpy(dtype=np.float64)
        c = r.eye_df["confidence"].to_numpy(dtype=np.float64)
        if r.baseline_interval:
            bmask = (t >= r.baseline_interval[0]) & (t <= r.baseline_interval[1]) & (p > 0) & (p < 150) & (c >= 0.6)
        else:
            bmask = (t <= t[0] + 30.0) & (p > 0) & (p < 150) & (c >= 0.6)
        b_med = float(np.median(p[bmask])) if bmask.sum() > 20 else float(np.median(p[(p > 0) & (p < 150)]))
        b_std = float(np.std(p[bmask])) if bmask.sum() > 20 else float(np.std(p[(p > 0) & (p < 150)]))
        for b in r.blocks:
            sel = (t >= b.start_time_s) & (t <= b.end_time_s) & (p > 0) & (p < 150) & (c >= 0.6)
            if sel.sum() > 20:
                lvl_rows.append(
                    {
                        "subject_id": r.subject_id,
                        "raw_level": b.raw_level,
                        "label": CLASS_NAMES[b.label],
                        "dur_s": b.end_time_s - b.start_time_s,
                        "valid_frac": float(np.mean(c[(t >= b.start_time_s) & (t <= b.end_time_s)] >= 0.6)),
                        "pupil_mean": float(np.mean(p[sel])),
                        "pupil_rel_base": float((np.mean(p[sel]) - b_med) / (b_med + 1e-6)),
                        "pupil_z_base": float((np.mean(p[sel]) - b_med) / (b_std + 1e-6)),
                        "task_acc": b.mean_accuracy,
                    }
                )
    ldf = pd.DataFrame(lvl_rows)
    print("\n=== Per-Level Physiological & Behavioral Summary (across subjects) ===")
    summary = ldf.groupby("raw_level")[["dur_s", "valid_frac", "pupil_rel_base", "pupil_z_base", "task_acc"]].agg(["mean", "std"])
    print(summary.round(4).to_string())
    ldf.to_csv(ROOT / "results" / "tables" / "dataset_level_signal_summary.csv", index=False)
    print(f"\nSaved QC reports to {out_csv}")


if __name__ == "__main__":
    main()
