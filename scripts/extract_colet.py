"""Extract COLET v3 (47 subjects x 4 tasks) from MATLAB v7.3 MCOS tables into compact NPZ + CSV."""

from __future__ import annotations

import json
import struct
from pathlib import Path
import h5py
import numpy as np
import pandas as pd


def read_str_list(f: h5py.File, ds: h5py.Dataset) -> list[str]:
    refs = np.array(ds).ravel()
    out = []
    for r in refs:
        arr = np.array(f[r]).ravel()
        if arr.dtype.kind in ("u", "i"):
            out.append("".join(chr(int(c)) for c in arr if c > 0))
        else:
            out.append(str(arr))
    return out


def read_col_as_array(f: h5py.File, ref) -> np.ndarray:
    obj = f[ref]
    if isinstance(obj, h5py.Dataset):
        if obj.dtype == h5py.ref_dtype:
            # Skip string/cell object columns like base_data/method
            return np.array([])
        return np.array(obj).ravel()
    return np.array([])


def main() -> None:
    mat_path = Path(r"d:\Antigravity\cognitive-load-estimation\data\raw\colet\data_v3.mat")
    out_dir = Path(r"d:\Antigravity\cognitive-load-estimation\data\processed\colet")
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(mat_path, "r") as f:
        mcos = f["#subsystem#"]["MCOS"]
        # Scan MCOS sequentially for all 7-slot table definitions (anchored on col_names datasets)
        tables = []
        n_mcos = mcos.shape[1]
        for i in range(6, n_mcos):
            obj = f[mcos[0, i]]
            if isinstance(obj, h5py.Dataset) and obj.dtype == h5py.ref_dtype:
                refs = np.array(obj).ravel()
                if refs.size > 0:
                    r0 = f[refs[0]]
                    if isinstance(r0, h5py.Dataset) and r0.dtype in (np.uint16, np.uint8):
                        # Verify next slot is metadata Group with VariableNamesOriginal
                        if i + 1 < n_mcos and isinstance(f[mcos[0, i + 1]], h5py.Group) and "VariableNamesOriginal" in f[mcos[0, i + 1]].keys():
                            cols = read_str_list(f, obj)
                            dref = f[mcos[0, i - 5]]
                            tables.append((i, cols, np.array(dref).ravel()))

        print(f"Total validated MATLAB tables found: {len(tables)}")
        # Group tables by subject! Notice each subject has:
        # 4 gaze, 4 pupil, 4 blinks, 4 annotation, (and 1 subject_info -> 17 tables OR 16 tables + 47 at end)
        # Let's check the sequence of table types!
        def ttype(cols):
            if "gaze_timestamp" in cols:
                return "gaze"
            if "pupil_timestamp" in cols:
                return "pupil"
            if "start_timestamp" in cols:
                return "blinks"
            if any(c.startswith("mental") for c in cols):
                return "ann"
            return "info"

        kinds = [ttype(t[1]) for t in tables]
        from collections import Counter
        print("Table kind counts:", Counter(kinds))
        print("First 25 kinds:", kinds[:25])
        print("Last 20 kinds:", kinds[-20:])

        # Map each subject strictly by order of appearance of gaze/pupil/blinks/ann blocks
        gaze_t = [t for t, k in zip(tables, kinds) if k == "gaze"]
        pupil_t = [t for t, k in zip(tables, kinds) if k == "pupil"]
        blink_t = [t for t, k in zip(tables, kinds) if k == "blinks"]
        ann_t = [t for t, k in zip(tables, kinds) if k == "ann"]
        assert len(gaze_t) == 188 and len(pupil_t) == 188 and len(blink_t) == 188 and len(ann_t) == 188

        # Verify task ordering using annotation column names (mental_1..4)!
        meta_rows = []
        for idx in range(188):
            si = idx // 4
            ti = idx % 4
            sub_id = f"colet-{si+1:02d}"
            task_num = ti + 1

            # Annotation
            _, a_cols, a_drefs = ann_t[idx]
            assert any(c.endswith(f"_{task_num}") for c in a_cols), f"Mismatch at idx={idx}: {a_cols}"
            ann_dict = {}
            for cname, dr in zip(a_cols, a_drefs):
                arr = read_col_as_array(f, dr)
                base_k = cname.rsplit("_", 1)[0]
                ann_dict[base_k] = float(arr[0]) if arr.size > 0 else np.nan

            # Pupil (extract timestamp, eye_id, confidence, norm_pos_x/y, diameter, diameter_3d, model_confidence)
            _, p_cols, p_drefs = pupil_t[idx]
            p_map = dict(zip(p_cols, p_drefs))
            p_ts = read_col_as_array(f, p_map["pupil_timestamp"]).astype(np.float64)
            p_eye = read_col_as_array(f, p_map["eye_id"]).astype(np.int8)
            p_conf = read_col_as_array(f, p_map["confidence"]).astype(np.float32)
            p_diam = read_col_as_array(f, p_map["diameter"]).astype(np.float32)
            p_diam3d = read_col_as_array(f, p_map["diameter_3d"]).astype(np.float32)
            p_nx = read_col_as_array(f, p_map["norm_pos_x"]).astype(np.float32)
            p_ny = read_col_as_array(f, p_map["norm_pos_y"]).astype(np.float32)

            # Gaze (timestamp, confidence, norm_pos_x, norm_pos_y, gaze_point_3d_x/y/z)
            _, g_cols, g_drefs = gaze_t[idx]
            g_map = dict(zip(g_cols, g_drefs))
            g_ts = read_col_as_array(f, g_map["gaze_timestamp"]).astype(np.float64)
            g_conf = read_col_as_array(f, g_map["confidence"]).astype(np.float32)
            g_nx = read_col_as_array(f, g_map["norm_pos_x"]).astype(np.float32)
            g_ny = read_col_as_array(f, g_map["norm_pos_y"]).astype(np.float32)

            # Blinks (start_timestamp, end_timestamp, duration, confidence)
            _, b_cols, b_drefs = blink_t[idx]
            b_map = dict(zip(b_cols, b_drefs))
            b_start = read_col_as_array(f, b_map["start_timestamp"]).astype(np.float64) if "start_timestamp" in b_map else np.array([], dtype=np.float64)
            b_end = read_col_as_array(f, b_map["end_timestamp"]).astype(np.float64) if "end_timestamp" in b_map else np.array([], dtype=np.float64)
            b_dur = read_col_as_array(f, b_map["duration"]).astype(np.float32) if "duration" in b_map else np.array([], dtype=np.float32)

            dur_s = float(g_ts[-1] - g_ts[0]) if g_ts.size > 1 else 0.0
            d3_valid = p_diam3d[np.isfinite(p_diam3d) & (p_diam3d > 0) & (p_diam3d < 15)]
            npz_path = out_dir / f"{sub_id}_task{task_num}.npz"
            np.savez_compressed(
                npz_path,
                p_ts=p_ts, p_eye=p_eye, p_conf=p_conf, p_diam=p_diam, p_diam3d=p_diam3d, p_nx=p_nx, p_ny=p_ny,
                g_ts=g_ts, g_conf=g_conf, g_nx=g_nx, g_ny=g_ny,
                b_start=b_start, b_end=b_end, b_dur=b_dur,
            )
            meta_rows.append({
                "subject_id": sub_id,
                "task_num": task_num,
                "dur_s": round(dur_s, 2),
                "n_gaze": int(g_ts.size),
                "n_pupil": int(p_ts.size),
                "n_blinks": int(b_start.size),
                "d3_valid_pct": round(float(d3_valid.size / max(p_diam3d.size, 1) * 100), 1),
                "d3_med_mm": round(float(np.median(d3_valid)) if d3_valid.size else 0.0, 3),
                **ann_dict,
            })

        mdf = pd.DataFrame(meta_rows)
        mdf.to_csv(out_dir / "colet_metadata.csv", index=False)
        print("\n=== COLET v3 Extraction Complete: 188/188 trials verified! ===")
        print(mdf.groupby("task_num")[["dur_s", "n_gaze", "n_blinks", "d3_valid_pct", "d3_med_mm", "mental", "mean"]].agg(["mean", "std"]).round(2).to_string())
        print("\nNASA-RTLX `mean` percentiles:", np.percentile(mdf["mean"].dropna(), [0, 25, 33.3, 50, 66.7, 75, 100]).round(2))
        print("NASA-RTLX `mental` percentiles:", np.percentile(mdf["mental"].dropna(), [0, 25, 33.3, 50, 66.7, 75, 100]).round(2))


if __name__ == "__main__":
    main()
