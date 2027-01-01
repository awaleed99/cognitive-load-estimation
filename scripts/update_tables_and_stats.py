"""Step 1: Export exact 44-feature dictionary, backfill EMA(0.10) for 1s/3s LOSO logs,
and add Holm-Bonferroni adjusted p-values to paired statistical tests.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import CLASS_NAMES, compute_classification_metrics
from src.features.extraction import FEATURE_DICTIONARY

V2_ADDED_DEFS = {
    "pupil_z_mean": {
        "group": "pupil_norm",
        "unit": "z-score",
        "source": "diameter_3d (ch0)",
        "definition": "Window mean of unsupervised per-subject z-scored 3D pupil diameter",
        "preprocessing": "Blink mask + linear interp + SavGol + 50 Hz + per-subject z-score",
    },
    "pupil_z_std": {
        "group": "pupil_norm",
        "unit": "z-score",
        "source": "diameter_3d (ch0)",
        "definition": "Window std of unsupervised per-subject z-scored 3D pupil diameter",
        "preprocessing": "Blink mask + linear interp + SavGol + 50 Hz + per-subject z-score",
    },
    "pupil_z_q90": {
        "group": "pupil_norm",
        "unit": "z-score",
        "source": "diameter_3d (ch0)",
        "definition": "90th percentile of per-subject z-scored 3D pupil diameter in window",
        "preprocessing": "Blink mask + linear interp + SavGol + 50 Hz + per-subject z-score",
    },
    "pupil_z_q10": {
        "group": "pupil_norm",
        "unit": "z-score",
        "source": "diameter_3d (ch0)",
        "definition": "10th percentile of per-subject z-scored 3D pupil diameter in window",
        "preprocessing": "Blink mask + linear interp + SavGol + 50 Hz + per-subject z-score",
    },
    "pupil_z_slope": {
        "group": "pupil_norm",
        "unit": "z-score/win",
        "source": "diameter_3d (ch0)",
        "definition": "OLS linear slope of per-subject z-scored 3D pupil diameter over normalized [0,1] window time",
        "preprocessing": "Blink mask + linear interp + SavGol + 50 Hz + per-subject z-score",
    },
    "blink_dens_mean": {
        "group": "blink_norm",
        "unit": "ratio",
        "source": "blink events",
        "definition": "Window mean of causal 5 s rolling blink-flag fraction",
        "preprocessing": "Explicit Pupil Core blink mask + causal 5 s rolling mean",
    },
    "blink_dens_max": {
        "group": "blink_norm",
        "unit": "ratio",
        "source": "blink events",
        "definition": "Window max of causal 5 s rolling blink-flag fraction",
        "preprocessing": "Explicit Pupil Core blink mask + causal 5 s rolling mean",
    },
    "fix_st_frac": {
        "group": "fixation_state",
        "unit": "ratio",
        "source": "gaze_x, gaze_y, blink",
        "definition": "Fraction of samples in window classified as fixation (~blink & gaze_vel < 30 deg/s)",
        "preprocessing": "Gaze clean + finite diff + I-VT threshold (30 deg/s)",
    },
    "sac_st_frac": {
        "group": "saccade_state",
        "unit": "ratio",
        "source": "gaze_x, gaze_y, blink",
        "definition": "Fraction of samples in window classified as saccade (~blink & gaze_vel >= 30 deg/s)",
        "preprocessing": "Gaze clean + finite diff + I-VT threshold (30 deg/s)",
    },
}


def export_feature_dictionary_44() -> None:
    feat_csv = ROOT / "data" / "features" / "colet_v3_v2_10s_z_features.csv"
    df_cols = pd.read_csv(feat_csv, nrows=2)
    fcols = [c for c in df_cols.columns if c not in ("subject_id", "timestamp_s", "raw_level", "label")]
    assert len(fcols) == 44, f"Expected 44 features, found {len(fcols)}: {fcols}"

    base_map = {entry["name"]: entry for entry in FEATURE_DICTIONARY}
    dropped = [k for k in base_map.keys() if k not in fcols]
    print(f"Base dictionary size: {len(base_map)} | Dropped/replaced ({len(dropped)}): {dropped}")

    rows = []
    for i, name in enumerate(fcols, start=1):
        if name in base_map:
            e = base_map[name]
            rows.append({
                "index": i,
                "name": name,
                "origin": "base_35",
                "group": e["group"],
                "unit": e["unit"],
                "source": e["source"],
                "definition": e["definition"],
                "preprocessing": e["preprocessing"] + " + unsupervised per-subject z-score",
            })
        elif name in V2_ADDED_DEFS:
            e = V2_ADDED_DEFS[name]
            rows.append({
                "index": i,
                "name": name,
                "origin": "v2_stream_norm_9",
                "group": e["group"],
                "unit": e["unit"],
                "source": e["source"],
                "definition": e["definition"],
                "preprocessing": e["preprocessing"],
            })
        else:
            raise KeyError(f"Undocumented feature column: {name}")

    out_path = ROOT / "results" / "tables" / "feature_dictionary_44.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(rows)} rows; base_35={sum(r['origin']=='base_35' for r in rows)}, v2_stream_norm_9={sum(r['origin']=='v2_stream_norm_9' for r in rows)})")


def backfill_ema010() -> None:
    logs_dir = ROOT / "results" / "logs"
    targets = [
        ("EXP-GBDT-1S", "v2_1s"),
        ("EXP-GBDT-3S", "v2_3s"),
        ("EXP-PTST-1S", "v2_1s"),
        ("EXP-PTST-3S", "v2_3s"),
    ]
    for eid, tag in targets:
        log_path = logs_dir / f"loso_{eid}.json"
        with open(log_path, "r", encoding="utf-8") as f:
            r = json.load(f)
        feat_path = ROOT / "data" / "features" / f"colet_v3_{tag}_z_features.csv"
        df = pd.read_csv(feat_path, usecols=["subject_id", "timestamp_s", "raw_level", "label"])
        P = np.asarray(r["y_proba"], dtype=np.float64)
        y = np.asarray(r["y_true"], dtype=np.int64)
        assert len(df) == len(y) == len(P), f"Length mismatch in {eid}: {len(df)} vs {len(y)}"
        assert np.array_equal(df["label"].to_numpy(dtype=np.int64), y), f"Label mismatch in {eid}"

        d_ema = df.copy()
        d_ema["_i"] = np.arange(len(d_ema))
        d_ema["p0"], d_ema["p1"], d_ema["p2"] = P[:, 0], P[:, 1], P[:, 2]
        d_ema = d_ema.sort_values(["subject_id", "raw_level", "timestamp_s"])
        for col in ("p0", "p1", "p2"):
            d_ema[col] = d_ema.groupby(["subject_id", "raw_level"])[col].transform(
                lambda s: s.ewm(alpha=0.10, adjust=False).mean()
            )
        d_ema = d_ema.sort_values("_i")
        ema_proba = d_ema[["p0", "p1", "p2"]].to_numpy(dtype=np.float64)
        ema_pred = np.argmax(ema_proba, axis=1)
        ema_m = compute_classification_metrics(y, ema_pred, CLASS_NAMES)

        sub_m = []
        subs = np.asarray(r["subjects"], dtype=str)
        for s in sorted(np.unique(subs)):
            sm = subs == s
            sfm = compute_classification_metrics(y[sm], ema_pred[sm], CLASS_NAMES)
            sub_m.append({"subject_id": str(s), "accuracy": sfm["accuracy"], "macro_f1": sfm["macro_f1"]})

        r["causal_ema_010_metrics"] = ema_m
        r["causal_ema_010_subject_metrics"] = sub_m
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)
        print(f"Backfilled EMA(0.10) for {eid}: Acc={ema_m['accuracy']*100:.2f}%, Macro-F1={ema_m['macro_f1']*100:.2f}%")


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def apply_holm_to_paired_tests() -> None:
    st_path = ROOT / "results" / "tables" / "paired_statistical_tests.json"
    with open(st_path, "r", encoding="utf-8") as f:
        tests = json.load(f)

    # Family 1: Primary 4 evaluation-level comparisons EXP-ENS-10S vs EXP-GBDT-10S
    fam1_keys = [
        "EXP-ENS-10S (window) vs EXP-GBDT-10S (window)",
        "EXP-ENS-10S (ema025) vs EXP-GBDT-10S (ema025)",
        "EXP-ENS-10S (ema010) vs EXP-GBDT-10S (ema010)",
        "EXP-ENS-10S (trial) vs EXP-GBDT-10S (trial)",
    ]
    # Family 2: 3 window-size comparisons PatchTST vs GBDT at trial level
    fam2_keys = [
        "EXP-PTST-1S (trial) vs EXP-GBDT-1S (trial)",
        "EXP-PTST-3S (trial) vs EXP-GBDT-3S (trial)",
        "EXP-PTST-10S (trial) vs EXP-GBDT-10S (trial)",
    ]
    # Family 3: EXP-ENS-10S vs EXP-PTST-10S across 3 window/EMA levels
    fam3_keys = [
        "EXP-ENS-10S (window) vs EXP-PTST-10S (window)",
        "EXP-ENS-10S (ema025) vs EXP-PTST-10S (ema025)",
        "EXP-ENS-10S (ema010) vs EXP-PTST-10S (ema010)",
    ]

    for fam_name, keys in [
        ("ens_vs_gbdt_4levels", fam1_keys),
        ("ptst_vs_gbdt_3wins_trial", fam2_keys),
        ("ens_vs_ptst_3levels", fam3_keys),
    ]:
        idxs = [i for i, t in enumerate(tests) if t["comparison"] in keys]
        if not idxs:
            continue
        pt_adj = holm_bonferroni([tests[i]["p_value_ttest"] for i in idxs])
        pw_adj = holm_bonferroni([tests[i]["p_value_wilcoxon"] for i in idxs])
        print(f"\nHolm-Bonferroni family [{fam_name}] (m={len(idxs)}):")
        for k, i in enumerate(idxs):
            tests[i]["holm_family"] = fam_name
            tests[i]["p_ttest_holm"] = pt_adj[k]
            tests[i]["p_wilcoxon_holm"] = pw_adj[k]
            tests[i]["significant_ttest_holm"] = bool(pt_adj[k] < 0.05)
            tests[i]["significant_wilcoxon_holm"] = bool(pw_adj[k] < 0.05)
            print(
                f"  {tests[i]['comparison']:46s} | p_t={tests[i]['p_value_ttest']:.5f} (Holm {pt_adj[k]:.5f}) "
                f"| p_w={tests[i]['p_value_wilcoxon']:.5f} (Holm {pw_adj[k]:.5f})"
            )

    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(tests, f, indent=2)
    print(f"\nUpdated {st_path}")


if __name__ == "__main__":
    export_feature_dictionary_44()
    backfill_ema010()
    # Regenerate model_comparison.csv, per_class_metrics.csv, paired_statistical_tests.json, and figures
    import subprocess
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "build_final_report.py")])
    apply_holm_to_paired_tests()
