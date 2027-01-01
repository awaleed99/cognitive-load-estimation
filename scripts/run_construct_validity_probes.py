"""Step 4: Construct-validity probes disentangling task condition vs. cognitive workload.

Addresses Major Weakness 1 rigorously on COLET v3 (47 subjects, 188 trials):
  1. Per-task disaggregated recall & predicted class breakdown (Task 1, 2, 3, 4 separately)
     from existing 47-fold LOSO OOF predictions (EXP-GBDT-10S, EXP-PTST-10S, EXP-ENS-10S).
  2. Held-out task-condition generalization probe (47-fold subject- AND task-independent LOSO):
       - Probe A: Train on Tasks {1, 2, 3} -> Test unseen Task 4 (High)
       - Probe B: Train on Tasks {1, 2, 4} -> Test unseen Task 3 (High)
  3. Blink-ablated 47-fold LOSO (7 sequence channels / 38 tabular features; ALL blink cues removed).
  4. Correlation of continuous OOF predicted load w_hat = P(Med) + 2*P(High) with subjective
     NASA-RTLX mean & mental demand (overall, within-subject centered, within single-task {1,2},
     and within dual-task {3,4}), plus 47-fold LOSO on pure fold-fitted NASA-RTLX tertiles!
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats

from scripts.run_reviewer_ablations_and_baselines import (
    load_colet_v2,
    summarize_oof,
    train_torch_fold_gpu,
)
from src.evaluation.metrics import CLASS_NAMES, compute_classification_metrics
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.models.patchtst import PatchTSTClassifier, PatchTSTConfig

BLINK_TAB_COLS = [
    "blink_count", "blink_rate_bpm", "blink_fraction",
    "blink_dur_total_s", "blink_dens_mean", "blink_dens_max",
]


def per_task_breakdown(eid: str, meta_df: pd.DataFrame) -> Dict[str, Any]:
    log = json.load(open(ROOT / "results" / "logs" / f"loso_{eid}.json", "r", encoding="utf-8"))
    P = np.asarray(log["y_proba"], dtype=np.float64)
    d = meta_df.copy()
    d["p0"], d["p1"], d["p2"] = P[:, 0], P[:, 1], P[:, 2]
    d["win_pred"] = np.argmax(P, axis=1)

    # EMA 0.25 and 0.10
    for alpha, cname in [(0.25, "ema25_pred"), (0.10, "ema10_pred")]:
        ds = d.sort_values(["subject_id", "raw_level", "timestamp_s"]).copy()
        for col in ("p0", "p1", "p2"):
            ds[col] = ds.groupby(["subject_id", "raw_level"])[col].transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean())
        ds = ds.sort_index()
        d[cname] = np.argmax(ds[["p0", "p1", "p2"]].to_numpy(), axis=1)

    # Trial-level
    g = d.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
    g["trial_pred"] = np.argmax(g[["p0", "p1", "p2"]].to_numpy(), axis=1)

    out = {}
    for tk in ["task-1", "task-2", "task-3", "task-4"]:
        sub_w = d[d["raw_level"] == tk]
        sub_t = g[g["raw_level"] == tk]
        gt = int(sub_w["label"].iloc[0])
        out[tk] = {
            "gt_class": CLASS_NAMES[gt],
            "n_windows": int(len(sub_w)),
            "n_trials": int(len(sub_t)),
            "win_recall": float((sub_w["win_pred"] == gt).mean()),
            "ema25_recall": float((sub_w["ema25_pred"] == gt).mean()),
            "ema10_recall": float((sub_w["ema10_pred"] == gt).mean()),
            "trial_recall": float((sub_t["trial_pred"] == gt).mean()),
            "trial_pred_counts": {CLASS_NAMES[c]: int((sub_t["trial_pred"] == c).sum()) for c in range(3)},
        }
        print(
            f"  {eid:12s} | {tk} ({CLASS_NAMES[gt]:6s}): "
            f"win={out[tk]['win_recall']*100:5.1f}% ema25={out[tk]['ema25_recall']*100:5.1f}% "
            f"ema10={out[tk]['ema10_recall']*100:5.1f}% trial={out[tk]['trial_recall']*100:5.1f}% "
            f"({out[tk]['trial_pred_counts']})",
            flush=True,
        )
    return out


def run_heldout_task_probe(
    probe_name: str,
    held_out_task: str,
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    meta_df: pd.DataFrame,
    y: np.ndarray,
    subs: np.ndarray,
    pt_cfg: PatchTSTConfig,
    gcfg: GBDTConfig,
) -> Dict[str, Any]:
    raw_lvls = meta_df["raw_level"].to_numpy(dtype=str)
    unique_subs = sorted(np.unique(subs).tolist())
    test_mask_all = raw_lvls == held_out_task
    oof_gb = np.zeros((int(test_mask_all.sum()), 3), dtype=np.float32)
    oof_pt = np.zeros((int(test_mask_all.sum()), 3), dtype=np.float32)
    sub_test = subs[test_mask_all]
    y_test = y[test_mask_all]

    for fi, s in enumerate(unique_subs):
        tr_full_m = (subs != s) & (raw_lvls != held_out_task)
        te_m = (subs == s) & (raw_lvls == held_out_task)
        te_pos = (sub_test == s)
        if te_m.sum() == 0:
            continue
        tr_subs = sorted(np.unique(subs[tr_full_m]).tolist())
        n_val = max(3, len(tr_subs) // 8)
        val_subs = [tr_subs[(fi * 3 + j) % len(tr_subs)] for j in range(n_val)]
        val_m = np.isin(subs, val_subs) & tr_full_m
        tr_m = tr_full_m & (~val_m)

        gb_m = GBDTBaseline(gcfg).fit(X_tab[tr_full_m], y[tr_full_m])
        oof_gb[te_pos] = gb_m.predict_proba(X_tab[te_m])
        oof_pt[te_pos] = train_torch_fold_gpu(
            lambda: PatchTSTClassifier(pt_cfg),
            X_seq[tr_m], y[tr_m], X_seq[val_m], y[val_m], X_seq[te_m],
            seed=42 + fi,
            lr=4e-4,
            batch_size=512,
            epochs=30,
            patience=7,
        )

    oof_hyb = 0.5 * oof_pt + 0.5 * oof_gb
    out = {}
    for mname, P in [("GBDT", oof_gb), ("PatchTST", oof_pt), ("Hybrid", oof_hyb)]:
        wp = np.argmax(P, axis=1)
        win_rec = float((wp == y_test).mean())
        df_t = pd.DataFrame({"sub": sub_test, "p0": P[:, 0], "p1": P[:, 1], "p2": P[:, 2], "y": y_test})
        g = df_t.groupby("sub", as_index=False)[["p0", "p1", "p2", "y"]].mean()
        tp = np.argmax(g[["p0", "p1", "p2"]].to_numpy(), axis=1)
        tr_rec = float((tp == g["y"].to_numpy()).mean())
        counts = {CLASS_NAMES[c]: int((tp == c).sum()) for c in range(3)}
        out[mname] = {"win_high_recall": win_rec, "trial_high_recall": tr_rec, "trial_pred_counts": counts, "n_windows": int(len(y_test)), "n_trials": int(len(g))}
        print(f"  [{probe_name}] {mname:8s} -> unseen {held_out_task}: Win High-Recall={win_rec*100:.2f}% | Trial High-Recall={tr_rec*100:.2f}% ({counts})", flush=True)
    return out


def nasa_rtlx_correlation(meta_df: pd.DataFrame) -> Dict[str, Any]:
    log = json.load(open(ROOT / "results" / "logs" / "loso_EXP-ENS-10S.json", "r", encoding="utf-8"))
    P = np.asarray(log["y_proba"], dtype=np.float64)
    d = meta_df.copy()
    d["p0"], d["p1"], d["p2"] = P[:, 0], P[:, 1], P[:, 2]
    g = d.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
    g["task_num"] = g["raw_level"].str.replace("task-", "").astype(int)
    g["w_hat"] = g["p1"] + 2.0 * g["p2"]  # continuous expected workload in [0, 2]

    mdf = pd.read_csv(ROOT / "data" / "processed" / "colet" / "colet_metadata.csv")
    merged = g.merge(mdf[["subject_id", "task_num", "mean", "mental", "temporal", "effort", "frustration"]], on=["subject_id", "task_num"], how="inner")
    assert len(merged) == 188, f"Expected 188 merged trials, got {len(merged)}"

    # Within-subject centered scores (removes subject rating scale bias!)
    for col in ["w_hat", "mean", "mental"]:
        merged[f"{col}_c"] = merged[col] - merged.groupby("subject_id")[col].transform("mean")

    def _corr(df_sub: pd.DataFrame, x: str, y: str) -> Dict[str, float]:
        r_p, p_p = stats.pearsonr(df_sub[x], df_sub[y])
        r_s, p_s = stats.spearmanr(df_sub[x], df_sub[y])
        return {"pearson_r": float(r_p), "pearson_p": float(p_p), "spearman_rho": float(r_s), "spearman_p": float(p_s), "n": int(len(df_sub))}

    res = {
        "overall_mean_rtlx": _corr(merged, "w_hat", "mean"),
        "overall_mental_rtlx": _corr(merged, "w_hat", "mental"),
        "within_subject_mean_rtlx": _corr(merged, "w_hat_c", "mean_c"),
        "within_subject_mental_rtlx": _corr(merged, "w_hat_c", "mental_c"),
        "single_task_1_2_mean_rtlx": _corr(merged[merged["task_num"].isin([1, 2])], "w_hat", "mean"),
        "dual_task_3_4_mean_rtlx": _corr(merged[merged["task_num"].isin([3, 4])], "w_hat", "mean"),
        "single_task_1_2_mental_rtlx": _corr(merged[merged["task_num"].isin([1, 2])], "w_hat", "mental"),
        "dual_task_3_4_mental_rtlx": _corr(merged[merged["task_num"].isin([3, 4])], "w_hat", "mental"),
    }
    print("\n=== 4A. OOF PREDICTED LOAD (w_hat = P(Med)+2*P(High)) vs SUBJECTIVE NASA-RTLX (N=188) ===", flush=True)
    for k, v in res.items():
        print(f"  {k:32s}: r={v['pearson_r']:+.3f} (p={v['pearson_p']:.2e}) | rho={v['spearman_rho']:+.3f} (p={v['spearman_p']:.2e}) | n={v['n']}", flush=True)
    return res


def run_nasa_tertile_loso(X_seq: np.ndarray, X_tab: np.ndarray, meta_df: pd.DataFrame, subs: np.ndarray, gcfg: GBDTConfig) -> Dict[str, Any]:
    """47-fold LOSO predicting pure subjective NASA-RTLX mean tertiles (fold-fitted cutoffs!)."""
    mdf = pd.read_csv(ROOT / "data" / "processed" / "colet" / "colet_metadata.csv")
    d = meta_df.copy()
    d["task_num"] = d["raw_level"].str.replace("task-", "").astype(int)
    d = d.merge(mdf[["subject_id", "task_num", "mean"]], on=["subject_id", "task_num"], how="left")
    rtlx_win = d["mean"].to_numpy(dtype=np.float64)

    pt_cfg = PatchTSTConfig(
        seq_len=100, n_channels=9, num_classes=3, patch_len=20, stride=10,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.35, attn_dropout=0.1,
        head_dropout=0.35, channel_independent=False, use_revin=False, pooling="stats",
    )
    unique_subs = sorted(np.unique(subs).tolist())
    oof_gb = np.zeros((len(subs), 3), dtype=np.float32)
    oof_pt = np.zeros((len(subs), 3), dtype=np.float32)
    y_rtlx_oof = np.zeros(len(subs), dtype=np.int64)

    for fi, s in enumerate(unique_subs):
        tr_full_m = subs != s
        te_m = subs == s
        # Compute tertile thresholds strictly from training subjects' trial-level RTLX scores (zero leakage!)
        tr_trials = mdf[mdf["subject_id"] != s]["mean"].dropna().to_numpy(dtype=np.float64)
        q1, q2 = np.percentile(tr_trials, [33.333, 66.667])
        y_fold = np.where(rtlx_win <= q1, 0, np.where(rtlx_win <= q2, 1, 2)).astype(np.int64)
        y_rtlx_oof[te_m] = y_fold[te_m]

        tr_subs = sorted(np.unique(subs[tr_full_m]).tolist())
        n_val = max(3, len(tr_subs) // 8)
        val_subs = [tr_subs[(fi * 3 + j) % len(tr_subs)] for j in range(n_val)]
        val_m = np.isin(subs, val_subs) & tr_full_m
        tr_m = tr_full_m & (~val_m)

        gb_m = GBDTBaseline(gcfg).fit(X_tab[tr_full_m], y_fold[tr_full_m])
        oof_gb[te_m] = gb_m.predict_proba(X_tab[te_m])
        oof_pt[te_m] = train_torch_fold_gpu(
            lambda: PatchTSTClassifier(pt_cfg),
            X_seq[tr_m], y_fold[tr_m], X_seq[val_m], y_fold[val_m], X_seq[te_m],
            seed=42 + fi,
            lr=4e-4,
            batch_size=512,
            epochs=30,
            patience=7,
        )

    meta_r = meta_df.copy()
    meta_r["label"] = y_rtlx_oof
    r_gb = summarize_oof("RTLX-TERTILE-GBDT", "GBDT 10s (NASA-RTLX tertiles)", meta_r, y_rtlx_oof, subs, oof_gb)
    r_pt = summarize_oof("RTLX-TERTILE-PTST", "PatchTST 10s (NASA-RTLX tertiles)", meta_r, y_rtlx_oof, subs, oof_pt)
    r_hy = summarize_oof("RTLX-TERTILE-HYB", "Hybrid 10s (NASA-RTLX tertiles)", meta_r, y_rtlx_oof, subs, 0.5 * oof_pt + 0.5 * oof_gb)
    return {
        k: {m: v[m] for m in ["win_acc", "win_f1", "win_auc", "ema025_acc", "ema025_f1", "ema010_acc", "ema010_f1", "trial_acc", "trial_f1", "trial_auc"]}
        for k, v in [("GBDT", r_gb), ("PatchTST", r_pt), ("Hybrid", r_hy)]
    }


def main() -> None:
    t0 = time.time()
    X_seq, X_tab_df, meta_df, y, subs = load_colet_v2("v2_10s")
    X_tab = X_tab_df.to_numpy(dtype=np.float32)
    gcfg = GBDTConfig(implementation="hist_gbdt", max_iter=250, learning_rate=0.05, max_depth=6, min_samples_leaf=15, l2_regularization=1.0, class_weight="balanced", random_state=42)
    pt_cfg9 = PatchTSTConfig(
        seq_len=100, n_channels=9, num_classes=3, patch_len=20, stride=10,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.35, attn_dropout=0.1,
        head_dropout=0.35, channel_independent=False, use_revin=False, pooling="stats",
    )

    print("=== 1. PER-TASK DISAGGREGATED RECALL (FROM 47-FOLD LOSO OOF LOGS) ===", flush=True)
    pt_breakdown = {}
    for eid in ["EXP-GBDT-10S", "EXP-PTST-10S", "EXP-ENS-10S"]:
        pt_breakdown[eid] = per_task_breakdown(eid, meta_df)

    print("\n=== 2. HELD-OUT TASK-CONDITION GENERALIZATION PROBES (47-FOLD LOSO) ===", flush=True)
    probe_t4 = run_heldout_task_probe("TRAIN-T123-TEST-T4", "task-4", X_seq, X_tab, meta_df, y, subs, pt_cfg9, gcfg)
    probe_t3 = run_heldout_task_probe("TRAIN-T124-TEST-T3", "task-3", X_seq, X_tab, meta_df, y, subs, pt_cfg9, gcfg)

    print("\n=== 3. BLINK-ABLATED 47-FOLD LOSO (7-CH / 38-FEAT, ZERO BLINK SIGNALS) ===", flush=True)
    keep_tab_idx = [i for i, c in enumerate(X_tab_df.columns) if c not in BLINK_TAB_COLS]
    X_seq_nb = X_seq[:, :, :7].copy()  # drop ch7=blink_flag, ch8=blink_z
    X_tab_nb = X_tab[:, keep_tab_idx].copy()
    print(f"No-blink shapes: X_seq={X_seq_nb.shape}, X_tab={X_tab_nb.shape}", flush=True)
    pt_cfg7 = PatchTSTConfig(
        seq_len=100, n_channels=7, num_classes=3, patch_len=20, stride=10,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.35, attn_dropout=0.1,
        head_dropout=0.35, channel_independent=False, use_revin=False, pooling="stats",
    )
    unique_subs = sorted(np.unique(subs).tolist())
    oof_gb_nb = np.zeros((len(y), 3), dtype=np.float32)
    oof_pt_nb = np.zeros((len(y), 3), dtype=np.float32)
    for fi, s in enumerate(unique_subs):
        tr_full_m, te_m = subs != s, subs == s
        tr_subs = sorted(np.unique(subs[tr_full_m]).tolist())
        n_val = max(3, len(tr_subs) // 8)
        val_subs = [tr_subs[(fi * 3 + j) % len(tr_subs)] for j in range(n_val)]
        val_m = np.isin(subs, val_subs) & tr_full_m
        tr_m = tr_full_m & (~val_m)
        gb_m = GBDTBaseline(gcfg).fit(X_tab_nb[tr_full_m], y[tr_full_m])
        oof_gb_nb[te_m] = gb_m.predict_proba(X_tab_nb[te_m])
        oof_pt_nb[te_m] = train_torch_fold_gpu(
            lambda: PatchTSTClassifier(pt_cfg7),
            X_seq_nb[tr_m], y[tr_m], X_seq_nb[val_m], y[val_m], X_seq_nb[te_m],
            seed=42 + fi,
            lr=4e-4,
            batch_size=512,
            epochs=30,
            patience=7,
        )
    r_nb_gb = summarize_oof("NOBLINK-GBDT-10S", "GBDT 10s (No-Blink, 38 feat)", meta_df, y, subs, oof_gb_nb)
    r_nb_pt = summarize_oof("NOBLINK-PTST-10S", "PatchTST 10s (No-Blink, 7 ch)", meta_df, y, subs, oof_pt_nb)
    r_nb_hy = summarize_oof("NOBLINK-HYB-10S", "Hybrid 10s (No-Blink, 1s PTST+GBDT)", meta_df, y, subs, 0.5 * oof_pt_nb + 0.5 * oof_gb_nb)

    # 4A. NASA-RTLX correlation
    corr_res = nasa_rtlx_correlation(meta_df)

    # 4B. Pure subjective NASA-RTLX tertile LOSO
    print("\n=== 4B. PURE SUBJECTIVE NASA-RTLX TERTILE 47-FOLD LOSO (FOLD-FITTED CUTOFFS) ===", flush=True)
    rtlx_res = run_nasa_tertile_loso(X_seq, X_tab, meta_df, subs, gcfg)

    payload = {
        "per_task_breakdown": pt_breakdown,
        "heldout_task_probes": {"train_123_test_4": probe_t4, "train_124_test_3": probe_t3},
        "no_blink_loso": {
            k: {m: v[m] for m in ["win_acc", "win_f1", "win_auc", "ema025_acc", "ema025_f1", "ema010_acc", "ema010_f1", "trial_acc", "trial_f1", "trial_auc", "trial_f1_low", "trial_f1_med", "trial_f1_high"]}
            for k, v in [("GBDT", r_nb_gb), ("PatchTST", r_nb_pt), ("Hybrid", r_nb_hy)]
        },
        "nasa_rtlx_correlation": corr_res,
        "nasa_rtlx_tertile_loso": rtlx_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    tdir = ROOT / "results" / "tables"
    with open(tdir / "construct_validity_probes.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    summary_rows = []
    for k, d in payload["no_blink_loso"].items():
        summary_rows.append({"Probe": f"No-Blink (7ch/38f) {k}", **{m: d[m] for m in ["win_acc", "win_f1", "ema025_acc", "ema025_f1", "ema010_acc", "ema010_f1", "trial_acc", "trial_f1", "trial_auc"]}})
    for k, d in payload["nasa_rtlx_tertile_loso"].items():
        summary_rows.append({"Probe": f"NASA-RTLX Tertile {k}", **{m: d[m] for m in ["win_acc", "win_f1", "ema025_acc", "ema025_f1", "ema010_acc", "ema010_f1", "trial_acc", "trial_f1", "trial_auc"]}})
    pd.DataFrame(summary_rows).to_csv(tdir / "construct_validity_summary.csv", index=False)
    print(f"\nSaved {tdir / 'construct_validity_probes.json'} and summary CSV ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
