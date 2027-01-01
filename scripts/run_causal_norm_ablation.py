"""Step 3: Strictly causal / online deployable normalization 47-fold LOSO ablation.

Quantifies the exact delta between offline whole-session per-subject z-scoring ([0, T])
and deployable causal normalization regimes where ZERO future samples (t' > t) of any
test participant are ever accessed and all population priors are fitted strictly on
each LOSO fold's 46 training subjects:

  1. Cold-Start (0 s warm-up, training-fold prior only)
  2. Fixed 30 s Unlabeled Warm-Up (t <= 30 s of test subject + training-fold scale priors)
  3. Causal Expanding Online ([0, t] Bayesian shrinkage toward training-fold prior,
     tau_stream = 1500 samples = 30 s @ 50 Hz, tau_tab = 15 windows)
  4. Offline Session [0, T] (reference upper bound from v2_10s)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from scripts.run_reviewer_ablations_and_baselines import (
    DROP_TAB_COLS,
    summarize_oof,
    train_torch_fold_gpu,
)
from src.data.colet_adapter import load_colet_recordings
from src.data.preprocessing import PreprocessConfig, preprocess_eye_stream
from src.features.extraction import extract_window_features
from src.features.fixation_saccade import compute_gaze_velocity_deg_s
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.models.patchtst import PatchTSTClassifier, PatchTSTConfig


def extract_chronological_raw_subjects() -> Tuple[List[Dict[str, Any]], List[str]]:
    """Precompute raw 50 Hz continuous streams and raw 10 s window tabular dicts (exact v2_10s windows)."""
    fdir = ROOT / "data" / "features"
    df_ref = pd.read_csv(fdir / "colet_v3_v2_10s_z_features.csv", nrows=2)
    tab_cols = [c for c in df_ref.columns if c not in ("subject_id", "timestamp_s", "raw_level", "label")]

    recs, _ = load_colet_recordings(ROOT / "data" / "processed" / "colet", label_mode="task_3class")
    fs_hz = 50.0
    win_len = int(round(10.0 * fs_hz))
    stride_len = int(round(1.0 * fs_hz))
    seq_ds = 5
    disp_win = int(round(1.0 * fs_hz))
    pcfg = PreprocessConfig(target_fs_hz=fs_hz, min_confidence=0.5, pupil_min_valid=1.2, pupil_max_valid=10.0)

    subj_data = []
    for rec in recs:
        clean_df, _ = preprocess_eye_stream(rec.eye_df, pcfg)
        t = clean_df["time"].to_numpy(dtype=np.float64)
        p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
        gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
        gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
        bm = clean_df["blink_mask"].to_numpy(dtype=np.float64)
        cf = clean_df["confidence"].to_numpy(dtype=np.float64)

        p_vel = np.zeros_like(p)
        if p.size >= 2:
            p_vel[1:] = np.clip(np.diff(p) * fs_hz, -15.0, 15.0)
        gvel = np.clip(compute_gaze_velocity_deg_s(gx, gy, fs_hz, 50.0, 30.0), 0.0, 1500.0)
        gacc = np.zeros_like(gvel)
        if gvel.size >= 2:
            gacc[1:] = np.clip(np.abs(np.diff(gvel)) * fs_hz, 0.0, 50000.0)
        gdisp = np.hypot(
            pd.Series(gx).rolling(disp_win, min_periods=1, center=True).std().fillna(0.0).to_numpy(dtype=np.float64) * 50.0,
            pd.Series(gy).rolling(disp_win, min_periods=1, center=True).std().fillna(0.0).to_numpy(dtype=np.float64) * 30.0,
        )
        fix_st = ((bm < 0.5) & (gvel < 30.0)).astype(np.float64)
        sac_st = ((bm < 0.5) & (gvel >= 30.0)).astype(np.float64)
        blink_dens = pd.Series(bm).rolling(int(round(5.0 * fs_hz)), min_periods=1).mean().to_numpy(dtype=np.float64)

        # 8 continuous raw channels + binary blink flag (idx 7)
        raw_ch = np.stack([
            p,
            p_vel,
            np.log1p(gvel),
            np.log1p(gacc),
            gdisp,
            fix_st,
            sac_st,
            bm,
            blink_dens,
        ], axis=-1).astype(np.float64)

        valid_masks = np.stack([
            (bm < 0.5) & (p > 1.2) & (p < 10.0),  # pupil
            (bm < 0.5) & (p > 1.2) & (p < 10.0),  # pupil_vel
            (bm < 0.5),                            # gvel_log
            (bm < 0.5),                            # gacc_log
            (bm < 0.5),                            # gdisp
            np.ones(len(t), dtype=bool),           # fix_st
            np.ones(len(t), dtype=bool),           # sac_st
            np.ones(len(t), dtype=bool),           # blink_flag (kept raw 0/1)
            np.ones(len(t), dtype=bool),           # blink_dens
        ], axis=-1)

        all_task_mask = np.zeros(len(t), dtype=bool)
        win_slices, win_labels, win_tss, win_lvls = [], [], [], []
        tab_base_list = []

        for blk in rec.blocks:
            idx = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
            all_task_mask |= (t >= blk.start_time_s) & (t <= blk.end_time_s)
            if idx.size < win_len:
                continue
            pos, i1 = int(idx[0]), int(idx[-1]) + 1
            while pos + win_len <= i1:
                sl = slice(pos, pos + win_len)
                if float(1.0 - np.mean(bm[sl])) >= 0.4:
                    feats = extract_window_features(p[sl], gx[sl], gy[sl], bm[sl], cf[sl], fs_hz=fs_hz)
                    feats = {k: v for k, v in feats.items() if k not in DROP_TAB_COLS}
                    feats["blink_dens_mean"] = float(np.mean(blink_dens[sl]))
                    feats["blink_dens_max"] = float(np.max(blink_dens[sl]))
                    feats["fix_st_frac"] = float(np.mean(fix_st[sl]))
                    feats["sac_st_frac"] = float(np.mean(sac_st[sl]))
                    feats.pop("pupil_mean", None)
                    # Store placeholders for pupil_z_* filled after stream normalization
                    win_slices.append((pos, pos + win_len))
                    win_labels.append(int(blk.label))
                    win_tss.append(float(0.5 * (t[pos] + t[pos + win_len - 1])))
                    win_lvls.append(blk.raw_level)
                    tab_base_list.append(feats)
                pos += stride_len

        # Unsupervised per-subject stream mean/std (used ONLY for training subjects' priors!)
        ch_mu = np.zeros(9, dtype=np.float64)
        ch_sd = np.ones(9, dtype=np.float64)
        for c in range(9):
            vm = valid_masks[:, c] & all_task_mask
            vals = raw_ch[vm, c]
            vals = vals[np.isfinite(vals)]
            if vals.size >= 10:
                ch_mu[c] = float(np.mean(vals))
                sd = float(np.std(vals))
                ch_sd[c] = sd if sd > 1e-6 else 1.0

        # Initial 30 s warm-up stream mean (relative to recording start t[0])
        warm_mask = (t <= t[0] + 30.0)
        warm_mu = np.zeros(9, dtype=np.float64)
        warm_n = np.zeros(9, dtype=np.int64)
        for c in range(9):
            vm = valid_masks[:, c] & warm_mask
            vals = raw_ch[vm, c]
            vals = vals[np.isfinite(vals)]
            warm_n[c] = vals.size
            if vals.size >= 10:
                warm_mu[c] = float(np.mean(vals))

        # Causal prefix sums for O(1) expanding [0, t] statistics!
        # Track sum, sum_sq, count strictly over task samples up to index i
        pref_n = np.zeros((len(t), 9), dtype=np.float64)
        pref_s = np.zeros((len(t), 9), dtype=np.float64)
        pref_s2 = np.zeros((len(t), 9), dtype=np.float64)
        for c in range(9):
            vm = (valid_masks[:, c] & np.isfinite(raw_ch[:, c])).astype(np.float64)
            v = np.where(vm > 0.5, raw_ch[:, c], 0.0)
            pref_n[:, c] = np.cumsum(vm)
            pref_s[:, c] = np.cumsum(v)
            pref_s2[:, c] = np.cumsum(v * v)

        # Build base tabular raw matrix (excluding pupil_z_*)
        df_b = pd.DataFrame(tab_base_list)
        subj_data.append({
            "subject_id": str(rec.subject_id),
            "t": t,
            "raw_ch": raw_ch,
            "ch_mu": ch_mu,
            "ch_sd": ch_sd,
            "warm_mu": warm_mu,
            "warm_n": warm_n,
            "pref_n": pref_n,
            "pref_s": pref_s,
            "pref_s2": pref_s2,
            "win_slices": win_slices,
            "labels": np.asarray(win_labels, dtype=np.int64),
            "tss": np.asarray(win_tss, dtype=np.float64),
            "lvls": np.asarray(win_lvls, dtype=str),
            "tab_base": df_b,
            "seq_ds": seq_ds,
        })
    return subj_data, tab_cols


def build_normalized_subject(
    sd: Dict[str, Any],
    regime: str,
    prior_ch_mu: np.ndarray,
    prior_ch_sd: np.ndarray,
    prior_tab_mu: np.ndarray,
    prior_tab_sd: np.ndarray,
    tab_cols: List[str],
    tau_stream: float = 1500.0,
    tau_tab: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize ONE subject's windows under specified causal regime using fold-fitted priors."""
    raw_ch = sd["raw_ch"]
    win_slices = sd["win_slices"]
    seq_ds = sd["seq_ds"]
    n_win = len(win_slices)
    df_b = sd["tab_base"]
    pz_cols = ["pupil_z_mean", "pupil_z_std", "pupil_z_q90", "pupil_z_q10", "pupil_z_slope"]

    X_seq = np.zeros((n_win, (win_slices[0][1] - win_slices[0][0]) // seq_ds, 9), dtype=np.float32)
    tab_mat = np.zeros((n_win, len(tab_cols)), dtype=np.float32)

    # First pass: compute causal sequence tensor per window and extract pupil_z_* features
    col_idx_map = {c: i for i, c in enumerate(tab_cols)}
    base_raw = np.zeros((n_win, len(tab_cols)), dtype=np.float64)
    for c in tab_cols:
        if c not in pz_cols:
            base_raw[:, col_idx_map[c]] = df_b[c].to_numpy(dtype=np.float64)

    for wi, (i0, i1) in enumerate(win_slices):
        if regime == "offline":
            mu = sd["ch_mu"]
            sc = sd["ch_sd"]
        elif regime == "cold_start":
            mu = prior_ch_mu
            sc = prior_ch_sd
        elif regime == "warmup_30s":
            # Only anchor location (mu) from initial 30 s unlabeled warm-up + train-fold scale prior
            mu = np.where(sd["warm_n"] >= 10, sd["warm_mu"], prior_ch_mu)
            sc = prior_ch_sd
        elif regime == "causal_expanding":
            # Strictly past samples [0, i1-1] shrunk toward 46-subject training-fold prior (Bayesian shrinkage)
            idx_end = max(0, i1 - 1)
            n_c = sd["pref_n"][idx_end]
            s_c = sd["pref_s"][idx_end]
            s2_c = sd["pref_s2"][idx_end]
            emp_mu = np.where(n_c > 0, s_c / np.maximum(n_c, 1.0), prior_ch_mu)
            emp_var = np.where(n_c > 1, np.maximum(s2_c / np.maximum(n_c, 1.0) - emp_mu * emp_mu, 0.0), prior_ch_sd ** 2)
            mu = (n_c * emp_mu + tau_stream * prior_ch_mu) / (n_c + tau_stream)
            var = (n_c * emp_var + tau_stream * (prior_ch_sd ** 2)) / (n_c + tau_stream)
            sc = np.maximum(np.sqrt(var), 1e-4)
        else:
            raise ValueError(regime)

        sw = raw_ch[i0:i1].copy()
        for c in range(9):
            if c == 7:
                # blink_flag kept binary {0, 1}
                continue
            sw[:, c] = np.clip((sw[:, c] - mu[c]) / max(float(sc[c]), 1e-6), -6.0, 6.0)

        pz_w = sw[:, 0]
        base_raw[wi, col_idx_map["pupil_z_mean"]] = float(np.mean(pz_w))
        base_raw[wi, col_idx_map["pupil_z_std"]] = float(np.std(pz_w))
        base_raw[wi, col_idx_map["pupil_z_q90"]] = float(np.percentile(pz_w, 90))
        base_raw[wi, col_idx_map["pupil_z_q10"]] = float(np.percentile(pz_w, 10))
        base_raw[wi, col_idx_map["pupil_z_slope"]] = float(np.polyfit(np.linspace(0, 1, len(pz_w)), pz_w, 1)[0])

        ln = (i1 - i0) // seq_ds
        X_seq[wi] = sw[: ln * seq_ds].reshape(ln, seq_ds, 9).mean(axis=1).astype(np.float32)

    # Normalize tabular features under same regime
    if regime == "offline":
        t_mu = np.mean(base_raw, axis=0)
        t_sd = np.std(base_raw, axis=0)
        t_sd = np.where(t_sd > 1e-6, t_sd, 1.0)
        tab_mat = np.clip((base_raw - t_mu[None, :]) / t_sd[None, :], -6.0, 6.0).astype(np.float32)
    elif regime == "cold_start":
        tab_mat = np.clip((base_raw - prior_tab_mu[None, :]) / np.maximum(prior_tab_sd[None, :], 1e-6), -6.0, 6.0).astype(np.float32)
    elif regime == "warmup_30s":
        # Compute mean of windows that fall completely inside first 30 s (+10s window margin -> t_end <= 40 s)
        t_ends = np.array([sd["t"][min(i1 - 1, len(sd["t"]) - 1)] for _, i1 in win_slices])
        wm = (t_ends - sd["t"][0]) <= 35.0
        if np.sum(wm) >= 3:
            w_mu = np.mean(base_raw[wm], axis=0)
            # Shrink warm-up location gently only when warm-up has few windows (<10)
            w_n = float(np.sum(wm))
            # Keep pupil_z_* anchored to stream warm-up (already baseline-referenced!); shift non-pupil features
            mu_use = prior_tab_mu.copy()
            for ci, cname in enumerate(tab_cols):
                if cname not in pz_cols:
                    mu_use[ci] = (w_n * w_mu[ci] + 5.0 * prior_tab_mu[ci]) / (w_n + 5.0)
        else:
            mu_use = prior_tab_mu
        tab_mat = np.clip((base_raw - mu_use[None, :]) / np.maximum(prior_tab_sd[None, :], 1e-6), -6.0, 6.0).astype(np.float32)
    elif regime == "causal_expanding":
        for wi in range(n_win):
            past = base_raw[: wi + 1]
            nw = float(wi + 1)
            emp_mu = np.mean(past, axis=0)
            emp_var = np.var(past, axis=0) if wi >= 1 else (prior_tab_sd ** 2)
            # pupil_z_* already come from causally normalized stream c0 -> keep fold prior for stability or slight shrink
            mu_w = (nw * emp_mu + tau_tab * prior_tab_mu) / (nw + tau_tab)
            var_w = (nw * emp_var + tau_tab * (prior_tab_sd ** 2)) / (nw + tau_tab)
            sd_w = np.maximum(np.sqrt(var_w), 1e-4)
            tab_mat[wi] = np.clip((base_raw[wi] - mu_w) / sd_w, -6.0, 6.0).astype(np.float32)

    return X_seq, tab_mat


def main() -> None:
    t_start = time.time()
    print("Extracting chronological raw COLET v3 streams (47 subjects)...", flush=True)
    subj_data, tab_cols = extract_chronological_raw_subjects()
    print(f"Extracted {len(subj_data)} subjects in {time.time()-t_start:.1f}s (tab_cols={len(tab_cols)}).", flush=True)

    # Also build offline v2_10s reference per subject for fold-prior training statistics
    meta_rows = []
    for sd in subj_data:
        for tss, lvl, lbl in zip(sd["tss"], sd["lvls"], sd["labels"]):
            meta_rows.append({"subject_id": sd["subject_id"], "timestamp_s": tss, "raw_level": lvl, "label": lbl})
    meta_all = pd.DataFrame(meta_rows)
    y_all = meta_all["label"].to_numpy(dtype=np.int64)
    subs_all = meta_all["subject_id"].to_numpy(dtype=str)
    print(f"Total windows: {len(y_all)} (expected 7,380 matching v2_10s).", flush=True)

    # Precompute each subject's offline raw tabular means/stds (used ONLY for training-fold prior!)
    sub_tab_mu, sub_tab_sd = [], []
    X_seq_off_list, X_tab_off_list = [], []
    for sd in subj_data:
        xs, xt = build_normalized_subject(sd, "offline", sd["ch_mu"], sd["ch_sd"], np.zeros(len(tab_cols)), np.ones(len(tab_cols)), tab_cols)
        X_seq_off_list.append(xs)
        X_tab_off_list.append(xt)
        # Recompute un-normalized tab base mean/sd (with offline pupil_z_*)
        df_b = sd["tab_base"].copy()
        pz_vals = []
        for (i0, i1) in sd["win_slices"]:
            p_z = np.clip((sd["raw_ch"][i0:i1, 0] - sd["ch_mu"][0]) / max(float(sd["ch_sd"][0]), 1e-6), -6.0, 6.0)
            pz_vals.append([
                float(np.mean(p_z)), float(np.std(p_z)),
                float(np.percentile(p_z, 90)), float(np.percentile(p_z, 10)),
                float(np.polyfit(np.linspace(0, 1, len(p_z)), p_z, 1)[0]),
            ])
        pz_arr = np.asarray(pz_vals, dtype=np.float64)
        for j, pc in enumerate(["pupil_z_mean", "pupil_z_std", "pupil_z_q90", "pupil_z_q10", "pupil_z_slope"]):
            df_b[pc] = pz_arr[:, j]
        mat = df_b[tab_cols].to_numpy(dtype=np.float64)
        sub_tab_mu.append(np.mean(mat, axis=0))
        sds = np.std(mat, axis=0)
        sub_tab_sd.append(np.where(sds > 1e-6, sds, 1.0))

    sub_ch_mu = np.stack([sd["ch_mu"] for sd in subj_data], axis=0)
    sub_ch_sd = np.stack([sd["ch_sd"] for sd in subj_data], axis=0)
    sub_tab_mu = np.stack(sub_tab_mu, axis=0)
    sub_tab_sd = np.stack(sub_tab_sd, axis=0)

    X_seq_off = np.concatenate(X_seq_off_list, axis=0)
    X_tab_off = np.concatenate(X_tab_off_list, axis=0)

    gcfg = GBDTConfig(implementation="hist_gbdt", max_iter=250, learning_rate=0.05, max_depth=6, min_samples_leaf=15, l2_regularization=1.0, class_weight="balanced", random_state=42)
    pt_cfg = PatchTSTConfig(
        seq_len=100, n_channels=9, num_classes=3, patch_len=20, stride=10,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.35, attn_dropout=0.1,
        head_dropout=0.35, channel_independent=False, use_revin=False, pooling="stats",
    )

    unique_subs = [sd["subject_id"] for sd in subj_data]
    # Note: sort subject indices alphabetically to match run_colet_experiments.py inner-val split
    sorted_subs = sorted(unique_subs)
    sub_idx_map = {s: i for i, s in enumerate(unique_subs)}

    # Train models on offline-normalized 46 training subjects ONCE per fold, then evaluate on
    # ALL 4 test-time normalization regimes for the held-out 47th subject!
    # (This simulates real deployment: model is trained offline on cohort, then deployed live on an unseen user!)
    regimes = ["offline", "causal_expanding", "warmup_30s", "cold_start"]
    oof_gb = {r: np.zeros((len(y_all), 3), dtype=np.float32) for r in regimes}
    oof_pt = {r: np.zeros((len(y_all), 3), dtype=np.float32) for r in regimes}

    # First check cold-start vs causal training mismatch: we report exact zero-retuning deployment!
    print("\nRunning 47-fold LOSO deployment simulation across 4 test-time normalization regimes...", flush=True)
    for fi, s in enumerate(sorted_subs):
        si = sub_idx_map[s]
        tr_full_m = subs_all != s
        te_m = subs_all == s
        tr_si = [j for j in range(len(subj_data)) if j != si]

        # Fold-strict population priors computed ONLY from 46 training subjects
        p_ch_mu = np.median(sub_ch_mu[tr_si], axis=0)
        p_ch_sd = np.median(sub_ch_sd[tr_si], axis=0)
        p_tb_mu = np.median(sub_tab_mu[tr_si], axis=0)
        p_tb_sd = np.median(sub_tab_sd[tr_si], axis=0)

        # Inner validation split for PatchTST
        tr_subs = sorted(np.unique(subs_all[tr_full_m]).tolist())
        n_val = max(3, len(tr_subs) // 8)
        val_subs = [tr_subs[(fi * 3 + j) % len(tr_subs)] for j in range(n_val)]
        val_m = np.isin(subs_all, val_subs) & tr_full_m
        tr_m = tr_full_m & (~val_m)

        # Prepare test inputs for all 4 regimes
        te_inputs = {}
        for rg in regimes:
            te_inputs[rg] = build_normalized_subject(
                subj_data[si], rg, p_ch_mu, p_ch_sd, p_tb_mu, p_tb_sd, tab_cols,
                tau_stream=1500.0, tau_tab=15.0,
            )

        # Train GBDT once on fold's 46 offline-normalized training subjects
        gb_m = GBDTBaseline(gcfg).fit(X_tab_off[tr_full_m], y_all[tr_full_m])
        for rg in regimes:
            oof_gb[rg][te_m] = gb_m.predict_proba(te_inputs[rg][1])

        # Train PatchTST once on fold's 46 training subjects & predict on all 4 test regimes
        # Pack concatenated test sequences to run in a single GPU call!
        lens = [len(te_inputs[rg][0]) for rg in regimes]
        X_te_cat = np.concatenate([te_inputs[rg][0] for rg in regimes], axis=0)
        probs_cat = train_torch_fold_gpu(
            lambda: PatchTSTClassifier(pt_cfg),
            X_seq_off[tr_m], y_all[tr_m], X_seq_off[val_m], y_all[val_m], X_te_cat,
            seed=42 + fi,
            lr=4e-4,
            batch_size=512,
            epochs=30,
            patience=7,
        )
        cur = 0
        for rg, ln in zip(regimes, lens):
            oof_pt[rg][te_m] = probs_cat[cur:cur + ln]
            cur += ln

        if fi % 10 == 0 or fi == len(sorted_subs) - 1:
            print(f"  Completed fold {fi+1:02d}/47 ({s})", flush=True)

    print("\n=== CAUSAL ONLINE NORMALIZATION 47-FOLD LOSO RESULTS (ZERO FUTURE TEST DATA) ===", flush=True)
    rows = []
    for rg in regimes:
        rg_label = {
            "offline": "Offline Session [0, T] (Upper Bound)",
            "causal_expanding": "Causal Expanding [0, t] (tau=30s/15w)",
            "warmup_30s": "Fixed 30 s Unlabeled Warm-Up",
            "cold_start": "Cold-Start (0 s, Train-Fold Prior Only)",
        }[rg]
        r_gb = summarize_oof(f"CAUSAL-GBDT-{rg.upper()}", f"GBDT 10s — {rg_label}", meta_all, y_all, subs_all, oof_gb[rg])
        r_pt = summarize_oof(f"CAUSAL-PTST-{rg.upper()}", f"PatchTST 10s — {rg_label}", meta_all, y_all, subs_all, oof_pt[rg])
        r_en = summarize_oof(f"CAUSAL-HYB-{rg.upper()}", f"Hybrid 10s (1s PTST+GBDT) — {rg_label}", meta_all, y_all, subs_all, 0.5 * oof_pt[rg] + 0.5 * oof_gb[rg])
        for mname, rr in [("GBDT 10s", r_gb), ("PatchTST 10s", r_pt), ("Hybrid 10s (1-seed)", r_en)]:
            rows.append({
                "Regime": rg,
                "Regime_Label": rg_label,
                "Model": mname,
                "Win_Acc": rr["win_acc"], "Win_F1": rr["win_f1"], "Win_AUC": rr["win_auc"],
                "EMA025_Acc": rr["ema025_acc"], "EMA025_F1": rr["ema025_f1"],
                "EMA010_Acc": rr["ema010_acc"], "EMA010_F1": rr["ema010_f1"],
                "Trial_Acc": rr["trial_acc"], "Trial_F1": rr["trial_f1"], "Trial_AUC": rr["trial_auc"],
                "Trial_F1_Low": rr["trial_f1_low"], "Trial_F1_Med": rr["trial_f1_med"], "Trial_F1_High": rr["trial_f1_high"],
            })

    out_csv = ROOT / "results" / "tables" / "causal_normalization_ablation.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} (total runtime {time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
