"""Step 2: Controlled 47-fold LOSO ablations & expanded baselines on COLET v3.

Runs strictly zero-leakage 47-fold LOSO-CV (same deterministic inner validation split
and training-fold-only scaling as scripts/run_colet_experiments.py):

Part A — Controlled 47-Fold LOSO Ablations:
  1. LOSO-ABL-GBDT-1S-RAW  : Un-z-scored raw features (1s, 47-fold LOSO)
  2. LOSO-ABL-GBDT-10S-RAW : Un-z-scored raw features (10s, 47-fold LOSO)
  3. LOSO-ABL-PTST-10S-REVIN: EXP-PTST-10S config EXCEPT use_revin=True
  4. LOSO-ABL-PTST-10S-CI  : EXP-PTST-10S config EXCEPT channel_independent=True

Part B — Expanded Baselines & GBDT Tuning Parity (10s, N=7,380, 47-fold LOSO):
  1. LOSO-BASE-LHIPA-PUPIL-10S : GBDT on 13 pupillometry/LHIPA-proxy features only
  2. LOSO-BASE-SVM-10S         : RBF-SVM (balanced, probability=True) on 44 features
  3. LOSO-BASE-RF-10S          : Random Forest (300 trees, depth 12, balanced) on 44 features
  4. LOSO-BASE-GBDT-TUNED-10S  : 10-fold GroupKFold tuned GBDT -> 47-fold LOSO (+ 0.5/0.5 hybrid w/ PTSTx3)
  5. LOSO-BASE-CNN1D-10S       : Matched-param 1D Residual Temporal CNN (~80K params)
  6. LOSO-BASE-BILSTM-10S      : Matched-param 2-Layer BiLSTM (~83K params)
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from src.data.colet_adapter import load_colet_recordings
from src.data.preprocessing import PreprocessConfig, SequenceScaler, preprocess_eye_stream
from src.evaluation.metrics import CLASS_NAMES, compute_classification_metrics, paired_f1_test
from src.features.extraction import extract_window_features
from src.features.fixation_saccade import compute_gaze_velocity_deg_s
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.models.patchtst import PatchTSTClassifier, PatchTSTConfig, build_criterion
from src.models.trainer import _augment_batch, compute_class_weights_tensor
from src.utils.seed import set_seed

DROP_TAB_COLS = {"pupil_dilation", "pupil_dilation_z", "confidence_mean", "gaze_x_mean", "gaze_y_mean"}
PUPIL_LHIPA_COLS = [
    "pupil_std", "pupil_iqr", "pupil_range", "pupil_cv", "pupil_slope",
    "pupil_vel_mean_abs", "pupil_vel_std", "pupil_osc_ratio",
    "pupil_z_mean", "pupil_z_std", "pupil_z_q90", "pupil_z_q10", "pupil_z_slope",
]


def load_colet_v2(tag: str) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    fdir = ROOT / "data" / "features"
    npz = np.load(fdir / f"colet_v3_{tag}_z_sequences.npz", allow_pickle=False)
    df = pd.read_csv(fdir / f"colet_v3_{tag}_z_features.csv")
    meta_cols = ["subject_id", "timestamp_s", "raw_level", "label"]
    fcols = [c for c in df.columns if c not in meta_cols]
    return (
        npz["X_seq"].astype(np.float32),
        df[fcols].astype(np.float32),
        df[meta_cols].copy(),
        npz["y"].astype(np.int64),
        npz["subjects"].astype(str),
    )


def extract_raw_tabular(window_sec: float, stride_sec: float = 1.0, fs_hz: float = 50.0) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Extract identical 44-feature schema WITHOUT per-subject z-scoring (for controlled RAW ablation)."""
    recs, _ = load_colet_recordings(ROOT / "data" / "processed" / "colet", label_mode="task_3class")
    pcfg = PreprocessConfig(target_fs_hz=fs_hz, min_confidence=0.5, pupil_min_valid=1.2, pupil_max_valid=10.0)
    win_len = int(round(window_sec * fs_hz))
    stride_len = max(1, int(round(stride_sec * fs_hz)))
    tabs, labels, subs, tss, lvls = [], [], [], [], []
    for rec in recs:
        clean_df, _ = preprocess_eye_stream(rec.eye_df, pcfg)
        t = clean_df["time"].to_numpy(dtype=np.float64)
        p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
        gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
        gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
        bm = clean_df["blink_mask"].to_numpy(dtype=np.float64)
        cf = clean_df["confidence"].to_numpy(dtype=np.float64)
        gvel = np.clip(compute_gaze_velocity_deg_s(gx, gy, fs_hz, 50.0, 30.0), 0.0, 1500.0)
        fix_st = ((bm < 0.5) & (gvel < 30.0)).astype(np.float64)
        sac_st = ((bm < 0.5) & (gvel >= 30.0)).astype(np.float64)
        blink_dens = pd.Series(bm).rolling(int(round(5.0 * fs_hz)), min_periods=1).mean().to_numpy(dtype=np.float64)
        for blk in rec.blocks:
            idx = np.where((t >= blk.start_time_s) & (t <= blk.end_time_s))[0]
            if idx.size < win_len:
                continue
            pos, i1 = int(idx[0]), int(idx[-1]) + 1
            while pos + win_len <= i1:
                sl = slice(pos, pos + win_len)
                if float(1.0 - np.mean(bm[sl])) >= 0.4:
                    feats = extract_window_features(p[sl], gx[sl], gy[sl], bm[sl], cf[sl], fs_hz=fs_hz)
                    feats = {k: v for k, v in feats.items() if k not in DROP_TAB_COLS}
                    pw = p[sl]
                    feats["pupil_z_mean"] = float(np.mean(pw))
                    feats["pupil_z_std"] = float(np.std(pw))
                    feats["pupil_z_q90"] = float(np.percentile(pw, 90))
                    feats["pupil_z_q10"] = float(np.percentile(pw, 10))
                    feats["pupil_z_slope"] = float(np.polyfit(np.linspace(0, 1, len(pw)), pw, 1)[0]) if len(pw) >= 3 else 0.0
                    feats["blink_dens_mean"] = float(np.mean(blink_dens[sl]))
                    feats["blink_dens_max"] = float(np.max(blink_dens[sl]))
                    feats["fix_st_frac"] = float(np.mean(fix_st[sl]))
                    feats["sac_st_frac"] = float(np.mean(sac_st[sl]))
                    feats.pop("pupil_mean", None)
                    tabs.append(feats)
                    labels.append(int(blk.label))
                    subs.append(rec.subject_id)
                    tss.append(float(0.5 * (t[pos] + t[pos + win_len - 1])))
                    lvls.append(blk.raw_level)
                pos += stride_len
    meta = pd.DataFrame({"subject_id": subs, "timestamp_s": tss, "raw_level": lvls, "label": labels})
    return (
        pd.DataFrame(tabs).fillna(0.0).astype(np.float32),
        meta,
        np.asarray(labels, dtype=np.int64),
        np.asarray(subs, dtype=str),
    )


def summarize_oof(
    exp_id: str,
    label: str,
    meta_df: pd.DataFrame,
    y: np.ndarray,
    subs: np.ndarray,
    oof_proba: np.ndarray,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    oof_pred = np.argmax(oof_proba, axis=1)
    win_m = compute_classification_metrics(y, oof_pred, CLASS_NAMES)

    def _ema(alpha: float):
        d = meta_df.copy()
        d["_i"] = np.arange(len(d))
        d["p0"], d["p1"], d["p2"] = oof_proba[:, 0], oof_proba[:, 1], oof_proba[:, 2]
        d = d.sort_values(["subject_id", "raw_level", "timestamp_s"])
        for col in ("p0", "p1", "p2"):
            d[col] = d.groupby(["subject_id", "raw_level"])[col].transform(
                lambda s: s.ewm(alpha=alpha, adjust=False).mean()
            )
        d = d.sort_values("_i")
        ep = np.argmax(d[["p0", "p1", "p2"]].to_numpy(), axis=1)
        return compute_classification_metrics(y, ep, CLASS_NAMES), ep

    ema25_m, ema25_p = _ema(0.25)
    ema10_m, ema10_p = _ema(0.10)

    grp = meta_df.copy()
    grp["p0"], grp["p1"], grp["p2"] = oof_proba[:, 0], oof_proba[:, 1], oof_proba[:, 2]
    g = grp.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
    y_t = g["label"].to_numpy(dtype=np.int64)
    p_t_prob = g[["p0", "p1", "p2"]].to_numpy(dtype=np.float64)
    p_t = np.argmax(p_t_prob, axis=1)
    trial_m = compute_classification_metrics(y_t, p_t, CLASS_NAMES)

    try:
        win_auc = float(roc_auc_score(y, oof_proba, multi_class="ovr", average="macro"))
        trial_auc = float(roc_auc_score(y_t, p_t_prob, multi_class="ovr", average="macro"))
    except Exception:
        win_auc, trial_auc = float("nan"), float("nan")

    sub_win, sub_ema25, sub_ema10, sub_trial = [], [], [], []
    for s in sorted(np.unique(subs)):
        sm = subs == s
        sub_win.append({"subject_id": s, "macro_f1": compute_classification_metrics(y[sm], oof_pred[sm], CLASS_NAMES)["macro_f1"]})
        sub_ema25.append({"subject_id": s, "macro_f1": compute_classification_metrics(y[sm], ema25_p[sm], CLASS_NAMES)["macro_f1"]})
        sub_ema10.append({"subject_id": s, "macro_f1": compute_classification_metrics(y[sm], ema10_p[sm], CLASS_NAMES)["macro_f1"]})
        tm_s = g["subject_id"].to_numpy() == s
        sub_trial.append({"subject_id": s, "macro_f1": compute_classification_metrics(y_t[tm_s], p_t[tm_s], CLASS_NAMES)["macro_f1"]})

    res = {
        "experiment_id": exp_id,
        "label": label,
        "win_acc": win_m["accuracy"],
        "win_f1": win_m["macro_f1"],
        "win_auc": win_auc,
        "ema025_acc": ema25_m["accuracy"],
        "ema025_f1": ema25_m["macro_f1"],
        "ema010_acc": ema10_m["accuracy"],
        "ema010_f1": ema10_m["macro_f1"],
        "trial_acc": trial_m["accuracy"],
        "trial_f1": trial_m["macro_f1"],
        "trial_auc": trial_auc,
        "trial_f1_low": trial_m["per_class"]["Low"]["f1"],
        "trial_f1_med": trial_m["per_class"]["Medium"]["f1"],
        "trial_f1_high": trial_m["per_class"]["High"]["f1"],
        "loso_mean_win_f1": float(np.mean([x["macro_f1"] for x in sub_win])),
        "loso_std_win_f1": float(np.std([x["macro_f1"] for x in sub_win], ddof=1)),
        "subject_win": sub_win,
        "subject_ema025": sub_ema25,
        "subject_ema010": sub_ema10,
        "subject_trial": sub_trial,
        "oof_proba": oof_proba.tolist(),
    }
    if extra:
        res.update(extra)
    print(
        f"[{exp_id:26s}] Win {res['win_acc']*100:5.2f}/{res['win_f1']*100:5.2f} "
        f"| EMA25 {res['ema025_acc']*100:5.2f}/{res['ema025_f1']*100:5.2f} "
        f"| EMA10 {res['ema010_acc']*100:5.2f}/{res['ema010_f1']*100:5.2f} "
        f"| Trial {res['trial_acc']*100:5.2f}/{res['trial_f1']*100:5.2f} (AUC {res['trial_auc']:.4f})",
        flush=True,
    )
    return res


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, kernel_size: int = 5, dropout: float = 0.35) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TemporalCNN1D(nn.Module):
    """Matched-parameter (~80K) 1D Residual Temporal CNN baseline with identical stats pooling."""

    def __init__(self, n_channels: int = 9, num_classes: int = 3, hidden: int = 60, dropout: float = 0.35) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_channels, hidden, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.b1 = ResBlock1D(hidden, kernel_size=5, dropout=dropout)
        self.b2 = ResBlock1D(hidden, kernel_size=5, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)  # (B, C, L)
        h = self.b2(self.b1(self.stem(h)))
        pooled = torch.cat([h.mean(dim=-1), h.std(dim=-1, unbiased=False), h.amax(dim=-1)], dim=-1)
        return self.head(pooled)


class BiLSTMClassifier(nn.Module):
    """Matched-parameter (~83K) 2-layer BiLSTM baseline with identical stats pooling."""

    def __init__(self, n_channels: int = 9, num_classes: int = 3, hidden: int = 40, dropout: float = 0.35) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2 * 3),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2 * 3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)  # (B, L, 2*H)
        pooled = torch.cat([h.mean(dim=1), h.std(dim=1, unbiased=False), h.amax(dim=1)], dim=-1)
        return self.head(pooled)


def _fast_macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0, (2.0 * tp) / np.where(denom > 0, denom, 1.0), 0.0)
    return float(np.mean(f1))


def train_torch_fold_gpu(
    model_fn,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    lr: float = 3e-4,
    weight_decay: float = 0.03,
    batch_size: int = 256,
    epochs: int = 35,
    patience: int = 8,
    cw_power: float = 0.5,
    label_smoothing: float = 0.05,
    aug_noise: float = 0.08,
    aug_mask: float = 0.20,
    aug_chdrop: float = 0.10,
) -> np.ndarray:
    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"

    sc = SequenceScaler("standard")
    Xtr_t = torch.from_numpy(sc.fit_transform(X_tr)).to(dev)
    ytr_t = torch.from_numpy(y_tr.astype(np.int64)).to(dev)
    Xva_t = torch.from_numpy(sc.transform(X_va)).to(dev)
    yva_np = y_va.astype(np.int64)
    yva_t = torch.from_numpy(yva_np).to(dev)
    Xte_t = torch.from_numpy(sc.transform(X_te)).to(dev)

    model = model_fn().to(dev)
    cw = compute_class_weights_tensor(y_tr, 3, dev, power=cw_power)
    criterion = build_criterion("weighted_ce", class_weights=cw, label_smoothing=label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    amp_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    n_tr = Xtr_t.size(0)

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            if aug_noise > 0 or aug_mask > 0 or aug_chdrop > 0:
                xb = _augment_batch(xb, aug_noise, aug_mask, aug_chdrop)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_scaler.step(opt)
            amp_scaler.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                va_logits = model(Xva_t)
                va_loss = float(criterion(va_logits, yva_t).item())
            va_preds = va_logits.argmax(dim=-1).cpu().numpy()
        va_f1 = _fast_macro_f1_np(yva_np, va_preds, 3)
        if (va_f1 > best_f1 + 1e-5) or (abs(va_f1 - best_f1) <= 1e-5 and va_loss < best_loss):
            best_f1, best_loss = va_f1, va_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(Xte_t), dim=-1).cpu().numpy()
    return probs


def run_loso_torch(exp_id: str, label: str, model_fn, X_seq: np.ndarray, meta_df: pd.DataFrame, y: np.ndarray, subs: np.ndarray, lr: float = 3e-4, batch_size: int = 256) -> Dict[str, Any]:
    t0 = time.time()
    n_params = sum(p.numel() for p in model_fn().parameters() if p.requires_grad)
    unique_subs = sorted(np.unique(subs).tolist())
    oof_proba = np.zeros((len(y), 3), dtype=np.float32)
    for fi, s in enumerate(unique_subs):
        tr_full_m = subs != s
        te_m = subs == s
        tr_subs = sorted(np.unique(subs[tr_full_m]).tolist())
        n_val = max(3, len(tr_subs) // 8)
        val_subs = [tr_subs[(fi * 3 + j) % len(tr_subs)] for j in range(n_val)]
        val_m = np.isin(subs, val_subs) & tr_full_m
        tr_m = tr_full_m & (~val_m)
        oof_proba[te_m] = train_torch_fold_gpu(
            model_fn, X_seq[tr_m], y[tr_m], X_seq[val_m], y[val_m], X_seq[te_m],
            seed=42 + fi, lr=lr, batch_size=batch_size,
        )
        if fi == 0 or (fi + 1) % 10 == 0 or (fi + 1) == len(unique_subs):
            print(f"  [{exp_id}] fold {fi+1:02d}/{len(unique_subs)} ({time.time()-t0:.1f}s elapsed)", flush=True)
    elapsed = round(time.time() - t0, 1)
    return summarize_oof(exp_id, label, meta_df, y, subs, oof_proba, extra={"n_params": int(n_params), "elapsed_s": elapsed})


def run_loso_sklearn(exp_id: str, label: str, pipe_fn, X: np.ndarray, meta_df: pd.DataFrame, y: np.ndarray, subs: np.ndarray) -> Dict[str, Any]:
    t0 = time.time()
    unique_subs = sorted(np.unique(subs).tolist())
    oof_proba = np.zeros((len(y), 3), dtype=np.float32)
    for s in unique_subs:
        tr_m, te_m = subs != s, subs == s
        clf = pipe_fn()
        clf.fit(X[tr_m], y[tr_m])
        probs = clf.predict_proba(X[te_m])
        classes = clf.named_steps["clf"].classes_
        for ci, c in enumerate(classes):
            oof_proba[te_m, int(c)] = probs[:, ci]
    elapsed = round(time.time() - t0, 1)
    return summarize_oof(exp_id, label, meta_df, y, subs, oof_proba, extra={"elapsed_s": elapsed})


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "sklearn", "torch_main", "torch_ci", "merge"], default="all")
    args = parser.parse_args()

    print(f"CUDA available: {torch.cuda.is_available()} | part={args.part}", flush=True)
    X_seq10, X_tab10_df, meta10, y10, subs10 = load_colet_v2("v2_10s")
    X_tab10 = X_tab10_df.to_numpy(dtype=np.float32)
    tdir = ROOT / "results" / "tables"
    ldir = ROOT / "results" / "logs"
    ldir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)

    gcfg_std = GBDTConfig(implementation="hist_gbdt", max_iter=250, learning_rate=0.05, max_depth=6, min_samples_leaf=15, l2_regularization=1.0, class_weight="balanced", random_state=42)
    pt_base_cfg = PatchTSTConfig(
        seq_len=100, n_channels=9, num_classes=3, patch_len=20, stride=10,
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.35, attn_dropout=0.1,
        head_dropout=0.35, channel_independent=False, use_revin=False, pooling="stats",
    )

    def _save_one(res: Dict[str, Any]) -> None:
        out_p = ldir / f"rev_{res['experiment_id']}.json"
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in res.items() if k != "oof_proba"}, f, indent=2)

    if args.part in ("all", "sklearn"):
        print("\n=== SKLEARN ABLATIONS & EXPANDED BASELINES (47-FOLD LOSO) ===", flush=True)
        if not (ldir / "rev_LOSO-ABL-GBDT-1S-RAW.json").exists():
            print("Extracting un-z-scored RAW features for 1s...", flush=True)
            X_raw1_df, meta_raw1, y_raw1, subs_raw1 = extract_raw_tabular(1.0, 1.0)
            _save_one(run_loso_sklearn("LOSO-ABL-GBDT-1S-RAW", "GBDT 1s (Raw, un-z-scored)", lambda: GBDTBaseline(gcfg_std).pipeline, X_raw1_df.to_numpy(dtype=np.float32), meta_raw1, y_raw1, subs_raw1))
        else:
            print("Skipping cached LOSO-ABL-GBDT-1S-RAW", flush=True)
        if not (ldir / "rev_LOSO-ABL-GBDT-10S-RAW.json").exists():
            print("Extracting un-z-scored RAW features for 10s...", flush=True)
            X_raw10_df, meta_raw10, y_raw10, subs_raw10 = extract_raw_tabular(10.0, 1.0)
            _save_one(run_loso_sklearn("LOSO-ABL-GBDT-10S-RAW", "GBDT 10s (Raw, un-z-scored)", lambda: GBDTBaseline(gcfg_std).pipeline, X_raw10_df.to_numpy(dtype=np.float32), meta_raw10, y_raw10, subs_raw10))
        else:
            print("Skipping cached LOSO-ABL-GBDT-10S-RAW", flush=True)

        pupil_idx = [X_tab10_df.columns.get_loc(c) for c in PUPIL_LHIPA_COLS if c in X_tab10_df.columns]
        _save_one(run_loso_sklearn("LOSO-BASE-LHIPA-PUPIL-10S", "GBDT 10s (Pupil/LHIPA-Only, 13 feat)", lambda: GBDTBaseline(gcfg_std).pipeline, X_tab10[:, pupil_idx], meta10, y10, subs10))

        _save_one(run_loso_sklearn(
            "LOSO-BASE-SVM-10S",
            "RBF-SVM 10s (44 feat, balanced)",
            lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler()), ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=42))]),
            X_tab10, meta10, y10, subs10,
        ))
        _save_one(run_loso_sklearn(
            "LOSO-BASE-RF-10S",
            "Random Forest 10s (300t, d12, balanced)",
            lambda: Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler()), ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=42))]),
            X_tab10, meta10, y10, subs10,
        ))

        print("\nRunning symmetric 10-fold GroupKFold GBDT grid search (27+2 configs)...", flush=True)
        gkf_splits = list(GroupKFold(n_splits=10).split(X_tab10, y10, subs10))
        stage1_grid = list(itertools.product([0.03, 0.05, 0.10], [4, 6, 8], [10, 15, 25]))
        best_s1 = None
        search_rows = []
        for lr_g, md_g, ml_g in stage1_grid:
            oof_p = np.zeros((len(y10), 3), dtype=np.float32)
            gc = GBDTConfig(implementation="hist_gbdt", max_iter=250, learning_rate=lr_g, max_depth=md_g, min_samples_leaf=ml_g, l2_regularization=1.0, class_weight="balanced", random_state=42)
            for tr_i, te_i in gkf_splits:
                m = GBDTBaseline(gc).fit(X_tab10[tr_i], y10[tr_i])
                oof_p[te_i] = m.predict_proba(X_tab10[te_i])
            wf1 = _fast_macro_f1_np(y10, np.argmax(oof_p, axis=1), 3)
            gdf = meta10.copy(); gdf["p0"], gdf["p1"], gdf["p2"] = oof_p[:, 0], oof_p[:, 1], oof_p[:, 2]
            gg = gdf.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
            tf1 = _fast_macro_f1_np(gg["label"].to_numpy(), np.argmax(gg[["p0", "p1", "p2"]].to_numpy(), axis=1), 3)
            score = 0.5 * (wf1 + tf1)
            row = {"lr": lr_g, "max_depth": md_g, "min_samples_leaf": ml_g, "l2": 1.0, "gkf10_win_f1": wf1, "gkf10_trial_f1": tf1, "gkf10_mean_f1": score}
            search_rows.append(row)
            if best_s1 is None or score > best_s1["gkf10_mean_f1"]:
                best_s1 = row

        best_cfg_row = best_s1
        for l2_g in [0.2, 5.0]:
            oof_p = np.zeros((len(y10), 3), dtype=np.float32)
            gc = GBDTConfig(implementation="hist_gbdt", max_iter=250, learning_rate=best_s1["lr"], max_depth=best_s1["max_depth"], min_samples_leaf=best_s1["min_samples_leaf"], l2_regularization=l2_g, class_weight="balanced", random_state=42)
            for tr_i, te_i in gkf_splits:
                m = GBDTBaseline(gc).fit(X_tab10[tr_i], y10[tr_i])
                oof_p[te_i] = m.predict_proba(X_tab10[te_i])
            wf1 = _fast_macro_f1_np(y10, np.argmax(oof_p, axis=1), 3)
            gdf = meta10.copy(); gdf["p0"], gdf["p1"], gdf["p2"] = oof_p[:, 0], oof_p[:, 1], oof_p[:, 2]
            gg = gdf.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
            tf1 = _fast_macro_f1_np(gg["label"].to_numpy(), np.argmax(gg[["p0", "p1", "p2"]].to_numpy(), axis=1), 3)
            score = 0.5 * (wf1 + tf1)
            row = {"lr": best_s1["lr"], "max_depth": best_s1["max_depth"], "min_samples_leaf": best_s1["min_samples_leaf"], "l2": l2_g, "gkf10_win_f1": wf1, "gkf10_trial_f1": tf1, "gkf10_mean_f1": score}
            search_rows.append(row)
            if score > best_cfg_row["gkf10_mean_f1"]:
                best_cfg_row = row

        print(f"Best gkf10 GBDT config: {best_cfg_row}", flush=True)
        gcfg_tuned = GBDTConfig(
            implementation="hist_gbdt", max_iter=250,
            learning_rate=best_cfg_row["lr"], max_depth=best_cfg_row["max_depth"],
            min_samples_leaf=best_cfg_row["min_samples_leaf"], l2_regularization=best_cfg_row["l2"],
            class_weight="balanced", random_state=42,
        )
        tuned_gbdt_res = run_loso_sklearn("LOSO-BASE-GBDT-TUNED-10S", "GBDT 10s (gkf10-Tuned)", lambda: GBDTBaseline(gcfg_tuned).pipeline, X_tab10, meta10, y10, subs10)
        tuned_gbdt_res["tuned_config"] = best_cfg_row
        tuned_gbdt_res["gkf10_grid_size"] = len(search_rows)
        _save_one(tuned_gbdt_res)
        with open(ldir / "rev_gbdt_grid_search.json", "w", encoding="utf-8") as f:
            json.dump({"search": search_rows, "best": best_cfg_row}, f, indent=2)

        se3_log = json.load(open(ldir / "loso_EXP-PTST-10S-SE3.json", "r", encoding="utf-8"))
        P_se3 = np.asarray(se3_log["y_proba"], dtype=np.float64)
        P_tgb = np.asarray(tuned_gbdt_res["oof_proba"], dtype=np.float64)
        _save_one(summarize_oof("LOSO-ENS-TUNED-GBDT-10S", "Hybrid PTST(x3)+Tuned GBDT (10s)", meta10, y10, subs10, 0.5 * P_se3 + 0.5 * P_tgb))

    if args.part in ("all", "torch_main"):
        print("\n=== TORCH ABLATION (RevIN) & DEEP BASELINES (CNN1D, BiLSTM) ===", flush=True)
        if not (ldir / "rev_LOSO-ABL-PTST-10S-REVIN.json").exists():
            pt_revin_cfg = copy.deepcopy(pt_base_cfg); pt_revin_cfg.use_revin = True
            _save_one(run_loso_torch("LOSO-ABL-PTST-10S-REVIN", "PatchTST 10s Joint-Ch (RevIN ON)", lambda: PatchTSTClassifier(pt_revin_cfg), X_seq10, meta10, y10, subs10))
        else:
            print("Skipping cached LOSO-ABL-PTST-10S-REVIN", flush=True)
        if not (ldir / "rev_LOSO-BASE-CNN1D-10S.json").exists():
            _save_one(run_loso_torch("LOSO-BASE-CNN1D-10S", "1D ResCNN 10s (~80K params)", lambda: TemporalCNN1D(9, 3, hidden=60, dropout=0.35), X_seq10, meta10, y10, subs10, lr=5e-4))
        else:
            print("Skipping cached LOSO-BASE-CNN1D-10S", flush=True)
        if not (ldir / "rev_LOSO-BASE-BILSTM-10S.json").exists():
            _save_one(run_loso_torch("LOSO-BASE-BILSTM-10S", "2-Layer BiLSTM 10s (~83K params)", lambda: BiLSTMClassifier(9, 3, hidden=40, dropout=0.35), X_seq10, meta10, y10, subs10, lr=1e-3))
        else:
            print("Skipping cached LOSO-BASE-BILSTM-10S", flush=True)

    if args.part in ("all", "torch_ci"):
        print("\n=== TORCH ABLATION: CHANNEL-INDEPENDENT PATCHTST (47-FOLD LOSO) ===", flush=True)
        if not (ldir / "rev_LOSO-ABL-PTST-10S-CI.json").exists():
            pt_ci_cfg = copy.deepcopy(pt_base_cfg); pt_ci_cfg.channel_independent = True
            _save_one(run_loso_torch("LOSO-ABL-PTST-10S-CI", "PatchTST 10s Channel-Indep (no RevIN)", lambda: PatchTSTClassifier(pt_ci_cfg), X_seq10, meta10, y10, subs10, batch_size=256))
        else:
            print("Skipping cached LOSO-ABL-PTST-10S-CI", flush=True)

    if args.part in ("all", "merge"):
        order = [
            "LOSO-ABL-GBDT-1S-RAW", "LOSO-ABL-GBDT-10S-RAW",
            "LOSO-ABL-PTST-10S-REVIN", "LOSO-ABL-PTST-10S-CI",
            "LOSO-BASE-LHIPA-PUPIL-10S", "LOSO-BASE-SVM-10S", "LOSO-BASE-RF-10S",
            "LOSO-BASE-GBDT-TUNED-10S", "LOSO-ENS-TUNED-GBDT-10S",
            "LOSO-BASE-CNN1D-10S", "LOSO-BASE-BILSTM-10S",
        ]
        results = []
        for eid in order:
            p = ldir / f"rev_{eid}.json"
            if p.exists():
                results.append(json.load(open(p, "r", encoding="utf-8")))

        ens_log = json.load(open(ldir / "loso_EXP-ENS-10S.json", "r", encoding="utf-8"))
        ens_win = {x["subject_id"]: x["macro_f1"] for x in ens_log["subject_metrics"]}
        ens_tr = {x["subject_id"]: x["macro_f1"] for x in ens_log["trial_subject_metrics"]}
        pt_log = json.load(open(ldir / "loso_EXP-PTST-10S.json", "r", encoding="utf-8"))
        pt_win = {x["subject_id"]: x["macro_f1"] for x in pt_log["subject_metrics"]}
        pt_tr = {x["subject_id"]: x["macro_f1"] for x in pt_log["trial_subject_metrics"]}
        common_s = sorted(ens_win.keys())

        stat_rows = []
        for r in results:
            if r["experiment_id"].startswith("LOSO-BASE-") or r["experiment_id"].startswith("LOSO-ABL-PTST-") or r["experiment_id"] == "LOSO-ENS-TUNED-GBDT-10S":
                mw = {x["subject_id"]: x["macro_f1"] for x in r["subject_win"]}
                mt = {x["subject_id"]: x["macro_f1"] for x in r["subject_trial"]}
                stat_rows.append(paired_f1_test([ens_win[s] for s in common_s], [mw[s] for s in common_s], "EXP-ENS-10S (win)", f"{r['experiment_id']} (win)"))
                stat_rows.append(paired_f1_test([ens_tr[s] for s in common_s], [mt[s] for s in common_s], "EXP-ENS-10S (trial)", f"{r['experiment_id']} (trial)"))
                if r["experiment_id"] in ("LOSO-ABL-PTST-10S-REVIN", "LOSO-ABL-PTST-10S-CI", "LOSO-BASE-CNN1D-10S", "LOSO-BASE-BILSTM-10S"):
                    stat_rows.append(paired_f1_test([pt_win[s] for s in common_s], [mw[s] for s in common_s], "EXP-PTST-10S (win)", f"{r['experiment_id']} (win)"))
                    stat_rows.append(paired_f1_test([pt_tr[s] for s in common_s], [mt[s] for s in common_s], "EXP-PTST-10S (trial)", f"{r['experiment_id']} (trial)"))

        csv_cols = [
            "experiment_id", "label", "n_params", "elapsed_s",
            "win_acc", "win_f1", "win_auc",
            "ema025_acc", "ema025_f1", "ema010_acc", "ema010_f1",
            "trial_acc", "trial_f1", "trial_auc",
            "trial_f1_low", "trial_f1_med", "trial_f1_high",
            "loso_mean_win_f1", "loso_std_win_f1",
        ]
        pd.DataFrame([{k: r.get(k, "") for k in csv_cols} for r in results]).to_csv(tdir / "expanded_baselines_and_ablations.csv", index=False)
        with open(ldir / "reviewer_ablations_baselines.json", "w", encoding="utf-8") as f:
            json.dump({"results": results, "paired_tests": stat_rows}, f, indent=2)
        with open(tdir / "expanded_paired_tests.json", "w", encoding="utf-8") as f:
            json.dump(stat_rows, f, indent=2)
        print(f"\nMerged {len(results)} results into {tdir / 'expanded_baselines_and_ablations.csv'}!", flush=True)


if __name__ == "__main__":
    main()
