"""Run systematic, strictly subject-independent COLET v3 experiments (GBDT vs PatchTST).

Supports:
- 10-fold GroupKFold (fast iteration over validation criteria)
- Full 47-fold LOSO-CV (authoritative final evaluation)
Saves full JSON logs, per-fold CSVs, confusion matrices, training curves, and deployable checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ["LOKY_MAX_CPU_COUNT"] = "8"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.evaluation.metrics import CLASS_NAMES, compute_classification_metrics
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.models.patchtst import PatchTSTConfig
from src.models.trainer import TrainConfig, predict_proba_torch, save_checkpoint, train_patchtst
from src.utils.seed import set_seed
from src.utils.visualization import plot_confusion_matrix, plot_training_curves


def load_colet_tag(tag: str, mode: str = "raw") -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, float]:
    fdir = ROOT / "data" / "features"
    seq_path = fdir / f"colet_v3_{tag}_{mode}_sequences.npz"
    csv_path = fdir / f"colet_v3_{tag}_{mode}_features.csv"
    npz = np.load(seq_path, allow_pickle=False)
    df = pd.read_csv(csv_path)
    meta_cols = ["subject_id", "timestamp_s", "raw_level", "label"]
    fcols = [c for c in df.columns if c not in meta_cols]
    return (
        npz["X_seq"].astype(np.float32),
        df[fcols].astype(np.float32),
        npz["y"].astype(np.int64),
        npz["subjects"].astype(str),
        npz["raw_levels"].astype(str),
        float(npz["fs_hz"][0]),
    )


def get_splits(y: np.ndarray, subjects: np.ndarray, cv_mode: str) -> List[tuple[np.ndarray, np.ndarray, str]]:
    unique_subs = sorted(np.unique(subjects).tolist())
    if cv_mode == "loso":
        return [(subjects != s, subjects == s, s) for s in unique_subs]
    k = int(cv_mode.replace("gkf", ""))
    gkf = GroupKFold(n_splits=k)
    splits = []
    for fi, (tr_idx, te_idx) in enumerate(gkf.split(np.zeros_like(y), y, subjects)):
        tr_m = np.zeros(len(y), dtype=bool); tr_m[tr_idx] = True
        te_m = np.zeros(len(y), dtype=bool); te_m[te_idx] = True
        splits.append((tr_m, te_m, f"fold-{fi+1:02d}"))
    return splits


def _compute_agg_metrics(
    tag: str,
    mode: str,
    y: np.ndarray,
    subs: np.ndarray,
    oof_proba: np.ndarray,
    ema_alpha: float = 0.25,
) -> Dict[str, Any]:
    csv_path = ROOT / "data" / "features" / f"colet_v3_{tag}_{mode}_features.csv"
    df = pd.read_csv(csv_path, usecols=["subject_id", "timestamp_s", "raw_level", "label"])
    df["p0"], df["p1"], df["p2"] = oof_proba[:, 0], oof_proba[:, 1], oof_proba[:, 2]

    # Causal EMA smoothing strictly within each (subject, task) continuous stream
    d_ema = df.sort_values(["subject_id", "raw_level", "timestamp_s"]).copy()
    for col in ("p0", "p1", "p2"):
        d_ema[col] = d_ema.groupby(["subject_id", "raw_level"])[col].transform(
            lambda s: s.ewm(alpha=ema_alpha, adjust=False).mean()
        )
    ema_pred = np.argmax(d_ema[["p0", "p1", "p2"]].to_numpy(), axis=1)
    ema_m = compute_classification_metrics(d_ema["label"].to_numpy(), ema_pred, CLASS_NAMES)

    # Trial-level mean probability aggregation across strictly held-out OOF windows (N=188)
    grp = df.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
    y_t = grp["label"].to_numpy(dtype=np.int64)
    p_t_prob = grp[["p0", "p1", "p2"]].to_numpy(dtype=np.float64)
    p_t = np.argmax(p_t_prob, axis=1)
    trial_m = compute_classification_metrics(y_t, p_t, CLASS_NAMES)

    # Trial-level per-subject metrics (for paired t-test on N=47 subjects!)
    t_sub_f1 = []
    for s in sorted(np.unique(grp["subject_id"])):
        sm = grp["subject_id"] == s
        sfm = compute_classification_metrics(y_t[sm], p_t[sm], CLASS_NAMES)
        t_sub_f1.append({"subject_id": str(s), "accuracy": sfm["accuracy"], "macro_f1": sfm["macro_f1"]})

    try:
        win_auc = float(roc_auc_score(y, oof_proba, multi_class="ovr", average="macro"))
        trial_auc = float(roc_auc_score(y_t, p_t_prob, multi_class="ovr", average="macro"))
    except Exception:
        win_auc = float("nan")
        trial_auc = float("nan")

    return {
        "window_macro_auc": win_auc,
        "trial_macro_auc": trial_auc,
        "causal_ema_metrics": ema_m,
        "trial_metrics": trial_m,
        "trial_subject_metrics": t_sub_f1,
    }


def eval_gbdt(
    tag: str,
    mode: str,
    cv_mode: str,
    exp_id: str,
    label: str,
    save_ckpt: bool = False,
    max_iter: int = 250,
    max_depth: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    _, X_tab, y, subs, _, fs_hz = load_colet_tag(tag, mode)
    X = X_tab.to_numpy(dtype=np.float32)
    splits = get_splits(y, subs, cv_mode)
    gcfg = GBDTConfig(
        implementation="hist_gbdt", max_iter=max_iter, learning_rate=0.05,
        max_depth=max_depth, min_samples_leaf=15, l2_regularization=1.0,
        class_weight="balanced", random_state=seed,
    )
    oof_pred = np.zeros_like(y)
    oof_proba = np.zeros((len(y), 3), dtype=np.float32)
    fold_results = []
    t0 = time.time()

    for fi, (tr_m, te_m, fid) in enumerate(splits):
        m = GBDTBaseline(gcfg).fit(X[tr_m], y[tr_m])
        probs = m.predict_proba(X[te_m])
        preds = np.argmax(probs, axis=-1)
        oof_pred[te_m] = preds
        clf_classes = m.pipeline.named_steps["clf"].classes_
        for ci, cls in enumerate(clf_classes):
            oof_proba[te_m, int(cls)] = probs[:, ci]
        fm = compute_classification_metrics(y[te_m], preds, CLASS_NAMES)
        fold_results.append({
            "fold": fi, "subject_id": fid, "n_test": int(te_m.sum()),
            "accuracy": fm["accuracy"], "macro_f1": fm["macro_f1"],
            "weighted_f1": fm["weighted_f1"], "balanced_accuracy": fm["balanced_accuracy"],
        })

    # Per-subject metrics from OOF predictions (strictly held-out!)
    sub_f1s, sub_accs = [], []
    for s in sorted(np.unique(subs)):
        sm = subs == s
        sfm = compute_classification_metrics(y[sm], oof_pred[sm], CLASS_NAMES)
        sub_f1s.append(sfm["macro_f1"])
        sub_accs.append(sfm["accuracy"])

    pooled = compute_classification_metrics(y, oof_pred, CLASS_NAMES)
    agg = _compute_agg_metrics(tag, mode, y, subs, oof_proba)
    res = {
        "experiment_id": exp_id, "model_name": label, "tag": tag, "norm_mode": mode, "cv_mode": cv_mode,
        "elapsed_s": round(time.time() - t0, 1),
        "feature_names": list(X_tab.columns),
        "pooled_metrics": pooled,
        **agg,
        "cv_mean_accuracy": float(np.mean([f["accuracy"] for f in fold_results])),
        "cv_std_accuracy": float(np.std([f["accuracy"] for f in fold_results], ddof=1)) if len(fold_results) > 1 else 0.0,
        "cv_mean_macro_f1": float(np.mean([f["macro_f1"] for f in fold_results])),
        "cv_std_macro_f1": float(np.std([f["macro_f1"] for f in fold_results], ddof=1)) if len(fold_results) > 1 else 0.0,
        "fold_results": fold_results,
        "subject_metrics": [
            {"subject_id": s, "accuracy": a, "macro_f1": f}
            for s, a, f in zip(sorted(np.unique(subs)), sub_accs, sub_f1s)
        ],
        "y_true": y.tolist(), "y_pred": oof_pred.tolist(), "y_proba": oof_proba.tolist(), "subjects": subs.tolist(),
    }
    tm = agg["trial_metrics"]
    print(f"[{exp_id}] {label} ({res['elapsed_s']}s) | Win Acc={pooled['accuracy']*100:.2f}% F1={pooled['macro_f1']*100:.2f}% AUC={agg['window_macro_auc']:.4f} | Trial Acc={tm['accuracy']*100:.2f}% F1={tm['macro_f1']*100:.2f}% AUC={agg['trial_macro_auc']:.4f} | WinF1={[(c, round(d['f1']*100,1)) for c,d in pooled['per_class'].items()]}", flush=True)

    _save_eval(res, None, exp_id)
    if save_ckpt:
        dep = GBDTBaseline(gcfg).fit(X, y)
        ckpt_p = ROOT / "models" / "checkpoints" / f"gbdt_colet_{tag}_{mode}.joblib"
        dep.save(ckpt_p)
        print(f"  Saved GBDT checkpoint: {ckpt_p.name}", flush=True)
    return res


def eval_patchtst(
    tag: str,
    mode: str,
    cv_mode: str,
    exp_id: str,
    label: str,
    patch_len: int = 16,
    stride: int = 8,
    d_model: int = 48,
    n_heads: int = 4,
    n_layers: int = 2,
    d_ff: int = 96,
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 256,
    epochs: int = 45,
    patience: int = 10,
    loss: str = "weighted_ce",
    class_weight_power: float = 1.0,
    pooling: str = "mean",
    use_revin: bool = True,
    channel_independent: bool = True,
    label_smoothing: float = 0.05,
    focal_gamma: float = 2.0,
    aug_noise_std: float = 0.0,
    aug_time_mask_prob: float = 0.0,
    aug_channel_drop_prob: float = 0.0,
    seed: int = 42,
    save_ckpt: bool = False,
) -> Dict[str, Any]:
    set_seed(seed)
    X_seq, _, y, subs, _, fs_hz = load_colet_tag(tag, mode)
    seq_len, n_ch = int(X_seq.shape[1]), int(X_seq.shape[2])
    pl = min(patch_len, seq_len)
    st = max(1, min(stride, pl))

    p_cfg = PatchTSTConfig(
        seq_len=seq_len, n_channels=n_ch, num_classes=3,
        patch_len=pl, stride=st, d_model=d_model, n_heads=n_heads,
        n_layers=n_layers, d_ff=d_ff, dropout=dropout, attn_dropout=0.1,
        head_dropout=dropout, channel_independent=channel_independent,
        use_revin=use_revin, pooling=pooling,
    )
    t_cfg = TrainConfig(
        lr=lr, weight_decay=weight_decay, batch_size=batch_size,
        epochs=epochs, early_stopping_patience=patience, grad_clip_norm=1.0,
        loss=loss, class_weight_power=class_weight_power,
        focal_gamma=focal_gamma, label_smoothing=label_smoothing,
        scheduler="cosine", aug_noise_std=aug_noise_std,
        aug_time_mask_prob=aug_time_mask_prob,
        aug_channel_drop_prob=aug_channel_drop_prob,
        seed=seed, device="auto",
    )

    splits = get_splits(y, subs, cv_mode)
    oof_pred = np.zeros_like(y)
    oof_proba = np.zeros((len(y), 3), dtype=np.float32)
    fold_results = []
    histories = []
    t0 = time.time()

    for fi, (tr_full_m, te_m, fid) in enumerate(splits):
        # Deterministic inner validation subjects strictly from tr_full_m (NO test leakage!)
        tr_subs = sorted(np.unique(subs[tr_full_m]).tolist())
        n_val = max(3, len(tr_subs) // 8)
        val_subs = [tr_subs[(fi * 3 + j) % len(tr_subs)] for j in range(n_val)]
        val_m = np.isin(subs, val_subs) & tr_full_m
        tr_m = tr_full_m & (~val_m)

        ftcfg = TrainConfig(**{**t_cfg.to_dict(), "seed": seed + fi})
        model, scaler, hist, best = train_patchtst(
            X_seq[tr_m], y[tr_m], X_seq[val_m], y[val_m], p_cfg, ftcfg, verbose=False
        )
        probs = predict_proba_torch(model, X_seq[te_m], scaler, batch_size=512, device=t_cfg.device)
        preds = np.argmax(probs, axis=-1)
        oof_pred[te_m] = preds
        oof_proba[te_m] = probs
        fm = compute_classification_metrics(y[te_m], preds, CLASS_NAMES)
        fold_results.append({
            "fold": fi, "subject_id": fid, "n_test": int(te_m.sum()),
            "best_epoch": best["best_epoch"], "best_val_macro_f1": best["best_val_macro_f1"],
            "accuracy": fm["accuracy"], "macro_f1": fm["macro_f1"],
            "weighted_f1": fm["weighted_f1"], "balanced_accuracy": fm["balanced_accuracy"],
        })
        histories.append(hist)
        if cv_mode != "loso" or (fi % 5 == 0) or (fi == len(splits) - 1):
            print(f"  [{exp_id}] {fi+1:02d}/{len(splits)} ({fid}) ep={best['best_epoch']:02d} acc={fm['accuracy']:.3f} f1={fm['macro_f1']:.3f}", flush=True)

    # Also compute exact per-subject held-out metrics (aligned for paired t-tests across ALL models!)
    sub_metrics = []
    for s in sorted(np.unique(subs)):
        sm = subs == s
        sfm = compute_classification_metrics(y[sm], oof_pred[sm], CLASS_NAMES)
        sub_metrics.append({"subject_id": s, "accuracy": sfm["accuracy"], "macro_f1": sfm["macro_f1"]})

    pooled = compute_classification_metrics(y, oof_pred, CLASS_NAMES)
    agg = _compute_agg_metrics(tag, mode, y, subs, oof_proba)
    res = {
        "experiment_id": exp_id, "model_name": label, "tag": tag, "norm_mode": mode, "cv_mode": cv_mode,
        "elapsed_s": round(time.time() - t0, 1),
        "model_config": p_cfg.to_dict(), "train_config": t_cfg.to_dict(),
        "pooled_metrics": pooled,
        **agg,
        "cv_mean_accuracy": float(np.mean([f["accuracy"] for f in fold_results])),
        "cv_std_accuracy": float(np.std([f["accuracy"] for f in fold_results], ddof=1)) if len(fold_results) > 1 else 0.0,
        "cv_mean_macro_f1": float(np.mean([f["macro_f1"] for f in fold_results])),
        "cv_std_macro_f1": float(np.std([f["macro_f1"] for f in fold_results], ddof=1)) if len(fold_results) > 1 else 0.0,
        "fold_results": fold_results,
        "subject_metrics": sub_metrics,
        "y_true": y.tolist(), "y_pred": oof_pred.tolist(), "y_proba": oof_proba.tolist(), "subjects": subs.tolist(),
    }
    tm = agg["trial_metrics"]
    print(f"[{exp_id}] {label} ({res['elapsed_s']}s) | Win Acc={pooled['accuracy']*100:.2f}% F1={pooled['macro_f1']*100:.2f}% AUC={agg['window_macro_auc']:.4f} | Trial Acc={tm['accuracy']*100:.2f}% F1={tm['macro_f1']*100:.2f}% AUC={agg['trial_macro_auc']:.4f} | WinF1={[(c, round(d['f1']*100,1)) for c,d in pooled['per_class'].items()]}", flush=True)

    _save_eval(res, histories, exp_id)
    if save_ckpt:
        all_subs = sorted(np.unique(subs).tolist())
        val_subs = all_subs[-6:]
        vm = np.isin(subs, val_subs)
        tm = ~vm
        dep_m, dep_sc, _, dep_best = train_patchtst(X_seq[tm], y[tm], X_seq[vm], y[vm], p_cfg, t_cfg, verbose=False)
        w_sec = float(tag.split("_")[-1].replace("s", ""))
        ckpt_p = ROOT / "models" / "checkpoints" / f"patchtst_colet_{tag}_{mode}.pt"
        save_checkpoint(
            dep_m, dep_sc, p_cfg, t_cfg, ckpt_p,
            extra_meta={
                "experiment_id": exp_id, "label": label, "tag": tag, "norm_mode": mode,
                "dataset": "COLET_v3", "window_sec": w_sec, "fs_hz": fs_hz,
                "loso_pooled_accuracy": pooled["accuracy"], "loso_pooled_macro_f1": pooled["macro_f1"],
                "cv_mode": cv_mode, "deploy_val_subjects": val_subs, "deploy_best": dep_best,
                "is_synthetic": False,
            },
        )
        print(f"  Saved PatchTST checkpoint: {ckpt_p.name}", flush=True)
    return res


def _save_eval(res: Dict[str, Any], histories: List | None, exp_id: str) -> None:
    logs_dir = ROOT / "results" / "logs"
    tables_dir = ROOT / "results" / "tables"
    figs_dir = ROOT / "results" / "figures"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    with open(logs_dir / f"loso_{exp_id}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    pd.DataFrame(res["fold_results"]).to_csv(tables_dir / f"folds_{exp_id}.csv", index=False)
    plot_confusion_matrix(
        res["pooled_metrics"]["confusion_matrix"], CLASS_NAMES,
        f"{res['model_name']} ({res['cv_mode'].upper()})",
        figs_dir / f"cm_{exp_id}.png",
    )
    if histories:
        plot_training_curves(histories, figs_dir / f"curves_{exp_id}.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["gbdt", "patchtst"], required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--mode", choices=["raw", "z"], default="z")
    parser.add_argument("--cv", default="gkf10")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--patch-len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=96)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--loss", default="weighted_ce")
    parser.add_argument("--cw-power", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--pooling", default="mean")
    parser.add_argument("--no-revin", action="store_true")
    parser.add_argument("--no-ci", action="store_true")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--aug-noise", type=float, default=0.0)
    parser.add_argument("--aug-mask", type=float, default=0.0)
    parser.add_argument("--aug-chdrop", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-ckpt", action="store_true")
    args = parser.parse_args()

    if args.kind == "gbdt":
        eval_gbdt(args.tag, args.mode, args.cv, args.exp_id, args.label, save_ckpt=args.save_ckpt, seed=args.seed)
    else:
        eval_patchtst(
            args.tag, args.mode, args.cv, args.exp_id, args.label,
            patch_len=args.patch_len, stride=args.stride, d_model=args.d_model,
            n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff,
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
            loss=args.loss, class_weight_power=args.cw_power,
            pooling=args.pooling, use_revin=not args.no_revin,
            channel_independent=not args.no_ci, label_smoothing=args.label_smoothing,
            focal_gamma=args.focal_gamma, aug_noise_std=args.aug_noise,
            aug_time_mask_prob=args.aug_mask, aug_channel_drop_prob=args.aug_chdrop,
            seed=args.seed, save_ckpt=args.save_ckpt,
        )


if __name__ == "__main__":
    main()
