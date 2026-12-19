"""Train and evaluate PatchTST Transformer under strict LOSO-CV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_adapter import load_windowed_dataset
from src.evaluation.loso_cv import run_loso_patchtst
from src.evaluation.metrics import CLASS_NAMES
from src.models.patchtst import PatchTSTConfig
from src.models.trainer import TrainConfig, save_checkpoint, train_patchtst
from src.utils.logging import ExperimentTracker
from src.utils.seed import set_seed
from src.utils.visualization import plot_confusion_matrix, plot_training_curves


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument("--model-config", default=str(ROOT / "config" / "model_config.yaml"))
    parser.add_argument("--tag", default="nback_3class_v1_3s")
    parser.add_argument("--exp-id", default="EXP-PATCHTST-3S")
    parser.add_argument("--label", default="PatchTST (3s)")
    parser.add_argument("--dataset-name", default="openneuro_ds007169")
    # Hyperparameter overrides for systematic iteration/ablation
    parser.add_argument("--patch-len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--loss", default=None)
    parser.add_argument("--pooling", default=None)
    parser.add_argument("--no-revin", action="store_true")
    parser.add_argument("--no-ci", action="store_true")
    parser.add_argument("--val-subs", type=int, default=2)
    parser.add_argument("--save-deploy-ckpt", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        m_raw = yaml.safe_load(f)["patchtst"]

    set_seed(cfg["project"]["seed"])
    fdir = ROOT / cfg["paths"]["features_dir"]
    seq_path = fdir / f"{args.dataset_name}_{args.tag}_sequences.npz"
    csv_path = fdir / f"{args.dataset_name}_{args.tag}_features.csv"
    ds = load_windowed_dataset(seq_path, csv_path, dataset_name=args.dataset_name)
    seq_len, n_ch = int(ds.X_seq.shape[1]), int(ds.X_seq.shape[2])

    patch_len = args.patch_len or m_raw["patch_len"]
    patch_len = min(patch_len, seq_len)
    stride = args.stride or m_raw["stride"]
    stride = min(stride, max(1, patch_len // 2))

    p_cfg = PatchTSTConfig(
        seq_len=seq_len,
        n_channels=n_ch,
        num_classes=cfg["project"]["num_classes"],
        patch_len=patch_len,
        stride=stride,
        d_model=args.d_model or m_raw["d_model"],
        n_heads=args.n_heads or m_raw["n_heads"],
        n_layers=args.n_layers or m_raw["n_layers"],
        d_ff=args.d_ff or m_raw["d_ff"],
        dropout=args.dropout if args.dropout is not None else m_raw["dropout"],
        attn_dropout=m_raw["attn_dropout"],
        head_dropout=m_raw["head_dropout"],
        channel_independent=(not args.no_ci) if args.no_ci else m_raw["channel_independent"],
        use_revin=(not args.no_revin) if args.no_revin else m_raw["use_revin"],
        pooling=args.pooling or m_raw["pooling"],
    )
    t_cfg = TrainConfig(
        lr=args.lr or m_raw["lr"],
        weight_decay=args.weight_decay if args.weight_decay is not None else m_raw["weight_decay"],
        batch_size=args.batch_size or m_raw["batch_size"],
        epochs=args.epochs or m_raw["epochs"],
        early_stopping_patience=args.patience or m_raw["early_stopping_patience"],
        grad_clip_norm=m_raw["grad_clip_norm"],
        loss=args.loss or m_raw["loss"],
        focal_gamma=m_raw["focal_gamma"],
        label_smoothing=m_raw["label_smoothing"],
        scheduler=m_raw["scheduler"],
        seed=cfg["project"]["seed"],
        device="auto",
    )

    print(f"=== {args.exp_id}: {args.label} ===")
    print(f"Data: {args.tag} | X_seq={ds.X_seq.shape} | subjects={len(np.unique(ds.subjects))} | synthetic={ds.is_synthetic}")
    print(f"PatchTST: {p_cfg.to_dict()}")
    print(f"Train:    {t_cfg.to_dict()}")

    tracker = ExperimentTracker(
        run_name=f"patchtst_{args.tag}",
        config={"model": p_cfg.to_dict(), "train": t_cfg.to_dict(), "tag": args.tag},
        log_dir=ROOT / cfg["paths"]["logs_dir"],
        experiment_id=args.exp_id,
    )

    res = run_loso_patchtst(
        X_seq=ds.X_seq,
        y=ds.y,
        subjects=ds.subjects,
        model_cfg=p_cfg,
        train_cfg=t_cfg,
        class_names=CLASS_NAMES,
        val_subject_count=args.val_subs,
        verbose=True,
        model_label=args.label,
    )
    res["experiment_id"] = args.exp_id
    res["tag"] = args.tag

    pm = res["pooled_metrics"]
    print(f"\n=== {args.exp_id} Pooled LOSO-CV Results ===")
    print(f"Accuracy:  {pm['accuracy']*100:.2f}%  (CV mean: {res['cv_mean_accuracy']*100:.2f}% +/- {res['cv_std_accuracy']*100:.2f}%)")
    print(f"Macro-F1:  {pm['macro_f1']*100:.2f}%  (CV mean: {res['cv_mean_macro_f1']*100:.2f}% +/- {res['cv_std_macro_f1']*100:.2f}%)")
    print(f"Balanced:  {pm['balanced_accuracy']*100:.2f}%")
    for cname, d in pm["per_class"].items():
        print(f"  {cname:6s}: P={d['precision']*100:.1f}% R={d['recall']*100:.1f}% F1={d['f1']*100:.1f}% (n={d['support']})")

    # Save LOSO JSON (strip verbose history from main summary or keep compact)
    res_save = {k: v for k, v in res.items() if k != "histories"}
    res_path = ROOT / cfg["paths"]["logs_dir"] / f"loso_{args.exp_id}.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(res_save, f, indent=2)

    pd.DataFrame(res["fold_results"]).to_csv(ROOT / cfg["paths"]["tables_dir"] / f"folds_{args.exp_id}.csv", index=False)

    cm_path = ROOT / cfg["paths"]["figures_dir"] / f"cm_{args.exp_id}.png"
    plot_confusion_matrix(pm["confusion_matrix"], CLASS_NAMES, f"{args.label} — LOSO-CV", cm_path)

    if res["histories"]:
        tc_path = ROOT / cfg["paths"]["figures_dir"] / f"curves_{args.exp_id}.png"
        plot_training_curves(res["histories"], tc_path)

    # Optionally train a single deployable checkpoint for real-time dashboard inference
    # (Uses grouped train/val split across subjects; NOT reported as LOSO test metric!)
    ckpt_saved = None
    if args.save_deploy_ckpt:
        subs = sorted(np.unique(ds.subjects.astype(str)).tolist())
        val_subs = subs[-2:]
        va_mask = np.isin(ds.subjects.astype(str), val_subs)
        tr_mask = ~va_mask
        dep_model, dep_scaler, _, dep_best = train_patchtst(
            ds.X_seq[tr_mask], ds.y[tr_mask], ds.X_seq[va_mask], ds.y[va_mask], p_cfg, t_cfg, verbose=False
        )
        ckpt_path = ROOT / cfg["paths"]["checkpoints_dir"] / f"patchtst_{args.tag}.pt"
        save_checkpoint(
            dep_model,
            dep_scaler,
            p_cfg,
            t_cfg,
            ckpt_path,
            extra_meta={
                "experiment_id": args.exp_id,
                "label": args.label,
                "tag": args.tag,
                "window_sec": ds.window_sec,
                "fs_hz": ds.fs_hz,
                "loso_pooled_accuracy": pm["accuracy"],
                "loso_pooled_macro_f1": pm["macro_f1"],
                "deploy_val_subjects": val_subs,
                "deploy_best": dep_best,
                "is_synthetic": ds.is_synthetic,
            },
        )
        ckpt_saved = str(ckpt_path)
        print(f"Saved deployable checkpoint: {ckpt_path}")

    tracker.set_summary({
        "pooled_accuracy": pm["accuracy"],
        "pooled_macro_f1": pm["macro_f1"],
        "cv_mean_accuracy": res["cv_mean_accuracy"],
        "cv_mean_macro_f1": res["cv_mean_macro_f1"],
        "checkpoint": ckpt_saved,
    })
    tracker.finish()


if __name__ == "__main__":
    main()
