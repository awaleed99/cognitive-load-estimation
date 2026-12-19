"""Train and evaluate the GBDT baseline using strict LOSO-CV."""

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
from src.evaluation.loso_cv import run_loso_gbdt
from src.evaluation.metrics import CLASS_NAMES
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.utils.logging import ExperimentTracker
from src.utils.seed import set_seed
from src.utils.visualization import plot_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument("--model-config", default=str(ROOT / "config" / "model_config.yaml"))
    parser.add_argument("--tag", default="nback_3class_v1_3s")
    parser.add_argument("--exp-id", default="EXP-GBDT-3S")
    parser.add_argument("--dataset-name", default="openneuro_ds007169")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)

    set_seed(cfg["project"]["seed"])
    fdir = ROOT / cfg["paths"]["features_dir"]
    seq_path = fdir / f"{args.dataset_name}_{args.tag}_sequences.npz"
    csv_path = fdir / f"{args.dataset_name}_{args.tag}_features.csv"
    ds = load_windowed_dataset(seq_path, csv_path, dataset_name=args.dataset_name)
    print(f"Loaded {args.tag}: X_tab={ds.X_tab.shape}, subjects={len(np.unique(ds.subjects))}, synthetic={ds.is_synthetic}")

    g_raw = mcfg["gbdt"]
    gcfg = GBDTConfig(
        implementation=g_raw["implementation"],
        max_iter=g_raw["max_iter"],
        learning_rate=g_raw["learning_rate"],
        max_depth=g_raw["max_depth"],
        min_samples_leaf=g_raw["min_samples_leaf"],
        l2_regularization=g_raw["l2_regularization"],
        class_weight=g_raw["class_weight"],
        random_state=cfg["project"]["seed"],
    )

    tracker = ExperimentTracker(
        run_name=f"gbdt_{args.tag}",
        config={"gbdt": gcfg.to_dict(), "tag": args.tag, "dataset": args.dataset_name},
        log_dir=ROOT / cfg["paths"]["logs_dir"],
        experiment_id=args.exp_id,
    )

    res = run_loso_gbdt(ds.X_tab, ds.y, ds.subjects, config=gcfg, class_names=CLASS_NAMES)
    res["model_name"] = f"GBDT ({args.tag})"
    res["experiment_id"] = args.exp_id
    res["feature_names"] = list(ds.X_tab.columns)

    pm = res["pooled_metrics"]
    print(f"\n=== {args.exp_id} Pooled LOSO-CV Results ===")
    print(f"Accuracy:  {pm['accuracy']*100:.2f}%  (CV mean: {res['cv_mean_accuracy']*100:.2f}% +/- {res['cv_std_accuracy']*100:.2f}%)")
    print(f"Macro-F1:  {pm['macro_f1']*100:.2f}%  (CV mean: {res['cv_mean_macro_f1']*100:.2f}% +/- {res['cv_std_macro_f1']*100:.2f}%)")
    print(f"Balanced:  {pm['balanced_accuracy']*100:.2f}%")
    for cname, d in pm["per_class"].items():
        print(f"  {cname:6s}: P={d['precision']*100:.1f}% R={d['recall']*100:.1f}% F1={d['f1']*100:.1f}% (n={d['support']})")

    # Save LOSO result JSON
    res_path = ROOT / cfg["paths"]["logs_dir"] / f"loso_{args.exp_id}.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # Fit deployable full-data baseline model artifact (used ONLY for live inference demo, NOT evaluation)
    full_model = GBDTBaseline(gcfg).fit(ds.X_tab.to_numpy(dtype=np.float32), ds.y)
    ckpt_path = ROOT / cfg["paths"]["checkpoints_dir"] / f"gbdt_{args.tag}.joblib"
    full_model.save(ckpt_path)

    # Confusion matrix figure
    cm_path = ROOT / cfg["paths"]["figures_dir"] / f"cm_{args.exp_id}.png"
    plot_confusion_matrix(pm["confusion_matrix"], CLASS_NAMES, f"GBDT Baseline ({args.tag}) — LOSO-CV", cm_path)

    # Save per-subject fold CSV
    pd.DataFrame(res["fold_results"]).to_csv(ROOT / cfg["paths"]["tables_dir"] / f"folds_{args.exp_id}.csv", index=False)

    tracker.set_summary({
        "pooled_accuracy": pm["accuracy"],
        "pooled_macro_f1": pm["macro_f1"],
        "cv_mean_accuracy": res["cv_mean_accuracy"],
        "cv_mean_macro_f1": res["cv_mean_macro_f1"],
        "checkpoint": str(ckpt_path),
    })
    tracker.finish()
    print(f"Saved result JSON: {res_path.name}, checkpoint: {ckpt_path.name}")


if __name__ == "__main__":
    main()
