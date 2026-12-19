"""Strict Leave-One-Subject-Out Cross-Validation (LOSO-CV) engine.

Guarantees ZERO subject leakage:
- Held-out test subject never enters training, inner validation, scaler fitting,
  class-weight estimation, or early-stopping checkpoint selection.
- Inner validation subject(s) are chosen deterministically from the remaining
  training subjects only.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.evaluation.metrics import CLASS_NAMES, compute_classification_metrics
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.models.patchtst import PatchTSTClassifier, PatchTSTConfig
from src.models.trainer import TrainConfig, predict_proba_torch, train_patchtst


def select_inner_val_subjects(train_subjects: List[str], fold_idx: int, val_count: int = 2) -> List[str]:
    """Deterministically pick inner validation subject(s) from train_subjects ONLY."""
    ordered = sorted(train_subjects)
    k = min(val_count, max(1, len(ordered) // 5))
    chosen = []
    for j in range(k):
        chosen.append(ordered[(fold_idx * 2 + j) % len(ordered)])
    return chosen


def run_loso_gbdt(
    X_tab: pd.DataFrame | np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    config: Optional[GBDTConfig] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate GBDT baseline using strict LOSO-CV."""
    X_arr = X_tab.to_numpy(dtype=np.float32) if isinstance(X_tab, pd.DataFrame) else np.asarray(X_tab, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    sub_arr = np.asarray(subjects).astype(str)
    unique_subs = sorted(np.unique(sub_arr).tolist())
    names = class_names or CLASS_NAMES

    oof_pred = np.zeros_like(y_arr)
    oof_proba = np.zeros((len(y_arr), len(names)), dtype=np.float32)
    fold_results: List[Dict[str, Any]] = []

    for fold_idx, test_sub in enumerate(unique_subs):
        test_mask = sub_arr == test_sub
        train_mask = ~test_mask
        model = GBDTBaseline(config or GBDTConfig())
        model.fit(X_arr[train_mask], y_arr[train_mask])
        probs = model.predict_proba(X_arr[test_mask])
        preds = np.argmax(probs, axis=-1)

        oof_pred[test_mask] = preds
        # Map probabilities into full class slots safely
        clf_classes = model.pipeline.named_steps["clf"].classes_
        for ci, cls in enumerate(clf_classes):
            oof_proba[test_mask, int(cls)] = probs[:, ci]

        fm = compute_classification_metrics(y_arr[test_mask], preds, names)
        fold_results.append(
            {
                "fold": fold_idx,
                "subject_id": test_sub,
                "n_test": int(test_mask.sum()),
                "accuracy": fm["accuracy"],
                "macro_f1": fm["macro_f1"],
                "weighted_f1": fm["weighted_f1"],
                "balanced_accuracy": fm["balanced_accuracy"],
            }
        )

    pooled = compute_classification_metrics(y_arr, oof_pred, names)
    fold_accs = [f["accuracy"] for f in fold_results]
    fold_f1s = [f["macro_f1"] for f in fold_results]

    return {
        "model_name": "GBDT_Baseline",
        "pooled_metrics": pooled,
        "cv_mean_accuracy": float(np.mean(fold_accs)),
        "cv_std_accuracy": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
        "cv_mean_macro_f1": float(np.mean(fold_f1s)),
        "cv_std_macro_f1": float(np.std(fold_f1s, ddof=1)) if len(fold_f1s) > 1 else 0.0,
        "fold_results": fold_results,
        "y_true": y_arr.tolist(),
        "y_pred": oof_pred.tolist(),
        "y_proba": oof_proba.tolist(),
        "subjects": sub_arr.tolist(),
    }


def run_loso_patchtst(
    X_seq: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    model_cfg: PatchTSTConfig,
    train_cfg: TrainConfig,
    class_names: Optional[List[str]] = None,
    val_subject_count: int = 2,
    verbose: bool = True,
    model_label: str = "PatchTST",
    on_fold_end: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    train_with_inner_val_refit: bool = False,
) -> Dict[str, Any]:
    """Evaluate PatchTST using strict LOSO-CV with inner grouped validation for early stopping."""
    X_arr = np.asarray(X_seq, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64)
    sub_arr = np.asarray(subjects).astype(str)
    unique_subs = sorted(np.unique(sub_arr).tolist())
    names = class_names or CLASS_NAMES

    oof_pred = np.zeros_like(y_arr)
    oof_proba = np.zeros((len(y_arr), len(names)), dtype=np.float32)
    fold_results: List[Dict[str, Any]] = []
    histories: List[Dict[str, List[float]]] = []

    for fold_idx, test_sub in enumerate(unique_subs):
        test_mask = sub_arr == test_sub
        remaining_subs = [s for s in unique_subs if s != test_sub]
        val_subs = select_inner_val_subjects(remaining_subs, fold_idx, val_count=val_subject_count)
        val_mask = np.isin(sub_arr, val_subs)
        train_mask = (~test_mask) & (~val_mask)

        fold_train_cfg = TrainConfig(**{**train_cfg.to_dict(), "seed": train_cfg.seed + fold_idx})
        model, scaler, hist, best_info = train_patchtst(
            X_train=X_arr[train_mask],
            y_train=y_arr[train_mask],
            X_val=X_arr[val_mask],
            y_val=y_arr[val_mask],
            model_cfg=model_cfg,
            train_cfg=fold_train_cfg,
            verbose=False,
        )

        # Optional refit using full train+val (excluding test!) for best_epoch iterations
        if train_with_inner_val_refit and best_info["best_epoch"] >= 1:
            refit_cfg = TrainConfig(
                **{
                    **fold_train_cfg.to_dict(),
                    "epochs": int(best_info["best_epoch"]),
                    "early_stopping_patience": int(best_info["best_epoch"]) + 5,
                }
            )
            full_tr_mask = ~test_mask
            model, scaler, _, _ = train_patchtst(
                X_train=X_arr[full_tr_mask],
                y_train=y_arr[full_tr_mask],
                X_val=X_arr[val_mask],
                y_val=y_arr[val_mask],
                model_cfg=model_cfg,
                train_cfg=refit_cfg,
                verbose=False,
            )

        probs = predict_proba_torch(model, X_arr[test_mask], scaler, device=train_cfg.device)
        preds = np.argmax(probs, axis=-1)

        oof_pred[test_mask] = preds
        oof_proba[test_mask] = probs

        fm = compute_classification_metrics(y_arr[test_mask], preds, names)
        fr = {
            "fold": fold_idx,
            "subject_id": test_sub,
            "val_subjects": val_subs,
            "n_test": int(test_mask.sum()),
            "best_epoch": best_info["best_epoch"],
            "best_val_macro_f1": best_info["best_val_macro_f1"],
            "accuracy": fm["accuracy"],
            "macro_f1": fm["macro_f1"],
            "weighted_f1": fm["weighted_f1"],
            "balanced_accuracy": fm["balanced_accuracy"],
        }
        fold_results.append(fr)
        histories.append(hist)
        if verbose:
            print(
                f"[{model_label}] Fold {fold_idx+1:02d}/{len(unique_subs)} ({test_sub}) | "
                f"val={val_subs} ep={fr['best_epoch']:02d} | "
                f"acc={fr['accuracy']:.3f} macro_f1={fr['macro_f1']:.3f}",
                flush=True,
            )
        if on_fold_end is not None:
            on_fold_end(fold_idx, fr)

    pooled = compute_classification_metrics(y_arr, oof_pred, names)
    fold_accs = [f["accuracy"] for f in fold_results]
    fold_f1s = [f["macro_f1"] for f in fold_results]

    return {
        "model_name": model_label,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "pooled_metrics": pooled,
        "cv_mean_accuracy": float(np.mean(fold_accs)),
        "cv_std_accuracy": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
        "cv_mean_macro_f1": float(np.mean(fold_f1s)),
        "cv_std_macro_f1": float(np.std(fold_f1s, ddof=1)) if len(fold_f1s) > 1 else 0.0,
        "fold_results": fold_results,
        "histories": histories,
        "y_true": y_arr.tolist(),
        "y_pred": oof_pred.tolist(),
        "y_proba": oof_proba.tolist(),
        "subjects": sub_arr.tolist(),
    }
