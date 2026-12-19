"""Classification metrics, LOSO aggregation, and paired statistical testing."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

CLASS_NAMES = ["Low", "Medium", "High"]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Compute complete 3-class classification metrics and confusion matrix."""
    names = class_names or CLASS_NAMES
    labels = list(range(len(names)))
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(yt, yp))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=labels, average="weighted", zero_division=0))
    macro_p = float(precision_score(yt, yp, labels=labels, average="macro", zero_division=0))
    macro_r = float(recall_score(yt, yp, labels=labels, average="macro", zero_division=0))
    cm = confusion_matrix(yt, yp, labels=labels)

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0
    )
    per_class = {
        names[i]: {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i in range(len(names))
    }

    return {
        "n_samples": int(len(yt)),
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": names,
    }


def paired_f1_test(
    scores_a: List[float] | np.ndarray,
    scores_b: List[float] | np.ndarray,
    name_a: str = "Model A",
    name_b: str = "Model B",
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Perform paired t-test (with Wilcoxon signed-rank & Cohen's dz companion checks)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.size != b.size or a.size < 2:
        return {
            "comparison": f"{name_a} vs {name_b}",
            "n_pairs": int(a.size),
            "error": "Need >= 2 paired observations of equal length.",
        }
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    cohens_dz = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    if np.allclose(diff, 0.0):
        t_stat, p_val = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        t_stat, p_val = stats.ttest_rel(a, b)
        try:
            w_stat, w_p = stats.wilcoxon(diff)
        except ValueError:
            w_stat, w_p = float("nan"), float("nan")

    try:
        _, shapiro_p = stats.shapiro(diff) if a.size >= 3 and not np.allclose(diff, 0.0) else (float("nan"), float("nan"))
    except Exception:
        shapiro_p = float("nan")

    return {
        "comparison": f"{name_a} vs {name_b}",
        "n_pairs": int(a.size),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "cohens_dz": cohens_dz,
        "t_statistic": float(t_stat),
        "p_value_ttest": float(p_val),
        "significant_ttest": bool(p_val < alpha),
        "wilcoxon_stat": float(w_stat),
        "p_value_wilcoxon": float(w_p),
        "shapiro_diff_p": float(shapiro_p),
        "alpha": alpha,
    }
