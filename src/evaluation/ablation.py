"""Ablation comparison utilities (window sizes, quantization, paired tests)."""

from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd

from src.evaluation.metrics import paired_f1_test


def build_comparison_table(results_list: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create a tidy summary DataFrame across baseline, PatchTST variants, and ablations."""
    rows = []
    for res in results_list:
        pm = res["pooled_metrics"]
        pc = pm["per_class"]
        rows.append(
            {
                "Model": res["model_name"],
                "N_Windows": pm["n_samples"],
                "Pooled_Accuracy": pm["accuracy"],
                "Pooled_Macro_F1": pm["macro_f1"],
                "Pooled_Weighted_F1": pm["weighted_f1"],
                "Balanced_Acc": pm["balanced_accuracy"],
                "Macro_Precision": pm["macro_precision"],
                "Macro_Recall": pm["macro_recall"],
                "F1_Low": pc["Low"]["f1"],
                "F1_Medium": pc["Medium"]["f1"],
                "F1_High": pc["High"]["f1"],
                "CV_Mean_Acc": res["cv_mean_accuracy"],
                "CV_Std_Acc": res["cv_std_accuracy"],
                "CV_Mean_Macro_F1": res["cv_mean_macro_f1"],
                "CV_Std_Macro_F1": res["cv_std_macro_f1"],
            }
        )
    return pd.DataFrame(rows)


def compare_subject_f1_pairs(
    res_a: Dict[str, Any],
    res_b: Dict[str, Any],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Align per-subject Macro-F1 scores by subject_id and run paired t-test."""
    map_a = {r["subject_id"]: r["macro_f1"] for r in res_a["fold_results"]}
    map_b = {r["subject_id"]: r["macro_f1"] for r in res_b["fold_results"]}
    common = sorted(set(map_a) & set(map_b))
    scores_a = [map_a[s] for s in common]
    scores_b = [map_b[s] for s in common]
    out = paired_f1_test(
        scores_a,
        scores_b,
        name_a=res_a["model_name"],
        name_b=res_b["model_name"],
        alpha=alpha,
    )
    out["subjects"] = common
    out["unit_of_comparison"] = "Per-subject held-out Macro-F1 (LOSO-CV folds)"
    return out
