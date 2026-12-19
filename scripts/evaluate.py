"""Aggregate LOSO-CV JSON outputs into comparison tables, statistical tests, and figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.ablation import build_comparison_table, compare_subject_f1_pairs
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_patchtst_architecture,
    plot_per_subject_scores,
    plot_pipeline_diagram,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-ids", nargs="+", required=True, help="List of EXP IDs (loso_<ID>.json in results/logs/)")
    parser.add_argument("--primary-id", default=None, help="Best PatchTST EXP ID for Figure 3 confusion matrix")
    args = parser.parse_args()

    logs_dir = ROOT / "results" / "logs"
    tables_dir = ROOT / "results" / "tables"
    figs_dir = ROOT / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    results = []
    res_map = {}
    for eid in args.exp_ids:
        p = logs_dir / f"loso_{eid}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing result file: {p}")
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        results.append(r)
        res_map[eid] = r

    comp_df = build_comparison_table(results)
    comp_csv = tables_dir / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)
    print("=== Model Comparison Table ===")
    print(comp_df.to_string(index=False))

    # Per-class detailed table
    pc_rows = []
    for r in results:
        for cname, d in r["pooled_metrics"]["per_class"].items():
            pc_rows.append(
                {
                    "Experiment_ID": r.get("experiment_id", r["model_name"]),
                    "Model": r["model_name"],
                    "Class": cname,
                    "Precision": d["precision"],
                    "Recall": d["recall"],
                    "F1": d["f1"],
                    "Support": d["support"],
                }
            )
    pc_df = pd.DataFrame(pc_rows)
    pc_df.to_csv(tables_dir / "per_class_metrics.csv", index=False)

    # Paired statistical tests across all pairs vs first model (typically GBDT baseline)
    stat_rows = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            st = compare_subject_f1_pairs(results[j], results[i])
            stat_rows.append(st)
    with open(tables_dir / "paired_statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stat_rows, f, indent=2)
    print("\n=== Paired Statistical Tests (Per-Subject LOSO Macro-F1) ===")
    for s in stat_rows:
        print(
            f"  {s['comparison']}: diff={s.get('mean_diff',0):+.4f}, "
            f"t={s.get('t_statistic',0):.3f}, p_ttest={s.get('p_value_ttest',1):.4g}, "
            f"p_wilcox={s.get('p_value_wilcoxon',1):.4g}, d_z={s.get('cohens_dz',0):.3f}"
        )

    # Publication figures
    plot_pipeline_diagram(figs_dir / "fig1_feature_pipeline.png")
    prim_id = args.primary_id or args.exp_ids[-1]
    prim = res_map[prim_id]
    mc = prim.get("model_config", {})
    plot_patchtst_architecture(
        figs_dir / "fig2_patchtst_architecture.png",
        seq_len=mc.get("seq_len", 150),
        n_channels=mc.get("n_channels", 9),
        patch_len=mc.get("patch_len", 16),
        stride=mc.get("stride", 8),
        d_model=mc.get("d_model", 64),
        n_layers=mc.get("n_layers", 3),
        n_heads=mc.get("n_heads", 4),
    )
    plot_confusion_matrix(
        prim["pooled_metrics"]["confusion_matrix"],
        prim["pooled_metrics"]["class_names"],
        f"Figure 3. Confusion Matrix — {prim['model_name']} (LOSO-CV)",
        figs_dir / "fig3_confusion_matrix.png",
    )
    plot_model_comparison(comp_df, figs_dir / "fig4_model_comparison.png")
    plot_per_subject_scores({r["model_name"]: r for r in results}, figs_dir / "per_subject_macro_f1.png")
    print(f"\nSaved tables to {tables_dir} and figures to {figs_dir}")


if __name__ == "__main__":
    main()
