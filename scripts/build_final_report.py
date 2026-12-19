"""Generate all final publication-grade tables, paired tests, and >=300 DPI figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import CLASS_NAMES, paired_f1_test
from src.utils.visualization import (
    CLASS_COLORS,
    plot_confusion_matrix,
    plot_patchtst_architecture,
    plot_pipeline_diagram,
    plot_training_curves,
)


def plot_colet_eda_clean(out_path: Path) -> None:
    df = pd.read_csv(ROOT / "data" / "features" / "colet_v3_v2_10s_z_features.csv")
    cols = [
        (df, "pupil_z_mean", "Pupil Diameter (3D, subj z)"),
        (df, "pupil_std", "Pupil Variability (std, subj z)"),
        (df, "fix_dur_mean_s", "Mean Fixation Duration (subj z)"),
        (df, "saccade_freq_hz", "Saccade Frequency (subj z)"),
        (df, "gaze_dispersion_deg", "Gaze Dispersion (subj z)"),
        (df, "blink_rate_bpm", "Blink Rate (subj z)"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "#F8FAFC"})
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.2))
    labels = ["Low", "Medium", "High"]
    for ax, (src, col, title) in zip(axes.flat, cols):
        if col not in src.columns:
            ax.set_visible(False)
            continue
        data = [src.loc[src["label"] == i, col].dropna().to_numpy() for i in range(3)]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.78)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.35)
    fig.suptitle("COLET v3 (v2 Pipeline, 10 s Windows) Eye-Tracking Feature Distributions (N = 47, Zero Task-1 Baseline)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_window_ablation(comp_df: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "#F8FAFC"})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 5.0), sharey=True)
    x = np.arange(len(comp_df))
    w = 0.37
    short_map = {
        "GBDT Baseline (1s)": "GBDT (1s)",
        "GBDT Baseline (3s)": "GBDT (3s)",
        "GBDT Baseline (10s)": "GBDT (10s)",
        "PatchTST Joint-Ch (1s)": "PatchTST (1s)",
        "PatchTST Joint-Ch (3s)": "PatchTST (3s)",
        "PatchTST Joint-Ch (10s)": "PatchTST (10s)",
        "PatchTST Joint-Ch 3-Seed (10s)": "PatchTST x3 (10s)",
        "Hybrid Ensemble: PatchTST(x3)+GBDT (10s)": "Hybrid Ens (10s)",
    }
    names = [short_map.get(m, m) for m in comp_df["Model"].tolist()]

    panels = [
        (ax1, "Win_Accuracy", "Win_Macro_F1", "(a) Isolated Single-Window"),
        (ax2, "EMA_Accuracy", "EMA_Macro_F1", "(b) Streaming Causal EMA (α = 0.25)"),
        (ax3, "Trial_Accuracy", "Trial_Macro_F1", "(c) Trial-Aggregated (N = 188)"),
    ]
    for ax, acc_col, f1_col, sub_title in panels:
        b1 = ax.bar(x - w / 2, comp_df[acc_col] * 100, w, label="Accuracy (%)", color="#2563EB")
        b2 = ax.bar(x + w / 2, comp_df[f1_col] * 100, w, label="Macro-F1 (%)", color="#7C3AED")
        ax.axhline(70.0, color="#DC2626", linestyle="--", lw=1.5, label="70% Acceptance Target", zorder=2)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}",
                        ha="center", va="bottom", fontsize=6.4, fontweight="bold", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=28, ha="right", fontsize=7.8, fontweight="bold")
        ax.set_title(sub_title, fontweight="bold")
        ax.set_ylim(0, 99)
        ax.grid(axis="y", alpha=0.35)
        ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)
    ax1.set_ylabel("Score (%)")
    fig.suptitle("Figure 4. 47-Fold LOSO-CV Model Comparison, Window Ablation & Hybrid Ensemble (COLET v3)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_subject_comparison(res_gbdt: dict, res_ptst: dict, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "#F8FAFC"})
    gb = {r["subject_id"]: r["macro_f1"] * 100 for r in res_gbdt["trial_subject_metrics"]}
    pt = {r["subject_id"]: r["macro_f1"] * 100 for r in res_ptst["trial_subject_metrics"]}
    subs = sorted(set(gb) & set(pt))
    x = np.arange(len(subs))
    w = 0.4
    fig, ax = plt.subplots(figsize=(13.2, 4.4))
    ax.bar(x - w / 2, [gb[s] for s in subs], w, label=res_gbdt["model_name"], color="#64748B", alpha=0.9)
    ax.bar(x + w / 2, [pt[s] for s in subs], w, label=res_ptst["model_name"], color="#7C3AED", alpha=0.92)
    ax.axhline(70.0, color="#DC2626", linestyle="--", lw=1.4, label="70% Target")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("colet-", "S") for s in subs], rotation=60, ha="right", fontsize=7.0)
    ax.set_ylabel("Per-Subject Trial Macro-F1 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Per-Subject Held-Out Macro-F1 Across All 47 COLET v3 Participants (LOSO-CV)")
    ax.grid(axis="y", alpha=0.35)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    logs_dir = ROOT / "results" / "logs"
    tables_dir = ROOT / "results" / "tables"
    figs_dir = ROOT / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    exp_ids = [
        "EXP-GBDT-1S", "EXP-GBDT-3S", "EXP-GBDT-10S",
        "EXP-PTST-1S", "EXP-PTST-3S", "EXP-PTST-10S",
        "EXP-PTST-10S-SE3", "EXP-ENS-10S",
    ]
    results = []
    rmap = {}
    for eid in exp_ids:
        p = logs_dir / f"loso_{eid}.json"
        if not p.exists():
            print(f"SKIP missing {p.name}")
            continue
        r = json.load(open(p, "r", encoding="utf-8"))
        results.append(r)
        rmap[eid] = r

    rows = []
    pc_rows = []
    for r in results:
        pm = r["pooled_metrics"]
        tm = r["trial_metrics"]
        em = r["causal_ema_metrics"]
        em10 = r.get("causal_ema_010_metrics") or {}
        rows.append({
            "Experiment_ID": r["experiment_id"],
            "Model": r["model_name"],
            "Window": r["tag"].split("_")[-1],
            "CV": r["cv_mode"].upper(),
            "N_Windows": pm["n_samples"],
            "Win_Accuracy": pm["accuracy"],
            "Win_Macro_F1": pm["macro_f1"],
            "Win_Balanced_Acc": pm["balanced_accuracy"],
            "Win_Macro_AUC": r["window_macro_auc"],
            "EMA_Accuracy": em["accuracy"],
            "EMA_Macro_F1": em["macro_f1"],
            "EMA010_Accuracy": em10.get("accuracy", float("nan")),
            "EMA010_Macro_F1": em10.get("macro_f1", float("nan")),
            "Trial_Accuracy": tm["accuracy"],
            "Trial_Macro_F1": tm["macro_f1"],
            "Trial_Macro_Precision": tm["macro_precision"],
            "Trial_Macro_Recall": tm["macro_recall"],
            "Trial_Macro_AUC": r["trial_macro_auc"],
            "Trial_F1_Low": tm["per_class"]["Low"]["f1"],
            "Trial_F1_Medium": tm["per_class"]["Medium"]["f1"],
            "Trial_F1_High": tm["per_class"]["High"]["f1"],
            "LOSO_Mean_Acc": r["cv_mean_accuracy"],
            "LOSO_Std_Acc": r["cv_std_accuracy"],
            "LOSO_Mean_Macro_F1": r["cv_mean_macro_f1"],
            "LOSO_Std_Macro_F1": r["cv_std_macro_f1"],
        })
        lvl_list = [("Window", pm), ("EMA_0.25", em)]
        if em10 and "per_class" in em10:
            lvl_list.append(("EMA_0.10", em10))
        lvl_list.append(("Trial", tm))
        for lvl_name, metrics_blk in lvl_list:
            for cname, d in metrics_blk["per_class"].items():
                pc_rows.append({
                    "Experiment_ID": r["experiment_id"],
                    "Model": r["model_name"],
                    "Level": lvl_name,
                    "Class": cname,
                    "Precision": d["precision"],
                    "Recall": d["recall"],
                    "F1": d["f1"],
                    "Support": d["support"],
                })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(tables_dir / "model_comparison.csv", index=False)
    pd.DataFrame(pc_rows).to_csv(tables_dir / "per_class_metrics.csv", index=False)
    print("=== Final 47-Fold LOSO-CV Comparison Table ===")
    disp_cols = ["Experiment_ID", "Win_Accuracy", "Win_Macro_F1", "EMA_Accuracy", "EMA_Macro_F1", "EMA010_Accuracy", "EMA010_Macro_F1", "Trial_Accuracy", "Trial_Macro_F1", "Trial_Macro_AUC"]
    dprint = comp_df[disp_cols].copy()
    for c in disp_cols[1:]:
        dprint[c] = (dprint[c] * 100 if "AUC" not in c else dprint[c]).round(4 if "AUC" in c else 2)
    print(dprint.to_string(index=False))

    # Paired statistical tests across N=47 subjects
    key_map = {
        "trial": "trial_subject_metrics",
        "window": "subject_metrics",
        "ema025": "causal_ema_025_subject_metrics",
        "ema010": "causal_ema_010_subject_metrics",
    }
    pairs = [
        ("EXP-ENS-10S", "EXP-GBDT-10S", "window"),
        ("EXP-ENS-10S", "EXP-PTST-10S", "window"),
        ("EXP-ENS-10S", "EXP-GBDT-10S", "ema025"),
        ("EXP-ENS-10S", "EXP-PTST-10S", "ema025"),
        ("EXP-ENS-10S", "EXP-GBDT-10S", "ema010"),
        ("EXP-ENS-10S", "EXP-PTST-10S", "ema010"),
        ("EXP-ENS-10S", "EXP-GBDT-10S", "trial"),
        ("EXP-PTST-10S", "EXP-GBDT-10S", "trial"),
        ("EXP-PTST-10S", "EXP-GBDT-10S", "window"),
        ("EXP-PTST-10S", "EXP-PTST-3S", "trial"),
        ("EXP-PTST-10S", "EXP-PTST-1S", "trial"),
        ("EXP-PTST-3S", "EXP-PTST-1S", "trial"),
        ("EXP-PTST-3S", "EXP-GBDT-3S", "trial"),
        ("EXP-PTST-1S", "EXP-GBDT-1S", "trial"),
    ]
    stat_out = []
    for a_id, b_id, unit in pairs:
        key = key_map[unit]
        if a_id not in rmap or b_id not in rmap or key not in rmap[a_id] or key not in rmap[b_id]:
            continue
        ma = {x["subject_id"]: x["macro_f1"] for x in rmap[a_id][key]}
        mb = {x["subject_id"]: x["macro_f1"] for x in rmap[b_id][key]}
        common = sorted(set(ma) & set(mb))
        st = paired_f1_test([ma[s] for s in common], [mb[s] for s in common], name_a=f"{a_id} ({unit})", name_b=f"{b_id} ({unit})")
        st["unit_of_comparison"] = f"Per-subject held-out {unit}-level Macro-F1 (N={len(common)} LOSO folds)"
        stat_out.append(st)
    with open(tables_dir / "paired_statistical_tests.json", "w", encoding="utf-8") as f:
        json.dump(stat_out, f, indent=2)
    print("\n=== Paired Statistical Tests (N=47 subjects) ===")
    for s in stat_out:
        print(f"  {s['comparison']:42s}: diff={s['mean_diff']:+.4f}, t={s['t_statistic']:+.3f}, p_t={s['p_value_ttest']:.4g}, p_w={s['p_value_wilcoxon']:.4g}, d_z={s['cohens_dz']:+.3f}")

    # Architecture ablation summary (from screening gkf10 logs)
    arch_rows = []
    for eid in ["SCR-PTST-10S-REVIN", "SCR-PTST-10S-Z-NOREVIN", "SCR-PTST-10S-FOCAL", "V3-CE-STATS", "V3-SQRT-STATS", "V3-SQRT-MEAN", "V3-SQRT-NONCI"]:
        p = logs_dir / f"loso_{eid}.json"
        if p.exists():
            r = json.load(open(p, "r", encoding="utf-8"))
            pm = r["pooled_metrics"]
            tm = r.get("trial_metrics", {})
            arch_rows.append({
                "Experiment_ID": eid,
                "Label": r["model_name"],
                "Win_Acc": pm["accuracy"],
                "Win_Macro_F1": pm["macro_f1"],
                "Trial_Acc": tm.get("accuracy", float("nan")),
                "Trial_Macro_F1": tm.get("macro_f1", float("nan")),
                "Trial_AUC": r.get("trial_macro_auc", float("nan")),
            })
    if arch_rows:
        pd.DataFrame(arch_rows).to_csv(tables_dir / "architecture_ablation.csv", index=False)

    # Generate publication figures (>= 300 DPI)
    plot_colet_eda_clean(figs_dir / "eda_colet_distributions.png")
    plot_pipeline_diagram(figs_dir / "fig1_feature_pipeline.png")
    if "EXP-PTST-10S" in rmap:
        mc = rmap["EXP-PTST-10S"]["model_config"]
        plot_patchtst_architecture(
            figs_dir / "fig2_patchtst_architecture.png",
            seq_len=mc["seq_len"], n_channels=mc["n_channels"],
            patch_len=mc["patch_len"], stride=mc["stride"],
            d_model=mc["d_model"], n_layers=mc["n_layers"], n_heads=mc["n_heads"],
            channel_independent=mc.get("channel_independent", True),
            use_revin=mc.get("use_revin", True),
            pooling=mc.get("pooling", "mean"),
        )
        hists = rmap["EXP-PTST-10S"].get("fold_histories") or []
        if hists:
            try:
                plot_training_curves(hists, figs_dir / "curves_EXP-PTST-10S.png")
            except Exception as e:
                print(f"Skipping training curves plot: {e}")
        cm_src = rmap.get("EXP-ENS-10S", rmap["EXP-PTST-10S"])
        cm_label = "Hybrid Ensemble: PatchTST(x3)+GBDT (10 s)" if "EXP-ENS-10S" in rmap else "PatchTST Joint-Ch (10 s)"
        panels_cm = [
            (cm_src["pooled_metrics"]["confusion_matrix"], "Single-Window (N = 7,380)"),
            (cm_src["causal_ema_metrics"]["confusion_matrix"], "Streaming EMA α=0.25 (N = 7,380)"),
            (cm_src["trial_metrics"]["confusion_matrix"], "Trial-Aggregated (N = 188)"),
        ]
        fig, axes_cm = plt.subplots(1, 3, figsize=(15.0, 4.7), gridspec_kw={"wspace": 0.22})
        for idx_ax, (ax, cm_raw, ttl) in enumerate(zip(axes_cm, [p[0] for p in panels_cm], [p[1] for p in panels_cm])):
            arr = np.asarray(cm_raw, dtype=np.float64)
            norm = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
            im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(3)); ax.set_yticks(range(3))
            ax.set_xticklabels(CLASS_NAMES, fontweight="bold"); ax.set_yticklabels(CLASS_NAMES, fontweight="bold")
            ax.set_xlabel("Predicted Cognitive Load", fontweight="bold")
            if idx_ax == 0:
                ax.set_ylabel("True Cognitive Load", fontweight="bold")
            ax.set_title(ttl, fontweight="bold", pad=10, fontsize=10.2)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{norm[i,j]*100:.1f}%\n(n={int(arr[i,j])})", ha="center", va="center",
                            color=("white" if norm[i, j] > 0.55 else "#0F172A"), fontsize=8.8, fontweight="bold")
        fig.colorbar(im, ax=list(axes_cm), fraction=0.020, pad=0.025, label="Row-Normalized Recall")
        fig.suptitle(f"Figure 3. Confusion Matrices — {cm_label}, 47-Fold LOSO-CV (COLET v3)", fontweight="bold", y=1.02)
        fig.savefig(figs_dir / "fig3_confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    plot_fig4_window_ablation(comp_df, figs_dir / "fig4_model_comparison.png")
    if "EXP-GBDT-10S" in rmap and "EXP-ENS-10S" in rmap:
        plot_per_subject_comparison(rmap["EXP-GBDT-10S"], rmap["EXP-ENS-10S"], figs_dir / "per_subject_macro_f1.png")
    elif "EXP-GBDT-10S" in rmap and "EXP-PTST-10S" in rmap:
        plot_per_subject_comparison(rmap["EXP-GBDT-10S"], rmap["EXP-PTST-10S"], figs_dir / "per_subject_macro_f1.png")
    print(f"Generated all tables & 300-DPI figures in {tables_dir} and {figs_dir}")


if __name__ == "__main__":
    main()
