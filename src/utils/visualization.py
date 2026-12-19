"""Publication-quality (>=300 DPI) matplotlib figures for manuscript and dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

CLASS_COLORS = ["#10B981", "#F59E0B", "#EF4444"]  # Low=Green, Medium=Amber, High=Red


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "grid.alpha": 0.35,
        }
    )


def plot_pipeline_diagram(out_path: str | Path) -> Path:
    """Figure 1: Eye-tracking feature extraction & real-time inference pipeline."""
    _style()
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.2, 1.0, 1.55, 1.2, "#1E293B", "Raw Eye Stream\n(Pupil Core / Webcam)\n~240 Hz IR or 30 fps"),
        (2.0, 1.0, 1.55, 1.2, "#0F766E", "Validation &\nBlink Cleaning\nMAD + Linear Interp"),
        (3.8, 1.0, 1.65, 1.2, "#0369A1", "Unsupervised Norm &\nFeature Extraction\nPupil/Saccade/Fix"),
        (5.7, 1.0, 1.55, 1.2, "#4338CA", "Sliding Window\n(1s / 3s / 10s)\nFold-Only Scaling"),
        (7.5, 1.0, 1.55, 1.2, "#7C3AED", "PatchTST / GBDT\nFP32 or INT8\n3-Class Logits"),
        (9.3, 1.0, 1.5, 1.2, "#BE123C", "EMA + Hysteresis\nAdaptive Dashboard\nLow / Med / High"),
    ]
    for x, y, w, h, color, txt in boxes:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=color, edgecolor="none", alpha=0.95
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    for x1, x2 in [(1.81, 1.94), (3.61, 3.74), (5.51, 5.64), (7.31, 7.44), (9.11, 9.24)]:
        ax.annotate("", xy=(x2, 1.6), xytext=(x1, 1.6), arrowprops=dict(arrowstyle="->", color="#334155", lw=2))

    # Branch note under Feature Extraction for dual output
    ax.text(5.5, 0.45, "Dual zero-leakage representation: 44-feature tabular vector (GBDT)  |  9-channel multivariate tensor (PatchTST)",
            ha="center", va="center", fontsize=8.4, color="#334155",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#E2E8F0", edgecolor="#94A3B8"))
    ax.set_title("Figure 1. End-to-End Eye-Tracking Feature Extraction and Cognitive-Load Inference Pipeline", y=0.94, fontsize=11.5)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_patchtst_architecture(
    out_path: str | Path,
    seq_len: int = 150,
    n_channels: int = 9,
    patch_len: int = 16,
    stride: int = 8,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
    channel_independent: bool = True,
    use_revin: bool = True,
    pooling: str = "mean",
) -> Path:
    """Figure 2: PatchTST classification architecture (CI or Joint-Channel)."""
    _style()
    n_patches = int(np.ceil((max(seq_len - patch_len, 0)) / stride)) + 1
    fig, ax = plt.subplots(figsize=(11.2, 3.7))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.5)
    ax.axis("off")

    norm_txt = "RevIN\nPer-Channel\nInstance Norm" if use_revin else "No RevIN\nPreserves Tonic\nPupil Level"
    norm_col = "#0284C7" if use_revin else "#64748B"
    if channel_independent:
        patch_txt = f"CI Patching\nP={patch_len}, S={stride}\n{n_patches} Patches/Ch"
        emb_txt = f"Linear Proj\n+ Pos & Ch Emb\nD={d_model}"
        foot_txt = f"Channel-Independent (CI) Backbone: shared Transformer weights process each of the {n_channels} signals separately"
        title_txt = "Figure 2. Channel-Independent PatchTST Architecture for 3-Class Cognitive Load Classification"
    else:
        patch_txt = f"Joint Patching\nP={patch_len}, S={stride}\n{n_patches}x({patch_len*n_channels}-d)"
        emb_txt = f"Linear Proj\n+ Pos Emb\nD={d_model}"
        foot_txt = f"Joint-Channel PatchTST: concatenates all {n_channels} synchronized eye channels per temporal patch to capture cross-channel coupling"
        title_txt = "Figure 2. Joint-Channel PatchTST Architecture for 3-Class Cognitive Load Classification"

    pool_map = {
        "mean": "Mean Pool",
        "stats": "Mean+Max+Std Pool",
        "cls": "CLS Token Pool",
        "flatten": "Flatten All Patches",
    }
    pool_lbl = pool_map.get(pooling, f"{pooling} Pool")
    head_txt = f"{pool_lbl}\nLN + Dropout\nLinear -> 3 Classes" if not channel_independent else f"{pool_lbl} + Concat\nLN + Dropout\nLinear -> 3 Classes"

    blocks = [
        (0.2, 0.95, 1.4, 1.35, "#334155", f"Input Tensor\n(B, L={seq_len}, C={n_channels})\n{n_channels} Eye Channels"),
        (1.85, 0.95, 1.35, 1.35, norm_col, norm_txt),
        (3.45, 0.95, 1.55, 1.35, "#0D9488", patch_txt),
        (5.25, 0.95, 1.45, 1.35, "#4F46E5", emb_txt),
        (6.95, 0.95, 1.75, 1.35, "#7C3AED", f"{n_layers}x Pre-LN Encoder\nMHSA ({n_heads} heads)\nGELU FFN"),
        (8.95, 0.95, 1.95, 1.35, "#DC2626", head_txt),
    ]
    for x, y, w, h, c, txt in blocks:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=c, edgecolor="none"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
    for x1, x2 in [(1.66, 1.79), (3.26, 3.39), (5.06, 5.19), (6.76, 6.89), (8.76, 8.89)]:
        ax.annotate("", xy=(x2, 1.62), xytext=(x1, 1.62), arrowprops=dict(arrowstyle="->", color="#1E293B", lw=2))

    # Colored output class pills
    for idx, (lbl, col) in enumerate(zip(["Low", "Medium", "High"], CLASS_COLORS)):
        ax.add_patch(mpatches.FancyBboxPatch((8.95 + idx * 0.66, 0.25), 0.59, 0.38, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=col, edgecolor="none"))
        ax.text(9.245 + idx * 0.66, 0.44, lbl, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")

    ax.text(4.35, 0.44, foot_txt.replace("to capture", "\nto capture").replace("processes each", "\nprocesses each"),
            ha="center", va="center", fontsize=7.8, color="#334155",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#EEF2FF", edgecolor="#A5B4FC"))
    ax.set_title(title_txt, y=0.94)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    cm: np.ndarray | List[List[int]],
    class_names: List[str],
    title: str,
    out_path: str | Path,
) -> Path:
    """Figure 3: Normalized + count confusion matrix."""
    _style()
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = arr.sum(axis=1, keepdims=True)
    norm = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall", fontsize=9)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontweight="bold")
    ax.set_yticklabels(class_names, fontweight="bold")
    ax.set_xlabel("Predicted Cognitive Load", fontweight="bold")
    ax.set_ylabel("True Cognitive Load", fontweight="bold")
    ax.set_title(title, pad=12)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = norm[i, j]
            cnt = int(arr[i, j])
            txt_color = "white" if val > 0.55 else "#0F172A"
            ax.text(j, i, f"{val*100:.1f}%\n(n={cnt})", ha="center", va="center", color=txt_color, fontsize=9.5, fontweight="bold")

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Figure 4: Model & temporal-window ablation comparison with 70% acceptance threshold."""
    _style()
    models = df["Model"].tolist()
    x = np.arange(len(models))
    w = 0.25

    fig, ax = plt.subplots(figsize=(max(7.2, len(models) * 1.65), 4.6))
    b1 = ax.bar(x - w, df["Pooled_Accuracy"] * 100, w, label="Accuracy (%)", color="#2563EB")
    b2 = ax.bar(x, df["Pooled_Macro_F1"] * 100, w, label="Macro-F1 (%)", color="#7C3AED")
    b3 = ax.bar(x + w, df["Balanced_Acc"] * 100, w, label="Balanced Acc (%)", color="#0D9488")

    ax.axhline(70.0, color="#DC2626", linestyle="--", linewidth=1.6, label="70% Acceptance Threshold")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=14, ha="right", fontsize=8.8)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, min(105, max(82, float(df[["Pooled_Accuracy", "Pooled_Macro_F1"]].to_numpy().max() * 100) + 14)))
    ax.set_title("Figure 4. LOSO-CV Model Comparison and Temporal-Window Ablation")
    ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_per_subject_scores(results_dict: Dict[str, Dict], out_path: str | Path) -> Path:
    """Per-subject held-out Macro-F1 bar comparison across LOSO-CV folds."""
    _style()
    keys = list(results_dict.keys())
    subs = [r["subject_id"] for r in results_dict[keys[0]]["fold_results"]]
    x = np.arange(len(subs))
    w = 0.8 / max(len(keys), 1)
    palette = ["#64748B", "#7C3AED", "#0D9488", "#2563EB"]

    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    for i, k in enumerate(keys):
        fmap = {r["subject_id"]: r["macro_f1"] * 100 for r in results_dict[k]["fold_results"]}
        vals = [fmap.get(s, 0.0) for s in subs]
        ax.bar(x + (i - (len(keys) - 1) / 2) * w, vals, w, label=k, color=palette[i % len(palette)])
    ax.axhline(70.0, color="#DC2626", linestyle="--", lw=1.4, label="70% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(subs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-Subject Held-Out LOSO-CV Macro-F1 Across All Participants")
    ax.grid(axis="y")
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_feature_distributions(features_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Visualize key eye-tracking feature distributions across Low / Medium / High classes."""
    _style()
    cols = [
        ("pupil_dilation_z", "Pupil Dilation (z-score)"),
        ("pupil_std", "Pupil Std (au)"),
        ("fix_dur_mean_s", "Mean Fixation Duration (s)"),
        ("saccade_freq_hz", "Saccade Frequency (Hz)"),
        ("gaze_dispersion_deg", "Gaze Dispersion (deg)"),
        ("blink_rate_bpm", "Blink Rate (blinks/min)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    labels = ["Low", "Medium", "High"]
    for ax, (col, title) in zip(axes.flat, cols):
        if col not in features_df.columns:
            ax.set_visible(False)
            continue
        data = [features_df.loc[features_df["label"] == i, col].dropna().to_numpy() for i in range(3)]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y")
    fig.suptitle("Eye-Tracking Feature Distributions Across Cognitive Load States (Real Data)", fontweight="bold", y=1.01)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_latency_breakdown(latency_rows: List[Dict], out_path: str | Path) -> Path:
    """CPU latency comparison chart against 50 ms real-time target."""
    _style()
    labels = [r["label"] for r in latency_rows]
    means = [r["mean_ms"] for r in latency_rows]
    p95s = [r["p95_ms"] for r in latency_rows]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(max(9.5, len(labels) * 1.06), 4.6))
    ax.bar(x - w / 2, means, w, label="Mean (ms)", color="#2563EB")
    ax.bar(x + w / 2, p95s, w, label="P95 (ms)", color="#F59E0B")
    ax.axhline(50.0, color="#DC2626", linestyle="--", lw=1.6, label="50 ms/frame Target")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.8, fontweight="bold")
    ax.set_ylabel("Latency (ms)")
    ax.set_ylim(0, 56)
    ax.set_title("CPU Single-Window Inference Latency Breakdown (Mean vs P95)")
    ax.grid(axis="y")
    ax.legend(frameon=True, facecolor="white")
    for i, (m, p) in enumerate(zip(means, p95s)):
        ax.text(i - w / 2, m + 0.5, f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
        ax.text(i + w / 2, p + 0.5, f"{p:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves(histories: List[Dict[str, List[float]]], out_path: str | Path) -> Path:
    """Mean ± std training/validation loss and val Macro-F1 across LOSO folds."""
    _style()
    min_ep = min(len(h["train_loss"]) for h in histories if h["train_loss"])
    tr_loss = np.array([h["train_loss"][:min_ep] for h in histories])
    va_loss = np.array([h["val_loss"][:min_ep] for h in histories])
    va_f1 = np.array([h["val_macro_f1"][:min_ep] for h in histories])
    eps = np.arange(1, min_ep + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    ax1.plot(eps, tr_loss.mean(0), label="Train Loss", color="#2563EB", lw=2)
    ax1.fill_between(eps, tr_loss.mean(0) - tr_loss.std(0), tr_loss.mean(0) + tr_loss.std(0), color="#2563EB", alpha=0.15)
    ax1.plot(eps, va_loss.mean(0), label="Val Loss", color="#EF4444", lw=2)
    ax1.fill_between(eps, va_loss.mean(0) - va_loss.std(0), va_loss.mean(0) + va_loss.std(0), color="#EF4444", alpha=0.15)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curves (LOSO Mean ± SD)")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(eps, va_f1.mean(0) * 100, label="Val Macro-F1 (%)", color="#7C3AED", lw=2)
    ax2.fill_between(eps, (va_f1.mean(0) - va_f1.std(0)) * 100, (va_f1.mean(0) + va_f1.std(0)) * 100, color="#7C3AED", alpha=0.18)
    ax2.axhline(70.0, color="#DC2626", linestyle="--", lw=1.4, label="70% Target")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro-F1 (%)")
    ax2.set_title("Inner Validation Macro-F1 (LOSO Mean ± SD)")
    ax2.grid(True)
    ax2.legend()

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out
