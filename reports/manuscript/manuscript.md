# Real-Time Cognitive Load Estimation via Eye-Tracking and Joint-Channel PatchTST Transformers

*(Markdown companion to [manuscript.tex](manuscript.tex), [manuscript.pdf](manuscript.pdf), and [references.bib](references.bib) — Project Pack 8, MSc Advanced AI Conclusion Projects 2026)*  
**Authors (3-Student Team):** **Abdel Rahman Waleed El Mikaati** (`S1`, Team Lead, Research, Dashboard & Manuscript) · **Abdallah Salah** (`S2`, Data & Eye-Tracking Engineer) · **Abdallah Osama El Khateeb** (`S3`, AI & Machine Learning Engineer)

---

## Abstract
Adaptive educational platforms lack non-intrusive, real-time feedback on learner cognitive overload. We build and evaluate an end-to-end, real-time three-class cognitive-load estimator (`Low`, `Medium`, `High`) using eye-tracking signals, a genuine **Joint-Channel PatchTST Transformer**, and an untuned equal-weight **Hybrid PatchTST(3-seed) + GBDT Ensemble**. Following verification of three open Pupil Labs Core datasets—**COLET v3** (primary, 47 participants, 188 trials, CC-BY-4.0), **OpenNeuro `ds007169`** (secondary, 18 subjects, CC0), and **OpenNeuro `ds007262`** (order-unconfounded check, 18 subjects, CC0)—we enforce strict zero-leakage preprocessing (no Task-1 baseline referencing, no tracker confidence shortcuts, no raw gaze coordinates, no trial duration) and 47-fold Leave-One-Subject-Out Cross-Validation (LOSO-CV).

Controlled screening ablations show:
1. Unsupervised per-subject normalization of *all* oculomotor channels lifts 1 s GBDT accuracy from `60.2%` to `68.9%`.
2. Disabling RevIN improves PatchTST by `+5.16 pp` accuracy and `+6.35 pp` Macro-F1 by preserving tonic pupil dilation.
3. **Joint-channel** patching outperforms channel-independent patching by `+3.19 pp` trial accuracy and `+4.02 pp` trial Macro-F1 while running ~9× faster.

In final 47-fold LOSO-CV:
- **Single-model PatchTST** exceeds 70% trial accuracy and Macro-F1 across all window lengths (**`81.91% / 77.64%`** at 1 s; **`81.38% / 76.93%`** at 10 s) and reaches **`81.38% / 70.98%`** on continuous streaming windows (3-seed, causal EMA `α = 0.10`).
- **Deployed Default Hybrid Ensemble (`EXP-ENS-10S`: `0.5 * PatchTST(x3) + 0.5 * GBDT`, 10 s)** achieves:
  - **Isolated Single-Window (`N = 7,380`):** **`80.75%` Acc / `68.35%` Macro-F1** (`AUC = 0.9023`)
  - **Streaming Causal EMA (`α = 0.25`, pre-specified default):** **`82.30%` Acc / `70.28%` Macro-F1** (`AUC = 0.9115`)
  - **Streaming Causal EMA (`α = 0.10`, high-smoothing):** **`83.78%` Acc / `72.35%` Macro-F1** (`AUC = 0.9155`)
  - **Trial-Aggregated (`N = 188`):** **`81.91%` Acc / `77.31%` Macro-F1** (`AUC = 0.9165`)
  - Statistically outperforms GBDT across **all four levels** on both paired *t*-tests (`p <= 0.0071`) and Wilcoxon signed-rank tests (`p <= 0.0256`).
- **Single-Thread CPU Latency (`i5-1240P`, target < 50 ms):** `1.482 ms` PatchTST FP32 (`2.470 ms` P95), `2.411 ms` dynamic INT8 (`1.65×` smaller), `3.881 ms` PatchTST 3-Seed, `15.537 ms` Hybrid Ensemble model-only, **`17.696 ms` End-to-End Hybrid Ensemble** (`22.662 ms` P95), and `8.611 ms` live MediaPipe Face Mesh landmarks.

---

## Key Artifacts
- **Full IEEEtran LaTeX source:** [manuscript.tex](manuscript.tex) + [references.bib](references.bib)
- **Figures (300 DPI):** [fig1_feature_pipeline.png](../../results/figures/fig1_feature_pipeline.png) · [fig2_patchtst_architecture.png](../../results/figures/fig2_patchtst_architecture.png) · [fig3_confusion_matrix.png](../../results/figures/fig3_confusion_matrix.png) · [fig4_model_comparison.png](../../results/figures/fig4_model_comparison.png) · [latency_breakdown.png](../../results/figures/latency_breakdown.png) · [per_subject_macro_f1.png](../../results/figures/per_subject_macro_f1.png) · [eda_colet_distributions.png](../../results/figures/eda_colet_distributions.png)
- **Tables & Logs:** [evaluation_report.md](../evaluation_report.md) · [model_comparison.csv](../../results/tables/model_comparison.csv) · [improvement_ensemble.csv](../../results/tables/improvement_ensemble.csv) · [per_class_metrics.csv](../../results/tables/per_class_metrics.csv) · [paired_statistical_tests.json](../../results/tables/paired_statistical_tests.json) · [latency_benchmark.json](../../results/tables/latency_benchmark.json)
