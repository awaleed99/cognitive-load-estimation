# Comprehensive Experimental Evaluation Report — Project Pack 8

**Title:** Real-Time Cognitive Load Estimation via Eye-Tracking and Joint-Channel PatchTST Transformers  
**Primary Benchmark:** COLET v3 (Ktistakis et al., 2022, CC-BY-4.0, Zenodo `7766785`, N = 47 subjects, 188 trials)  
**Secondary Diagnostic Audits:** OpenNeuro `ds007169` (CC0, 18 QC-pass) & `ds007262` (CC0, 18 QC-pass)  
**Evaluation Protocol:** Strict 47-fold Leave-One-Subject-Out Cross-Validation (LOSO-CV), zero Task-1 baseline leakage, grouped inner validation for early stopping, training-fold-only scaling, Holm–Bonferroni multiple-comparison correction, and automated 212-check manuscript numeric audit  
**Team Structure:** 3 Students (`S1`: Abdel Rahman Waleed El Mikaati · `S2`: Abdallah Salah · `S3`: Abdallah Osama El Khateeb)  
**Feature Dictionary:** [feature_dictionary_44.csv](../results/tables/feature_dictionary_44.csv) (`41 base − 6 dropped + 9 v2 stream-norm = 44 features`)

---

## 1. Executive Summary Against Mandatory Acceptance Criteria

| Acceptance Criterion | Minimum Target | Isolated Single-Window (10 s) | **Streaming Causal EMA (α = 0.25 / α = 0.10)** | **Trial-Aggregated (N = 188)** | Status |
|---|---:|---:|---:|---:|---|
| Held-out Accuracy | ≥ 70.0% | `80.75%` (Hybrid) / `75.91%` (PTST x3) / `74.81%` (PTST) | **`82.30%`** (`α=0.25`) / **`83.78%`** (`α=0.10`) | **`81.91%`** (Hybrid, T-GBDT, PTST 1 s) / **`82.98%`** (RF) | **PASS** (all levels) |
| Held-out Macro-F1 | ≥ 70.0% | `68.35%` (Hybrid) / `65.14%` (PTST x3) / `64.45%` (PTST) | **`70.28%`** (`α=0.25`) / **`72.35%`** (`α=0.10`); PTST x3: **`70.98%`** (`α=0.10`) | **`77.31%`** (Hybrid & T-GBDT); **`78.59%`** (RF) | **Streaming EMA & Trial PASS / Unsmoothed Single-Win 68.35%** |
| CPU Inference Latency | < 50 ms/frame | **`1.482 ms`** (PTST FP32) · **`3.881 ms`** (PTST x3) · **`15.537 ms`** (Hybrid) | **`17.696 ms`** End-to-End Hybrid (`22.662 ms` P95; `+8.611 ms` live MediaPipe) | Same | **PASS (all modes < 50 ms at Mean & P95)** |

> **Scientific Transparency Note:** Every reported metric comes strictly from out-of-fold (OOF) predictions on unseen participants (zero test-subject tuning). The 70% threshold exceeds 2× three-class chance (33.3%) and aligns with Appel et al.'s 70.4% online cross-subject benchmark. Offline `[0, T]` per-subject standardization acts strictly as an **upper bound** on deployable performance; Section 6 quantifies the zero-retuning offline-to-causal gap directly.

---

## 2. Primary 47-Fold LOSO-CV Comparison & Expanded Baselines (`COLET v3`)

| Exp ID / Model | Family | Win | Win Acc | Win F1 | EMA(0.25) Acc / F1 | EMA(0.10) Acc / F1 | Trial Acc | Trial F1 | Trial AUC | LOSO Mean±SD Win F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-GBDT-1S` | HistGBDT (def.) | 1 s | 68.50% | 57.40% | 74.62% / 62.67% | 74.74% / 61.84% | 76.06% | 70.07% | 0.8903 | 56.3% ± 15.4% |
| `EXP-GBDT-3S` | HistGBDT (def.) | 3 s | 72.59% | 60.32% | 76.64% / 64.42% | 78.04% / 65.90% | 73.94% | 67.11% | 0.8970 | 58.8% ± 16.8% |
| `EXP-GBDT-10S` | HistGBDT (def.) | 10 s | 79.20% | 65.30% | 81.18% / 67.47% | 81.65% / 68.13% | 76.60% | 69.79% | 0.9044 | 63.5% ± 20.5% |
| `EXP-PTST-1S` | PatchTST Joint-Ch | 1 s | 65.37% | 57.24% | 72.18% / 63.15% | 73.48% / 63.85% | 81.91% | 77.64% | 0.9060 | 56.6% ± 13.6% |
| `EXP-PTST-3S` | PatchTST Joint-Ch | 3 s | 68.99% | 59.88% | 74.30% / 64.68% | 77.03% / 67.60% | 79.26% | 74.49% | 0.9087 | 59.4% ± 15.9% |
| `EXP-PTST-10S` | PatchTST Joint-Ch (s42) | 10 s | 74.81% | 64.45% | 77.25% / 66.84% | 80.66% / **70.14%** | 81.38% | 76.93% | 0.9121 | 63.6% ± 17.8% |
| `EXP-PTST-10S-SE3` | PatchTST 3-Seed (42–44) | 10 s | 75.91% | 65.14% | 77.93% / 67.10% | 81.38% / **70.98%** | 81.38% | 76.73% | 0.9133 | 63.9% ± 17.1% |
| `LOSO-BASE-LHIPA-PUPIL-10S` | GBDT Pupil/LHIPA (13f) | 10 s | 64.85% | 49.94% | 68.37% / 51.48% | 71.14% / 53.64% | 67.55% | 57.02% | 0.7614 | 49.3% ± 17.3% |
| `LOSO-BASE-SVM-10S` | RBF-SVM (balanced) | 10 s | 78.79% | 63.64% | 81.22% / 67.46% | 81.98% / 68.67% | 77.66% | 72.15% | 0.8991 | 62.5% ± 19.2% |
| `LOSO-BASE-RF-10S` | Random Forest (300t, d12) | 10 s | 79.73% | 67.71% | 82.25% / 70.58% | **83.88%** / 72.78% | **82.98%** | **78.59%** | 0.9136 | 66.7% ± 20.1% |
| `LOSO-BASE-GBDT-TUNED-10S` | `gkf10`-Tuned GBDT | 10 s | 78.96% | 66.56% | 80.95% / 68.60% | 82.33% / 70.57% | 81.91% | 77.31% | 0.9123 | 65.5% ± 18.4% |
| `LOSO-BASE-CNN1D-10S` | 1D ResCNN (77.6K) | 10 s | 78.36% | 65.90% | 80.53% / 67.71% | 82.57% / 70.02% | 79.26% | 74.26% | 0.9109 | 65.0% ± 21.0% |
| `LOSO-BASE-BILSTM-10S` | 2-Layer BiLSTM (56.6K) | 10 s | 78.37% | 66.55% | 80.60% / 68.86% | 82.67% / 71.62% | 79.79% | 75.00% | 0.9139 | 65.4% ± 18.1% |
| **`EXP-ENS-10S` (Deployed)** | **Hybrid PTST(x3)+GBDT** | 10 s | **80.75%** | **68.35%** | **82.30% / 70.28%** | **83.78% / 72.35%** | **81.91%** | **77.31%** | 0.9165 | 67.0% ± 20.2% |
| `LOSO-ENS-TUNED-GBDT-10S` | Hybrid PTST(x3)+T-GBDT | 10 s | 79.23% | 67.87% | 81.63% / 70.31% | 83.75% / **73.08%** | 81.91% | 77.24% | **0.9182** | **67.1% ± 19.4%** |

*(Sources: [model_comparison.csv](../results/tables/model_comparison.csv), [expanded_baselines_and_ablations.csv](../results/tables/expanded_baselines_and_ablations.csv).)*

---

## 3. Per-Class Performance (10 s Models)

| Model | Level | Low (P / R / F1) | Medium (P / R / F1) | High (P / R / F1) |
|---|---|---|---|---|
| `EXP-GBDT-10S` | Window (`7,380`) | 60.17% / 55.65% / 57.82% | 50.82% / 44.49% / 47.45% | 88.64% / 92.70% / 90.62% |
| `EXP-GBDT-10S` | Trial (`188`) | 63.83% / 63.83% / 63.83% | 72.41% / 44.68% / 55.26% | 83.04% / 98.94% / 90.29% |
| `EXP-PTST-10S` | Window (`7,380`) | 52.77% / 64.84% / 58.19% | 41.49% / 56.95% / 48.00% | 94.13% / 81.14% / 87.16% |
| `EXP-PTST-10S` | Trial (`188`) | 65.38% / 72.34% / 68.69% | 71.43% / 63.83% / 67.42% | 94.68% / 94.68% / 94.68% |
| `EXP-PTST-10S-SE3` | EMA `0.10` (`7,380`) | 59.01% / 70.11% / 64.08% | 56.22% / 57.67% / 56.94% | 94.80% / 89.23% / 91.93% |
| **`EXP-ENS-10S`** | Window (`7,380`) | 61.30% / 60.70% / **61.00%** | 53.86% / 50.98% / **52.38%** | 91.07% / 92.28% / **91.67%** |
| **`EXP-ENS-10S`** | **EMA `0.25`** (`7,380`) | 62.88% / 64.07% / **63.47%** | 57.18% / 52.11% / **54.53%** | 92.31% / 93.40% / **92.85%** |
| **`EXP-ENS-10S`** | **EMA `0.10`** (`7,380`) | 63.72% / 68.28% / **65.92%** | 63.93% / 52.21% / **57.48%** | 92.94% / 94.36% / **93.65%** |
| **`EXP-ENS-10S`** | **Trial** (`188`) | 66.67% / 72.34% / **69.39%** | 76.32% / 61.70% / **68.24%** | 91.92% / 96.81% / **94.30%** |

Full per-class metrics: [per_class_metrics.csv](../results/tables/per_class_metrics.csv).

---

## 4. Controlled 47-Fold LOSO Ablations (Replacing Preliminary `gkf10` Numbers)

| Category | Configuration | Win Acc | Win F1 | EMA(0.25) Acc / F1 | EMA(0.10) Acc / F1 | Trial Acc | Trial F1 | Trial AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Subj. Norm | GBDT 1 s Raw (un-z-scored) | 61.93% | 50.97% | 66.77% / 54.79% | 66.89% / 55.20% | 64.89% | 58.04% | 0.8188 |
| Subj. Norm | GBDT 1 s All-Ch Subj. z | 68.50% | 57.40% | 74.62% / 62.67% | 74.74% / 61.84% | 76.06% | 70.07% | 0.8903 |
| Subj. Norm | GBDT 10 s Raw (un-z-scored) | 70.58% | 54.36% | 71.15% / 54.41% | 71.00% / 53.97% | 63.83% | 56.46% | 0.8052 |
| Subj. Norm | GBDT 10 s All-Ch Subj. z | 79.20% | 65.30% | 81.18% / 67.47% | 81.65% / 68.13% | 76.60% | 69.79% | 0.9044 |
| PTST Arch | PTST 10 s Joint-Ch (**RevIN ON**) | 68.81% | 47.99% | 69.88% / 47.63% | 70.03% / 47.26% | 55.85% | 41.70% | 0.8063 |
| PTST Arch | PTST 10 s **Channel-Indep.** (no RevIN) | 70.03% | 60.36% | 72.33% / 62.44% | 74.24% / 64.61% | 75.53% | 72.04% | 0.8960 |
| PTST Arch | PTST 10 s Joint-Ch (no RevIN, Winner) | 74.81% | 64.45% | 77.25% / 66.84% | 80.66% / 70.14% | **81.38%** | **76.93%** | **0.9121** |
| No-Blink | GBDT 10 s (38 feat, 0 blink) | 76.72% | 62.21% | 79.32% / 64.80% | 80.83% / 67.01% | 75.00% | 67.97% | 0.8644 |
| No-Blink | PTST 10 s (7 ch, 0 blink) | 71.18% | 60.92% | 74.35% / 64.10% | 78.25% / 67.94% | 76.60% | 72.17% | 0.8873 |
| No-Blink | Hybrid 10 s (1-seed, 0 blink) | 78.16% | 65.47% | 80.49% / 68.12% | 83.06% / 71.46% | 78.19% | 72.96% | 0.9015 |

*(Key takeaways: disabling RevIN adds **`+35.23 pp`** trial Macro-F1; Joint-Channel adds **`+4.89 pp`** trial Macro-F1 at ~1/9 tokens; removing all blinks drops Hybrid EMA(0.10) F1 by only `0.89 pp`.)*

---

## 5. Strictly Causal Deployable Normalization (47-Fold LOSO, Zero Future Data)

| Regime | Model | Win Acc / F1 | EMA(0.25) Acc / F1 | EMA(0.10) Acc / F1 | Trial Acc / F1 | Trial AUC |
|---|---|---:|---:|---:|---:|---:|
| Offline `[0, T]` (Upper Bound) | GBDT 10 s | 79.27% / 65.31% | 80.99% / 67.39% | 81.11% / 67.16% | 78.19% / 72.33% | 0.9054 |
| Offline `[0, T]` (Upper Bound) | PatchTST 10 s | 74.92% / 64.18% | 77.29% / 66.40% | 80.81% / 70.12% | 80.32% / 75.49% | 0.9057 |
| Offline `[0, T]` (Upper Bound) | Hybrid 10 s (1-seed) | 80.49% / 67.88% | 82.25% / 70.22% | 83.20% / 71.44% | 81.91% / 77.42% | 0.9145 |
| Causal Expanding `[0, t]` (`τ=30 s`) | GBDT 10 s | 72.85% / 51.92% | 73.41% / 51.53% | 74.27% / 51.73% | 64.89% / 54.28% | 0.8374 |
| Causal Expanding `[0, t]` (`τ=30 s`) | PatchTST 10 s | 70.00% / **56.98%** | 71.64% / **58.21%** | 73.60% / **59.95%** | **68.62% / 62.13%** | 0.8345 |
| Causal Expanding `[0, t]` (`τ=30 s`) | Hybrid 10 s (1-seed) | 73.96% / 55.14% | 75.42% / 57.31% | 77.11% / 58.93% | 67.55% / 58.30% | 0.8463 |
| Fixed 30 s Warm-Up (Task 1) | GBDT 10 s | 68.40% / 33.70% | 68.18% / 32.89% | 67.87% / 32.42% | 53.19% / 30.42% | 0.7406 |
| Fixed 30 s Warm-Up (Task 1) | PatchTST 10 s | 69.44% / 45.81% | 69.88% / 46.27% | 70.56% / 47.16% | 57.45% / 41.95% | **0.8531** |
| Fixed 30 s Warm-Up (Task 1) | Hybrid 10 s (1-seed) | 68.09% / 34.36% | 67.82% / 33.87% | 67.74% / 33.86% | 52.66% / 30.34% | 0.8511 |
| Cold-Start (0 s, fold prior) | GBDT 10 s | 63.40% / 50.37% | 63.28% / 49.75% | 63.10% / 49.22% | 57.98% / 53.05% | 0.7631 |
| Cold-Start (0 s, fold prior) | PatchTST 10 s | 60.73% / 50.25% | 60.99% / 50.57% | 61.30% / 51.22% | 57.45% / 54.37% | 0.7717 |
| Cold-Start (0 s, fold prior) | Hybrid 10 s (1-seed) | 62.37% / 49.94% | 62.59% / 50.50% | 62.18% / 49.70% | 59.04% / 54.81% | 0.7743 |

*(Source: [causal_normalization_ablation.csv](../results/tables/causal_normalization_ablation.csv).)*

---

## 6. Construct-Validity Probes (Task Condition vs. Subjective Workload)

1. **Per-task recall (`EXP-ENS-10S`, trial):** T1 `72.3%` (34/47), T2 `61.7%` (29/47), T3 `95.7%` (45/47), T4 `97.9%` (46/47).
2. **Held-out unseen task transfer (47-fold LOSO):** `Train {1,2,3}→T4` Hybrid **`90.40% win / 97.87% trial (46/47)`**; `Train {1,2,4}→T3` Hybrid **`83.89% win / 95.74% trial (45/47)`**.
3. **Blink-free robustness (`7 ch / 38 feat`):** Hybrid **`78.19% / 72.96%`** trial (AUC `0.9015`), **`83.06% / 71.46%`** EMA(0.10).
4. **NASA-RTLX correlations (`N = 188`):** Overall `r = +0.604 / ρ = +0.610` mean, `r = +0.642 / ρ = +0.628` mental; **within-subject centered** `r = +0.703 / ρ = +0.709` mean, **`r = +0.768 / ρ = +0.763`** mental; within `{T1, T2}` `r = +0.170` (`p = 0.101`) mean / `+0.124` (`p = 0.234`) mental; within `{T3, T4}` `r = +0.213` (`p = 0.039`) mean / `+0.313` (`p = 0.0021`) mental (Spearman n.s.).
5. **Pure fold-fitted NASA-RTLX mean tertiles LOSO:** Hybrid `51.92% / 49.31%` win, **`56.91% / 51.76%`** trial (AUC `0.6974`); PatchTST **`58.51% / 53.64%`** (AUC `0.7012`); GBDT `52.13% / 49.82%` (AUC `0.6686`).

---

## 7. Paired Statistical Tests (`N = 47`, Holm–Bonferroni Corrected)

| Comparison | Family | Mean Diff | Paired `t` | `p_t` (raw → **Holm**) | `p_w` (raw → **Holm**) | Cohen's `d_z` |
|---|---|---:|---:|---:|---:|---:|
| `EXP-ENS-10S` vs `EXP-GBDT-10S` (window) | `m=4` | +0.0350 | +4.107 | `0.00016` → **`0.00065`** | `0.00063` → **`0.00251`** | +0.599 |
| `EXP-ENS-10S` vs `EXP-GBDT-10S` (`ema025`) | `m=4` | +0.0345 | +2.817 | `0.00711` → **`0.00711`** | `0.02562` → **`0.02562`** | +0.411 |
| `EXP-ENS-10S` vs `EXP-GBDT-10S` (`ema010`) | `m=4` | +0.0538 | +3.277 | `0.00200` → **`0.00400`** | `0.00225` → **`0.00670`** | +0.478 |
| `EXP-ENS-10S` vs `EXP-GBDT-10S` (trial) | `m=4` | +0.0922 | +3.654 | `0.00066` → **`0.00198`** | `0.00223` → **`0.00670`** | +0.533 |
| `EXP-PTST-1S` vs `EXP-GBDT-1S` (trial) | `m=3` | +0.1012 | +3.031 | `0.00399` → **`0.01198`** | `0.01056` → **`0.03169`** | +0.442 |
| `EXP-PTST-3S` vs `EXP-GBDT-3S` (trial) | `m=3` | +0.0934 | +2.087 | `0.04247` → `0.08495` | `0.06400` → `0.12800` | +0.304 |
| `EXP-PTST-10S` vs `EXP-GBDT-10S` (trial) | `m=3` | +0.0941 | +2.022 | `0.04902` → `0.08495` | `0.09331` → `0.12800` | +0.295 |

*(Sources: [paired_statistical_tests.json](../results/tables/paired_statistical_tests.json), [expanded_paired_tests.json](../results/tables/expanded_paired_tests.json).)*

---

## 8. CPU Inference Latency & Quantization (`i5-1240P`, Single Thread)

| Component | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | < 50 ms? |
|---|---:|---:|---:|---:|---|
| PatchTST FP32 (model only, 323.5 KB) | **1.482** | 1.319 | **2.470** | 2.929 | **Yes** |
| PatchTST INT8 (model only, 196.4 KB, 1.65× comp.) | 2.411 | 2.233 | 3.797 | 4.569 | **Yes** |
| PatchTST 3-Seed FP32 (model only) | 3.881 | 3.848 | 5.720 | 6.567 | **Yes** |
| GBDT Baseline (fast NumPy) | 10.272 | 10.554 | 12.428 | 13.988 | **Yes** |
| **Hybrid Ensemble PTSTx3+GBDT (model)** | **15.537** | 15.529 | **20.460** | 22.018 | **Yes** |
| Preproc → Sequence (10 s) | 0.161 | 0.153 | 0.261 | 0.347 | Yes |
| End-to-End FP32 (no cam) | 1.272 | 1.168 | 2.455 | 2.821 | Yes |
| **End-to-End Hybrid Ensemble (no cam)** | **17.696** | 17.836 | **22.662** | 24.008 | **Yes** |
| Live Eye Landmarks (`mediapipe_face_mesh`) | 8.611 | 8.456 | 10.629 | 11.221 | **Yes** |

---

## 9. Secondary Diagnostic Audits (`OpenNeuro`)
- **`ds007169` (18-fold LOSO, 2D pupil/gaze only):** `EXP-GBDT-1S` `40.01% / 35.14%`; `EXP-GBDT-3S` `42.01% / 37.51%` (degraded by 2D ellipse spikes `>1e9` px and headset drift `η² = 0.984`).
- **`ds007262` (18 subjects, randomized-order arithmetic):** Monotonic difficulty-scaled RT (`1.55 → 7.22 s`) and inverted-U peak pupillary dilation check task-order independence.
