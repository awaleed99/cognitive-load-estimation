# Comprehensive Experimental Evaluation Report — Project Pack 8

**Title:** Real-Time Cognitive Load Estimation via Eye-Tracking and Transformers  
**Primary Benchmark:** COLET v3 (Ktistakis et al., 2022, CC-BY-4.0, Zenodo `7766785`, N = 47 subjects, 188 trials)  
**Evaluation Protocol:** Strict 47-fold Leave-One-Subject-Out Cross-Validation (LOSO-CV), zero Task-1 baseline leakage, grouped inner validation for early stopping, training-fold-only scaling, and fixed untuned ensemble weights  
**Team Structure:** 3 Students (`S1`: Abdel Rahman Waleed El Mikaati · `S2`: Abdallah Salah · `S3`: Abdallah Osama El Khateeb) — overriding the catalog's default 4-student assumption

---

## 1. Executive Summary Against Mandatory Acceptance Criteria

| Acceptance Criterion | Minimum Target | Isolated Single-Window (10 s) | **Streaming Causal EMA (α = 0.25 / α = 0.10)** | **Trial-Aggregated (N = 188)** | Status |
|---|---:|---:|---:|---:|---|
| Held-out Accuracy | ≥ 70.0% | `80.75%` (Hybrid) / `75.91%` (PTST x3) / `74.81%` (PTST) | **`82.30%`** (`α=0.25`) / **`83.78%`** (`α=0.10`) | **`81.91%`** (Hybrid & PTST 1 s) | **PASS** (all levels) |
| Held-out Macro-F1 | ≥ 70.0% | `68.35%` (Hybrid) / `65.14%` (PTST x3) / `64.45%` (PTST) | **`70.28%`** (`α=0.25`) / **`72.35%`** (`α=0.10`); Pure PTST x3: **`70.98%`** (`α=0.10`) | **`77.31%`** (Hybrid); **`77.64%`** (PTST 1 s) | **Streaming EMA & Trial PASS / Unsmoothed Single-Win 68.35%** |
| CPU Inference Latency | < 50 ms/frame | **`1.482 ms`** (PTST FP32) · **`3.881 ms`** (PTST x3) · **`15.537 ms`** (Hybrid) | **`17.696 ms`** End-to-End Hybrid (`22.662 ms` P95; `~26.3 ms` incl. `8.611 ms` live MediaPipe) | Same | **PASS (all modes < 50 ms at Mean & P95)** |

> **Scientific Transparency Note:** Every reported metric comes strictly from out-of-fold (OOF) predictions on unseen participants (zero test-subject tuning). Combining complementary sequence (`PatchTST 3-seed`, seeds 42/43/44) and tabular (`GBDT`) representations with equal untuned `0.5 / 0.5` weights lifts isolated single-window performance to `80.75% Acc / 68.35% Macro-F1` (`AUC = 0.9023`). Adding causal real-time exponential moving average smoothing clears **both 70% thresholds continuously**: **`82.30% Acc / 70.28% Macro-F1`** at our conservative pre-specified `α = 0.25` (dashboard default) and **`83.78% Acc / 72.35% Macro-F1`** at `α = 0.10` (note that causal EMA resets per task stream and introduces ~4–10 s smoothing inertia). Pure 3-seed PatchTST also clears 70% on streaming `EMA(0.10)` (`81.38% Acc / 70.98% Macro-F1`). Nested validation-tuned class log-biases were also tested ([improve_ensemble.py](../scripts/improve_ensemble.py)) and offered no gain (`68.35%` single-window, `69.00%` EMA `0.25`), confirming our fixed ensemble is not overfitted.

---

## 2. Primary 47-Fold LOSO-CV Comparison (`COLET v3`, v2 Zero-Leakage Pipeline)

| Exp ID | Model | Win | Win Acc | Win F1 | Win AUC | EMA(0.25) Acc / F1 | EMA(0.10) Acc / F1 | Trial Acc | Trial F1 | Trial AUC | LOSO Mean±SD Win F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-GBDT-1S` | GBDT Baseline | 1 s | 68.50% | 57.40% | 0.8039 | 74.62% / 62.67% | — | 76.06% | 70.07% | 0.8903 | 56.28% ± 15.43% |
| `EXP-GBDT-3S` | GBDT Baseline | 3 s | 72.59% | 60.32% | 0.8257 | 76.64% / 64.42% | — | 73.94% | 67.11% | 0.8970 | 58.76% ± 16.77% |
| `EXP-GBDT-10S` | GBDT Baseline | 10 s | 79.20% | 65.30% | 0.8818 | 81.18% / 67.47% | 81.65% / 68.13% | 76.60% | 69.79% | 0.9044 | 63.48% ± 20.50% |
| `EXP-PTST-1S` | PatchTST Joint-Ch | 1 s | 65.37% | 57.24% | 0.8067 | 72.18% / 63.15% | — | **81.91%** | **77.64%** | 0.9060 | 56.64% ± 13.63% |
| `EXP-PTST-3S` | PatchTST Joint-Ch | 3 s | 68.99% | 59.88% | 0.8351 | 74.30% / 64.68% | — | 79.26% | 74.49% | 0.9087 | 59.43% ± 15.85% |
| `EXP-PTST-10S` | PatchTST Joint-Ch (s42) | 10 s | 74.81% | 64.45% | 0.8820 | 77.25% / 66.84% | 80.66% / **70.14%** | 81.38% | 76.93% | 0.9121 | 63.57% ± 17.81% |
| `EXP-PTST-10S-SE3` | PatchTST 3-Seed (42–44) | 10 s | 75.91% | 65.14% | 0.8897 | 77.93% / 67.10% | 81.38% / **70.98%** | 81.38% | 76.73% | 0.9133 | 63.85% ± 17.14% |
| **`EXP-ENS-10S`** | **Hybrid PTST(x3)+GBDT** | 10 s | **80.75%** | **68.35%** | **0.9023** | **82.30% / 70.28%** | **83.78% / 72.35%** | **81.91%** | **77.31%** | **0.9165** | **66.98% ± 20.15%** |

*(Individual seed runs: `EXP-PTST-10S-S43`: Win `75.03% / 63.72%`, Trial `81.38% / 76.86%`; `EXP-PTST-10S-S44`: Win `75.20% / 64.20%`, Trial `79.26% / 74.57%`.)*

---

## 3. Per-Class Performance (Table V — 10 s Models)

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

Full per-class metrics across all 8 configurations are saved in [per_class_metrics.csv](../results/tables/per_class_metrics.csv).

---

## 4. Confusion Matrices & Why the Hybrid Ensemble Fixes `Medium` Precision (`EXP-ENS-10S`)

- **Single-Window (`N = 7,380`):** `[[865, 278, 282], [307, 495, 169], [239, 146, 4599]]`
- **Streaming EMA `α = 0.25` (`N = 7,380`):** `[[913, 271, 241], [318, 506, 147], [221, 108, 4655]]`
- **Streaming EMA `α = 0.10` (`N = 7,380`):** `[[973, 229, 223], [330, 507, 134], [224, 57, 4703]]`
- **Trial-Aggregated (`N = 188`):** `[[34, 9, 4], [14, 29, 4], [3, 0, 91]]`
- **Root-Cause Resolution:** Single PatchTST misclassified `456` true `High` windows as `Medium` (`41.5%` Medium precision), whereas GBDT collapsed `Medium` recall to `44.5%`. Blending `0.5 * PatchTST(x3) + 0.5 * GBDT` cuts `High → Medium` false positives by **3.1×** (`456 → 146` single-window; `108` at EMA `0.25`; **`57` at EMA `0.10`**, and **`0/94`** at trial level!), lifting streaming `Medium` precision to `57.2%` (`α=0.25`) / `63.9%` (`α=0.10`) and pushing overall streaming Macro-F1 past 70%.

---

## 5. Iterative Screening Ablation History (10-Fold GroupKFold)

| Exp ID | Configuration | Win Acc | Win Macro-F1 | Trial Acc | Trial Macro-F1 | Trial AUC | Key Insight |
|---|---|---:|---:|---:|---:|---:|---|
| `SCR-GBDT-1S-RAW` | GBDT 1 s raw | 54.26% | 44.93% | — | — | — | Unnormalized cross-subject floor |
| `SCR-GBDT-1S-Z` | GBDT 1 s pupil-z only | 60.18% | 48.61% | — | — | — | +5.92 pp Acc from pupil z-score |
| `V2-GBDT-1S` | GBDT 1 s all-ch z-score | 68.92% | 57.31% | — | — | — | +8.74 pp Acc from normalizing *all* channels |
| `SCR-PTST-10S-REVIN` | PatchTST 10 s, CI + RevIN | 64.68% | 52.86% | — | — | — | RevIN strips tonic pupil dilation |
| `SCR-PTST-10S-Z-NOREVIN` | PatchTST 10 s, CI, no RevIN | 69.84% | 59.21% | — | — | — | **+5.16 pp Acc / +6.35 pp F1** without RevIN |
| `V3-CE-STATS` | v2 10 s, CI, CE, stats, aug | 74.16% | 63.41% | 76.06% | 71.54% | 0.8975 | Regularization + `stats` pooling stabilizes training |
| `V3-SQRT-MEAN` | v2 10 s, CI, sqrtW-CE, mean, aug | 75.72% | 63.63% | 78.19% | 72.55% | 0.8998 | Mild class weight + `mean` under CI |
| **`V3-SQRT-NONCI`** | **v2 10 s, Joint-Ch, sqrtW-CE, stats, aug** | **75.80%** | **65.56%** | **81.38%** | **76.57%** | **0.9133** | **Winner:** cross-channel coupling boosts Trial F1 **+4.02 pp** & runs ~9× faster |

---

## 6. Paired Statistical Comparisons (`N = 47` Unseen Subjects, `α = 0.05`)

| Comparison | Mean Diff | Paired `t` | `p` (t-test) | `p` (Wilcoxon) | Cohen's `d_z` | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **`EXP-ENS-10S` vs `EXP-GBDT-10S` (window)** | **+0.0350** | +4.107 | **0.000163** | **0.000629** | +0.599 | **Highly significant on both tests** |
| **`EXP-ENS-10S` vs `EXP-GBDT-10S` (`ema025`)** | **+0.0345** | +2.817 | **0.00711** | **0.0256** | +0.411 | **Significant on both tests** |
| **`EXP-ENS-10S` vs `EXP-GBDT-10S` (`ema010`)** | **+0.0538** | +3.277 | **0.00200** | **0.00225** | +0.478 | **Highly significant on both tests** |
| **`EXP-ENS-10S` vs `EXP-GBDT-10S` (trial)** | **+0.0922** | +3.654 | **0.000660** | **0.00223** | +0.533 | **Highly significant on both tests** |
| `EXP-ENS-10S` vs `EXP-PTST-10S` (window) | +0.0341 | +1.809 | 0.0771 | **0.0499** | +0.264 | Borderline Wilcoxon gain over single PatchTST |
| `EXP-PTST-1S` vs `EXP-GBDT-1S` (trial) | +0.1012 | +3.031 | **0.00400** | **0.0106** | +0.442 | Significant on both tests |
| `EXP-PTST-3S` vs `EXP-GBDT-3S` (trial) | +0.0934 | +2.087 | **0.0425** | 0.0640 | +0.304 | Significant (t-test); marginal (Wilcoxon) |
| `EXP-PTST-10S` vs `EXP-GBDT-10S` (trial) | +0.0941 | +2.022 | **0.0490** | 0.0933 | +0.295 | Borderline (t-test); trend (Wilcoxon) |

---

## 7. Secondary Cross-Dataset Check (`OpenNeuro ds007169` & `ds007262`)
- **`ds007169` (18-fold LOSO-CV, n-back, pupil/gaze only):** `EXP-GBDT-1S` `40.01% / 35.14%`; `EXP-GBDT-3S` `42.01% / 37.51%` (limited by 2D ellipse spikes `>1e9` px and headset drift `eta^2 = 0.984`).
- **`ds007262` (18 subjects, randomized-order arithmetic):** Verified monotonic difficulty-scaled RT (`1.55 s → 7.22 s`) and inverted-U peak pupillary response (`-0.0446 → +0.0255 → -0.0135`) independently of sequential order.

---

## 8. CPU Inference Latency & Quantization (`i5-1240P`, Single Thread, Uncontended)

- **PatchTST Model Size:** `80,195` parameters; FP32 `323.5 KB` → Dynamic INT8 `196.4 KB` (**`1.65×` compression**).

| Component | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | < 50 ms? |
|---|---:|---:|---:|---:|---|
| PatchTST FP32 (model only) | **1.482** | 1.319 | **2.470** | 2.929 | **Yes** |
| PatchTST INT8 (model only) | **2.411** | 2.233 | **3.797** | 4.569 | **Yes** |
| PatchTST 3-Seed FP32 (model only) | **3.881** | 3.848 | **5.720** | 6.567 | **Yes** |
| GBDT Baseline (fast NumPy imputer/scaler) | **10.272** | 10.554 | **12.428** | 13.988 | **Yes** |
| **Hybrid Ensemble PTSTx3+GBDT (model only)** | **15.537** | 15.529 | **20.460** | 22.018 | **Yes** |
| Preproc → Sequence (10 s) | 0.161 | 0.153 | 0.261 | 0.347 | Yes |
| End-to-End FP32 (no cam) | **1.272** | 1.168 | **2.455** | 2.821 | **Yes** |
| End-to-End INT8 (no cam) | **2.373** | 2.189 | **4.102** | 4.687 | **Yes** |
| Full 44-Feat + Seq Preproc | 1.619 | 1.501 | 2.637 | 3.114 | Yes |
| **End-to-End Hybrid Ensemble (no cam)** | **17.696** | 17.836 | **22.662** | 24.008 | **Yes** |
| Live Eye Landmarks (`mediapipe_face_mesh`) | **8.611** | 8.456 | **10.629** | 11.221 | **Yes** |
