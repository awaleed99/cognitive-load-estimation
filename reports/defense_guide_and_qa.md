# Defense Presentation Guide & Supervisor Q&A

**Deck:** [defense_presentation.pptx](defense_presentation.pptx) (15 slides, 16:9 widescreen, speaker notes included inside every slide)  
**Paper:** [manuscript/manuscript.pdf](manuscript/manuscript.pdf)  
**Team:** Abdel Rahman Waleed El Mikaati · Abdallah Salah · Abdallah Osama El Khateeb

---

## 1. Suggested Speaking Split (12–15 Minutes)

| Slides | Section | Speaker | Est. Time |
|---|---|---|---|
| **1 – 5** | Title, Outline, Problem Statement, Challenges & Gap Analysis Table | **Abdel Rahman Waleed El Mikaati** | ~3.5 min |
| **6 – 7** | Datasets, Zero-Leakage Audit & Feature Engineering | **Abdallah Salah** | ~2.5 min |
| **8 – 12** | Baseline (GBDT), Proposed PatchTST, Ablation Study, LOSO Results & Statistical Tests | **Abdallah Osama El Khateeb** | ~5.0 min |
| **13 – 15** | Real-Time CPU Latency, Live Dashboard Demo, Discussion, Limitations & Conclusion | **Abdel Rahman Waleed El Mikaati** *(+ all 3 for Q&A)* | ~3.5 min |

---

## 2. Quick Live Demo Routine (Slide 13, ~2 Minutes)

1. Double-click [run_dashboard.bat](../run_dashboard.bat) before your slot so `http://localhost:8501` is already open.
2. In the left sidebar, point out the default model (**Hybrid Ensemble: PatchTST(x3)+GBDT, 10 s**) and **EMA Smoothing `α = 0.25`** (`82.3% Acc / 70.3% Macro-F1` streaming; `81.9% / 77.3%` per trial).
3. On **Live Monitoring & Replay**, pick a COLET participant (for example `colet-10` or `colet-01`) and click **Run Real-Time Replay**:
   - Point to the Green / Amber / Red workload card and confidence readout.
   - Point to the latency card (~15–18 ms on CPU, well below the 50 ms budget).
   - Briefly click **Live Webcam** just to show the yellow sensor-limitation notice explaining why RGB webcam iris ratios are treated as proxies rather than millimeter infrared pupil measurements.
4. Click through **Eye-Tracking Analytics** (pupil, saccade, fixation, and blink traces), **Prediction History** (raw vs. smoothed timeline + CSV export), and **Research Evaluation** (full 47-fold LOSO tables and figures).

---

## 3. Common Defense Questions & Straight Answers

**Q1: What are your final Accuracy and Macro-F1 scores?**  
All numbers come from 47-fold Leave-One-Subject-Out Cross-Validation on COLET v3 (47 unseen participants, 188 trials):
- **Continuous real-time streaming (Hybrid PatchTST + GBDT with causal EMA):** **`82.30%` Accuracy / `70.28%` Macro-F1** at our conservative default (`α = 0.25`), and **`83.78%` Accuracy / `72.35%` Macro-F1** at `α = 0.10`.
- **Full trial / task level (`N = 188`):** **`81.91%` Accuracy / `77.31%` Macro-F1** (`AUC = 0.9165`). Single PatchTST alone reaches **`81.38% / 76.93%`** at 10 s and **`81.91% / 77.64%`** at 1 s.
- **Isolated single 10 s window with zero temporal smoothing:** **`80.75%` Accuracy / `68.35%` Macro-F1** (`74.81% / 64.45%` single PatchTST; `79.20% / 65.30%` GBDT). Without smoothing across recent windows, brief calm pauses inside a Medium task overlap Low.

**Q2: Does PatchTST actually improve over the GBDT baseline on its own?**  
Yes. At 10 s, GBDT never reaches 70% Macro-F1 — not on single windows (`65.30%`), not with EMA smoothing (`67.47%` / `68.13%`), and not on full trials (`69.79%`), because summary statistics lose temporal order and miss more than half of Medium trials (`44.7%` recall). PatchTST alone passes 70% Macro-F1 on full trials at every window length (`77.64%` at 1 s, `74.49%` at 3 s, `76.93%` at 10 s) and also passes 70% on continuous streaming at `α = 0.10` (`70.14%` single-seed, `70.98%` 3-seed). Averaging PatchTST and GBDT (`0.5 / 0.5`, untuned) beats GBDT across all four evaluation levels with `p <= 0.0071` (paired *t*-test) and `p <= 0.0256` (Wilcoxon).

**Q3: Why did you turn off RevIN and Channel Independence in PatchTST?**  
In forecasting (Nie et al., 2023), `RevIN` subtracts each window's mean and divides by its standard deviation. In pupillometry, sustained pupil dilation *is* the workload signal — subtracting the window mean erased it. Turning `RevIN` off added `+5.16` points of Accuracy and `+6.35` points of Macro-F1. Switching from Channel Independence to Joint-Channel patching let each 2-second token combine all 9 synchronized eye signals (`180-d → 64-d`), adding another `+4.02` points of trial Macro-F1 while running ~9× faster.

**Q4: How did you make sure there is no data leakage?**  
Every held-out student in the 47 LOSO folds was completely excluded from training, scaler fitting, and inner early-stopping validation. We also audited our feature pipeline and removed four subtle shortcuts: Task-1 baseline referencing, tracker confidence, raw `(x, y)` screen coordinates, and trial duration. Ensemble weights were fixed at `0.5 / 0.5` without tuning on test folds.

**Q5: Why is dynamic INT8 (2.41 ms) slightly slower than FP32 (1.48 ms) on CPU?**  
Our Joint-Channel PatchTST only has `80,195` parameters (`D = 64`, 9 tokens). Dynamic INT8 cuts file size by `1.65×` (`323.5 KB → 196.4 KB`), but on tiny `64 × 64` matrix multiplications, runtime activation quantization/dequantization adds ~0.9 ms of overhead. Both modes are over 20× faster than the 50 ms target, and even our full End-to-End Hybrid Ensemble takes just `17.70 ms` (`22.66 ms` P95).
