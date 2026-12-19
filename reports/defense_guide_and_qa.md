# MSc Project Defense Guide, Live Demo Script & Examiner Q&A — Project Pack 8

**Project Title:** Real-Time Cognitive Load Estimation via Eye-Tracking and Joint-Channel PatchTST Transformers  
**Slide Deck:** [defense_presentation.pptx](defense_presentation.pptx) (`14 slides`, 16:9 widescreen, with full speaker notes embedded in every slide)  
**Compiled IEEE Paper:** [manuscript/manuscript.pdf](manuscript/manuscript.pdf) ([manuscript.tex](manuscript/manuscript.tex))  

---

## 1. Three-Student Team Speaking Schedule (~12–15 Minutes Total)

| Segment | Slides | Presenter | Time | Focus |
|---|---|---|---|---|
| **Opening, Problem & Literature Gap** | Slides **1 – 3** | **S1 — Abdel Rahman Waleed El Mikaati** | ~3.0 min | Title, team roles, CLT/TEPR motivation, Pack 8 scope boundaries, why forecasting PatchTST defaults (`RevIN` + `CI`) fail on tonic pupil signals |
| **Datasets, Zero-Leakage Audit & Features** | Slides **4 – 6** | **S2 — Abdallah Salah** | ~3.5 min | Heidelberg audit, `ds007169` 2D ellipse failure diagnosis, `COLET v3` 3D pupil (mm) + NASA-RTLX, 4 eliminated leakage shortcuts, 9 sequence channels + 44 features, `is_proxy=True` webcam ethics |
| **PatchTST Architecture, LOSO Results & Latency** | Slides **7 – 11** | **S3 — Abdallah Osama El Khateeb** | ~4.5 min | Joint-Ch RevIN-free PatchTST (`80,195` params), `gkf10` ablation progression, 47-fold LOSO-CV results (`1s`/`3s`/`10s` + Hybrid Ensemble), confusion matrices (`3.1×` fewer `High→Medium` errors), paired *t*-test & Wilcoxon (`p <= 0.0071`), `< 20 ms` CPU latency & INT8 quantization |
| **Live Dashboard Demo, Limitations & Close** | Slides **12 – 14** | **S1 — Abdel Rahman Waleed El Mikaati** *(+ S2 & S3 for Q&A)* | ~3.0 min | Live demo via `run_dashboard.bat`, Green/Amber/Red state smoothing, honest limitations, final acceptance checklist |

---

## 2. Two-Minute Live Demo Checklist (During Slide 12)

1. **Before entering the room:** Double-click [run_dashboard.bat](../run_dashboard.bat) so `http://localhost:8501` is already open in your browser.
2. **Show Sidebar (`Session Control`):** Point out that **`Hybrid Ensemble: PatchTST(x3)+GBDT (10s) [Default]`** and **`EMA Smoothing α = 0.25`** are active by default, displaying the leak-free 47-fold LOSO-CV badge (`82.3% Acc / 70.3% F1` at `α=0.25`, `83.8% / 72.4%` at `α=0.10`, `81.9% / 77.3%` Trial).
3. **Tab 1 (`Live Monitoring & Replay`):** Select a COLET v3 subject (e.g., `colet-10` or `colet-01`), click **▶ Run Real-Time Replay**, and highlight:
   - Color-coded Cognitive Load Indicator (**Green = Low**, **Amber = Medium**, **Red = High**) + confidence %.
   - Metric cards showing **Avg Model Latency (~15–18 ms)** — well under `50 ms`.
   - **⬇ Export Session Predictions & Features (CSV)** button.
   - Briefly switch the radio button to **Live Webcam** to show the explicit yellow **`is_proxy=True` Webcam Sensor Limitation** banner (scientific honesty!).
4. **Tab 2 (`Eye-Tracking Analytics`) & Tab 3 (`Prediction History`):** Show the 2×2 pupil/saccade/fixation/blink trends and the Raw vs. Smoothed state timeline showing how causal EMA + hysteresis prevents flickering without hiding raw predictions.
5. **Tab 4 (`Research Evaluation`):** Scroll through the 47-fold LOSO table, paired *t*-test / Wilcoxon JSONs, latency table, and 300-DPI Figures 3 & 4.

---

## 3. High-Probability Supervisor & Examiner Q&A

### Q1 (To S1 / S3): *"What are your exact Accuracy and Macro-F1 numbers, and do you pass 70%?"*
- **Real-time continuous streaming (Deployed Default: Hybrid PatchTST×3 + GBDT, 47-fold LOSO-CV):**
  - Conservative pre-specified **`EMA α = 0.25`:** **`82.30%` Accuracy / `70.28%` Macro-F1** (**PASS**)
  - Stronger smoothing **`EMA α = 0.10`:** **`83.78%` Accuracy / `72.35%` Macro-F1** (**PASS**)
  - Pure PatchTST alone at `EMA α = 0.10`: **`80.66% / 70.14%`** (single-seed) and **`81.38% / 70.98%`** (3-seed) (**PASS**)
- **Trial / Task level (`N = 188` unseen trials):** **`81.91%` Accuracy / `77.31%` Macro-F1** (`AUC = 0.9165`) for Hybrid Ensemble; **`81.38% / 76.93%`** (10 s) and **`81.91% / 77.64%`** (1 s) for single PatchTST alone (**PASS**).
- **Isolated unsmoothed single 10 s snapshot (reported transparently):** **`80.75%` Accuracy / `68.35%` Macro-F1** (`74.81% / 64.45%` single PatchTST; `79.20% / 65.30%` GBDT), because momentary calm glances during Task 2 (`Medium`, only 13.2% of windows) overlap Task 1 (`Low`) until causal EMA integrates recent context.

### Q2 (To S3): *"Why did disabling RevIN and Channel Independence improve PatchTST?"*
- In time-series forecasting (Nie et al., 2023), `RevIN` subtracts each window's mean and divides by its standard deviation. In pupillometry, **sustained tonic pupil dilation *is* the primary workload signal** — `RevIN` wiped it out! Disabling `RevIN` boosted 10 s PatchTST by **`+5.16 pp` Accuracy and `+6.35 pp` Macro-F1**.
- Similarly, cognitive overload triggers **coupled cross-channel events** (simultaneous pupil dilation + blink burst/suppression + saccade shift). **Joint-channel patching** concatenates all 9 channels inside each 2 s sub-patch (`180-d → 64-d`), improving Trial Macro-F1 by **`+4.02 pp`** (`72.55% → 76.57%` on `gkf10`) while reducing token count **9×**.

### Q3 (To S2): *"How did you guarantee zero data leakage across participants?"*
1. **Strict 47-fold LOSO-CV:** Each held-out participant is 100% unseen during training, feature scaling (`SequenceScaler` / `RobustScaler`), and inner early-stopping validation.
2. **Removed Task-1 baseline referencing:** Using Task 1 (`Low`) as a subject baseline would give Task 1 artificially zero mean and low variance. Instead, we standardize using each participant's *entire unlabeled recording* (`mean`/`std`, touching zero labels).
3. **Removed non-physiological shortcuts:** Dropped tracker `confidence`, raw `(x, y)` coordinates, and trial duration.
4. **Untuned ensemble weights:** `0.5 / 0.5` fixed blend; we even verified nested validation-tuned class log-biases (`improve_ensemble.py`), which gave `0.00 pp` single-window gain, proving zero threshold overfitting.

### Q4 (To S3): *"Why was INT8 quantized PatchTST slightly slower (2.41 ms) than FP32 (1.48 ms)?"*
- Because our Joint-Channel PatchTST is very compact (`80,195` parameters, `d_model = 64`, only `9` tokens). Dynamic INT8 shrinks checkpoint size **`1.65×`** (`323.5 KB → 196.4 KB`), which helps memory/storage, but on tiny `64 × 64` CPU matrix multiplications, per-call dynamic activation quantization/dequantization overhead (~0.9 ms) exceeds the integer-matmul savings. Both `1.48 ms` and `2.41 ms` are **20×–33× faster** than the `50 ms` real-time target, and even our full End-to-End Hybrid Ensemble runs in **`17.70 ms`** (`22.66 ms` P95).

### Q5 (To S2): *"Can a regular laptop webcam replace an infrared eye tracker?"*
- **No — not for clinical or research-grade pupillometry**, and we state this explicitly in the UI (`is_proxy=True`) and manuscript. A 30 fps RGB webcam cannot resolve sub-millimeter pupil dilation under varying ambient light. Our MediaPipe Face Mesh pipeline (`8.61 ms`/frame) extracts iris-to-eye-width ratio, gaze centroid velocity, and EAR blinks as **live demonstration proxies**, whereas all scientific benchmark claims come strictly from 240 Hz infrared 3D pupillometry (`COLET v3`).
