# Project Proposal — Project Pack 8

## Title
**Real-Time Cognitive Load Estimation via Eye-Tracking and Transformers**

**Domain:** Educational Technology / Affective Computing  
**Course:** MSc Advanced AI Conclusion Projects 2026  
**Team Size:** 3 Students (`S1`: Abdel Rahman Waleed El Mikaati · `S2`: Abdallah Salah · `S3`: Abdallah Osama El Khateeb) — overriding the catalog's default 4-student assumption.

## 1. Problem Statement
Existing educational platforms deliver a one-size-fits-all pace because they lack real-time feedback on student cognitive overload—the mental strain that rises when a task exceeds working-memory capacity (Sweller, 1988). Learners silently disengage before performance drops become visible. Non-intrusive eye-tracking signals offer a continuous physiological proxy for mental workload without wearable EEG/GSR rigs.

## 2. Official Objective (Research Question)
> *"Process eye-tracking data (pupil dilation, saccade frequency, fixation duration) to classify student cognitive load into Low, Medium, and High states in real-time."*

## 3. Scope Boundaries

| In Scope | Out of Scope |
|---|---|
| Eye-tracking feature extraction (pupil, saccade, fixation, gaze, blink) | EEG / GSR / multimodal sensor fusion |
| Genuine PatchTST 3-class Transformer classifier (CI & joint-channel ablations) | Generative educational content adaptation |
| GBDT baseline + LOSO-CV + paired statistical tests | Mobile / edge hardware deployment optimization |
| Temporal window ablation (`1 s`, `3 s`, plus extended `10 s` primary) | Full LMS integration / longitudinal studies |
| Real-time CPU inference (< 50 ms/frame) + dynamic INT8 quantization | Human-subject data collection without IRB approval |
| Adaptive Streamlit dashboard with green/amber/red color cues | — |

## 4. Architectural Decision Records (ADRs)
1. **ADR-01 — Sensor & Primary Dataset:** After evaluating Heidelberg resources (unsuitable/restricted) and OpenNeuro `ds007169` (2D ellipse artifacts, headset drift, single-modality ceiling ~42% raw / ~58% calibrated), adopt **COLET v3** (Ktistakis et al., 2022, CC-BY-4.0, Zenodo `7766785`, 47 subjects, 240 Hz binocular Pupil Core with **3D spherical pupil diameter in mm** + explicit blinks + NASA-RTLX) as primary benchmark; retain `ds007169` & `ds007262` as secondary/sanity checks. Webcam RGB input is supported explicitly as proxy features (`is_proxy=True`).
2. **ADR-02 — Model Architecture:** Implement a genuine configurable **PatchTST** classifier (Nie et al., 2023) supporting optional RevIN, Channel-Independent (CI) vs. Joint-Channel patching, multi-head self-attention, and `mean`/`cls`/`flatten`/`stats` pooling; select the final configuration strictly on cross-validated screening before running full 47-fold LOSO-CV. Compare against `HistGradientBoostingClassifier` on 44 engineered oculomotor features.
3. **ADR-03 — Evaluation Protocol & Targets:** Strict Leave-One-Subject-Out Cross-Validation (LOSO-CV, N=47 folds) with grouped inner validation for early stopping, zero Task-1 baseline leakage, and training-fold-only scaling. Report **both** single-window and trial-aggregated (N=188) metrics transparently against the >= 70% Accuracy / >= 70% Macro-F1 acceptance criteria and < 50 ms/frame CPU latency target.

## 5. Team Allocation (3 Students Only)

| Student | Name | Role | Primary Responsibilities | Backup |
|---|---|---|---|---|
| **S1** | **Abdel Rahman Waleed El Mikaati** | Team Lead, Research & Manuscript Lead | Project coordination, ADRs, literature review, IEEE manuscript, dashboard UI/UX, defense | S3 |
| **S2** | **Abdallah Salah** | Data & Eye-Tracking Engineer | Dataset verification, preprocessing, blink handling, calibration, sensor/webcam pipeline, privacy docs | S1 |
| **S3** | **Abdallah Osama El Khateeb** | AI & Machine Learning Engineer | GBDT baseline, PatchTST implementation, training/tuning, LOSO-CV, ablations, quantization, latency benchmark | S2 |
