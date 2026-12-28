# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- **Primary Operators (MSc AI Engineering Team):** Abdel Rahman Waleed El Mikaati, Abdallah Salah, and Abdallah Osama El Khateeb demonstrating real-time three-class cognitive workload classification live during their MSc in Advanced AI project defense and local laptop testing.
- **Primary Evaluators (University Examiners & Thesis Supervisors):** Academic reviewers evaluating scientific rigor, real-time streaming responsiveness, sensor transparency, and zero-leakage 47-subject evaluation from several meters away on a bright lecture-hall projector as well as close-up screen inspection.

## Product Purpose

Estimates learner cognitive load in real time (`Low`, `Medium`, `High`) from eye-tracking physiology (3D pupil dilation, saccade dynamics, fixation duration, angular gaze velocity, and blink density) using a trained PatchTST time-series Transformer and Hybrid PatchTST(x3) + GBDT ensemble, so adaptive educational systems and researchers can detect cognitive overload without intrusive wearable EEG/GSR sensors.

## Positioning

A zero-leakage, subject-independent eye-tracking workload telemetry console validated across all 47 participants (`188` trials) of the COLET v3 240 Hz Pupil Core dataset (`82.30%` Accuracy / `70.28%` Macro-F1 streaming EMA at `α = 0.25`; `81.91%` Accuracy / `77.31%` Macro-F1 trial-level; `1.48 ms` single-thread CPU PatchTST latency and `17.70 ms` end-to-end Hybrid Ensemble latency), paired with a baseline-calibrated live RGB webcam proxy pipeline (`is_proxy=True`) anchored to empirical COLET v3 population priors.

## Operating Context

- **Primary physical scene:** Brightly lit university defense lecture hall on a large projection screen (viewed from several meters away by examiners while operated live at a podium laptop), plus close-up indoor laptop sessions for live webcam calibration and prerecorded participant replay.
- **Live demo flow:** Screen 1 leads immediately with interactive real-time cognitive load monitoring — switching instantaneously across COLET v3 participant tasks (`Task 1 Low`, `Task 2 Medium`, `Task 3 High`, `Task 4 High`, or `Full Session` timeline scrubbing) and calibrated 2-step live webcam streaming (`3 s` calm baseline calibration followed by `0.6 s` rolling updates), with deep oculomotor analytics, session history export, and 47-fold LOSO-CV benchmark tables/figures one click away.

## Capabilities and Constraints

- **Real model execution only:** All predictions come strictly from trained local checkpoints (`Hybrid Ensemble: PatchTST(x3)+GBDT 10s`, `PatchTST 3-Seed FP32`, `PatchTST FP32/INT8` at `1s`, `3s`, `10s`, and `GBDT Baseline`). Never fabricate, hardcode, or override model outputs.
- **Scientific & sensor honesty:** Standard RGB webcam input (`MediaPipe Face Mesh` / `OpenCV` fallback) cannot measure physical 3D millimeter pupil diameter; webcam sessions must always explicitly disclose proxy status (`is_proxy=True`) and distinguish calibrated webcam proxies from infrared Pupil Core pupillometry.
- **Scope boundaries (Project Pack 8):** Three-class eye-tracking cognitive load estimation (`Low`, `Medium`, `High`), temporal window ablation (`1 s`, `3 s`, `10 s`), CPU latency under `50 ms`, and adaptive workload telemetry only — no EEG/GSR fusion, no generative LMS content authoring.
- **Local privacy & offline operation:** Runs 100% locally via Python/Streamlit (`run_dashboard.bat`) without external paid APIs or cloud transmission of participant video.

## Brand Commitments

- **Project Title:** Real-Time Cognitive Load Estimation via Eye-Tracking & PatchTST (MSc in Advanced AI, 2026).
- **Authors:** Abdel Rahman Waleed El Mikaati, Abdallah Salah, Abdallah Osama El Khateeb.
- **Canonical State Vocabulary:** Three workload states — `Low`, `Medium`, and `High` — with clear semantic distinction and temporal hysteresis/EMA smoothing so rapid raw frame fluctuations remain inspectable without erratic UI flicker. The separate two-level webcam uses `High` and `Not high`, because a webcam cannot tell Low from Medium.

## Evidence on Hand

- **Dataset & Priors:** Processed COLET v3 47-subject 240 Hz recordings (`data/processed/colet/`), empirical population reference priors (`models/configs/colet_v2_reference_priors.json`), and OpenNeuro `ds007169` secondary dataset support.
- **Trained Checkpoints:** `models/checkpoints/hybrid_ensemble_colet_v2_10s_z.ensemble.json`, `patchtst_colet_v2_{1s,3s,10s}_z.pt` (+ `_int8.pt`, `_s43.pt`, `_s44.pt`), and `gbdt_colet_v2_{1s,3s,10s}_z.joblib`.
- **Verified Experimental Artifacts:** `results/tables/model_comparison.csv`, `results/tables/improvement_ensemble.csv`, `results/tables/per_class_metrics.csv`, `results/tables/paired_statistical_tests.json`, `results/tables/latency_benchmark.csv`, and `results/figures/*.png`.

## Product Principles

1. **Immediate live demonstration:** Opening the console puts runnable cognitive-load telemetry (`Low`, `Medium`, `High` task switching, timeline inspection, and 2-step calibrated webcam capture) directly under the operator's fingertips without hunting through clutter.
2. **Projector-distance legibility:** Key state readouts, probabilities, task progressions, and charts must read crisply across a sunlit lecture room without sacrificing dense numerical precision for close-up inspection.
3. **Transparent scientific provenance:** Every number on screen makes clear whether it comes from infrared 3D pupillometry vs. calibrated webcam proxies, and separates single-session replay checks from zero-leakage 47-fold LOSO-CV evidence.
4. **Zero extraneous cognitive load:** An interface measuring cognitive overload must never inflict visual overload of its own — group controls cleanly, keep ≤4 choices per decision cluster, and eliminate decorative noise.

## Accessibility & Inclusion

- High-contrast daylight legibility (≥4.5:1 body text, ≥3:1 large state numerals and data traces) suitable for washed-out classroom projectors.
- Non-color-only state encoding: pair `Low`, `Medium`, and `High` color signals with explicit state labels, tabular numeric probabilities, and distinct structural badges so color-vision-deficient examiners can read every state unambiguously.
