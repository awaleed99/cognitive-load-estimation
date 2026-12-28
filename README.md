# Real-Time Cognitive Load Estimation via Eye-Tracking and Transformers

**MSc in Advanced Artificial Intelligence — Conclusion Project (2026)**  
**Domain:** Educational Technology & Affective Computing  
**Authors:** Abdel Rahman Waleed El Mikaati · Abdallah Salah · Abdallah Osama El Khateeb

Non-intrusive, real-time three-class cognitive-load estimation (**Low**, **Medium**, **High**) from eye-tracking streams (pupil dilation, saccade rate, fixation duration, gaze dispersion, and blinks) using a physiology-adapted **Joint-Channel PatchTST Transformer**, a **HistGBDT** baseline, and an interactive **Streamlit** dashboard.

---

## Key Verified Results (47-Fold LOSO-CV on COLET v3, Zero Task-1 Baseline Leakage)

| Model | Win Acc | Win F1 | **EMA(0.25) Acc / F1** | **EMA(0.10) Acc / F1** | **Trial Acc (N=188)** | **Trial F1** | Trial AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBDT Baseline (1 s) | 68.50% | 57.40% | 74.62% / 62.67% | — | 76.06% | 70.07% | 0.8903 |
| GBDT Baseline (3 s) | 72.59% | 60.32% | 76.64% / 64.42% | — | 73.94% | 67.11% | 0.8970 |
| GBDT Baseline (10 s) | 79.20% | 65.30% | 81.18% / 67.47% | 81.65% / 68.13% | 76.60% | 69.79% | 0.9044 |
| PatchTST Joint-Ch (1 s) | 65.37% | 57.24% | 72.18% / 63.15% | — | **81.91%** | **77.64%** | 0.9060 |
| PatchTST Joint-Ch (3 s) | 68.99% | 59.88% | 74.30% / 64.68% | — | 79.26% | 74.49% | 0.9087 |
| PatchTST Joint-Ch (10 s) | 74.81% | 64.45% | 77.25% / 66.84% | 80.66% / **70.14%** | 81.38% | 76.93% | 0.9121 |
| PatchTST 3-Seed (10 s) | 75.91% | 65.14% | 77.93% / 67.10% | 81.38% / **70.98%** | 81.38% | 76.73% | 0.9133 |
| **Hybrid Ensemble: PTST(x3)+GBDT (10 s)** *(Default)* | **80.75%** | **68.35%** | **82.30% / 70.28%** | **83.78% / 72.35%** | **81.91%** | **77.31%** | **0.9165** |

- **Continuous Streaming (> 70% Acc & Macro-F1):** With untuned equal-weight probability ensembling (`0.5 * PatchTST(x3) + 0.5 * GBDT`) and causal EMA smoothing, continuous streaming reaches **`82.30% Acc / 70.28% Macro-F1`** at the pre-specified `α = 0.25` (dashboard default) and **`83.78% Acc / 72.35% Macro-F1`** at `α = 0.10`. Even **pure PatchTST** crosses 70% on streaming windows at `α = 0.10` (`80.66% / 70.14%` single-seed; `81.38% / 70.98%` 3-seed).
- **Isolated Single-Window (Transparent Reporting):** Without any temporal smoothing across frames, isolated 10 s windows reach `80.75% Acc / 68.35% Macro-F1` (`AUC = 0.9023`) for the Hybrid Ensemble (`74.81% / 64.45%` single PatchTST; `79.20% / 65.30%` GBDT).
- **Trial-Aggregated (N=188):** Every PatchTST configuration and the Hybrid Ensemble (`81.91% Acc / 77.31% Macro-F1 / 0.9165 AUC`; multi-scale PatchTST 1s+3s+10s: `82.45% / 78.19%`) clears 70% on both metrics and beats GBDT with strong statistical significance (`EXP-ENS-10S` vs `EXP-GBDT-10S`: `p_t = 0.00066`, Wilcoxon `p_w = 0.00223` trial; `p_t = 0.00016`, `p_w = 0.00063` window; `p_t = 0.0071`, `p_w = 0.0256` EMA α=0.25).
- **CPU Single-Thread Latency (i5-1240P, target < 50 ms — ALL modes PASS at Mean & P95):**
  - PatchTST FP32 (`80,195` params, `323.5 KB`): **`1.482 ms` mean** (`2.470 ms` P95) model-only; **`1.272 ms` mean** (`2.455 ms` P95) end-to-end no-cam.
  - PatchTST Dynamic INT8 (`196.4 KB`, `1.65×` smaller): **`2.411 ms` mean** (`3.797 ms` P95) model-only.
  - PatchTST 3-Seed FP32: **`3.881 ms` mean** (`5.720 ms` P95) model-only.
  - GBDT Baseline (fast cached NumPy imputer/scaler): **`10.272 ms` mean** (`12.428 ms` P95) model-only.
  - **Hybrid Ensemble (`PatchTST x3 + GBDT`, default):** **`15.537 ms` mean** (`20.460 ms` P95) model-only; **`17.696 ms` mean** (`22.662 ms` P95) end-to-end no-cam.
  - Live Webcam `mediapipe_face_mesh`: **`8.611 ms` mean** (`10.629 ms` P95).

### Accuracy per dashboard input (read this before a live demo)

The table above covers **full-session replay only**. The other inputs are normalized differently and are less accurate.
Measured with the app's own engine on unseen people (`scripts/validate_input_paths.py`, 10-fold, one PatchTST seed + GBDT, 188 tasks):

| Input | Task Acc | Macro-F1 | Low recognised | Medium recognised | High recognised |
|---|---:|---:|---:|---:|---:|
| Full-session replay | 80.9% | 76.0% | 72% | 57% | 97% |
| Short infrared clip (3 s resting baseline) | 67.0% | 59.4% | 28% | 70% | 85% |
| Eye video (the same clips drawn as video and measured back) | 67.0% | 58.2% | 21% | 77% | 85% |
| Webcam (simulated: 30 fps, no pupil signal, noisy gaze) | 58.5% | 50.7% | 77% | 15% | 71% |

**Two-level webcam (High / Not high)** uses its own model without pupil features (`scripts/train_webcam_two_level.py`). On the same kind of simulated webcam data and unseen people it gets
**84%** of whole tasks correct (High 80%, Low 82%, Medium 91% recognised as such), 81% after about 20 s and 76% on its first estimate. Always giving one answer scores about 50%.

Always answering "High" scores 50% on tasks and about 68% on 10 s windows.

- **Replay is not causal:** each person is normalized over the whole recording, including parts that come later. Live use cannot do this.
- **The webcam is a demo, not a measurement:** neither webcam option can see pupil dilation, and neither has been validated on labelled webcam users.
- **Replaying a COLET participant in the dashboard looks better than these numbers,** because the deployed models were trained on those participants.
- **Fixed task order:** every COLET recording is stored as Task 1 to 4, so difficulty may be partly confounded with time on task.
- **The sample CSVs and eye videos** (`samples/`, from `scripts/make_samples.py`) are real COLET measurements; in the videos the eye is drawn from them (CC-BY-4.0, Ktistakis et al. 2022). They come from `colet-25` and, for `samples/upload_videos` (colour style, for trying the video upload), `colet-10`. Both were picked because models that never saw these people also classify all three clips correctly. That holds for only 5 of 47 people. The video reader has not been tested on real eye videos.
- Recordings without enough usable eye data give **no estimate** instead of a label.

---

## System Overview

- **Primary Dataset:** **COLET v3** (Ktistakis et al., 2022, *CMPB* 224:106989, Zenodo `7766785`, **CC-BY-4.0**) — 47 subjects × 4 tasks = 188 trials (~240 Hz binocular Pupil Labs Core, 3D spherical pupil diameter in mm + explicit blinks + NASA-RTLX).
- **Secondary Checks:** **OpenNeuro `ds007169`** (CC0, 18 QC-passed subjects, n-back; eye-tracking only) & **`ds007262`** (CC0, 18 QC-passed subjects, randomized-order arithmetic).
- **Zero-Leakage Features:** 9 unsupervised subject-normalized physiological channels for PatchTST (`pupil_mm_z`, `pupil_vel_z`, `gaze_vel_log_z`, `gaze_acc_log_z`, `gaze_disp_local_z`, `fix_state_z`, `sac_state_z`, `blink_flag`, `blink_z`) + 44 tabular features for GBDT. Zero Task-1 baseline referencing, zero tracker confidence shortcut, zero raw `(x, y)` coordinates, zero duration shortcut.
- **Models & Default Ensemble:** Configurable **PatchTST** (`src/models/patchtst.py`) with joint-channel patching, no RevIN, Pre-LN MHSA encoder, `stats` (`mean+std+max`) pooling, `sqrtW-CE`, and training-only stochastic augmentation; Scikit-learn `HistGradientBoostingClassifier` (`src/models/baseline_gbdt.py`); and the deployed default **Hybrid Ensemble** (`0.5 * PatchTST(3-seed) + 0.5 * GBDT`, `models/checkpoints/hybrid_ensemble_colet_v2_10s_z.ensemble.json`) paired with causal EMA smoothing (`α = 0.25` default).
- **Dashboard:** Streamlit + Plotly application (`app.py`) defaulting to the Hybrid Ensemble + Causal EMA (`α = 0.25`), supporting COLET v3 replay, CSV upload, live webcam proxy capture (`is_proxy=True` warning), Low/Medium/High color cues (Green/Amber/Red), analytics, prediction history, CSV export, and Research Evaluation tab.

---

## Exact Commands to Reproduce

```powershell
# 1. Setup Environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
pip install -r requirements.txt

# 2. Run Unit & Smoke Tests (27 tests, no camera required)
pytest tests/test_pipeline.py -v

# 3. Extract COLET v3 Features (from Zenodo 7766785 COLET_v3.zip in data/raw/colet/)
python scripts/extract_colet.py
python scripts/extract_colet_v2.py
python scripts/train_webcam_two_level.py # train and score the High / Not high webcam model
python scripts/validate_input_paths.py   # accuracy of replay / short clip / webcam-like input

# 4. Run 47-Fold LOSO-CV Training (GBDT 1s/3s/10s + PatchTST 1s/3s/10s + Seeds 43 & 44)
python -u scripts/run_colet_experiments.py --kind gbdt --tag v2_1s --mode z --cv loso --exp-id EXP-GBDT-1S --label "GBDT Baseline (1s)" --save-ckpt
python -u scripts/run_colet_experiments.py --kind gbdt --tag v2_3s --mode z --cv loso --exp-id EXP-GBDT-3S --label "GBDT Baseline (3s)" --save-ckpt
python -u scripts/run_colet_experiments.py --kind gbdt --tag v2_10s --mode z --cv loso --exp-id EXP-GBDT-10S --label "GBDT Baseline (10s)" --save-ckpt
python -u scripts/run_colet_experiments.py --kind patchtst --tag v2_1s --mode z --cv loso --exp-id EXP-PTST-1S --label "PatchTST Joint-Ch (1s)" --patch-len 10 --stride 5 --d-model 64 --n-heads 4 --n-layers 2 --d-ff 128 --dropout 0.35 --lr 0.0003 --weight-decay 0.03 --batch-size 256 --epochs 35 --patience 8 --no-revin --no-ci --pooling stats --loss weighted_ce --cw-power 0.5 --aug-noise 0.08 --aug-mask 0.2 --aug-chdrop 0.1 --save-ckpt
python -u scripts/run_colet_experiments.py --kind patchtst --tag v2_3s --mode z --cv loso --exp-id EXP-PTST-3S --label "PatchTST Joint-Ch (3s)" --patch-len 20 --stride 10 --d-model 64 --n-heads 4 --n-layers 2 --d-ff 128 --dropout 0.35 --lr 0.0003 --weight-decay 0.03 --batch-size 256 --epochs 35 --patience 8 --no-revin --no-ci --pooling stats --loss weighted_ce --cw-power 0.5 --aug-noise 0.08 --aug-mask 0.2 --aug-chdrop 0.1 --save-ckpt
python -u scripts/run_colet_experiments.py --kind patchtst --tag v2_10s --mode z --cv loso --exp-id EXP-PTST-10S --label "PatchTST Joint-Ch (10s)" --patch-len 20 --stride 10 --d-model 64 --n-heads 4 --n-layers 2 --d-ff 128 --dropout 0.35 --lr 0.0003 --weight-decay 0.03 --batch-size 256 --epochs 35 --patience 8 --no-revin --no-ci --pooling stats --loss weighted_ce --cw-power 0.5 --aug-noise 0.08 --aug-mask 0.2 --aug-chdrop 0.1 --save-ckpt
python -u scripts/run_colet_experiments.py --kind patchtst --tag v2_10s --mode z --cv loso --exp-id EXP-PTST-10S-S43 --label "PatchTST Joint-Ch (10s, seed 43)" --patch-len 20 --stride 10 --d-model 64 --n-heads 4 --n-layers 2 --d-ff 128 --dropout 0.35 --lr 0.0003 --weight-decay 0.03 --batch-size 256 --epochs 35 --patience 8 --no-revin --no-ci --pooling stats --loss weighted_ce --cw-power 0.5 --aug-noise 0.08 --aug-mask 0.2 --aug-chdrop 0.1 --seed 43
python -u scripts/run_colet_experiments.py --kind patchtst --tag v2_10s --mode z --cv loso --exp-id EXP-PTST-10S-S44 --label "PatchTST Joint-Ch (10s, seed 44)" --patch-len 20 --stride 10 --d-model 64 --n-heads 4 --n-layers 2 --d-ff 128 --dropout 0.35 --lr 0.0003 --weight-decay 0.03 --batch-size 256 --epochs 35 --patience 8 --no-revin --no-ci --pooling stats --loss weighted_ce --cw-power 0.5 --aug-noise 0.08 --aug-mask 0.2 --aug-chdrop 0.1 --seed 44

# 5. Build Hybrid Ensemble Manifest/Checkpoints, Benchmark Latency & Generate Report Figures
python -u scripts/build_ensemble_checkpoints.py
python -u scripts/improve_ensemble.py
python -u scripts/benchmark_latency_colet.py
python -u scripts/build_final_report.py

# 6. Launch Dashboard & Docker
streamlit run app.py
docker build -t cognitive-load-pack8 .
docker run -p 8501:8501 cognitive-load-pack8
```

---

## Documentation Index
- [reports/proposal.md](reports/proposal.md) — Proposal, scope, ADRs, team structure
- [reports/dataset_plan.md](reports/dataset_plan.md) — Heidelberg check, COLET v3, `ds007169`, `ds007262`, ethics
- [reports/evaluation_report.md](reports/evaluation_report.md) — Full LOSO-CV metrics, ensemble analysis, ablations, latency
- [reports/risk_register_and_team.md](reports/risk_register_and_team.md) — Risk register & 3-student roles (`S1–S3`)
- [reports/manuscript/manuscript.pdf](reports/manuscript/manuscript.pdf) — Compiled two-column IEEEtran PDF paper ([manuscript.tex](reports/manuscript/manuscript.tex), [manuscript.md](reports/manuscript/manuscript.md), [references.bib](reports/manuscript/references.bib))
- [reports/defense_presentation.pptx](reports/defense_presentation.pptx) — 14-slide 16:9 MSc Defense PowerPoint deck with embedded figures & speaker notes
- [reports/defense_guide_and_qa.md](reports/defense_guide_and_qa.md) — Speaking schedule, live demo script & supervisor Q&A cheat-sheet
- [data/README.md](data/README.md) — Dataset provenance & privacy notes

---

## Team Contributions

| Member | Role | Main Responsibilities |
|---|---|---|
| **Abdel Rahman Waleed El Mikaati** | Team Lead, Research & Dashboard | Project coordination, literature review, IEEE manuscript, Streamlit dashboard, defense presentation |
| **Abdallah Salah** | Data & Eye-Tracking Pipeline | Dataset audits, HDF5 decoding, blink & artifact cleaning, feature extraction, webcam calibration & privacy |
| **Abdallah Osama El Khateeb** | Machine Learning & Evaluation | GBDT baseline, Joint-Channel PatchTST, 47-fold LOSO-CV, ablations, Hybrid Ensemble, INT8 & CPU latency |
