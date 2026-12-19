# Risk Register & Team Responsibility Documentation — Project Pack 8

## 1. Project Risk Register

| Risk | Likelihood | Impact | Mitigation Implemented | Status |
|---|---|---|---|---|
| Dataset access & licensing | Medium | High | Verified official CC-BY-4.0 (`COLET v3`, Zenodo `7766785`), CC0 (`ds007169`, `ds007262`) | Mitigated |
| Missing or noisy cognitive-load labels | Medium | High | Validated COLET task complexity corroborated by NASA-RTLX ratings + secondary n-back & arithmetic checks | Mitigated |
| Model misclassification (esp. Medium class) | High | High | Iterative feature/architecture ablations (all-ch subject norm, `noRevIN`, `joint-ch`, `stats` pooling, `sqrtW-CE`, time-series aug) | Mitigated |
| GPU scarcity / compute limits | Low | Medium | Trained on RTX 3050 Laptop GPU (4 GB) using FP16 AMP; CPU single-thread FP32 & dynamic INT8 quantization for inference | Mitigated |
| Webcam measurement limitations | High | Medium | Explicitly flagged RGB iris-ratio features as `is_proxy=True`; separated infrared dataset evaluation from webcam demo | Mitigated |
| Scope creep (EEG/GSR, LMS, genAI) | High | Medium | Excluded EEG/ECG downloads, generative content, mobile/edge, and LMS integration per Pack 8 MVP | Mitigated |
| Reproducibility failure | Medium | High | Fixed seeds (`42`), pinned `requirements.txt` (`numpy==1.26.4`), `Dockerfile`, automated `pytest` suite, JSON logs | Mitigated |
| Ethics & privacy | Medium | High | Used de-identified open datasets only; no unconsented human data collection; local-only webcam processing | Mitigated |

## 2. Actual Team Structure — 3 Students Only

> *Note:* This project explicitly overrides the 4-student default assumption in Project Pack 8 (pp. 94–95). **No S4 role exists.** All work is distributed across three students (`S1`, `S2`, `S3`).

| Student | Name | Role | Primary Responsibilities |
|---|---|---|---|
| **S1** | **Abdel Rahman Waleed El Mikaati** | Team Lead, Research & Manuscript Lead | Project coordination, ADRs, literature review, research documentation, IEEE manuscript, dashboard UI/UX, final presentation and defense |
| **S2** | **Abdallah Salah** | Data & Eye-Tracking Engineer | Dataset acquisition, dataset validation, sensor integration, webcam processing, eye-landmark detection, feature extraction, preprocessing, calibration, and data privacy documentation |
| **S3** | **Abdallah Osama El Khateeb** | AI & Machine Learning Engineer | GBDT baseline, PatchTST architecture, model training, hyperparameter tuning, accuracy and F1 optimization, LOSO cross-validation, ablation experiments, inference optimization, and latency benchmarking |

### Shared Responsibilities
All three students participate in: system integration, testing and debugging, experimental result verification, performance improvement, final application demonstration, research paper review, and project defense preparation.

### Backup Matrix

| Main Responsibility | Primary | Backup |
|---|---|---|
| Project coordination and manuscript | S1 (Abdel Rahman Waleed El Mikaati) | S3 (Abdallah Osama El Khateeb) |
| Dataset and eye-tracking pipeline | S2 (Abdallah Salah) | S1 (Abdel Rahman Waleed El Mikaati) |
| PatchTST and model development | S3 (Abdallah Osama El Khateeb) | S2 (Abdallah Salah) |
| Dashboard and application integration | S1 (Abdel Rahman Waleed El Mikaati) | S3 (Abdallah Osama El Khateeb) |
| Evaluation and validation | S3 (Abdallah Osama El Khateeb) | S2 (Abdallah Salah) |
