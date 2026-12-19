# Dataset Research, Verification & Plan

## 1. Investigation of "EyeTracking Heidelberg"
During initial dataset verification, we investigated open-access eye-tracking resources linked to Heidelberg:
- The **University of Heidelberg / Hertie Institute VR tea-preparation dataset** provides eye-tracking, head/hand kinematics, and NASA-TLX workload scores for 24 participants in VR daily-living tasks, rather than standard screen-based learning/working-memory eye-tracking streams with clean continuous 3-class difficulty blocks.
- **Heidelberg Engineering HEYEX/SPECTRALIS** datasets are clinical retinal/OCT imaging archives requiring research agreements and are not cognitive-load benchmarks.
- Consequently, we systematically verified three properly licensed open-access **Pupil Labs Core** infrared eye-tracking benchmarks (`COLET v3`, `OpenNeuro ds007169`, `OpenNeuro ds007262`) using eye-tracking signals only (zero EEG/ECG downloaded or fused).

## 2. Selected Primary Benchmark — COLET v3
- **Title:** *COLET: A dataset for COgnitive workLoad estimation based on eye-tracking*
- **Authors:** Emmanouil Ktistakis et al. (2022), *Computer Methods and Programs in Biomedicine*, 224:106989 (`doi:10.1016/j.cmpb.2022.106989`)
- **Source & License:** Zenodo `7766785` (`COLET_v3.zip`), **CC-BY-4.0**
- **Hardware:** Binocular Pupil Labs Pupil Core infrared eye tracker (~240 Hz)
- **Participants:** 47 participants × 4 visual-search puzzle tasks = **188 complete trials** (all decoded from MATLAB v7.3 HDF5 MCOS tables via `scripts/extract_colet.py` into compact `.npz` archives totaling 103.5 MB).
- **Signals Used:** 3D spherical pupil diameter (`diameter_3d` in mm, distance- and angle-invariant), normalized gaze coordinates (converted strictly into translation-invariant velocity, acceleration, and dispersion), and explicit Pupil Core blink detections.
- **Ground-Truth 3-Class Mapping (Task Complexity, Corroborated by NASA-RTLX):**
  - `Low` (0): Task 1 (mean duration 39.8 s, mean blinks 3.0, mean 3D pupil 3.45 mm, RTLX mean 19.4, mental 25.5)
  - `Medium` (1): Task 2 (mean duration 30.1 s, mean blinks 2.1, mean 3D pupil 3.62 mm, RTLX mean 28.7, mental 36.1)
  - `High` (2): Task 3 & Task 4 (Task 3: 69.0 s, 20.3 blinks, 3.71 mm, RTLX mean 45.0, mental 66.8; Task 4: 59.4 s, 18.7 blinks, 3.79 mm, RTLX mean 51.9, mental 72.6)
- **Zero-Leakage v2 Feature Pipeline (`scripts/extract_colet_v2.py`):**
  - Unsupervised per-subject z-scoring across **all 9 sequence channels** (no class labels accessed).
  - Strictly excludes **Task-1 baseline referencing**, **tracker `confidence` shortcuts**, **raw absolute `(x, y)` coordinates**, and **trial duration**.
  - Produced four window configurations (`1s`, `3s`, `10s`, `15s`) with 1 s stride (`10s` and `15s` downsampled 5:1 from 50 Hz to 10 Hz for compact receptive fields).

## 3. Secondary Benchmark — OpenNeuro `ds007169`
- **Name:** *Multimodal Cognitive Workload n-back Task, 4 Difficulties* (v1.0.5)
- **Authors:** Matthew Barras & Liam Booth
- **DOI & License:** `doi:10.18112/openneuro.ds007169.v1.0.5`, **CC0 (Public Domain)**
- **Participants:** 18 QC-passed subjects (`sub-013`, `sub-017` excluded by authors), ~249.1 Hz Pupil Core, 4 n-back blocks (`1-back`..`4-back`).
- **Role:** Used for initial pipeline verification and secondary cross-dataset evaluation (`EXP-GBDT-1S`: 40.01% Acc / 35.14% F1; `EXP-GBDT-3S`: 42.01% Acc / 37.51% F1). Diagnosed causes of lower ceiling: severe 2D ellipse blowups (`>1e9` pixels prior to physiological gating), headset slip drift between resting fixation and task (`subject eta^2 = 0.984`), and weaker raw oculomotor separation. EEG/ECG files were never downloaded.

## 4. Order-Unconfounded Sanity Check — OpenNeuro `ds007262`
- **Name:** *EEG Cognitive Workload 8-level arithmetic* (v1.1.0, eye-tracking subset only)
- **DOI & License:** `doi:10.18112/openneuro.ds007262.v1.1.0`, **CC0**
- **Participants:** 18 QC-passed subjects, randomized trial order across arithmetic difficulty levels.
- **Role:** Confirmed monotonic difficulty-scaled reaction times (1.55 s → 7.22 s) and inverted-U peak pupillary response (`-0.0446 → +0.0255 → -0.0135`) independently of sequential task presentation order.

## 5. Ethics, Consent & Privacy
No new human-subject data were collected in this session. Per Project Pack 8, any future in-house webcam collection (10–15 participants) requires prior institutional IRB/ethics approval and written informed consent, with all video kept strictly local and never committed to Git or redistributed in archives.
