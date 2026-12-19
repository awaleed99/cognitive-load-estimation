# Data Directory Documentation

This project evaluated **three open-access, properly licensed Pupil Labs Core eye-tracking datasets** without downloading or fusing any EEG/ECG/GSR signals (strictly preserving Project Pack 8 scope):

## 1. Primary Benchmark — COLET v3 (`data/processed/colet/`)
- **Title:** *COLET: A dataset for COgnitive workLoad estimation based on eye-tracking*
- **Authors:** Emmanouil Ktistakis, Vasileios Skaramagkas, Dimitris Manousos, Nikolaos S. Tachos, Evanthia Tripoliti, Dimitrios I. Fotiadis, Manolis Tsiknakis (2022)
- **Journal:** *Computer Methods and Programs in Biomedicine*, 106989 (`doi:10.1016/j.cmpb.2022.106989`)
- **Source & License:** Zenodo `7766785` (`COLET_v3.zip`), **CC-BY-4.0**
- **Participants:** 47 subjects × 4 interactive visual-search puzzle tasks = 188 trials (~240 Hz binocular)
- **Signals Used:** 3D spherical pupil diameter (`diameter_3d`, mm — distance/angle-invariant!), gaze coordinates (converted to translation-invariant velocities/accelerations/dispersions), and explicit Pupil Core blink events.
- **Ground-Truth Cognitive Load:** 3-class task complexity mapping (`Task 1` = Low, `Task 2` = Medium, `Task 3 & 4` = High), independently corroborated by NASA-RTLX ratings (`mean` 19.4 → 28.7 → 45.0 / 51.9; `mental` 25.5 → 36.1 → 66.8 / 72.6).
- **Zero-Leakage Guarantee:** All `Task-1` baseline references, tracker `confidence` shortcuts, raw absolute `(x, y)` coordinates, and variable-length trial durations were **excluded** from v2 model inputs. Per-subject normalization uses ONLY the subject's unlabeled stream statistics (`mean`/`std`) with zero label access.

## 2. Secondary Benchmark (Cross-Dataset Check) — OpenNeuro `ds007169` (`data/raw/ds007169/`)
- **Title:** *Multimodal Cognitive Workload n-back Task, 4 Difficulties* (v1.0.5)
- **Authors:** Matthew Barras & Liam Booth
- **DOI & License:** `doi:10.18112/openneuro.ds007169.v1.0.5`, **CC0**
- **Participants:** 18 QC-passed subjects (`sub-013`, `sub-017` excluded by dataset authors), ~249.1 Hz Pupil Core, 170.1 s × 4 blocks (`1-back`..`4-back`)
- **Role:** Used for initial pipeline verification and cross-dataset difficulty reporting (single-modality uncalibrated 3-class ceiling ~42% raw / ~58% calibrated due to 2D ellipse blowups and headset drift). EEG/ECG files were never downloaded.

## 3. Randomized-Order Reference — OpenNeuro `ds007262` (`data/raw/ds007262/`)
- **Title:** *Cognitive Workload 8-level arithmetic* (v1.1.0)
- **DOI & License:** `doi:10.18112/openneuro.ds007262.v1.1.0`, **CC0**
- **Participants:** 18 QC-passed subjects, randomized trial order across 7 arithmetic difficulty ranges.
- **Role:** Used to verify difficulty-scaled reaction times (1.55 s → 7.22 s) and inverted-U peak pupillary response independently of sequential task ordering.

## Privacy & Ethics
All experimental datasets are de-identified, publicly licensed open-access corpora. Raw `.zip` and `.mat` archives and participant `.tsv` files are excluded from Git via `.gitignore`. No unconsented human-subject data were collected or packaged.
