# Author Response to Peer Review

**Manuscript Title:** Real-Time Cognitive Load Estimation via Eye-Tracking and Joint-Channel PatchTST Transformers  
**Authors:** Abdel Rahman Waleed El Mikaati, Abdallah Salah, Abdallah Osama El Khateeb  
**Initial Review Outcome:** 5.5 / 10 (Borderline Reject; calibrated 4.62)  
**Revision Summary:** We thank the reviewers for a remarkably constructive, precise, and technically fair evaluation. We ran **four new 47-fold LOSO-CV experimental suites** (11 expanded baselines & ablations, 12 causal online normalization configurations, 4 construct-validity/NASA-RTLX probes, and Holm–Bonferroni multiple-comparison adjustments), exported the complete 44-feature dictionary, added an **automated 212-check numeric consistency audit** (`scripts/verify_manuscript_numbers.py`, **0 discrepancies**), and fully revised `reports/manuscript/manuscript.tex` and `reports/manuscript/manuscript.pdf` (8-page IEEEtran).

> **Scientific Integrity Commitment:** Where new experiments exposed limitations or competitive baselines—specifically balanced Random Forest and tuned GBDT parity, the offline-to-causal drop, and weak subjective NASA-RTLX tertile LOSO—we report every number candidly and adjust our claims accordingly.

---

## Response to Major Weaknesses

### Major 1 — Construct Validity: Task Recognition vs. Graded Cognitive Load
> *Reviewer concern:* COLET v3 labels reflect task identity (Task 1–4) with a ~10× blink jump between Tasks 1–2 and Tasks 3–4; models might be learning stimulus-specific signatures rather than load.

**Actions Taken & Evidence Added (`Section V.C`, `Table VII`, `Section VII` Limitation 1):**
1. **Per-task recall (`EXP-ENS-10S`):** Trial recall is 72.3% (Task 1, Low, 34/47), 61.7% (Task 2, Medium, 29/47), **95.7%** (Task 3, High, 45/47), and **97.9%** (Task 4, High, 46/47); window recalls are 60.7%, 51.0%, 90.4%, and 94.5%.
2. **Held-out task-condition transfer (47-fold subject- & task-independent LOSO):**
   - Train `{1, 2, 3}` → Test unseen **Task 4**: **90.40% window / 97.87% trial (46/47)** High recall for Hybrid (91.02% / 97.87% GBDT; 82.79% / 95.74% PatchTST).
   - Train `{1, 2, 4}` → Test unseen **Task 3**: **83.89% window / 95.74% trial (45/47)** High recall for Hybrid (84.77% / 95.74% GBDT; 72.68% / 89.36% PatchTST).
3. **Blink-free 47-fold LOSO (7 channels / 38 features, zero blink inputs):** Hybrid retains **78.16% / 65.47%** window, **83.06% / 71.46%** EMA(0.10), and **78.19% / 72.96%** trial (AUC **0.9015**) — only a 4.35 pp trial Macro-F1 drop vs. full features, showing the ~10× Task 2→3 blink jump is a minority cue, not the driver.
4. **Subjective NASA-RTLX alignment (`N = 188` trials) & tertile LOSO:** Continuous OOF load $\hat{w} = P(\text{Med}) + 2P(\text{High})$ correlates strongly across all trials ($r = +0.604, \rho = +0.610, p < 10^{-19}$ mean; $r = +0.642, \rho = +0.628, p < 10^{-21}$ mental) and *within subject* ($r = +0.703, \rho = +0.709$ mean; **$r = +0.768, \rho = +0.763, p < 10^{-36}$** mental). However, within-regime correlations attenuate sharply (`{1,2}`: $r = +0.170, p = 0.101$ mean; `{3,4}`: $r = +0.213, p = 0.039$ mean, Spearman n.s.), and **pure fold-fitted NASA-RTLX mean tertiles LOSO** drops to **56.91% / 51.76%** trial (AUC 0.6974) Hybrid and **58.51% / 53.64%** (AUC 0.7012) PatchTST (GBDT: 52.13% / 49.82%).
5. **Claim Reframing:** We explicitly reframe the estimator in the Abstract, Discussion, Limitations, and Conclusion as **task-condition cognitive-workload recognition** corroborated group-wise by NASA-RTLX, rather than pure graded subjective load estimation.

---

### Major 2 — Deployable (Causal) Normalization Never Tested
> *Reviewer concern:* Offline per-subject z-scoring uses participant stream statistics $[0, T]$; live deployability requires testing strictly causal normalization with zero future data.

**Actions Taken & Evidence Added (`Section III.B`, `Eq. (1)`, `Table VII`, `Section VII` Limitation 2):**
We executed a complete 47-fold LOSO comparison across 4 normalization regimes × 3 models (12 rows in `results/tables/causal_normalization_ablation.csv`, all priors computed strictly from each fold's 46 training subjects):

| Regime | GBDT 10 s (Win / Trial F1) | PatchTST 10 s (Win / Trial F1) | Hybrid 10 s 1-seed (Win / EMA0.10 / Trial F1, Trial AUC) |
|---|---|---|---|
| **Offline $[0, T]$ (Upper Bound)** | 65.31% / 72.33% | 64.18% / 75.49% | 67.88% / 71.44% / 77.42% (0.9145) |
| **Causal Expanding $[0, t]$ ($\tau = 30\text{ s}$)** | 51.92% / 54.28% | **56.98% / 62.13%** | 55.14% / 58.93% / 58.30% (0.8463) |
| **Fixed 30 s Warm-Up (Task 1 only)** | 33.70% / 30.42% | 45.81% / 41.95% | 34.36% / 33.86% / 30.34% (**0.8511**; PTST **0.8531**) |
| **Cold-Start (0 s, Fold Prior Only)** | 50.37% / 53.05% | 50.25% / 54.37% | 49.94% / 49.70% / 54.81% (0.7743) |

**Key Findings:** Offline $[0, T]$ is now explicitly framed as an **upper bound**. Under zero-retuning causal expanding $[0, t]$, Hybrid drops 12.74 pp window F1 and 19.12 pp trial F1, while **PatchTST outperforms GBDT by +7.85 pp trial F1** (62.13% vs. 54.28%). Crucially, Fixed 30 s Warm-Up retains **0.8511–0.8531 AUC** but collapses F1 because Task 1 shifts subsequent tasks across the $z = 0$ decision boundary, pinpointing threshold re-centering as the concrete deployability challenge.

---

### Major 3 — Internal Numeric Inconsistencies in Abstract & Ablation Prose
> *Reviewer concern:* Abstract cited `68.9%` vs Table V `68.50%`, `+3.19/+4.02 pp` vs V.B `+5.85/+4.80 pp`, and `76.57%` vs `76.93%`.

**Root Cause & Fix:** Those earlier discrepancies mixed preliminary 10-fold `gkf10` screening numbers with final 47-fold LOSO numbers.
- All ablations (`Raw vs. Subj. z`, `RevIN ON vs. OFF`, `Channel-Indep. vs. Joint-Channel`, `No-Blink`) were **re-run cleanly on the exact same 47-fold LOSO-CV split** (`Table VII`):
  - GBDT 1 s Raw → Subj. `z`: `61.93% / 50.97%` → **`68.50% / 57.40%`** (+6.57 pp Acc / +12.03 pp trial F1; `68.9%` removed).
  - GBDT 10 s Raw → Subj. `z`: `70.58% / 54.36%` → **`79.20% / 65.30%`** (+8.62 pp Acc / +13.33 pp trial F1).
  - PatchTST 10 s RevIN ON → OFF: `68.81% / 47.99%` win, `55.85% / 41.70%` trial → **`74.81% / 64.45%`** win, **`81.38% / 76.93%`** trial (**+35.23 pp trial F1**).
  - PatchTST 10 s CI → Joint-Ch: `70.03% / 60.36%` win, `75.53% / 72.04%` trial → **`74.81% / 64.45%`** win, **`81.38% / 76.93%`** trial (**+4.78 pp win Acc / +4.09 pp win F1 / +5.85 pp trial Acc / +4.89 pp trial F1**).
- Added **`scripts/verify_manuscript_numbers.py`**, which runs **212 automated checks** directly comparing `manuscript.tex` against all CSV/JSON artifacts in `results/tables/` and explicitly guards against all 4 forbidden stale tokens (`68.9%`, `+3.19`, `+4.02`, `76.57%`). **Result: `PASS: 0 discrepancies`**.

---

## Response to Minor, Trivial & Nice-to-Have Points

| Item | Reviewer Point | Resolution & Location |
|---|---|---|
| **Minor 1** | Thin baseline set & asymmetric tuning budget | Added 6 matched 47-fold LOSO baselines in **`Table V`** (`results/tables/expanded_baselines_and_ablations.csv`): **Pupil/LHIPA-Only GBDT** (13 feat: 67.55% / 57.02% trial), **RBF-SVM** (77.66% / 72.15%), **Balanced Random Forest** (**82.98% / 78.59%**, AUC 0.9136), **29-config `gkf10`-tuned GBDT** (81.91% / 77.31%, AUC 0.9123), **matched-param 1D ResCNN** (77.6K params: 79.26% / 74.26%), **2-layer BiLSTM** (56.6K params: 79.79% / 75.00%), and **Hybrid PTSTx3 + Tuned GBDT** (81.91% / 77.24%, highest trial AUC **0.9182**, EMA0.10 F1 **73.08%**). Reported candidly with significance tests. |
| **Minor 2** | `41` vs `44` features unexplained | Exact equation added in **`Section III.B`**: `41` base − `6` dropped shortcut/raw-scale columns + `9` v2 stream-normalized features = **`44` features**. Full table exported at **`results/tables/feature_dictionary_44.csv`**. |
| **Minor 3** | 70% acceptance threshold unjustified | Justified in **`Section IV`**: >2× three-class chance (33.3%) and aligned with Appel et al. [11] (70.4% online cross-subject benchmark). |
| **Minor 4** | No multiple-comparison correction | Added **Holm–Bonferroni** adjustment in **`Section V.D`** (`results/tables/paired_statistical_tests.json`). All 4 primary `EXP-ENS-10S vs EXP-GBDT-10S` levels survive ($p_t^{\text{H}} \le 0.0071$, $p_w^{\text{H}} \le 0.0256$). For `PTST vs GBDT` trial ($m=3$), 1 s survives ($p_t^{\text{H}}=0.0120$), while 3 s/10 s become marginal ($p_t^{\text{H}}=0.0850$). |
| **Minor 5** | Three-dataset framing overstates secondary audits | Revised Abstract, `Section III.A`, `Table II`, and Limitation 3 to designate **COLET v3** explicitly as the *single primary benchmark*, and `ds007169`/`ds007262` strictly as *secondary diagnostic audits*. |
| **Trivial 1** | Missing `EMA(0.10)` for 1 s/3 s in Table V | Backfilled and populated **all 4 missing `EMA(0.10)` cells** in **`Table V`** (`EXP-GBDT-1S`: 74.74%/61.84%, `3S`: 78.04%/65.90%, `EXP-PTST-1S`: 73.48%/63.85%, `3S`: 77.03%/67.60%). |
| **Trivial 2** | `"0/94 (trial)"` phrasing clarity | Replaced with `"0 out of 94 High-load trials misclassified as Medium"` in `Section V.A`. |
| **Nice 1** | Code/data availability + 44-feature dictionary | Added **`Data and Code Availability`** section linking `https://github.com/awaleed99/cognitive-load-estimation`, DOIs/licenses for all 3 datasets, and `results/tables/feature_dictionary_44.csv`. |
| **Nice 2** | Situate vs. Ktistakis et al. [7] COLET numbers | Added direct comparison in **`Section II.B`** noting Ktistakis et al.'s ~88% binary low/high result under their original task protocol vs. our harder 3-class zero-leakage LOSO setting. |

---

## Reproducibility & Verification Checklist
- `scripts/verify_manuscript_numbers.py`: **212/212 PASS (0 discrepancies)**.
- `tectonic -X compile reports/manuscript/manuscript.tex`: **8-page IEEEtran PDF, 0 errors, 0 undefined citations/references**, visually inspected page-by-page.
- `pytest tests/test_pipeline.py -v`: Verified after final updates.
