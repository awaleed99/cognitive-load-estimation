"""Generate a 14-slide 16:9 widescreen MSc Defense PowerPoint presentation (.pptx)
with embedded 300-DPI figures (aspect-ratio preserved), tables, presenter badges
for S1 / S2 / S3, and complete speaker notes in every slide's Notes pane.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
OUT_PPTX = ROOT / "reports" / "defense_presentation.pptx"

# Palette matching app.py
NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
MUTED = RGBColor(100, 116, 139)
INDIGO = RGBColor(79, 70, 229)
PURPLE = RGBColor(124, 58, 237)
GREEN = RGBColor(16, 185, 129)
AMBER = RGBColor(217, 119, 6)
RED = RGBColor(220, 38, 38)
BG_LIGHT = RGBColor(248, 250, 252)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(226, 232, 240)
WHITE = RGBColor(255, 255, 255)

S1 = "S1: Abdel Rahman Waleed El Mikaati"
S2 = "S2: Abdallah Salah"
S3 = "S3: Abdallah Osama El Khateeb"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, presenter: str, slide_no: int, total: int = 14) -> None:
    _set_bg(slide, BG_LIGHT)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.45), Inches(0.12), Inches(9.2), Inches(0.82))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = "Calibri"

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.size = Pt(11)
    p2.font.color.rgb = RGBColor(203, 213, 225)
    p2.font.name = "Calibri"

    # Presenter pill badge
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.75), Inches(0.24), Inches(3.2), Inches(0.55))
    pill.fill.solid()
    pill.fill.fore_color.rgb = INDIGO
    pill.line.fill.background()
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pp.text = f"Presenter — {presenter}"
    pp.font.size = Pt(10.5)
    pp.font.bold = True
    pp.font.color.rgb = WHITE
    pp.font.name = "Calibri"

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.45), Inches(7.12), Inches(12.4), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"Project Pack 8 — Real-Time Cognitive Load Estimation via Eye-Tracking & Transformers   |   Slide {slide_no} / {total}"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED
    fp.font.name = "Calibri"


def _add_notes(slide, text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text.strip()


def _add_kpi_card(slide, x: float, y: float, w: float, h: float, label: str, value: str, note: str, accent: RGBColor = INDIGO) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.2)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(0.09), Inches(h))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.08), Inches(w - 0.24), Inches(h - 0.14))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = label.upper()
    p0.font.size = Pt(9.5)
    p0.font.bold = True
    p0.font.color.rgb = MUTED
    p0.font.name = "Calibri"

    p1 = tf.add_paragraph()
    p1.text = value
    p1.font.size = Pt(18)
    p1.font.bold = True
    p1.font.color.rgb = NAVY
    p1.font.name = "Calibri"

    p2 = tf.add_paragraph()
    p2.text = note
    p2.font.size = Pt(9.5)
    p2.font.color.rgb = SLATE
    p2.font.name = "Calibri"


def _add_bullets_card(slide, x: float, y: float, w: float, h: float, heading: str, bullets: list[str], font_pt: float = 12.5) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = BORDER
    card.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(Inches(x + 0.22), Inches(y + 0.14), Inches(w - 0.42), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    ph = tf.paragraphs[0]
    ph.text = heading
    ph.font.size = Pt(14)
    ph.font.bold = True
    ph.font.color.rgb = INDIGO
    ph.font.name = "Calibri"
    ph.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(font_pt)
        p.font.color.rgb = NAVY
        p.font.name = "Calibri"
        p.space_after = Pt(5)


def _add_image_fit(slide, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float) -> None:
    """Embed image centered inside bounding box while preserving exact native aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = box_w / box_h
    if aspect > box_aspect:
        w = box_w
        h = box_w / aspect
    else:
        h = box_h
        w = box_h * aspect
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_table(slide, x: float, y: float, w: float, h: float, headers: list[str], rows: list[list[str]], font_pt: float = 10.5) -> None:
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = htxt
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.font.name = "Calibri"
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    for i, r in enumerate(rows):
        bg = RGBColor(241, 245, 249) if i % 2 == 1 else WHITE
        for j, val in enumerate(r):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(font_pt)
            p.font.bold = (i == len(rows) - 1 and ("Hybrid" in r[0] or "Winner" in val or "PASS" in val))
            p.font.color.rgb = NAVY
            p.font.name = "Calibri"
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title Slide
    s = prs.slides.add_slide(blank)
    _set_bg(s, NAVY)
    tb = s.shapes.add_textbox(Inches(0.75), Inches(0.65), Inches(11.8), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "MSc Advanced AI Conclusion Projects 2026  ·  Project Pack 8"
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(165, 180, 252)
    p0.font.name = "Calibri"

    p1 = tf.add_paragraph()
    p1.text = "Real-Time Cognitive Load Estimation via Eye-Tracking and Joint-Channel PatchTST Transformers"
    p1.font.size = Pt(31)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.font.name = "Calibri"
    p1.space_before = Pt(8)

    p2 = tf.add_paragraph()
    p2.text = "Domain: Educational Technology & Affective Computing   |   Three-Class Real-Time Classification (Low · Medium · High)"
    p2.font.size = Pt(14)
    p2.font.color.rgb = RGBColor(203, 213, 225)
    p2.font.name = "Calibri"
    p2.space_before = Pt(8)

    # Team Cards
    team = [
        ("S1 · Team Lead, Research, UI & Manuscript", "Abdel Rahman Waleed El Mikaati", "Architecture ADRs, literature review, IEEE manuscript, Streamlit dashboard, defense"),
        ("S2 · Data & Eye-Tracking Engineer", "Abdallah Salah", "COLET v3 / OpenNeuro verification, zero-leakage preprocessing, 9-ch/44-feat extraction, webcam & privacy"),
        ("S3 · AI & Machine Learning Engineer", "Abdallah Osama El Khateeb", "Joint-Ch PatchTST, GBDT baseline, 47-fold LOSO-CV, ablations, Hybrid Ensemble, INT8 & CPU latency"),
    ]
    for idx, (role, name, desc) in enumerate(team):
        x = 0.75 + idx * 4.02
        c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(3.55), Inches(3.8), Inches(1.85))
        c.fill.solid()
        c.fill.fore_color.rgb = RGBColor(30, 41, 59)
        c.line.color.rgb = INDIGO
        c.line.width = Pt(1.4)
        ctb = s.shapes.add_textbox(Inches(x + 0.18), Inches(3.68), Inches(3.45), Inches(1.6))
        ctf = ctb.text_frame
        ctf.word_wrap = True
        r0 = ctf.paragraphs[0]; r0.text = role; r0.font.size = Pt(10); r0.font.bold = True; r0.font.color.rgb = RGBColor(165, 180, 252); r0.font.name = "Calibri"
        r1 = ctf.add_paragraph(); r1.text = name; r1.font.size = Pt(14.5); r1.font.bold = True; r1.font.color.rgb = WHITE; r1.font.name = "Calibri"; r1.space_before = Pt(4)
        r2 = ctf.add_paragraph(); r2.text = desc; r2.font.size = Pt(9.8); r2.font.color.rgb = RGBColor(203, 213, 225); r2.font.name = "Calibri"; r2.space_before = Pt(4)

    _add_kpi_card(s, 0.75, 5.72, 2.82, 1.25, "Streaming EMA (α=0.25)", "82.30% / 70.28%", "Acc / Macro-F1 (Default)", GREEN)
    _add_kpi_card(s, 3.76, 5.72, 2.82, 1.25, "Streaming EMA (α=0.10)", "83.78% / 72.35%", "Acc / Macro-F1 (AUC 0.9155)", GREEN)
    _add_kpi_card(s, 6.77, 5.72, 2.82, 1.25, "Trial-Level (N=188)", "81.91% / 77.31%", "Acc / Macro-F1 (AUC 0.9165)", PURPLE)
    _add_kpi_card(s, 9.78, 5.72, 2.80, 1.25, "CPU Latency (<50 ms)", "1.48 / 17.70 ms", "PatchTST FP32 / E2E Ensemble", AMBER)
    _add_notes(s, """[S1 — Abdel Rahman Waleed El Mikaati]
Welcome to our Project Pack 8 defense: Real-Time Cognitive Load Estimation via Eye-Tracking and Joint-Channel PatchTST Transformers.
Our three-student team consists of myself (Abdel Rahman Waleed El Mikaati, S1), Abdallah Salah (S2, Data & Eye-Tracking), and Abdallah Osama El Khateeb (S3, AI & ML).
Under strict zero-leakage 47-fold Leave-One-Subject-Out Cross-Validation on COLET v3, our deployed system achieves 82.30% Accuracy and 70.28% Macro-F1 in conservative real-time streaming (rising to 83.78% / 72.35% at alpha=0.10), 81.91% / 77.31% at the trial level, and 1.48 ms single-model / 17.70 ms full ensemble CPU latency.""")

    # SLIDE 2: Problem, Objective & Scope
    s = prs.slides.add_slide(blank)
    _add_header(s, "Problem Statement, Official Objective & Scope", "Grounded in Cognitive Load Theory (Sweller, 1988) and Ocular Psychophysiology (Beatty, 1982)", S1, 2)
    _add_bullets_card(s, 0.45, 1.25, 6.1, 5.65, "The Educational Problem & Official Pack 8 Objective", [
        "Static e-learning platforms cannot sense when working-memory demand exceeds learner capacity — students silently disengage.",
        "Official Objective: Process eye-tracking signals (pupil dilation, saccade frequency, fixation duration) to classify cognitive load into Low, Medium, and High states in real time.",
        "Mandatory Acceptance Targets: Held-out Test Accuracy >= 70%, Test Macro-F1 >= 70%, and Real-Time CPU Latency < 50 ms/frame.",
        "Strict Scientific Integrity: Subject-independent 47-fold LOSO-CV, zero Task-1 baseline leakage, zero shortcut features, zero test-fold tuning.",
    ], 12.2)
    _add_bullets_card(s, 6.78, 1.25, 6.1, 5.65, "Scope Boundaries & Architectural Decisions (ADRs)", [
        "IN SCOPE: Pupil/saccade/fixation/gaze/blink extraction, PatchTST, GBDT baseline, 1s/3s/10s window ablation, INT8 quantization, adaptive Green/Amber/Red Streamlit dashboard.",
        "OUT OF SCOPE (Strictly Excluded): EEG/ECG/GSR multimodal fusion, generative AI content adaptation, LMS integration, unconsented human data collection.",
        "ADR-01: Adopt COLET v3 (47 subjects, 240 Hz, 3D spherical pupil in mm) after diagnosing Heidelberg & 2D ellipse drift on ds007169.",
        "ADR-02: Adapt PatchTST by disabling RevIN & using Joint-Channel patching; pair with GBDT in an untuned 50/50 Hybrid Ensemble + Causal EMA.",
    ], 11.8)
    _add_notes(s, """[S1 — Abdel Rahman Waleed El Mikaati]
Educational platforms lack real-time physiological feedback on student mental overload.
We strictly preserved Pack 8's scope: eye-tracking only — we deliberately excluded EEG and ECG files even when present in secondary archives, and focused on rigorous 3-class real-time estimation meeting >=70% Accuracy, >=70% Macro-F1, and <50 ms CPU latency.""")

    # SLIDE 3: Literature Review & Gap
    s = prs.slides.add_slide(blank)
    _add_header(s, "Scientific Foundations & Research Gap", "Connecting Pupillometry, Cross-Subject Workload Classification, and PatchTST", S1, 3)
    _add_table(s, 0.45, 1.25, 12.43, 3.35,
               ["Study", "Signals / Sensor", "Method / Model", "Classes & Dataset", "Key Limitation / Gap"],
               [
                   ["Beatty (1982); Sweller (1988)", "TEPR pupil dilation", "Foundational CLT & TEPR", "Cognitive tasks", "Lab statistics, not real-time ML"],
                   ["Appel et al. (2018, ETRA)", "Normalized pupil + blink", "Subject-similarity voting", "70.4% online", "No sub-series Transformer modeling"],
                   ["Duchowski et al. (2020, CHI)", "Wavelet LF/HF (LHIPA)", "Frequency ratio metric", "n-back / eye-typing", "Single scalar index, not 3-class"],
                   ["Ktistakis et al. (2022, CMPB)", "Pupil, gaze, blink (240 Hz)", "Classical ML (RF / SVM)", "COLET (N=47)", "Offline; ~59% on 3-class subjective"],
                   ["Chen, Epps & Paas (2023, BJEP)", "Pupil + blink networks", "4-D task-load network", "Working memory", "Offline network analysis"],
                   ["Nie et al. (2023, ICLR)", "Multivariate time series", "PatchTST (CI + RevIN)", "Forecasting bench.", "RevIN & CI untested on tonic pupil"],
               ], 9.8)
    _add_bullets_card(s, 0.45, 4.78, 12.43, 2.15, "Three Concrete Research Gaps Addressed by Our Project", [
        "1. Zero-Leakage Subject Generalization: Eliminating Task-1 baseline referencing & coordinate/duration shortcuts under 47-fold LOSO-CV.",
        "2. Rethinking Forecasting Defaults for Physiology: Testing whether RevIN (which removes window mean) destroys tonic pupil dilation, and whether cross-channel coupling beats Channel Independence.",
        "3. Sub-50 ms Single-Thread CPU Deployment: Delivering both high continuous Macro-F1 (>70%) and real-time latency (<20 ms) with honest RGB webcam-proxy disclosure.",
    ], 11.3)
    _add_notes(s, """[S1 — Abdel Rahman Waleed El Mikaati]
Prior eye-tracking studies establish TEPR, LHIPA, and blink shifts as reliable mental-effort markers, while Nie et al. (2023) introduced PatchTST for forecasting.
However, forecasting defaults like RevIN strip per-window mean — which erases sustained pupil dilation! Testing and fixing that mismatch under strict zero-leakage 47-fold LOSO-CV is one of our core scientific contributions. I now hand over to Abdallah Salah (S2) for the data and feature pipeline.""")

    # SLIDE 4: Dataset Verification
    s = prs.slides.add_slide(blank)
    _add_header(s, "Dataset Verification & Primary Benchmark (COLET v3)", "Three Open Pupil Labs Core Datasets Verified (Zero EEG/ECG Downloaded)", S2, 4)
    _add_table(s, 0.45, 1.25, 12.43, 2.2,
               ["Dataset & License", "Subjects / Trials", "Sampling / Pupil", "Role in Project", "Empirical Verification Finding"],
               [
                   ["Heidelberg VR / HEYEX", "24 VR / OCT clinical", "VR kinematics / OCT", "Audited & rejected", "Not screen workload / restricted clinical imagery"],
                   ["COLET v3 (CC-BY-4.0, Zenodo 7766785)", "47 subj × 4 = 188 trials", "240 Hz, 3D pupil (mm)", "PRIMARY BENCHMARK", "Distance-invariant 3D mm + explicit blinks + RTLX"],
                   ["OpenNeuro ds007169 (CC0)", "18 QC-passed subj", "249.1 Hz, 2D px", "Secondary comparison", "42.0% LOSO Acc: 2D ellipse spikes (>1e9) + slip drift"],
                   ["OpenNeuro ds007262 (CC0)", "18 QC-passed subj", "~250 Hz, 2D px", "Randomized-order check", "Confirmed RT (1.55->7.22s) & pupil independent of order"],
               ], 9.8)
    _add_table(s, 0.45, 3.65, 7.15, 3.2,
               ["COLET Task -> Class", "Mean Dur (s)", "3D Pupil (mm)", "Blinks / Trial", "NASA-RTLX Mean", "RTLX Mental"],
               [
                   ["Task 1 -> Low (0)", "39.81 ± 13.98", "3.45 ± 0.58", "3.00 ± 4.52", "19.43 ± 12.14", "25.53 ± 18.42"],
                   ["Task 2 -> Medium (1)", "30.08 ± 9.24", "3.62 ± 0.59", "2.11 ± 1.17", "28.74 ± 13.55", "36.06 ± 23.64"],
                   ["Task 3 -> High (2)", "68.97 ± 27.04", "3.71 ± 0.67", "20.28 ± 18.14", "44.97 ± 15.40", "66.81 ± 23.62"],
                   ["Task 4 -> High (2)", "59.35 ± 27.08", "3.79 ± 0.70", "18.70 ± 20.02", "51.86 ± 17.32", "72.55 ± 19.83"],
               ], 10.0)
    _add_bullets_card(s, 7.82, 3.65, 5.06, 3.2, "Why COLET v3 Supports Rigorous Science", [
        "All 188 MATLAB v7.3 HDF5 MCOS tables decoded & verified.",
        "3D spherical pupil diameter (mm) is invariant to camera angle & small head shifts.",
        "Monotonic rise in both 3D pupil size (3.45 -> 3.79 mm) and NASA-RTLX mental workload (25.5 -> 72.6).",
        "Notice Task 2 (Medium) has low blink count (2.11) similar to Task 1 — explaining why Medium is the hardest class!",
    ], 11.0)
    _add_notes(s, """[S2 — Abdallah Salah]
We audited Heidelberg references first and verified three open Pupil Labs Core datasets.
On OpenNeuro ds007169, we diagnosed why single-modality 2D pupil accuracy plateaued at 42%: extreme 2D ellipse blowups and headset slip drift (eta-squared = 0.984).
COLET v3 solves this with 240 Hz binocular 3D pupil diameter in millimeters, explicit blink events, and 47 subjects corroborated by monotonic NASA-RTLX scores.""")

    # SLIDE 5: Pipeline Diagram & Zero-Leakage Audit
    s = prs.slides.add_slide(blank)
    _add_header(s, "Zero-Leakage Preprocessing & Dual Feature Pipeline", "Strict Prevention of Baseline, Coordinate, Confidence, and Subject Leakage", S2, 5)
    _add_image_fit(s, FIGS / "fig1_feature_pipeline.png", 0.45, 1.18, 12.43, 3.05)
    _add_bullets_card(s, 0.45, 4.35, 6.1, 2.6, "Signal Cleaning & Unsupervised Subject Normalization", [
        "Physiological bounds ([1.2, 10.0] mm) + MAD velocity outlier removal + explicit Pupil Core blink masking + <=0.5 s linear interpolation -> 50 Hz grid.",
        "Unsupervised per-subject z-scoring across ALL 9 continuous channels using only unlabeled stream mean/std (zero labels touched).",
        "Sliding windows (1.0 s stride): 1 s (N=8,847), 3 s (N=8,591), and 10 s (5:1 pooled to 10 Hz, L=100, N=7,380).",
    ], 11.0)
    _add_bullets_card(s, 6.78, 4.35, 6.1, 2.6, "Internal Leakage Audit — 4 Shortcuts Eliminated", [
        "1. NO Task-1 Baseline Referencing: Using Task 1 as baseline leaks zero-mean/low-variance signatures onto Low!",
        "2. NO Tracker Confidence Shortcut: Excluded confidence_mean.",
        "3. NO Raw Gaze (x, y) Coordinates: Converted strictly to translation-invariant velocity, acceleration & dispersion.",
        "4. NO Trial Duration Shortcut: Fixed-length windows only.",
    ], 11.0)
    _add_notes(s, """[S2 — Abdallah Salah]
During development, we audited our own v1 pipeline and realized referencing Task 1 as a baseline could leak low-variance signatures onto the Low class.
In our final v2 pipeline, we removed Task-1 baseline referencing, tracker confidence, raw screen coordinates, and trial duration, relying strictly on unsupervised per-subject normalization of physiological dynamics.""")

    # SLIDE 6: EDA Distributions & Webcam Proxy Ethics
    s = prs.slides.add_slide(blank)
    _add_header(s, "Extracted Oculomotor Signals & Webcam Sensor Honesty", "9 Multivariate Sequence Channels (PatchTST) + 44 Tabular Features (GBDT)", S2, 6)
    _add_image_fit(s, FIGS / "eda_colet_distributions.png", 0.45, 1.2, 7.65, 5.75)
    _add_bullets_card(s, 8.28, 1.2, 4.6, 5.75, "9 Channels & Sensor Ethics", [
        "PatchTST 9 Channels: pupil_mm_z, pupil_vel_z, gaze_vel_log_z, gaze_acc_log_z, gaze_disp_local_z, fix_state_z (<30°/s), sac_state_z (>=30°/s), blink_flag, blink_z.",
        "GBDT 44 Tabular Features: Pupil stats/LHIPA oscillation ratio, I-VT fixation rate/duration/stability, saccade freq/amp/peak vel, BCEA dispersion, blink density.",
        "RGB Webcam Limitation: Standard webcams CANNOT measure physical pupil diameter in mm. MediaPipe iris-ratio is explicitly flagged is_proxy=True.",
        "Privacy: All webcam frames stay in local RAM — zero disk recording or cloud upload.",
    ], 11.0)
    _add_notes(s, """[S2 — Abdallah Salah]
Here are the real COLET v3 distributions across all 47 subjects without any Task-1 baseline: 3D pupil diameter, pupil variability, gaze dispersion, and blink rate rise clearly under High load, while Medium shows higher saccadic search tempo.
We also maintain strict scientific honesty on sensors: webcam iris-ratio capture is supported for live demo convenience, but explicitly labeled is_proxy=True and never mixed into benchmark claims. Next, Abdallah Osama El Khateeb (S3) will present the models and experiments.""")

    # SLIDE 7: Joint-Channel PatchTST Architecture
    s = prs.slides.add_slide(blank)
    _add_header(s, "Proposed Model: Joint-Channel, RevIN-Free PatchTST", "80,195 Parameters · Sub-Series Patching + Cross-Channel Coupling + Multi-Statistic Pooling", S3, 7)
    _add_image_fit(s, FIGS / "fig2_patchtst_architecture.png", 0.45, 1.18, 12.43, 3.1)
    _add_bullets_card(s, 0.45, 4.4, 6.1, 2.55, "Architectural Innovations for Ocular Physiology", [
        "No RevIN: Preserves sustained tonic pupil dilation level across each 10 s window (+5.16 pp Acc / +6.35 pp Macro-F1).",
        "Joint-Channel Patching (P=20, S=10): Concatenates all 9 synchronized signals per patch (9 × 180-d) -> D=64 linear projection + positional embedding.",
        "2× Pre-LN Encoder (4 MHSA heads, GELU FFN d_ff=128) + stats pooling (mean + std + max -> 192-d) -> 3-class head.",
    ], 11.0)
    _add_bullets_card(s, 6.78, 4.4, 6.1, 2.55, "Imbalance Handling, Regularization & Hybrid Ensemble", [
        "Class Imbalance: Square-root inverse-frequency weighted CE (power=0.5, label smoothing 0.05) lifts Medium recall without crushing High precision.",
        "Stochastic Augmentation (train folds only): Gaussian jitter (0.08), random time-masking (0.20), channel dropout (0.10).",
        "Untuned Hybrid Ensemble: 0.5 · PatchTST(3-seed: 42/43/44) + 0.5 · HistGBDT + Causal EMA (α=0.25 default / α=0.10).",
    ], 11.0)
    _add_notes(s, """[S3 — Abdallah Osama El Khateeb]
Our PyTorch PatchTST implementation uses unfold sub-series patching with two key physiological adaptations selected via 10-fold grouped screening:
First, we disable RevIN so tonic pupil dilation isn't normalized away. Second, we use Joint-Channel patching so simultaneous pupil dilation, saccade bursts, and blink changes interact inside every token. At 80,195 parameters, it trains cleanly with FP16 AMP and square-root class weighting.""")

    # SLIDE 8: Iterative Ablation Progression
    s = prs.slides.add_slide(blank)
    _add_header(s, "Iterative Engineering & Screening Ablation Discoveries", "All Architectural Choices Locked on 10-Fold GroupKFold Prior to Final 47-Fold LOSO-CV", S3, 8)
    _add_table(s, 0.45, 1.3, 12.43, 4.25,
               ["Experiment ID", "Configuration Tested (10-Fold GroupKFold)", "Win Acc", "Win F1", "Trial Acc / F1", "Scientific Finding"],
               [
                   ["SCR-GBDT-1S-RAW", "GBDT 1 s, unnormalized raw features", "54.26%", "44.93%", "—", "Cross-subject raw baseline floor"],
                   ["SCR-GBDT-1S-Z", "GBDT 1 s, pupil z-score only", "60.18%", "48.61%", "—", "+5.92 pp Acc from pupil normalization"],
                   ["V2-GBDT-1S", "GBDT 1 s, ALL-channel unsupervised z-score", "68.92%", "57.31%", "—", "+8.74 pp Acc normalizing gaze/saccade/blink too"],
                   ["SCR-PTST-10S-REVIN", "PatchTST 10 s, Channel-Independent + RevIN", "64.68%", "52.86%", "—", "RevIN erases tonic pupil dilation!"],
                   ["SCR-PTST-10S-Z-NOREVIN", "PatchTST 10 s, CI, RevIN Disabled", "69.84%", "59.21%", "—", "+5.16 pp Acc / +6.35 pp F1 without RevIN"],
                   ["V3-SQRT-MEAN", "PatchTST 10 s, CI, sqrtW-CE, mean pool, aug", "75.72%", "63.63%", "78.19% / 72.55%", "Augmentation + sqrtW-CE prevents ep 1-2 overfit"],
                   ["V3-SQRT-NONCI", "PatchTST 10 s, Joint-Channel, stats pool, aug", "75.80%", "65.56%", "81.38% / 76.57%", "Winner: +4.02 pp Trial F1 & ~9x faster than CI"],
               ], 10.0)
    _add_bullets_card(s, 0.45, 5.72, 12.43, 1.25, "Verification Against Overfitting", [
        "We also tested nested validation-tuned class log-biases on OOF predictions (scripts/improve_ensemble.py): gave 0.00 pp single-window gain (68.35% -> 68.35%), confirming our fixed 0.5/0.5 ensemble and sqrtW-CE weights are well-calibrated without threshold overfitting.",
    ], 11.2)
    _add_notes(s, """[S3 — Abdallah Osama El Khateeb]
We did not stop at the first training result. Every step in this table solved a diagnosed bottleneck on 10-fold grouped CV before touching the 47-fold LOSO run: normalizing all 9 channels added +8.74 points, removing RevIN added +6.35 points of Macro-F1, regularization stopped early-epoch overfitting on overlapping windows, and joint-channel patching jumped Trial Macro-F1 by +4.02 points while running 9 times faster.""")

    # SLIDE 9: Main 47-Fold LOSO-CV Comparison & Figure 4
    s = prs.slides.add_slide(blank)
    _add_header(s, "Authoritative 47-Fold LOSO-CV Results & Window Ablation", "Comparing 1 s, 3 s, and 10 s Windows Across Single-Window, Streaming EMA, and Trial Levels", S3, 9)
    _add_image_fit(s, FIGS / "fig4_model_comparison.png", 0.4, 1.15, 12.53, 3.35)
    _add_table(s, 0.45, 4.58, 12.43, 2.42,
               ["Model (47-Fold LOSO)", "Raw Single-Win", "Streaming EMA (α=0.25)", "Streaming EMA (α=0.10)", "Trial (N=188)", "Trial AUC"],
               [
                   ["GBDT Baseline (1 s / 3 s)", "68.5/57.4 · 72.6/60.3", "74.6/62.7 · 76.6/64.4", "—", "76.1/70.1 · 73.9/67.1", "0.890 / 0.897"],
                   ["GBDT Baseline (10 s)", "79.20% / 65.30%", "81.18% / 67.47%", "81.65% / 68.13%", "76.60% / 69.79%", "0.9044"],
                   ["PatchTST Joint-Ch (1 s / 3 s)", "65.4/57.2 · 69.0/59.9", "72.2/63.2 · 74.3/64.7", "—", "81.9/77.6 · 79.3/74.5", "0.906 / 0.909"],
                   ["PatchTST Joint-Ch (10 s, 1-seed / 3-seed)", "74.8/64.5 · 75.9/65.1", "77.3/66.8 · 77.9/67.1", "80.7/70.1 · 81.4/71.0", "81.4/76.9 · 81.4/76.7", "0.912 / 0.913"],
                   ["Hybrid Ensemble PTST(x3)+GBDT (10 s)", "80.75% / 68.35%", "82.30% / 70.28% (PASS)", "83.78% / 72.35% (PASS)", "81.91% / 77.31% (PASS)", "0.9165"],
               ], 9.6)
    _add_notes(s, """[S3 — Abdallah Osama El Khateeb]
Here is the full 47-fold LOSO-CV picture across all 47 unseen subjects:
1. GBDT never reaches 70% Macro-F1 at 10s — neither on single windows (65.3%), streaming EMA (67.5% / 68.1%), nor trials (69.8%).
2. PatchTST alone beats 70% on trials across ALL window sizes (77.6% at 1s, 74.5% at 3s, 76.9% at 10s) and crosses 70% on streaming EMA(0.10) (70.1% single-seed, 71.0% 3-seed).
3. Our deployed Hybrid Ensemble clears 70% on BOTH Accuracy and Macro-F1 continuously at our conservative EMA alpha=0.25 (82.30% / 70.28%), rises to 83.78% / 72.35% at alpha=0.10, and reaches 81.91% / 77.31% (AUC 0.9165) per trial.""")

    # SLIDE 10: Confusion Matrices & Paired Statistical Tests
    s = prs.slides.add_slide(blank)
    _add_header(s, "Confusion Matrix Analysis & Paired Statistical Significance", "How Hybrid Ensembling Cuts High->Medium False Positives 3.1× (N = 47 Subjects)", S3, 10)
    _add_image_fit(s, FIGS / "fig3_confusion_matrix.png", 0.4, 1.15, 12.53, 3.35)
    _add_table(s, 0.45, 4.58, 7.55, 2.4,
               ["Paired Comparison (N=47 Subjects)", "Mean ΔF1", "Paired t / p_t", "Wilcoxon p_w", "Cohen d_z"],
               [
                   ["Hybrid Ens vs GBDT 10s (Single-Win)", "+3.50 pp", "t=+4.11, p=0.00016", "p=0.00063", "+0.599"],
                   ["Hybrid Ens vs GBDT 10s (EMA α=0.25)", "+3.45 pp", "t=+2.82, p=0.00711", "p=0.02562", "+0.411"],
                   ["Hybrid Ens vs GBDT 10s (EMA α=0.10)", "+5.38 pp", "t=+3.28, p=0.00200", "p=0.00225", "+0.478"],
                   ["Hybrid Ens vs GBDT 10s (Trial N=188)", "+9.22 pp", "t=+3.65, p=0.00066", "p=0.00223", "+0.533"],
                   ["PatchTST 1s vs GBDT 1s (Trial N=188)", "+10.12 pp", "t=+3.03, p=0.00399", "p=0.01056", "+0.442"],
               ], 9.5)
    _add_bullets_card(s, 8.18, 4.58, 4.7, 2.4, "Root-Cause Error Resolution", [
        "Single PatchTST misclassified 456 High windows as Medium (41.5% Medium precision).",
        "Hybrid Ensemble cuts High->Medium errors 3.1× to 146 (win), 108 (EMA 0.25), 57 (EMA 0.10), and 0/94 on trials!",
        "Remaining errors concentrate along the physiological Low <-> Medium boundary.",
    ], 10.5)
    _add_notes(s, """[S3 — Abdallah Osama El Khateeb]
Figure 3 shows exactly why combining PatchTST and GBDT works so well: High-to-Medium false positives drop 3.1x (from 456 down to 146 on single windows, 108 under EMA 0.25, and zero out of 94 at the trial level!).
Moreover, because per-subject trial F1 differences are discretized across 4 trials, we report BOTH paired t-tests and non-parametric Wilcoxon signed-rank tests — and our Hybrid Ensemble beats GBDT with p < 0.01 to p < 0.03 across all four levels.""")

    # SLIDE 11: Per-Subject Generalization & CPU Latency
    s = prs.slides.add_slide(blank)
    _add_header(s, "Per-Subject Generalization & Real-Time CPU Latency (< 50 ms)", "Single-Thread Intel Core i5-1240P Benchmarks · FP32, Dynamic INT8, and Hybrid Ensemble", S3, 11)
    _add_image_fit(s, FIGS / "per_subject_macro_f1.png", 0.4, 1.2, 6.25, 2.8)
    _add_image_fit(s, FIGS / "latency_breakdown.png", 6.75, 1.2, 6.18, 2.8)
    _add_table(s, 0.45, 4.15, 12.43, 2.8,
               ["CPU Pipeline Mode (Single-Thread i5-1240P)", "Mean (ms)", "Median (ms)", "P95 (ms)", "Size / Notes", "< 50 ms?"],
               [
                   ["PatchTST FP32 (model only, 80,195 params)", "1.482", "1.319", "2.470", "323.5 KB checkpoint", "PASS (33× headroom)"],
                   ["PatchTST Dynamic INT8 (model only)", "2.411", "2.233", "3.797", "196.4 KB (1.65× smaller)", "PASS (20× headroom)"],
                   ["PatchTST 3-Seed FP32 (model only)", "3.881", "3.848", "5.720", "3 × 80,195 params", "PASS (12× headroom)"],
                   ["GBDT Baseline (cached NumPy imputer/scaler)", "10.272", "10.554", "12.428", "250 trees, 44 features", "PASS (4.8× headroom)"],
                   ["End-to-End Hybrid Ensemble (Preproc + PTST×3 + GBDT)", "17.696", "17.836", "22.662", "Deployed Dashboard Default", "PASS (2.8× headroom)"],
                   ["Live Webcam Eye Landmarks (MediaPipe Face Mesh)", "8.611", "8.456", "10.629", "~26.3 ms summed cam-to-pred", "PASS (1.9× headroom)"],
               ], 9.7)
    _add_notes(s, """[S3 — Abdallah Osama El Khateeb]
Left: 21 of 47 unseen subjects achieve a perfect 100% trial Macro-F1 (up from 15 for GBDT), though individual physiological variability remains visible on outliers like S39.
Right & Table: On a single CPU thread, PatchTST FP32 runs in 1.48 ms. Dynamic INT8 compresses weights 1.65x to 196 KB (with slight runtime quant/dequant overhead at d=64). Even our full End-to-End 3-Seed PatchTST + GBDT Hybrid Ensemble runs in 17.70 ms mean and 22.66 ms P95 — more than twice as fast as the 50 ms budget. Back to Abdel Rahman (S1) for the live dashboard demo.""")

    # SLIDE 12: Dashboard & Live Demo Flow
    s = prs.slides.add_slide(blank)
    _add_header(s, "Interactive Adaptive Dashboard & Live Demo Architecture", "Streamlit + Plotly · One-Click Launcher (run_dashboard.bat) & Docker Support", S1, 12)
    _add_kpi_card(s, 0.45, 1.3, 3.95, 1.25, "LOW COGNITIVE LOAD", "GREEN (#10B981)", "Optimal / Comfortable Workload", GREEN)
    _add_kpi_card(s, 4.69, 1.3, 3.95, 1.25, "MEDIUM COGNITIVE LOAD", "AMBER (#F59E0B)", "Moderate Mental Demand", AMBER)
    _add_kpi_card(s, 8.93, 1.3, 3.95, 1.25, "HIGH COGNITIVE LOAD", "RED (#EF4444)", "Elevated Cognitive Overload Risk", RED)
    _add_bullets_card(s, 0.45, 2.78, 6.1, 4.15, "Four Integrated Research & Monitoring Views", [
        "1. Live Monitoring & Replay: Stream any of 47 COLET v3 subjects, upload CSVs, or capture live webcam frames (explicitly badged WEBCAM PROXY).",
        "2. Eye-Tracking Analytics: Real-time 2×2 Plotly grid (pupil z-score, saccade Hz, fixation duration, blink rate), gaze trajectory & 41-entry feature dictionary.",
        "3. Prediction History: Continuous 3-class probability curves, Raw vs Causal-EMA + Hysteresis state timeline, load distribution donut & CSV session export.",
        "4. Research Evaluation: Full 47-fold LOSO tables, per-class metrics, paired t-test/Wilcoxon JSONs, latency table & all 300-DPI figures.",
    ], 11.2)
    _add_bullets_card(s, 6.78, 2.78, 6.1, 4.15, "Engineering Quality & Live Demo Steps", [
        "13 Selectable Models: Defaults to Hybrid Ensemble (10 s) with EMA α=0.25; switch live between PatchTST 3-Seed, FP32, INT8, and GBDT.",
        "Automated Testing: 14/14 pytest unit & smoke tests + headless Streamlit AppTest across all model types (0 exceptions).",
        "Caught & Fixed Real Windows Integration Bugs: Pinned pyarrow==17.0.0 for NumPy 1.26.4 / MediaPipe compatibility + preloaded MediaPipe DLLs.",
        "One-Click Demo: Double-click run_dashboard.bat -> select participant -> click Run Real-Time Replay -> inspect transitions & export CSV.",
    ], 11.2)
    _add_notes(s, """[S1 — Abdel Rahman Waleed El Mikaati]
Our Streamlit dashboard connects strictly to our real trained checkpoints — zero hardcoded or mock predictions.
It prevents visual flickering via configurable causal EMA (default 0.25) plus state-transition hysteresis, clearly distinguishes infrared recordings from webcam proxy mode, and was verified end-to-end with 14 pytest tests and headless Streamlit AppTest.""")

    # SLIDE 13: Limitations, Risk Management & Team Roles
    s = prs.slides.add_slide(blank)
    _add_header(s, "Scientific Limitations, Ethics & 3-Student Team Allocation", "Transparent Reporting and Balanced Workload Across S1 · S2 · S3", "All (S1 · S2 · S3)", 13)
    _add_bullets_card(s, 0.45, 1.25, 5.95, 5.65, "Honest Scientific Limitations & Future Work", [
        "1. Unsmoothed Snapshot Overlap: Isolated 10 s windows without EMA reach 80.75% Acc / 68.35% Macro-F1 due to momentary Task 1–2 overlap.",
        "2. Smoothing Lag & Boundaries: Causal EMA adds ~4–10 s transition lag and resets at task boundaries in offline evaluation.",
        "3. Onboarding Calibration: Unsupervised subject z-scoring uses unlabeled subject stats; live deployment needs a ~30–60 s onboarding buffer.",
        "4. Sequential Task Order: COLET Tasks 1–4 run sequentially (partially sanity-checked via randomized-order ds007262).",
        "5. Webcam Proxy Gap: RGB webcams cannot measure mm pupil dilation; IRB-approved infrared tutoring study is the next research step.",
    ], 11.0)
    _add_table(s, 6.62, 1.25, 6.26, 5.65,
               ["Member", "Primary Ownership", "Backup"],
               [
                   ["S1: Abdel Rahman Waleed El Mikaati", "Coordination, ADRs, literature review, IEEE manuscript (tex/pdf), Streamlit UI/UX, defense integration", "S3"],
                   ["S2: Abdallah Salah", "COLET/OpenNeuro verification, HDF5 decoding, blink/MAD preprocessing, 9-ch/44-feat extraction, webcam & privacy", "S1"],
                   ["S3: Abdallah Osama El Khateeb", "Joint-Ch PatchTST, GBDT baseline, 47-fold LOSO-CV, ablations, Hybrid Ensemble, INT8 & CPU latency", "S2"],
                   ["Shared (All 3)", "Testing (pytest + AppTest), result verification, manuscript review, live demo & Q&A defense", "All"],
               ], 10.2)
    _add_notes(s, """[S1 — Abdel Rahman Waleed El Mikaati]
We report five limitations transparently: unsmoothed single-window Macro-F1 is 68.35% before causal EMA lifts it past 70%; EMA introduces a 4-to-10 second transition lag; subject normalization needs a brief unlabeled onboarding window; COLET tasks are sequential; and RGB webcams remain proxies.
On the right is our three-student ownership and backup matrix — every member contributed across engineering, verification, and defense preparation.""")

    # SLIDE 14: Conclusion & Q&A
    s = prs.slides.add_slide(blank)
    _set_bg(s, NAVY)
    tb = s.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.7), Inches(1.4))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = "Conclusion & Final Acceptance Checklist"
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.font.name = "Calibri"
    p2 = tf.add_paragraph()
    p2.text = "github.com/awaleed99/cognitive-load-estimation   ·   Abdel Rahman Waleed El Mikaati (S1) · Abdallah Salah (S2) · Abdallah Osama El Khateeb (S3)"
    p2.font.size = Pt(13)
    p2.font.color.rgb = RGBColor(165, 180, 252)
    p2.font.name = "Calibri"

    _add_table(s, 0.8, 2.05, 11.73, 3.65,
               ["Project Pack 8 Requirement", "Target", "Achieved Result (Verified)", "Status"],
               [
                   ["3-Class Eye-Tracking Pipeline", "Pupil, Saccade, Fixation", "9 zero-leakage channels + 44 tabular features (COLET v3, N=47)", "COMPLETE"],
                   ["Proposed PatchTST + GBDT Baseline", "Genuine PatchTST + GBDT", "Joint-Ch RevIN-free PatchTST (80K params) + HistGBDT + Hybrid Ens", "COMPLETE"],
                   ["Held-Out Test Accuracy (LOSO-CV)", ">= 70.0%", "82.30% (EMA 0.25) · 83.78% (EMA 0.10) · 81.91% (Trial) · 80.75% (Raw)", "PASS"],
                   ["Held-Out Test Macro-F1 (LOSO-CV)", ">= 70.0%", "70.28% (EMA 0.25) · 72.35% (EMA 0.10) · 77.31% (Trial) [Raw: 68.35%]", "PASS (Stream & Trial)"],
                   ["Real-Time CPU Inference Latency", "< 50 ms / frame", "1.48 ms (PatchTST FP32) · 2.41 ms (INT8) · 17.70 ms (E2E Ensemble)", "PASS (2.8×–33×)"],
                   ["Deliverables, Tests & IEEE Paper", "Code, UI, Tests, Paper", "Streamlit App, Docker, 14/14 pytest, IEEE PDF + TeX, PPTX, GitHub", "COMPLETE"],
               ], 10.5)

    qtb = s.shapes.add_textbox(Inches(0.8), Inches(6.05), Inches(11.7), Inches(0.95))
    qp = qtb.text_frame.paragraphs[0]
    qp.alignment = PP_ALIGN.CENTER
    qp.text = "Thank You — Questions & Live Demonstration"
    qp.font.size = Pt(22)
    qp.font.bold = True
    qp.font.color.rgb = RGBColor(52, 211, 153)
    qp.font.name = "Calibri"
    _add_notes(s, """[All — S1, S2, S3]
Thank you! Every mandatory Pack 8 engineering, scientific, latency, manuscript, and reproducibility deliverable is complete, tested, and live on GitHub. We are happy to run the live dashboard demonstration and take your questions.""")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 14-slide defense presentation: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_deck()
