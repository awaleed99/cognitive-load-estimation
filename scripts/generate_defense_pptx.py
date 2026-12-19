"""Generate a clean, natural, human-styled 15-slide MSc Defense PowerPoint (.pptx).

Covers all defense sections requested:
  1. Title Slide
  2. Presentation Outline
  3. Problem Statement
  4. Key Challenges in Eye-Tracking Workload Estimation
  5. Literature Review & Gap Analysis Table
  6. Datasets & Leakage-Free Preprocessing
  7. Extracted Eye-Tracking Features & Sensor Limits
  8. Baseline Model: Gradient Boosted Decision Trees (GBDT)
  9. Proposed Model: Joint-Channel PatchTST (+ Hybrid Streaming Ensemble)
 10. Ablation Study (Features, Architecture & Window Length)
 11. Experimental Results (47-Fold LOSO-CV)
 12. Error Analysis (Confusion Matrices) & Statistical Significance
 13. Real-Time CPU Latency & Interactive Dashboard
 14. Discussion & Honest Limitations
 15. Conclusion & Future Work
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

# Clean academic palette (warm white canvas, deep oxford navy, muted slate, subtle teal/blue accents)
INK = RGBColor(23, 32, 48)
SUB_INK = RGBColor(71, 85, 105)
MUTED = RGBColor(115, 128, 148)
ACCENT = RGBColor(30, 64, 175)       # Academic royal navy-blue
ACCENT_SOFT = RGBColor(239, 244, 255)
TEAL = RGBColor(15, 118, 110)
TEAL_SOFT = RGBColor(240, 253, 250)
AMBER_SOFT = RGBColor(254, 243, 199)
AMBER_INK = RGBColor(146, 64, 14)
RED_ACC = RGBColor(185, 28, 28)
GREEN_ACC = RGBColor(21, 128, 61)
CANVAS = RGBColor(252, 252, 253)
WHITE = RGBColor(255, 255, 255)
LINE = RGBColor(218, 224, 235)
ROW_ALT = RGBColor(246, 248, 252)

FONT_HEAD = "Segoe UI"
FONT_BODY = "Calibri"


def _bg(slide, color: RGBColor = CANVAS) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _header(slide, section_tag: str, title: str, page: int, total: int = 15) -> None:
    _bg(slide, CANVAS)

    # Top thin accent strip
    top = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    top.fill.solid()
    top.fill.fore_color.rgb = ACCENT
    top.line.fill.background()

    # Section tag
    tb_tag = slide.shapes.add_textbox(Inches(0.65), Inches(0.24), Inches(10.5), Inches(0.28))
    p0 = tb_tag.text_frame.paragraphs[0]
    p0.text = section_tag.upper()
    p0.font.name = FONT_HEAD
    p0.font.size = Pt(9.5)
    p0.font.bold = True
    p0.font.color.rgb = ACCENT

    # Main slide title
    tb_t = slide.shapes.add_textbox(Inches(0.65), Inches(0.48), Inches(12.0), Inches(0.55))
    tf = tb_t.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.name = FONT_HEAD
    p1.font.size = Pt(23)
    p1.font.bold = True
    p1.font.color.rgb = INK

    # Thin horizontal divider rule
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.10), Inches(12.03), Inches(0.02))
    rule.fill.solid()
    rule.fill.fore_color.rgb = LINE
    rule.line.fill.background()

    # Clean academic footer
    ft_l = slide.shapes.add_textbox(Inches(0.65), Inches(7.08), Inches(9.5), Inches(0.28))
    pl = ft_l.text_frame.paragraphs[0]
    pl.text = "El Mikaati · Salah · El Khateeb   |   Real-Time Cognitive Load Estimation via Eye-Tracking & PatchTST"
    pl.font.name = FONT_BODY
    pl.font.size = Pt(9.5)
    pl.font.color.rgb = MUTED

    ft_r = slide.shapes.add_textbox(Inches(11.3), Inches(7.08), Inches(1.38), Inches(0.28))
    pr = ft_r.text_frame.paragraphs[0]
    pr.alignment = PP_ALIGN.RIGHT
    pr.text = f"{page} / {total}"
    pr.font.name = FONT_BODY
    pr.font.size = Pt(9.5)
    pr.font.bold = True
    pr.font.color.rgb = SUB_INK


def _notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def _box(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    bullets: list[str],
    font_pt: float = 13.0,
    fill_rgb: RGBColor = WHITE,
    border_rgb: RGBColor = LINE,
    title_rgb: RGBColor = INK,
    numbered: bool = False,
) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.03
    rect.fill.solid()
    rect.fill.fore_color.rgb = fill_rgb
    rect.line.color.rgb = border_rgb
    rect.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(Inches(x + 0.24), Inches(y + 0.18), Inches(w - 0.46), Inches(h - 0.30))
    tf = tb.text_frame
    tf.word_wrap = True

    pt = tf.paragraphs[0]
    pt.text = title
    pt.font.name = FONT_HEAD
    pt.font.size = Pt(14.5)
    pt.font.bold = True
    pt.font.color.rgb = title_rgb
    pt.space_after = Pt(8)

    for idx, item in enumerate(bullets, start=1):
        p = tf.add_paragraph()
        prefix = f"{idx}.  " if numbered else "–  "
        if ":" in item and not item.startswith("http"):
            lead, rest = item.split(":", 1)
            r0 = p.add_run()
            r0.text = prefix + lead + ":"
            r0.font.name = FONT_BODY
            r0.font.size = Pt(font_pt)
            r0.font.bold = True
            r0.font.color.rgb = INK
            r1 = p.add_run()
            r1.text = rest
            r1.font.name = FONT_BODY
            r1.font.size = Pt(font_pt)
            r1.font.color.rgb = SUB_INK
        else:
            p.text = prefix + item
            p.font.name = FONT_BODY
            p.font.size = Pt(font_pt)
            p.font.color.rgb = SUB_INK
        p.space_after = Pt(6.5)


def _stat_tile(slide, x: float, y: float, w: float, h: float, big: str, label: str, sub: str, accent: RGBColor = ACCENT) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.04
    rect.fill.solid()
    rect.fill.fore_color.rgb = WHITE
    rect.line.color.rgb = LINE
    rect.line.width = Pt(1.0)

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.14), Inches(w - 0.36), Inches(h - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = big
    p0.font.name = FONT_HEAD
    p0.font.size = Pt(16.5)
    p0.font.bold = True
    p0.font.color.rgb = INK

    p1 = tf.add_paragraph()
    p1.text = label
    p1.font.name = FONT_BODY
    p1.font.size = Pt(11)
    p1.font.bold = True
    p1.font.color.rgb = accent
    p1.space_before = Pt(2)

    p2 = tf.add_paragraph()
    p2.text = sub
    p2.font.name = FONT_BODY
    p2.font.size = Pt(9.8)
    p2.font.color.rgb = MUTED
    p2.space_before = Pt(2)


def _callout(slide, x: float, y: float, w: float, h: float, text: str, bg: RGBColor = ACCENT_SOFT, ink: RGBColor = ACCENT) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    rect.adjustments[0] = 0.05
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.color.rgb = ink
    rect.line.width = Pt(0.9)
    tf = rect.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = FONT_BODY
    p.font.size = Pt(11.5)
    p.font.bold = True
    p.font.color.rgb = ink


def _img_fit(slide, img_path: Path, bx: float, by: float, bw: float, bh: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    asp = iw / ih
    basp = bw / bh
    if asp > basp:
        w, h = bw, bw / asp
    else:
        h, w = bh, bh * asp
    x = bx + (bw - w) / 2.0
    y = by + (bh - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_pt: float = 10.5,
    highlight_last: bool = False,
) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(cw)

    for j, htxt in enumerate(headers):
        c = tbl.cell(0, j)
        c.fill.solid()
        c.fill.fore_color.rgb = INK
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]
        p.text = htxt
        p.font.name = FONT_HEAD
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER

    for i, r in enumerate(rows):
        is_hi = highlight_last and (i == len(rows) - 1)
        bg = ACCENT_SOFT if is_hi else (ROW_ALT if i % 2 == 1 else WHITE)
        for j, val in enumerate(r):
            c = tbl.cell(i + 1, j)
            c.fill.solid()
            c.fill.fore_color.rgb = bg
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.text = val
            p.font.name = FONT_BODY
            p.font.size = Pt(font_pt)
            p.font.bold = is_hi or (j == 0)
            p.font.color.rgb = ACCENT if is_hi else INK
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER


def build() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1 — Title Slide (clean university defense look)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _bg(s, WHITE)
    left_band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.38), Inches(7.5))
    left_band.fill.solid()
    left_band.fill.fore_color.rgb = INK
    left_band.line.fill.background()

    accent_band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(0), Inches(0.10), Inches(7.5))
    accent_band.fill.solid()
    accent_band.fill.fore_color.rgb = ACCENT
    accent_band.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.05), Inches(0.85), Inches(11.3), Inches(3.25))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "MSc in Advanced Artificial Intelligence  ·  Conclusion Project Defense (Pack 8)"
    p0.font.name = FONT_HEAD
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = ACCENT

    p1 = tf.add_paragraph()
    p1.text = "Real-Time Cognitive Load Estimation via Eye-Tracking and PatchTST Transformers"
    p1.font.name = FONT_HEAD
    p1.font.size = Pt(30)
    p1.font.bold = True
    p1.font.color.rgb = INK
    p1.space_before = Pt(10)

    p2 = tf.add_paragraph()
    p2.text = "Non-intrusive three-class mental workload classification (Low, Medium, High) for adaptive digital learning"
    p2.font.name = FONT_BODY
    p2.font.size = Pt(15)
    p2.font.color.rgb = SUB_INK
    p2.space_before = Pt(8)

    div = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.05), Inches(4.25), Inches(11.2), Inches(0.02))
    div.fill.solid()
    div.fill.fore_color.rgb = LINE
    div.line.fill.background()

    # Team block
    tb_team = s.shapes.add_textbox(Inches(1.05), Inches(4.52), Inches(11.3), Inches(2.2))
    ttf = tb_team.text_frame
    ttf.word_wrap = True
    th = ttf.paragraphs[0]
    th.text = "Presented by"
    th.font.name = FONT_HEAD
    th.font.size = Pt(11)
    th.font.bold = True
    th.font.color.rgb = MUTED

    members = [
        ("Abdel Rahman Waleed El Mikaati", "Team Lead, Research, Manuscript & Dashboard"),
        ("Abdallah Salah", "Data Pipeline, Eye-Tracking Preprocessing & Feature Engineering"),
        ("Abdallah Osama El Khateeb", "PatchTST Architecture, GBDT Baseline, LOSO Evaluation & Latency"),
    ]
    for nm, rl in members:
        pm = ttf.add_paragraph()
        r_n = pm.add_run()
        r_n.text = f"{nm}   "
        r_n.font.name = FONT_HEAD
        r_n.font.size = Pt(15)
        r_n.font.bold = True
        r_n.font.color.rgb = INK
        r_r = pm.add_run()
        r_r.text = f"—  {rl}"
        r_r.font.name = FONT_BODY
        r_r.font.size = Pt(13.5)
        r_r.font.color.rgb = SUB_INK
        pm.space_before = Pt(6)

    _notes(s, """Speaker: Abdel Rahman
Good morning/afternoon everyone. Today Abdallah Salah, Abdallah Osama, and I are presenting our MSc conclusion project on real-time cognitive load estimation from eye-tracking signals using PatchTST Transformers. Our goal was to build and rigorously validate a practical system that detects whether a learner is experiencing Low, Medium, or High mental workload in real time.""")

    # ------------------------------------------------------------------
    # SLIDE 2 — Presentation Outline
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "Overview", "Presentation Outline", 2)
    _box(s, 0.65, 1.38, 5.85, 5.35, "Part I — Problem, Data & Models", [
        "Problem Statement: Why online learning misses student overload",
        "Key Challenges: Why cross-subject eye tracking is genuinely hard",
        "Gap Analysis: Where existing papers and forecasting Transformers fall short",
        "Datasets & Leakage Audit: Testing 3 open datasets and removing shortcuts",
        "Baseline Model: HistGBDT on 44 engineered oculomotor features",
        "Proposed Model: Joint-Channel, RevIN-free PatchTST + Hybrid Streaming",
    ], 13.0, numbered=True)
    _box(s, 6.83, 1.38, 5.85, 5.35, "Part II — Experiments, System & Reflection", [
        "Ablation Study: What actually moved Accuracy and Macro-F1",
        "Experimental Results: 47-fold Leave-One-Subject-Out Cross-Validation",
        "Error Analysis & Statistics: Confusion matrices and paired tests (N = 47)",
        "Real-Time Latency & Dashboard: Sub-20 ms CPU inference and live app",
        "Discussion & Limitations: Physiological trade-offs and honest boundaries",
        "Conclusion & Future Work: Takeaways and next steps",
    ], 13.0, numbered=True)
    _notes(s, """Speaker: Abdel Rahman
Here is how we split the talk: I will cover the problem statement, core challenges, and literature gap. Abdallah Salah will walk through our dataset audit, preprocessing, and feature extraction. Abdallah Osama will cover the GBDT baseline, our modified PatchTST model, the ablation study, and the 47-fold cross-validation and latency results. Then I will wrap up with the live dashboard, discussion, and conclusions.""")

    # ------------------------------------------------------------------
    # SLIDE 3 — Problem Statement
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "1. Problem Statement", "Why Digital Learning Needs Real-Time Cognitive Load Feedback", 3)
    _box(s, 0.65, 1.32, 7.35, 3.80, "The Blind Spot in Current E-Learning Platforms", [
        "Fixed pacing ignores working memory: Learning breaks down once task complexity exceeds finite working-memory limits (Sweller, 1988).",
        "Quiz scores arrive too late: Test errors only appear after overload and disengagement have already occurred.",
        "Wearables don't fit everyday study: EEG and skin-conductance sensors work in labs, but are too intrusive for routine coursework.",
        "Eye movements react within seconds: Pupil dilation, fixations, saccades, and blinks track mental effort involuntarily without contact.",
    ], 11.8)
    _box(s, 8.25, 1.32, 4.43, 3.80, "Our Research Objective", [
        "Signals: Pupil size, saccade rate, fixation duration, gaze dispersion & blinks.",
        "Output: Real-time Low, Medium, and High workload states.",
        "Targets: >= 70% Accuracy & >= 70% Macro-F1 on unseen people, < 50 ms on CPU.",
    ], 11.8, fill_rgb=ACCENT_SOFT, border_rgb=ACCENT, title_rgb=ACCENT)

    _stat_tile(s, 0.65, 5.32, 3.85, 1.52, "Low Load", "Comfortable Pace", "Steady gaze, smaller baseline pupil", GREEN_ACC)
    _stat_tile(s, 4.74, 5.32, 3.85, 1.52, "Medium Load", "Active Mental Effort", "Brisk visual search, moderate dilation", AMBER_INK)
    _stat_tile(s, 8.83, 5.32, 3.85, 1.52, "High Load", "Overload Risk", "Sustained dilation & blink bursts", RED_ACC)
    _notes(s, """Speaker: Abdel Rahman
Online courses treat every learner at the same pace because they only see clicks and quiz answers, which lag behind actual mental strain. EEG headsets work in labs but aren't practical at a student's desk. Eye tracking gives us a contact-free physiological signal: pupil dilation, fixations, saccades, and blinks react directly to mental effort. Our objective is to turn those raw signals into reliable Low, Medium, and High workload predictions in under 50 milliseconds on a standard CPU.""")

    # ------------------------------------------------------------------
    # SLIDE 4 — Key Challenges
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "2. Challenges", "What Makes Cross-Subject Eye-Tracking Classification Difficult?", 4)
    _box(s, 0.65, 1.38, 5.88, 2.55, "1. Large Person-to-Person Baseline Shifts", [
        "Natural resting pupil size varies widely across individuals (roughly 2.5 mm to 5.5 mm) — often dwarfing the 0.2–0.4 mm task-evoked dilation.",
        "A model trained on raw pupil size memorizes people rather than workload, failing on unseen students under Leave-One-Subject-Out testing.",
    ], 12.2)
    _box(s, 6.80, 1.38, 5.88, 2.55, "2. Blinks, Slip Drift & 2D Camera Artifacts", [
        "Blinks and partial eyelid closures create sharp false drops in pupil diameter and wild spikes in angular gaze velocity.",
        "On 2D eye-camera datasets (like OpenNeuro ds007169), slight headset slip shifted baseline variance so severely (η² = 0.984) that accuracy stalled near 42%.",
    ], 12.2)
    _box(s, 0.65, 4.18, 5.88, 2.60, "3. Class Imbalance & the Fuzzy 'Medium' State", [
        "Mental workload is continuous, not neatly boxed: intermediate tasks share low blink rates with easy tasks and active scanning with hard tasks.",
        "In COLET v3 (10 s windows), Medium makes up just 13.2% of samples versus 67.5% High — making Macro-F1 much harder to pass than raw Accuracy.",
    ], 12.2)
    _box(s, 6.80, 4.18, 5.88, 2.60, "4. Real-Time CPU Budget & Webcam Hardware Limits", [
        "Classroom laptops rarely have dedicated GPUs available for background monitoring, requiring < 50 ms inference on a single CPU thread.",
        "Standard RGB webcams (30 fps) cannot measure millimeter pupil changes like 240 Hz infrared trackers — requiring honest separation of proxy vs IR signals.",
    ], 12.2)
    _notes(s, """Speaker: Abdel Rahman
Before showing our architecture, it helps to be candid about four real engineering hurdles we hit. First, between-person differences in resting pupil size are much larger than the 0.3 mm dilation caused by cognitive load. Second, blinks and 2D ellipse fitting errors corrupt raw streams. Third, Medium workload is only 13% of our windows and physiologically overlaps both neighbors, which punishes Macro-F1 heavily. Fourth, everything has to run under 50 ms on CPU without overclaiming what a regular laptop webcam can measure.""")

    # ------------------------------------------------------------------
    # SLIDE 5 — Gap Analysis Table
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "3. Gap Analysis", "Literature Review & Research Gap Matrix", 5)
    _table(
        s, 0.65, 1.32, 12.03, 4.25,
        ["Prior Work", "Sensor / Data", "Model", "Classes", "Unseen-Subj. LOSO?", "Real-Time CPU?", "Main Gap"],
        [
            ["Palinko et al. (2010, ETRA)", "Remote IR tracker", "Statistical TEPR", "2 (low/high)", "No", "No (offline)", "Simulator stats only; no 3-class ML"],
            ["Appel et al. (2018, ETRA)", "IR pupil + blinks", "Similarity voting", "2–3 levels", "Yes (70.4% acc)", "Online (~s)", "Hand-crafted features; no F1 / latency audit"],
            ["Duchowski et al. (2020, CHI)", "IR pupil (LHIPA)", "Wavelet LF/HF ratio", "2–3 tasks", "Within-subj.", "Near-RT", "Single scalar index; struggles across subjects"],
            ["Ktistakis et al. (2022, CMPB)", "Pupil Core 240 Hz", "RF / SVM / kNN", "2 & 3 (COLET)", "Yes", "No (offline)", "Strong binary (~88%), but 3-class ~59%"],
            ["Chen, Epps & Paas (2023, BJEP)", "IR pupil + blinks", "Network analysis", "2 per load", "No", "No (offline)", "Theoretical WM mapping, not predictive"],
            ["Nie et al. (2023, ICLR)", "Multivariate TS", "PatchTST (CI+RevIN)", "Forecasting", "N/A", "GPU focus", "RevIN erases tonic pupil level; ignores coupling"],
            ["Our Work (2026)", "Pupil Core 3D + Webcam*", "Joint-Ch PatchTST + GBDT", "3 (L / M / H)", "47-Fold LOSO (Zero-Leak)", "1.5–17.7 ms CPU", "Solves RevIN/CI gap; >70% Acc & F1; live UI"],
        ],
        col_widths=[2.15, 1.65, 1.85, 1.15, 1.45, 1.33, 2.45],
        font_pt=9.6,
        highlight_last=True,
    )
    _callout(
        s, 0.65, 5.78, 12.03, 0.95,
        "Core Research Gap: No prior study adapted PatchTST for tonic pupillometry (removing RevIN & Channel Independence) and validated 3-class workload under strict zero-leakage 47-fold LOSO-CV with sub-20 ms single-thread CPU latency.",
    )
    _notes(s, """Speaker: Abdel Rahman
This gap analysis table summarizes where our work sits. Classical eye-tracking papers like Ktistakis et al. introduced the excellent 47-subject COLET dataset, but three-class cross-subject performance with standard classifiers stayed around 59%. Meanwhile, Nie et al.'s PatchTST is state of the art for time-series forecasting, yet its two default assumptions — Reversible Instance Normalization and Channel Independence — turn out to hurt physiological classification. Bridging that gap under strict zero-leakage LOSO validation is our main contribution. I'll hand over to Abdallah Salah now.""")

    # ------------------------------------------------------------------
    # SLIDE 6 — Datasets & Zero-Leakage Audit
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "4. Datasets & Data Integrity", "Dataset Selection, Cross-Dataset Checks & Zero-Leakage Pipeline", 6)
    _img_fit(s, FIGS / "fig1_feature_pipeline.png", 0.65, 1.22, 12.03, 2.50)
    _table(
        s, 0.65, 3.85, 7.05, 2.95,
        ["COLET v3 Task -> Class", "Duration (s)", "3D Pupil (mm)", "Blinks", "NASA-RTLX", "Mental Demand"],
        [
            ["Task 1 -> Low", "39.8 ± 14.0", "3.45 ± 0.58", "3.0 ± 4.5", "19.4 ± 12.1", "25.5 ± 18.4"],
            ["Task 2 -> Medium", "30.1 ± 9.2", "3.62 ± 0.59", "2.1 ± 1.2", "28.7 ± 13.6", "36.1 ± 23.6"],
            ["Task 3 -> High", "69.0 ± 27.0", "3.71 ± 0.67", "20.3 ± 18.1", "45.0 ± 15.4", "66.8 ± 23.6"],
            ["Task 4 -> High", "59.4 ± 27.1", "3.79 ± 0.70", "18.7 ± 20.0", "51.9 ± 17.3", "72.6 ± 19.8"],
        ],
        font_pt=9.8,
    )
    _box(s, 7.92, 3.85, 4.76, 2.98, "Four Shortcuts We Removed", [
        "No Task-1 baseline: Avoids giving Low near-zero variance.",
        "No confidence or duration: Drops non-ocular shortcuts.",
        "No raw (x, y) coords: Speed & dispersion only.",
        "3 datasets checked: Heidelberg, ds007169 & ds007262.",
    ], 9.6)
    _notes(s, """Speaker: Abdallah Salah
Thank you Abdel Rahman. We actually tested three open Pupil Labs datasets before locking our primary benchmark. After checking Heidelberg archives and seeing 2D pupil-ellipse drift cap OpenNeuro ds007169 at 42%, we selected COLET v3: 47 participants, 188 trials at 240 Hz, with 3D spherical pupil diameter in millimeters and NASA-RTLX workload scores rising monotonically from 19.4 to 51.9. Just as important, we audited our own preprocessing and stripped out four subtle shortcuts — including Task-1 baseline referencing, raw screen coordinates, confidence, and trial length — so our models learn pure physiology.""")

    # ------------------------------------------------------------------
    # SLIDE 7 — Extracted Signals & Webcam Sensor Honesty
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "5. Feature Engineering", "Dual Oculomotor Representation & Sensor Honesty", 7)
    _img_fit(s, FIGS / "eda_colet_distributions.png", 0.65, 1.28, 7.45, 5.55)
    _box(s, 8.30, 1.28, 4.38, 5.55, "Two Complementary Views of Each Window", [
        "9 Sequence Channels (for PatchTST): Subject-normalized 3D pupil size, pupil velocity, log gaze speed, log gaze acceleration, 1 s local gaze dispersion, I-VT fixation state (<30°/s), saccade state (>=30°/s), explicit blink flag, and 5 s blink density.",
        "44 Tabular Features (for GBDT): Summary quantiles, pupil slope, LHIPA oscillation ratio, fixation count/duration/stability, saccade rate/amplitude/peak speed, BCEA dispersion, and blink rate.",
        "Honest Webcam Boundary: Standard RGB webcams only yield iris-to-eye-width proxies — flagged explicitly in our UI and kept separate from infrared benchmarks.",
    ], 11.2)
    _notes(s, """Speaker: Abdallah Salah
From every cleaned 50 Hz stream, we build two representations: a 9-channel multivariate time series for PatchTST and a 44-feature summary vector for GBDT, standardized per participant using only their unlabeled stream statistics. You can see in the boxplots on the left how 3D pupil diameter, pupil variability, and blink rate climb under High load, while Medium shows brisk saccadic scanning. Next, Abdallah Osama will walk through the GBDT baseline and our proposed PatchTST model.""")

    # ------------------------------------------------------------------
    # SLIDE 8 — Baseline Model (GBDT)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "6. Baseline Model", "Non-Trivial Tabular Baseline: Histogram Gradient Boosted Trees (GBDT)", 8)
    _box(s, 0.65, 1.32, 6.0, 3.72, "Why HistGBDT Is a Strong, Fair Baseline", [
        "Model: Scikit-learn HistGradientBoosting (250 trees, depth 6, lr 0.05, L2 = 1.0).",
        "Imbalance & scaling: Balanced class weights + fold-only RobustScaler pipeline.",
        "Fair comparison: Exact same 47-fold LOSO splits and windows (1 s, 3 s, 10 s).",
        "Fast CPU speed: Cached NumPy arrays execute in 10.27 ms on a single thread.",
    ], 11.4)
    _box(s, 6.88, 1.32, 5.80, 3.72, "Where GBDT Excels — and Where It Struggles", [
        "Strength: Reaches 79.20% 10 s window accuracy and 90.6% F1 on High load.",
        "Weakness 1: Static summaries lose temporal order — Medium trial recall drops to 44.7%.",
        "Weakness 2: Misses the 70% Macro-F1 bar at 3 s (67.11%) and 10 s (69.79% trial, 67.47% EMA).",
    ], 11.4, fill_rgb=TEAL_SOFT, border_rgb=TEAL, title_rgb=TEAL)

    _table(
        s, 0.65, 5.25, 12.03, 1.55,
        ["GBDT Baseline Window", "Single-Win Acc", "Single-Win Macro-F1", "Streaming EMA (α=0.25)", "Trial Acc (N=188)", "Trial Macro-F1"],
        [
            ["1-second window (N = 8,847)", "68.50%", "57.40%", "74.62% / 62.67%", "76.06%", "70.07%"],
            ["3-second window (N = 8,591)", "72.59%", "60.32%", "76.64% / 64.42%", "73.94%", "67.11%"],
            ["10-second window (N = 7,380)", "79.20%", "65.30%", "81.18% / 67.47%", "76.60%", "69.79%"],
        ],
        font_pt=10.2,
    )
    _notes(s, """Speaker: Abdallah Osama
Thanks Abdallah. Before claiming a deep Transformer helps, we built a strong HistGradientBoosting baseline over all 44 engineered features with balanced class weights. GBDT is genuinely competitive on raw 10-second window accuracy at 79.2% because tree splits love sharp blink and pupil quantile thresholds for High load. However, collapsing a 10-second stream into static summary stats loses temporal dynamics: GBDT misses more than half of Medium trials (44.7% recall) and stalls below the 70% Macro-F1 bar at both 3 seconds and 10 seconds.""")

    # ------------------------------------------------------------------
    # SLIDE 9 — Proposed Model (Joint-Channel PatchTST + Hybrid Streaming)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "7. Proposed Model", "Joint-Channel, RevIN-Free PatchTST & Hybrid Streaming Architecture", 9)
    _img_fit(s, FIGS / "fig2_patchtst_architecture.png", 0.65, 1.20, 12.03, 2.60)
    _box(s, 0.65, 3.92, 5.90, 2.95, "How We Adapted PatchTST for Eye-Tracking", [
        "Disable RevIN: Keeps sustained pupil dilation across each 10 s window (+6.35 pp F1).",
        "Joint-Channel patches (P=20, S=10): Concatenates all 9 signals per 2 s patch (180-d -> D=64) to capture coupled pupil-saccade-blink shifts (~9× fewer tokens, 80K params).",
        "Pooling & regularization: Mean+Std+Max pooling, √class weights, and train-only jitter/masking.",
    ], 10.4)
    _box(s, 6.80, 3.92, 5.88, 2.95, "Complementary Hybrid Streaming (Default)", [
        "Complementary strengths: PatchTST lifts Medium/Low recall; GBDT sharpens High precision.",
        "Untuned 50/50 blend: Equal average of 3 PatchTST seeds and GBDT — zero extra fitted weights.",
        "Causal EMA (α = 0.25): Smooths past windows in real time, pushing continuous Macro-F1 > 70%.",
    ], 10.4, fill_rgb=ACCENT_SOFT, border_rgb=ACCENT, title_rgb=ACCENT)
    _notes(s, """Speaker: Abdallah Osama
Here is our proposed Joint-Channel PatchTST architecture. Two changes made all the difference compared to standard forecasting PatchTST. First, we removed RevIN so sustained pupil dilation across a 10-second window isn't subtracted away. Second, we switched from Channel-Independent tokens to Joint-Channel tokens: each 2-second patch concatenates all 9 synchronized eye signals into a 180-dimensional vector projected to D=64, letting self-attention model simultaneous pupil dilation, gaze slowdown, and blink suppression directly. At just 80,195 parameters, it runs in 1.5 ms on CPU. And because PatchTST and GBDT make opposite errors on the Medium boundary, an untuned 50/50 probability average plus causal EMA gives us the best of both worlds.""")

    # ------------------------------------------------------------------
    # SLIDE 10 — Ablation Study
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "8. Ablation Study", "Step-by-Step Ablation: What Actually Improved Performance?", 10)
    _table(
        s, 0.65, 1.32, 12.03, 4.35,
        ["Ablation Step", "Design Change Tested", "Win Acc", "Win Macro-F1", "Trial Acc / Macro-F1", "Key Takeaway"],
        [
            ["1. Raw unnormalized features", "GBDT (1 s) without subject normalization", "54.26%", "44.93%", "—", "Fails across unseen people"],
            ["2. Pupil-only normalization", "Standardize pupil channel per subject", "60.18%", "48.61%", "—", "+5.9 pp Acc, gaze still noisy"],
            ["3. All-channel normalization", "Unsupervised subject z-score on all 9 signals", "68.92%", "57.31%", "76.06% / 70.07% (LOSO)", "+8.7 pp Acc; gaze & blink baselines vary too"],
            ["4. Vanilla PatchTST (CI + RevIN)", "Forecasting defaults on 10 s windows (gkf10)", "64.68%", "52.86%", "—", "RevIN erases tonic pupil dilation"],
            ["5. Disable RevIN", "Keep tonic amplitude across 10 s window", "69.84%", "59.21%", "—", "+5.16 pp Acc & +6.35 pp Macro-F1"],
            ["6. Regularization + √class weights", "CI PatchTST + jitter/masking + sqrtW-CE", "75.72%", "63.63%", "78.19% / 72.55%", "Prevents epoch 1–2 overfitting"],
            ["7. Joint-Channel PatchTST", "Cross-channel patches + Mean/Std/Max pool", "75.80%", "65.56%", "81.38% / 76.57% (gkf10)", "+4.02 pp Trial F1 & ~9× faster than CI"],
            ["8. 3-Seed + GBDT + Causal EMA", "47-fold LOSO untuned 0.5/0.5 + EMA (α=0.25 / 0.10)", "80.75% (raw)", "68.35% (raw)", "82.30%/70.28% -> 83.78%/72.35% (stream)", "Clears 70% Acc & F1 continuously & per trial"],
        ],
        col_widths=[2.35, 2.80, 1.05, 1.20, 2.15, 2.48],
        font_pt=9.4,
        highlight_last=True,
    )
    _callout(
        s, 0.65, 5.84, 12.03, 0.90,
        "Sanity check against threshold overfitting: We also tested nested validation-tuned class log-biases on out-of-fold predictions — single-window Macro-F1 stayed unchanged (68.35%), confirming our gains come from representation & ensembling rather than threshold tuning.",
        bg=TEAL_SOFT, ink=TEAL,
    )
    _notes(s, """Speaker: Abdallah Osama
All architectural decisions in steps 1 through 7 were locked on 10-fold grouped cross-validation before running our final 47-fold LOSO evaluation in step 8. Three jumps stand out: normalizing all nine oculomotor channels rather than just pupil added nearly 9 points of accuracy; turning off RevIN added 6.35 points of Macro-F1; and switching from Channel Independence to Joint-Channel tokens boosted trial Macro-F1 by another 4 points while cutting compute 9x. Finally, testing nested threshold tuning gave zero artificial boost, confirming our fixed 50/50 ensemble isn't overfitted.""")

    # ------------------------------------------------------------------
    # SLIDE 11 — Main Experimental Results (47-Fold LOSO-CV)
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "9. Experimental Results", "47-Fold Leave-One-Subject-Out Cross-Validation & Window Ablation", 11)
    _img_fit(s, FIGS / "fig4_model_comparison.png", 0.55, 1.18, 12.23, 3.30)
    _table(
        s, 0.65, 4.58, 12.03, 2.30,
        ["Model (47 Unseen Subjects)", "Isolated Window (Acc / F1)", "Streaming EMA α=0.25", "Streaming EMA α=0.10", "Full Trial N=188 (Acc / F1)", "Trial AUC"],
        [
            ["GBDT Baseline (1 s / 3 s)", "68.5/57.4%  ·  72.6/60.3%", "74.6/62.7%  ·  76.6/64.4%", "—", "76.1/70.1%  ·  73.9/67.1%", "0.890 / 0.897"],
            ["GBDT Baseline (10 s)", "79.20% / 65.30%", "81.18% / 67.47%", "81.65% / 68.13%", "76.60% / 69.79%", "0.9044"],
            ["PatchTST Alone (1 s / 3 s)", "65.4/57.2%  ·  69.0/59.9%", "72.2/63.2%  ·  74.3/64.7%", "—", "81.91/77.64%  ·  79.26/74.49%", "0.906 / 0.909"],
            ["PatchTST Alone (10 s: 1-seed / 3-seed)", "74.8/64.5%  ·  75.9/65.1%", "77.3/66.8%  ·  77.9/67.1%", "80.66/70.14%  ·  81.38/70.98%", "81.38/76.93%  ·  81.38/76.73%", "0.912 / 0.913"],
            ["Hybrid Ensemble: PatchTST(x3) + GBDT (10 s)", "80.75% / 68.35%", "82.30% / 70.28%", "83.78% / 72.35%", "81.91% / 77.31%", "0.9165"],
        ],
        font_pt=9.5,
        highlight_last=True,
    )
    _notes(s, """Speaker: Abdallah Osama
Here are the final 47-fold LOSO results across all 47 unseen participants, reported transparently across three evaluation levels: isolated single windows, continuous causal EMA streaming, and full trials. Notice that PatchTST alone clears 70% Accuracy and 70% Macro-F1 on trials at every window duration — peaking at 81.91% / 77.64% at 1 second — and also clears 70% on continuous streaming at alpha=0.10 (70.98% Macro-F1), whereas 10-second GBDT never reaches 70% Macro-F1 at any level. Combining them in our deployed Hybrid Ensemble reaches 82.30% Accuracy and 70.28% Macro-F1 at our conservative alpha=0.25 default, 83.78% / 72.35% at alpha=0.10, and 81.91% / 77.31% per trial.""")

    # ------------------------------------------------------------------
    # SLIDE 12 — Error Analysis & Statistical Significance
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "9. Experimental Results — Error & Statistical Analysis", "Confusion Matrices & Paired Hypothesis Tests Across All 47 Subjects", 12)
    _img_fit(s, FIGS / "fig3_confusion_matrix.png", 0.55, 1.18, 12.23, 3.25)
    _table(
        s, 0.65, 4.55, 7.25, 2.32,
        ["Paired Comparison (N = 47 Folds)", "Mean ΔF1", "Paired t-test", "Wilcoxon Signed-Rank", "Effect d_z"],
        [
            ["Hybrid Ens vs GBDT 10s (Single Window)", "+3.50 pp", "t = +4.11, p = 0.00016", "p = 0.00063", "+0.60"],
            ["Hybrid Ens vs GBDT 10s (EMA α = 0.25)", "+3.45 pp", "t = +2.82, p = 0.0071", "p = 0.0256", "+0.41"],
            ["Hybrid Ens vs GBDT 10s (EMA α = 0.10)", "+5.38 pp", "t = +3.28, p = 0.0020", "p = 0.0023", "+0.48"],
            ["Hybrid Ens vs GBDT 10s (Trial N = 188)", "+9.22 pp", "t = +3.65, p = 0.00066", "p = 0.0022", "+0.53"],
            ["PatchTST 1s vs GBDT 1s (Trial N = 188)", "+10.12 pp", "t = +3.03, p = 0.0040", "p = 0.0106", "+0.44"],
        ],
        font_pt=9.5,
    )
    _box(s, 8.12, 4.55, 4.56, 2.32, "What the Confusion Matrices Show", [
        "3.1× fewer High->Medium false alarms: Drops from 456 windows (single PatchTST) to 146 (ensemble), 108 (EMA 0.25), and 0/94 on trials.",
        "Remaining errors sit on Low <-> Medium: Physiologically expected because Task 2 shares Task 1's low blink rate (2.1 vs 3.0 blinks/trial).",
    ], 10.6)
    _notes(s, """Speaker: Abdallah Osama
Looking at the confusion matrices explains why Macro-F1 jumped past 70%. Single PatchTST had good Medium recall, but 456 High windows leaked into Medium, hurting Medium precision. Blending with GBDT cut those High-to-Medium false positives by more than three-fold — down to zero out of 94 at the trial level. Because per-subject F1 across 4 trials is non-normal, we ran both paired t-tests and Wilcoxon signed-rank tests across all 47 subjects: every single comparison against GBDT is statistically significant with p below 0.03.""")

    # ------------------------------------------------------------------
    # SLIDE 13 — CPU Latency & Interactive Dashboard
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "10. Real-Time System & Dashboard", "Single-Thread CPU Latency (< 50 ms) & Interactive Streamlit Application", 13)
    _img_fit(s, FIGS / "latency_breakdown.png", 0.55, 1.22, 7.25, 3.30)
    _box(s, 7.98, 1.22, 4.70, 3.32, "Adaptive Dashboard (run_dashboard.bat)", [
        "Visual load cue: Green (Low), Amber (Medium), Red (High) with EMA + hysteresis.",
        "3 input modes: Replay 47 COLET subjects, upload CSVs, or live webcam (proxy badge).",
        "Analytics & evaluation: Live ocular traces, CSV export, and all LOSO figures.",
    ], 10.3)
    _table(
        s, 0.65, 4.68, 12.03, 2.18,
        ["CPU Inference Mode (Intel Core i5-1240P, 1 Thread)", "Mean", "Median", "P95", "Model Footprint / Note"],
        [
            ["PatchTST FP32 (single model, 80,195 params)", "1.48 ms", "1.32 ms", "2.47 ms", "323.5 KB — 33× faster than 50 ms budget"],
            ["PatchTST Dynamic INT8 (quantized)", "2.41 ms", "2.23 ms", "3.80 ms", "196.4 KB (1.65× smaller; tiny-matmul dequant overhead)"],
            ["End-to-End Hybrid Ensemble (Preproc + PTST×3 + GBDT)", "17.70 ms", "17.84 ms", "22.66 ms", "Deployed default — > 2× headroom below 50 ms"],
            ["Live Webcam Landmarks (MediaPipe Face Mesh)", "8.61 ms", "8.46 ms", "10.63 ms", "~26.3 ms combined camera-to-prediction latency"],
        ],
        font_pt=9.8,
        highlight_last=False,
    )
    _notes(s, """Speaker: Abdel Rahman (taking over for System Demo, Discussion & Conclusion)
On a single laptop CPU thread, a single FP32 PatchTST forward pass takes just 1.48 milliseconds. Dynamic INT8 shrinks the checkpoint 1.65x down to 196 KB, though on tiny 64x64 matrices runtime quantization adds about 0.9 ms — an honest systems finding worth noting. Even our full End-to-End Hybrid Ensemble runs in 17.70 ms mean and 22.66 ms P95, leaving more than 2x headroom under the 50 ms real-time target. All 13 checkpoints are wired directly into our Streamlit dashboard, tested with 14 pytest unit tests and automated Streamlit AppTest checks.""")

    # ------------------------------------------------------------------
    # SLIDE 14 — Discussion & Limitations
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "11. Discussion & Limitations", "What Worked, Why It Worked, and Honest Boundaries", 14)
    _img_fit(s, FIGS / "per_subject_macro_f1.png", 0.60, 1.20, 12.13, 2.35)
    _box(s, 0.65, 3.68, 5.88, 3.18, "Key Scientific Insights", [
        "Forecasting defaults fail on tonic signals: Turning off RevIN and Channel Independence added +10 pp trial F1 by keeping pupil amplitude and cross-signal timing.",
        "Responsiveness vs. stability: 1 s PatchTST excels per task (77.6% F1); 10 s Hybrid + EMA gives steadier live UI tracking (82.3%–83.8% Acc).",
        "Strong generalization: 21 of 47 unseen subjects hit 100% trial F1 (vs. 15/47 with GBDT).",
    ], 10.3)
    _box(s, 6.80, 3.68, 5.88, 3.18, "Honest Limitations", [
        "Unsmoothed snapshots: Isolated 10 s Macro-F1 is 68.35% due to brief calm glances in Medium tasks.",
        "Lag & cold start: Causal EMA adds ~4–10 s lag; subject normalization needs ~30–60 s warm-up.",
        "Task order & webcam gap: COLET runs Tasks 1–4 in order (checked via ds007262), and RGB webcams remain proxies rather than millimeter IR trackers.",
    ], 10.3, fill_rgb=AMBER_SOFT, border_rgb=AMBER_INK, title_rgb=AMBER_INK)
    _notes(s, """Speaker: Abdel Rahman
Stepping back, two lessons stood out. Scientifically, blind adoption of forecasting tricks like RevIN actively hurts physiological classification because signal amplitude matters. Practically, there is an inherent trade-off between instant responsiveness and stability: an isolated unsmoothed 10-second snapshot gets 68.35% Macro-F1 because human attention fluctuates second by second, whereas causal EMA smoothing crosses 70.3% to 72.4% at the cost of a 4-to-10 second transition lag. We also highlight cold-start calibration, sequential task order in COLET, and the hardware gap between 30 fps webcams and 240 Hz infrared eye trackers.""")

    # ------------------------------------------------------------------
    # SLIDE 15 — Conclusion & Future Work
    # ------------------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header(s, "12. Conclusion", "Summary of Contributions & Future Work", 15)
    _box(s, 0.65, 1.35, 7.25, 4.10, "What We Delivered & Verified", [
        "Leakage-free eye-tracking pipeline: Audited 3 open datasets and extracted 9 sequence channels + 44 tabular features on COLET v3 (47 subjects, 188 trials) with zero baseline or coordinate shortcuts.",
        "Physiology-adapted PatchTST: Demonstrated that disabling RevIN (+6.35 pp F1) and using Joint-Channel patching (+4.02 pp Trial F1, ~9× faster) substantially outperforms forecasting defaults.",
        "Exceeds all accuracy, F1 & latency targets: 82.30% Acc / 70.28% Macro-F1 (EMA α=0.25), 83.78% / 72.35% (EMA α=0.10), and 81.91% / 77.31% per trial (p <= 0.0071 vs GBDT) at 17.70 ms end-to-end CPU latency (1.48 ms single PatchTST).",
        "Complete reproducible software package: Live Streamlit app, one-click launcher, Docker image, 14/14 unit tests, and 6-page IEEE paper.",
    ], 11.5)
    _box(s, 8.12, 1.35, 4.56, 4.10, "Future Work", [
        "Online rolling calibration: Replace full-session subject stats with causal 60 s warm-up normalization for instant cold-start deployment.",
        "IRB-approved live tutoring study: Validate adaptive hint/pacing interventions with an infrared tracker during randomized lessons.",
        "Domain adaptation for webcams: Calibrate RGB iris proxies against paired infrared ground truth.",
    ], 11.5, fill_rgb=ACCENT_SOFT, border_rgb=ACCENT, title_rgb=ACCENT)

    _callout(
        s, 0.65, 5.72, 12.03, 1.02,
        "Thank You — Questions & Live Demonstration   |   Code, Models & Paper: github.com/awaleed99/cognitive-load-estimation",
    )
    _notes(s, """Speaker: Abdel Rahman (with Abdallah Salah & Abdallah Osama for Q&A)
To conclude: we built, ablated, and deployed an end-to-end eye-tracking cognitive-load estimator that meets Project Pack 8's 70% Accuracy, 70% Macro-F1, and sub-50 ms CPU latency targets under strict 47-fold Leave-One-Subject-Out validation. All code, trained checkpoints, tests, our 6-page IEEE manuscript, and the one-click dashboard are open on GitHub. Thank you — we're ready to run a quick live demo and answer your questions.""")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved 15-slide human-styled defense deck: {OUT_PPTX} ({OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build()
