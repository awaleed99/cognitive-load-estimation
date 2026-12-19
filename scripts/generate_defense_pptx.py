"""Detailed 17-slide MSc defense deck (no on-slide script bars).

Design rules (so the presenter does not need to memorise anything):
  * Every slide headline is a plain-English takeaway sentence.
  * Short bullets, large fonts, jargon explained in place.
  * A "SAY THIS" bar at the bottom of every slide holds the exact words to speak.
  * Slide 3 is a plain-English glossary; slide 17 holds ready answers to likely questions.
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
OUT = ROOT / "reports" / "defense_presentation.pptx"
TOTAL = 17

INK = RGBColor(23, 32, 48)
SUB = RGBColor(71, 85, 105)
MUTED = RGBColor(115, 128, 148)
BLUE = RGBColor(30, 64, 175)
BLUE_SOFT = RGBColor(239, 244, 255)
TEAL = RGBColor(15, 118, 110)
TEAL_SOFT = RGBColor(240, 253, 250)
AMBER = RGBColor(146, 64, 14)
AMBER_SOFT = RGBColor(254, 243, 199)
GREEN = RGBColor(21, 128, 61)
RED = RGBColor(185, 28, 28)
CANVAS = RGBColor(252, 252, 253)
WHITE = RGBColor(255, 255, 255)
LINE = RGBColor(218, 224, 235)
ALT = RGBColor(246, 248, 252)
SAY_BG = RGBColor(255, 251, 235)
SAY_LINE = RGBColor(217, 119, 6)

HEAD = "Segoe UI"
BODY = "Calibri"

AR = "Abdel Rahman"
SA = "Abdallah Salah"
OS = "Abdallah Osama"


def bg(s, c=CANVAS):
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = c


def rect(s, x, y, w, h, fill=WHITE, line=LINE, lw=1.0, shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.03):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        r.adjustments[0] = adj
    r.fill.solid()
    r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(lw)
    return r


def header(s, tag, title, n):
    bg(s)
    rect(s, 0, 0, 13.333, 0.08, BLUE, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(0.65), Inches(0.22), Inches(12.0), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = tag.upper()
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(10), True, BLUE
    tb = s.shapes.add_textbox(Inches(0.65), Inches(0.48), Inches(12.0), Inches(0.6))
    tb.text_frame.word_wrap = True
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(23), True, INK
    rect(s, 0.65, 1.12, 12.03, 0.02, LINE, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(0.65), Inches(7.1), Inches(10), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    p.text = "El Mikaati · Salah · El Khateeb   |   Real-Time Cognitive Load Estimation from Eye Tracking"
    p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(9.5), MUTED
    tb = s.shapes.add_textbox(Inches(11.3), Inches(7.1), Inches(1.38), Inches(0.28))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    p.text = f"{n} / {TOTAL}"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = BODY, Pt(9.5), True, SUB


def card(s, x, y, w, h, title, items, pt=14, fill=WHITE, border=LINE, tcol=INK, numbered=False):
    rect(s, x, y, w, h, fill, border)
    tb = s.shapes.add_textbox(Inches(x + 0.22), Inches(y + 0.14), Inches(w - 0.44), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(15), True, tcol
    p.space_after = Pt(7)
    for i, it in enumerate(items, 1):
        p = tf.add_paragraph()
        pre = f"{i}.  " if numbered else "•  "
        if "::" in it:
            a, b = it.split("::", 1)
            r = p.add_run(); r.text = pre + a
            r.font.name, r.font.size, r.font.bold, r.font.color.rgb = BODY, Pt(pt), True, INK
            r = p.add_run(); r.text = b
            r.font.name, r.font.size, r.font.color.rgb = BODY, Pt(pt), SUB
        else:
            p.text = pre + it
            p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(pt), SUB
        p.space_after = Pt(6)


def tile(s, x, y, w, h, big, label, sub, col=BLUE):
    rect(s, x, y, w, h, WHITE, LINE)
    rect(s, x, y, w, 0.07, col, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(x + 0.15), Inches(y + 0.14), Inches(w - 0.3), Inches(h - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = big
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(16), True, INK
    p = tf.add_paragraph(); p.text = label
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = BODY, Pt(11.5), True, col
    p = tf.add_paragraph(); p.text = sub
    p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(10.5), MUTED


def callout(s, x, y, w, h, text, fill=BLUE_SOFT, col=BLUE, pt=13):
    r = rect(s, x, y, w, h, fill, col, 0.9, adj=0.05)
    tf = r.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.2)
    p = tf.paragraphs[0]; p.text = text
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = BODY, Pt(pt), True, col


def img(s, path, bx, by, bw, bh):
    with Image.open(path) as im:
        iw, ih = im.size
    a, ba = iw / ih, bw / bh
    w, h = (bw, bw / a) if a > ba else (bh * a, bh)
    s.shapes.add_picture(str(path), Inches(bx + (bw - w) / 2), Inches(by + (bh - h) / 2), width=Inches(w), height=Inches(h))


def table(s, x, y, w, h, heads, rows, widths=None, pt=11.5, hi_last=False):
    t = s.shapes.add_table(len(rows) + 1, len(heads), Inches(x), Inches(y), Inches(w), Inches(h)).table
    if widths:
        for j, cw in enumerate(widths):
            t.columns[j].width = Inches(cw)
    for j, hd in enumerate(heads):
        c = t.cell(0, j); c.fill.solid(); c.fill.fore_color.rgb = INK
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = c.text_frame.paragraphs[0]; p.text = hd
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(pt), True, WHITE
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
    for i, r in enumerate(rows):
        hi = hi_last and i == len(rows) - 1
        for j, v in enumerate(r):
            c = t.cell(i + 1, j); c.fill.solid()
            c.fill.fore_color.rgb = BLUE_SOFT if hi else (ALT if i % 2 else WHITE)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]; p.text = v
            p.font.name, p.font.size, p.font.bold = BODY, Pt(pt), (hi or j == 0)
            p.font.color.rgb = BLUE if hi else INK
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER



def build():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    B = prs.slide_layouts[6]

    # 1 -- Title
    s = prs.slides.add_slide(B); bg(s, WHITE)
    rect(s, 0, 0, 0.38, 7.5, INK, None, shape=MSO_SHAPE.RECTANGLE)
    rect(s, 0.38, 0, 0.1, 7.5, BLUE, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(1.05), Inches(0.6), Inches(11.4), Inches(3.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "MSc in Advanced Artificial Intelligence  ·  Conclusion Project Defense"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(13), True, BLUE
    p = tf.add_paragraph(); p.text = "Reading a Learner's Mental Effort from Their Eyes, in Real Time"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(30), True, INK
    p.space_before = Pt(12)
    p = tf.add_paragraph(); p.text = "Real-Time Cognitive Load Estimation via Eye-Tracking and PatchTST Transformers"
    p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(17), SUB
    p.space_before = Pt(10)
    p = tf.add_paragraph(); p.text = "A system that classifies a student's mental workload as Low, Medium or High within milliseconds, using only eye-movement signals."
    p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(14), MUTED
    p.space_before = Pt(8)
    rect(s, 1.05, 3.85, 11.2, 0.02, LINE, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(1.05), Inches(3.95), Inches(11.3), Inches(1.6))
    tf = tb.text_frame
    p = tf.paragraphs[0]; p.text = "Presented by"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(11), True, MUTED
    for nm, rl in [("Abdel Rahman Waleed El Mikaati", "research, dashboard and paper"),
                   ("Abdallah Salah", "data and eye-tracking pipeline"),
                   ("Abdallah Osama El Khateeb", "models, experiments and speed tests")]:
        p = tf.add_paragraph(); p.space_before = Pt(5)
        r = p.add_run(); r.text = nm + "   "
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(16), True, INK
        r = p.add_run(); r.text = "-  " + rl
        r.font.name, r.font.size, r.font.color.rgb = BODY, Pt(14), SUB
    tile(s, 1.05, 5.6, 2.7, 1.4, "82.3% / 70.3%", "Live Acc / Macro-F1", "47 unseen people", GREEN)
    tile(s, 3.95, 5.6, 2.7, 1.4, "81.9% / 77.3%", "Task Acc / Macro-F1", "188 full trials", GREEN)
    tile(s, 6.85, 5.6, 2.7, 1.4, "17.7 ms", "CPU latency", "limit was 50 ms", AMBER)
    tile(s, 9.75, 5.6, 2.5, 1.4, "p < 0.03", "Beats baseline", "two paired tests", BLUE)

    # 2 -- Roadmap
    s = prs.slides.add_slide(B); header(s, "Roadmap", "Our talk in three simple steps", 2)
    steps = [("1. The problem", "Why online learning cannot sense student overload, what makes eye-based detection hard, and what earlier research left open.",
              ["Problem statement", "Key challenges", "Gap analysis table"], "Abdel Rahman", BLUE),
             ("2. What we built", "How we cleaned the data, built a strong baseline, and improved PatchTST step by step with controlled experiments.",
              ["Data and features", "GBDT baseline", "Proposed model and ablation"], "Salah and Osama", TEAL),
             ("3. What we found", "How well it works on unseen people, how fast it runs, a live demo, and an honest list of limits.",
              ["Results and statistics", "Speed and dashboard", "Discussion and conclusion"], "Osama and Abdel Rahman", AMBER)]
    for i, (h, t, bl, who, col) in enumerate(steps):
        x = 0.65 + i * 4.06
        rect(s, x, 1.35, 3.85, 4.75, WHITE, LINE)
        rect(s, x, 1.35, 3.85, 0.09, col, None, shape=MSO_SHAPE.RECTANGLE)
        tb = s.shapes.add_textbox(Inches(x + 0.25), Inches(1.6), Inches(3.4), Inches(4.4)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = h
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(21), True, col
        p = tf.add_paragraph(); p.text = t; p.space_before = Pt(10)
        p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(13.5), INK
        for b in bl:
            p = tf.add_paragraph(); p.text = "•  " + b; p.space_before = Pt(7)
            p.font.name, p.font.size, p.font.bold, p.font.color.rgb = BODY, Pt(12.5), True, SUB
        p = tf.add_paragraph(); p.text = "Presenter: " + who; p.space_before = Pt(14)
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = BODY, Pt(12), True, MUTED
    callout(s, 0.65, 6.25, 12.03, 0.65, "Goal: classify mental effort as Low, Medium or High, correctly on new people, in under 50 milliseconds.", pt=15)

    # 3 -- Glossary
    s = prs.slides.add_slide(B); header(s, "Quick glossary", "Six terms used throughout this talk, in plain English", 3)
    terms = [("Cognitive load", "How hard a person's brain is working at this moment. Too little means boredom, too much means overload and poor learning."),
             ("Pupil dilation", "The pupil widens by a fraction of a millimetre when we think harder. It is involuntary, so it is hard to fake."),
             ("Window", "A short slice of eye data (1, 3 or 10 seconds) that receives one prediction. Longer windows are steadier but slower to react."),
             ("LOSO test", "Leave-One-Subject-Out: train on 46 people, test on the 47th, repeat 47 times. It proves the model works on strangers."),
             ("Macro-F1", "A fair score that averages Low, Medium and High equally, so a model cannot look good by only predicting the most common class."),
             ("EMA smoothing", "Exponential moving average: blends the newest prediction with recent ones so the on-screen colour does not flicker.")]
    for i, (a, b) in enumerate(terms):
        x, y = 0.65 + (i % 3) * 4.06, 1.35 + (i // 3) * 2.8
        rect(s, x, y, 3.85, 2.6, WHITE, LINE)
        tb = s.shapes.add_textbox(Inches(x + 0.22), Inches(y + 0.18), Inches(3.4), Inches(2.3)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = a
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(17), True, BLUE
        p = tf.add_paragraph(); p.text = b; p.space_before = Pt(8)
        p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(14), INK

    # 4 -- Problem
    s = prs.slides.add_slide(B); header(s, "1 · Problem statement", "Online courses cannot tell when a student is overloaded", 4)
    card(s, 0.65, 1.3, 7.3, 3.75, "What goes wrong today", [
        "One pace for everyone:: learning breaks down when a task demands more than working memory can hold (Sweller, 1988).",
        "Feedback arrives too late:: quiz scores reveal overload only after frustration and disengagement have already happened.",
        "Sensors do not fit real study:: EEG caps and skin sensors work in labs but are intrusive and expensive for daily coursework.",
        "Eyes react within seconds:: pupil size, fixations, saccades and blinks respond to mental effort without any contact."], 14)
    card(s, 8.2, 1.3, 4.48, 3.75, "Our objective", [
        "Input:: pupil dilation, saccade frequency, fixation duration, gaze spread and blinks.",
        "Output:: a live Low, Medium or High workload label.",
        "Targets:: at least 70% accuracy and 70% Macro-F1 on unseen people, in under 50 ms on a CPU."], 14, BLUE_SOFT, BLUE, BLUE)
    tile(s, 0.65, 5.25, 3.85, 1.65, "LOW", "Comfortable pace", "Calm, steady gaze and a smaller pupil. The task may even be too easy.", GREEN)
    tile(s, 4.74, 5.25, 3.85, 1.65, "MEDIUM", "Productive effort", "Active visual search with a moderately wider pupil. The ideal learning zone.", AMBER)
    tile(s, 8.83, 5.25, 3.85, 1.65, "HIGH", "Overload risk", "Wide pupil, bursts of blinking and unstable gaze. Time to slow down or help.", RED)

    # 5 -- Challenges
    s = prs.slides.add_slide(B); header(s, "2 · Challenges", "Four reasons this is genuinely hard", 5)
    card(s, 0.65, 1.3, 5.95, 2.75, "1. People are very different", [
        "Resting pupil size differs by millimetres between individuals.",
        "The effect of the task is only about 0.2 to 0.4 mm, so a careless model memorises who the person is instead of how hard they are working."], 14)
    card(s, 6.73, 1.3, 5.95, 2.75, "2. Eye signals are noisy", [
        "Blinks create fake pupil drops and sudden gaze spikes.",
        "On one 2D dataset (ds007169), headset drift and ellipse-fit errors capped accuracy near 42%."], 14)
    card(s, 0.65, 4.2, 5.95, 2.7, "3. The Medium class is blurry", [
        "Medium is only 13% of our windows while High is 67%, which punishes Macro-F1.",
        "Medium resembles Low (few blinks) and High (busy scanning), so errors cluster around it."], 14)
    card(s, 6.73, 4.2, 5.95, 2.7, "4. It must run on an ordinary laptop", [
        "The limit is 50 ms on one CPU thread with no GPU.",
        "Webcams are not infrared trackers, so we label their output as a proxy and never mix it into reported scores."], 14)

    # 6 -- Gap analysis
    s = prs.slides.add_slide(B); header(s, "3 · Gap analysis", "What earlier work did, and what was still missing", 6)
    table(s, 0.65, 1.3, 12.03, 4.3,
          ["Study", "What they did", "Tested on new people?", "Real-time?", "What was missing"],
          [["Palinko et al. 2010", "Used pupil change to estimate load while driving", "No", "No", "No machine-learning classifier"],
           ["Appel et al. 2018", "Pupil features with subject-similarity voting", "Yes (70.4%)", "Slow", "Hand-made features; no F1 or speed audit"],
           ["Duchowski et al. 2020", "LHIPA pupil-oscillation index", "Partly", "Near", "A single index, not three classes"],
           ["Ktistakis et al. 2022", "Released COLET dataset, classic ML", "Yes", "No", "Three-class result only about 59%"],
           ["Chen et al. 2023", "Pupil and blink analysis of task load", "No", "No", "Explains load, does not predict it"],
           ["Nie et al. 2023", "PatchTST for forecasting", "n/a", "GPU", "Default RevIN erases pupil size"],
           ["OUR WORK", "PatchTST adapted for eyes, blended with GBDT", "Yes, 47 people", "17.7 ms CPU", "Closes the gap"]],
          [2.1, 3.4, 2.0, 1.4, 3.13], 12, True)
    callout(s, 0.65, 5.8, 12.03, 1.05, "The gap: nobody had adapted PatchTST to eye-tracking signals and tested it strictly on unseen people, with real-time speed on a normal CPU. That is what this project does.", pt=15)

    # 7 -- Data
    s = prs.slides.add_slide(B); header(s, "4 · Data", "We chose COLET v3 and removed four hidden shortcuts", 7)
    img(s, FIGS / "fig1_feature_pipeline.png", 0.65, 1.2, 12.03, 1.9)
    table(s, 0.65, 3.25, 6.9, 2.3,
          ["Task → class", "Pupil (mm)", "Blinks", "Self-rated effort"],
          [["Task 1 → Low", "3.45", "3.0", "19.4"], ["Task 2 → Medium", "3.62", "2.1", "28.7"],
           ["Task 3 → High", "3.71", "20.3", "45.0"], ["Task 4 → High", "3.79", "18.7", "51.9"]], None, 13)
    card(s, 7.75, 3.25, 4.93, 3.65, "Shortcuts we removed", [
        "Task-1 baseline:: subtracting it would unfairly define Low.",
        "Tracker confidence and trial length:: not eye physiology.",
        "Raw screen (x, y) position:: reveals the task, not the effort.",
        "Test people:: never touched training, scaling or tuning."], 13, TEAL_SOFT, TEAL, TEAL)
    callout(s, 0.65, 5.7, 6.9, 1.2, "COLET v3: 47 people, 188 trials, 240 Hz infrared tracking, true pupil size in mm. We also audited Heidelberg, ds007169 and ds007262.", pt=13)

    # 8 -- Features
    s = prs.slides.add_slide(B); header(s, "5 · Features", "Each eye recording becomes two simple inputs", 8)
    img(s, FIGS / "eda_colet_distributions.png", 0.65, 1.25, 7.2, 5.65)
    card(s, 8.05, 1.25, 4.63, 5.65, "What the models see", [
        "For PatchTST:: 9 signals over time: pupil size, pupil speed, gaze speed, gaze acceleration, gaze spread, fixation state, saccade state, blink flag and blink density.",
        "For GBDT:: 44 summary numbers per window: averages, counts, rates and variability.",
        "Fair to every person:: each signal is rescaled per person without using labels.",
        "What the chart shows:: pupil size and blink rate climb as load rises from Low to High."], 13)

    # 9 -- Baseline
    s = prs.slides.add_slide(B); header(s, "6 · Baseline", "Baseline: a strong tree model (GBDT) on summary numbers", 9)
    card(s, 0.65, 1.3, 5.9, 3.2, "How it works", [
        "Gradient-boosted trees:: 250 trees of depth 6, learning rate 0.05.",
        "Balanced class weights:: so Medium is not ignored.",
        "Same fair test:: the same 47 people and the same windows as PatchTST.",
        "Fast:: about 10 ms on one CPU thread."], 14)
    card(s, 6.78, 1.3, 5.9, 3.2, "Its strength and weakness", [
        "Strength:: 79.2% accuracy and 90.6% F1 on High at 10 s.",
        "Weakness:: summary numbers lose time order, so Medium is often missed.",
        "Result:: Medium recall is only 44.7% and Macro-F1 stays under 70% at 3 s and 10 s."], 14, TEAL_SOFT, TEAL, TEAL)
    table(s, 0.65, 4.7, 12.03, 1.7,
          ["GBDT window", "Accuracy", "Macro-F1", "Per full task: Accuracy / Macro-F1"],
          [["1 second", "68.5%", "57.4%", "76.1% / 70.1%"], ["3 seconds", "72.6%", "60.3%", "73.9% / 67.1%"],
           ["10 seconds", "79.2%", "65.3%", "76.6% / 69.8%"]], None, 13)
    callout(s, 0.65, 6.5, 12.03, 0.45, "A strong baseline matters: any gain we report is measured against a model that is already good.", pt=12.5)

    # 10 -- Proposed
    s = prs.slides.add_slide(B); header(s, "7 · Proposed model", "Our model: PatchTST, changed to suit eye signals", 10)
    img(s, FIGS / "fig2_patchtst_architecture.png", 0.65, 1.2, 12.03, 2.1)
    card(s, 0.65, 3.4, 5.9, 3.5, "Two key changes", [
        "No RevIN:: it subtracts each window's average, which erases pupil size, our most important signal.",
        "Joint-channel patches:: every 2-second patch reads all 9 signals together, so pupil, gaze and blinks can interact.",
        "Small and fast:: only 80,195 parameters, 323 KB.",
        "Trained fairly:: square-root class weights plus noise, masking and channel-drop augmentation."], 13)
    card(s, 6.78, 3.4, 5.9, 3.5, "Final system = blend + smoothing", [
        "Blend:: average three PatchTST runs with GBDT, 50/50, no tuning.",
        "Why it works:: PatchTST finds Medium, GBDT is sharp on High, so their mistakes differ.",
        "Smoothing (EMA):: averages recent windows so the live display is steady.",
        "Two settings:: alpha 0.25 (default, quicker) and 0.10 (steadier)."], 13, BLUE_SOFT, BLUE, BLUE)

    # 11 -- Ablation
    s = prs.slides.add_slide(B); header(s, "8 · Ablation study", "Each change was tested alone, and each one helped", 11)
    table(s, 0.65, 1.3, 12.03, 4.5,
          ["Step", "What we changed", "Accuracy", "Macro-F1", "Lesson"],
          [["1", "Raw features, no per-person scaling", "54.3%", "44.9%", "Fails on new people"],
           ["2", "Scale the pupil signal per person", "60.2%", "48.6%", "+5.9 points accuracy"],
           ["3", "Scale all 9 signals per person", "68.9%", "57.3%", "+8.7 points accuracy"],
           ["4", "PatchTST with default RevIN", "64.7%", "52.9%", "RevIN hurts"],
           ["5", "Turn RevIN off", "69.8%", "59.2%", "+5.2 accuracy, +6.4 F1"],
           ["6", "Joint-channel patches (full-task F1)", "81.4%", "76.6%", "+4 F1 and 9x faster"],
           ["7", "3 runs + GBDT + smoothing (live)", "82.3%", "70.3%", "Passes 70% live"]],
          [0.8, 4.6, 1.8, 1.8, 3.03], 13, True)
    callout(s, 0.65, 5.95, 12.03, 0.95, "Steps 1-6 were chosen on a separate 10-fold grouped test. The final 47-person test was run once on the locked design. We also tried tuning class thresholds on held-out data and it gave no gain, so the gains are real and not overfitting.", TEAL_SOFT, TEAL, 13)

    # 12 -- Results
    s = prs.slides.add_slide(B); header(s, "9 · Results", "On 47 unseen people we pass 70% accuracy and Macro-F1", 12)
    img(s, FIGS / "fig4_model_comparison.png", 0.5, 1.2, 12.3, 2.85)
    table(s, 0.65, 4.15, 12.03, 2.1,
          ["Model (10 s unless noted)", "Single window", "Live, smoothed (alpha 0.25)", "Live (alpha 0.10)", "Whole task (188)"],
          [["GBDT baseline", "79.2% / 65.3%", "81.2% / 67.5%", "81.7% / 68.1%", "76.6% / 69.8%"],
           ["PatchTST alone", "74.8% / 64.5%", "77.3% / 66.8%", "80.7% / 70.1%", "81.4% / 76.9%"],
           ["FINAL: blend of both", "80.8% / 68.4%", "82.3% / 70.3%", "83.8% / 72.4%", "81.9% / 77.3%"]],
          [3.0, 2.2, 2.6, 2.1, 2.13], 13, True)
    callout(s, 0.65, 6.4, 12.03, 0.55, "Each cell is accuracy / Macro-F1. A raw single window gives 68.4% Macro-F1; smoothing or whole tasks lift it past 70%.", pt=13)

    # 13 -- Errors + stats
    s = prs.slides.add_slide(B); header(s, "9 · Results", "The blend removes most High→Medium mistakes, and it is statistically better", 13)
    img(s, FIGS / "fig3_confusion_matrix.png", 0.5, 1.2, 12.3, 2.75)
    table(s, 0.65, 4.05, 7.3, 2.3,
          ["Blend vs GBDT (47 people)", "Gain in F1", "t-test p", "Wilcoxon p"],
          [["Single window", "+3.5 pts", "0.00016", "0.00063"], ["Smoothed alpha 0.25", "+3.5 pts", "0.0071", "0.026"],
           ["Smoothed alpha 0.10", "+5.4 pts", "0.0020", "0.0023"], ["Whole task", "+9.2 pts", "0.00066", "0.0022"]], None, 13)
    card(s, 8.15, 4.05, 4.53, 2.3, "How to read this", [
        "Fewer false alarms:: High→Medium errors fall from 456 to 146 per window and to 0 of 94 per task.",
        "p below 0.05:: the improvement is very unlikely to be luck."], 12.5, TEAL_SOFT, TEAL, TEAL)
    callout(s, 0.65, 6.45, 12.03, 0.5, "Remaining mistakes sit mostly between Low and Medium, which look physiologically alike (few blinks in both).", pt=12.5)

    # 14 -- Speed + dashboard
    s = prs.slides.add_slide(B); header(s, "10 · Real-time system", "Fast enough for live use: 17.7 ms versus a 50 ms limit", 14)
    img(s, FIGS / "latency_breakdown.png", 0.5, 1.2, 7.3, 3.2)
    card(s, 8.0, 1.2, 4.68, 3.2, "Live dashboard (run_dashboard.bat)", [
        "Green / Amber / Red card:: with smoothing so it does not flicker.",
        "Three inputs:: 47 recorded people, an uploaded CSV, or a live webcam.",
        "Also included:: live charts, prediction history, CSV export and all result tables."], 12.5)
    table(s, 0.65, 4.55, 12.03, 1.8,
          ["Mode (one CPU thread)", "Average", "Slowest 5%", "Note"],
          [["PatchTST alone", "1.5 ms", "2.5 ms", "323 KB model; INT8 version is 1.65x smaller"],
           ["Full blend, start to finish", "17.7 ms", "22.7 ms", "Default in the app"],
           ["Webcam eye tracking", "8.6 ms", "10.6 ms", "Proxy signal, not infrared"]], None, 13)
    callout(s, 0.65, 6.45, 12.03, 0.5, "Tested with 14 automated tests and a headless run of every model in the dashboard.", pt=12.5)

    # 15 -- Discussion
    s = prs.slides.add_slide(B); header(s, "11 · Discussion", "What we learned, and where it still falls short", 15)
    img(s, FIGS / "per_subject_macro_f1.png", 0.65, 1.2, 12.03, 2.0)
    card(s, 0.65, 3.3, 5.9, 3.6, "What we learned", [
        "Do not copy forecasting defaults:: RevIN hides the very signal we need.",
        "Mix model types:: sequence and tree models make different mistakes.",
        "Smoothing trades speed for stability:: about 4-10 s of lag buys a steady display.",
        "Generalisation:: 21 of 47 unseen people scored 100% per task, versus 15 for GBDT."], 13)
    card(s, 6.78, 3.3, 5.9, 3.6, "Honest limits", [
        "Raw single windows:: 68.4% Macro-F1 until smoothed.",
        "Warm-up needed:: about 30-60 s of unlabeled data to rescale a new person.",
        "Task order:: COLET runs Tasks 1-4 in order (we cross-checked with a randomised dataset).",
        "Webcams:: only approximate proxies, not infrared pupillometry."], 13, AMBER_SOFT, AMBER, AMBER)

    # 16 -- Conclusion
    s = prs.slides.add_slide(B); header(s, "12 · Conclusion", "We built a working, tested real-time system, and it meets all targets", 16)
    card(s, 0.65, 1.3, 7.3, 3.9, "What we delivered", [
        "Clean data:: three datasets audited and four shortcuts removed.",
        "A better model:: PatchTST adapted for eye signals and blended with GBDT.",
        "Targets met on unseen people:: 82.3% accuracy and 70.3% Macro-F1 live.",
        "Fast and complete:: 17.7 ms on one CPU thread, plus dashboard, tests, Docker, IEEE paper and GitHub."], 13.5)
    card(s, 8.2, 1.3, 4.48, 3.9, "Future work", [
        "Warm-up:: rescale a new person from only their first minute.",
        "Classroom study:: test adaptive hints with infrared trackers.",
        "Webcam calibration:: match webcam proxies to infrared ground truth."], 13.5, BLUE_SOFT, BLUE, BLUE)
    tile(s, 0.65, 5.4, 2.9, 1.5, "82.3% / 70.3%", "Live Acc / Macro-F1", "alpha 0.25 default", GREEN)
    tile(s, 3.75, 5.4, 2.9, 1.5, "81.9% / 77.3%", "Per task Acc / Macro-F1", "188 trials", GREEN)
    tile(s, 6.85, 5.4, 2.9, 1.5, "17.7 ms", "End-to-end latency", "target under 50 ms", AMBER)
    tile(s, 9.95, 5.4, 2.73, 1.5, "Thank you", "Questions welcome", "github.com/awaleed99", BLUE)

    # 17 -- Q&A
    s = prs.slides.add_slide(B); header(s, "Backup · Likely questions", "Ready answers if you are asked", 17)
    qa = [("Why not just 70% on one raw window?", "A single raw window gives 68.4% Macro-F1. Smoothing over recent windows gives 70.3% and full tasks give 77.3%. We report all three openly."),
          ("How did you avoid data leakage?", "Test people never touch training, scaling or tuning. We removed Task-1 baseline, confidence, raw position and trial length."),
          ("Why turn RevIN off?", "RevIN subtracts each window's average, which erases pupil size. Turning it off gave +5.2 accuracy and +6.4 F1 points."),
          ("Why is INT8 slower than FP32?", "The model is tiny, so conversion overhead (about 0.9 ms) outweighs the savings. INT8 is still 1.65x smaller."),
          ("Can a webcam replace infrared?", "No. Webcam values are proxies, labelled in the app and never used for the reported scores.")]
    for i, (q, a) in enumerate(qa):
        y = 1.3 + i * 1.1
        rect(s, 0.65, y, 12.03, 1.0, WHITE, LINE)
        tb = s.shapes.add_textbox(Inches(0.85), Inches(y + 0.06), Inches(11.7), Inches(0.9)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; r = p.add_run(); r.text = "Q: " + q
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(14), True, BLUE
        p = tf.add_paragraph(); p.text = a
        p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(13), INK

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"Saved {TOTAL}-slide deck: {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    build()
