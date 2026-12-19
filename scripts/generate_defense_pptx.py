"""Self-explanatory 17-slide MSc defense deck.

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


def say(s, who, text, y=6.2, h=0.82):
    """Bottom script bar: exactly what to say."""
    rect(s, 0.65, y, 12.03, h, SAY_BG, SAY_LINE, 1.0)
    tb = s.shapes.add_textbox(Inches(0.85), Inches(y + 0.06), Inches(11.65), Inches(h - 0.1))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    r0 = p.add_run()
    r0.text = f"SAY THIS ({who}):  "
    r0.font.name, r0.font.size, r0.font.bold, r0.font.color.rgb = HEAD, Pt(10.5), True, SAY_LINE
    r1 = p.add_run()
    r1.text = text
    r1.font.name, r1.font.size, r1.font.color.rgb = BODY, Pt(12.5), INK
    s.notes_slide.notes_text_frame.text = f"[{who}] {text}"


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

    # 1 ── Title
    s = prs.slides.add_slide(B); bg(s, WHITE)
    rect(s, 0, 0, 0.38, 7.5, INK, None, shape=MSO_SHAPE.RECTANGLE)
    rect(s, 0.38, 0, 0.1, 7.5, BLUE, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(1.05), Inches(0.9), Inches(11.3), Inches(3.0))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = "MSc in Advanced Artificial Intelligence  ·  Conclusion Project Defense"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(13), True, BLUE
    p = tf.add_paragraph(); p.text = "Reading a Learner's Mental Effort from Their Eyes, in Real Time"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(34), True, INK
    p.space_before = Pt(12)
    p = tf.add_paragraph(); p.text = "Real-Time Cognitive Load Estimation via Eye-Tracking and PatchTST Transformers"
    p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(17), SUB
    p.space_before = Pt(10)
    rect(s, 1.05, 4.2, 11.2, 0.02, LINE, None, shape=MSO_SHAPE.RECTANGLE)
    tb = s.shapes.add_textbox(Inches(1.05), Inches(4.4), Inches(11.3), Inches(1.7))
    tf = tb.text_frame
    p = tf.paragraphs[0]; p.text = "Presented by"
    p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(11), True, MUTED
    for nm, rl in [("Abdel Rahman Waleed El Mikaati", "research, dashboard, paper"),
                   ("Abdallah Salah", "data and eye-tracking pipeline"),
                   ("Abdallah Osama El Khateeb", "models, experiments, speed tests")]:
        p = tf.add_paragraph(); p.space_before = Pt(6)
        r = p.add_run(); r.text = nm + "   "
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(16), True, INK
        r = p.add_run(); r.text = "—  " + rl
        r.font.name, r.font.size, r.font.color.rgb = BODY, Pt(14), SUB
    say(s, AR, "Hello everyone. We are Abdel Rahman, Abdallah Salah and Abdallah Osama. Our project is about telling, in real time, how hard a student's brain is working, just by watching their eyes.", y=6.15, h=0.9)

    # 2 ── Roadmap
    s = prs.slides.add_slide(B); header(s, "Roadmap", "Our talk in three simple steps", 2)
    for i, (h, t, who, col) in enumerate([
        ("1. The problem", "Why online learning cannot tell when a student is overloaded, and why this is hard to solve.", AR, BLUE),
        ("2. What we built", "Clean data, a baseline model, and our improved PatchTST model, tested step by step.", f"{SA} → {OS}", TEAL),
        ("3. What we found", "Results on people the model never saw, how fast it runs, a live demo, and honest limits.", f"{OS} → {AR}", AMBER)]):
        x = 0.65 + i * 4.06
        rect(s, x, 1.45, 3.85, 3.95, WHITE, LINE)
        rect(s, x, 1.45, 3.85, 0.09, col, None, shape=MSO_SHAPE.RECTANGLE)
        tb = s.shapes.add_textbox(Inches(x + 0.25), Inches(1.7), Inches(3.4), Inches(3.5)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = h
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(20), True, col
        p = tf.add_paragraph(); p.text = t; p.space_before = Pt(10)
        p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(16), INK
        p = tf.add_paragraph(); p.text = "Presenter: " + who; p.space_before = Pt(14)
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = BODY, Pt(12), True, MUTED
    callout(s, 0.65, 5.5, 12.03, 0.55, "Goal: classify mental effort as Low, Medium or High, correctly on new people, in under 50 milliseconds.")
    say(s, AR, "First I explain the problem, then my teammates show what we built and tested, and finally we show the results, the live demo and the limits.")

    # 3 ── Glossary
    s = prs.slides.add_slide(B); header(s, "Quick glossary", "Six terms you will hear, in plain English", 3)
    terms = [("Cognitive load", "How hard the brain is working right now."),
             ("Pupil dilation", "The pupil grows slightly when thinking harder."),
             ("Window", "A short slice of eye data (1, 3 or 10 seconds) that gets one prediction."),
             ("LOSO test", "Leave-One-Subject-Out: train on 46 people, test on the 47th. Repeat 47 times. This shows it works on new people."),
             ("Macro-F1", "A fair score that treats Low, Medium and High equally, so the model cannot win by guessing the common class."),
             ("EMA smoothing", "Averages the last few predictions so the display does not flicker.")]
    for i, (a, b) in enumerate(terms):
        x, y = 0.65 + (i % 3) * 4.06, 1.4 + (i // 3) * 2.3
        rect(s, x, y, 3.85, 2.1, WHITE, LINE)
        tb = s.shapes.add_textbox(Inches(x + 0.2), Inches(y + 0.15), Inches(3.45), Inches(1.85)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.text = a
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = HEAD, Pt(16), True, BLUE
        p = tf.add_paragraph(); p.text = b; p.space_before = Pt(6)
        p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(13.5), INK
    say(s, AR, "Before we start, here are the key words in simple terms. If a term comes up later, this slide is the reference.")

    # 4 ── Problem
    s = prs.slides.add_slide(B); header(s, "1 · Problem statement", "Online courses cannot tell when a student is overloaded", 4)
    card(s, 0.65, 1.3, 7.3, 3.2, "What goes wrong today", [
        "Same pace for everyone:: learning breaks down when a task is too hard for working memory.",
        "Feedback comes too late:: quiz scores show overload only after it has happened.",
        "Sensors are impractical:: EEG caps work in labs, not at a student's desk.",
        "Eyes react fast:: pupils, fixations and blinks change within seconds of mental effort."], 14)
    card(s, 8.2, 1.3, 4.48, 3.2, "Our objective", [
        "Input:: pupil size, saccades, fixations, blinks",
        "Output:: Low, Medium or High load",
        "Targets:: 70%+ accuracy and 70%+ Macro-F1, under 50 ms"], 14, BLUE_SOFT, BLUE, BLUE)
    tile(s, 0.65, 4.65, 3.85, 1.4, "LOW", "Comfortable pace", "Calm gaze, smaller pupil", GREEN)
    tile(s, 4.74, 4.65, 3.85, 1.4, "MEDIUM", "Active effort", "Busy scanning, moderate pupil", AMBER)
    tile(s, 8.83, 4.65, 3.85, 1.4, "HIGH", "Overload risk", "Wide pupil, many blinks", RED)
    say(s, AR, "Online platforms treat all students the same and only see quiz results, which arrive too late. Eyes show mental effort within seconds and need no wearable device, so we use them to detect Low, Medium and High load.")

    # 5 ── Challenges
    s = prs.slides.add_slide(B); header(s, "2 · Challenges", "Four reasons this is genuinely hard", 5)
    card(s, 0.65, 1.3, 5.95, 2.25, "1. People are very different", [
        "Resting pupil size varies by millimetres between people.",
        "Task effect is only ~0.2–0.4 mm, so models memorise people instead of effort."], 13.5)
    card(s, 6.73, 1.3, 5.95, 2.25, "2. Noisy eye signals", [
        "Blinks create fake pupil drops and gaze spikes.",
        "One 2D dataset reached only ~42% accuracy because of headset drift."], 13.5)
    card(s, 0.65, 3.7, 5.95, 2.3, "3. The Medium class is blurry", [
        "Medium is only 13% of our data, High is 67%.",
        "Medium looks like Low (few blinks) and like High (busy scanning)."], 13.5)
    card(s, 6.73, 3.7, 5.95, 2.3, "4. Must run on a normal laptop", [
        "Under 50 ms on one CPU thread, no GPU.",
        "Webcams are not infrared trackers, so we label them honestly as proxies."], 13.5)
    say(s, AR, "Four things make this hard: people differ a lot, eye signals are noisy, Medium is the smallest and blurriest class, and everything must run fast on an ordinary laptop.", y=6.15, h=0.9)

    # 6 ── Gap analysis
    s = prs.slides.add_slide(B); header(s, "3 · Gap analysis", "What earlier work did, and what was still missing", 6)
    table(s, 0.65, 1.3, 12.03, 3.7,
          ["Study", "What they did", "Tested on new people?", "Real-time?", "What was missing"],
          [["Palinko 2010", "Pupil change as load signal", "No", "No", "No machine-learning model"],
           ["Appel 2018", "Pupil features + voting", "Yes (70.4%)", "Slow", "Hand-made features, no F1 or speed report"],
           ["Duchowski 2020", "Pupil index (LHIPA)", "Partly", "Near", "One number, not 3 classes"],
           ["Ktistakis 2022", "COLET dataset + classic ML", "Yes", "No", "3-class result only ~59%"],
           ["Chen 2023", "Pupil and blink analysis", "No", "No", "Explains, does not predict"],
           ["Nie 2023", "PatchTST for forecasting", "n/a", "GPU", "Its defaults erase pupil size"],
           ["OUR WORK", "PatchTST fixed for eyes + GBDT", "Yes, 47 people", "17.7 ms CPU", "Fills the gap"]],
          [1.9, 3.1, 2.2, 1.6, 3.23], 11.5, True)
    callout(s, 0.65, 5.15, 12.03, 0.9, "The gap: nobody had adapted PatchTST to eye signals and tested it strictly on unseen people with real-time speed on a normal CPU.", pt=14)
    say(s, AR, "Earlier studies proved that eyes reflect effort, but they were offline, used simple features, or reached only about 59% on three classes. PatchTST is strong, but its default settings hide pupil size. Fixing that is our contribution. Now Salah explains the data.")

    # 7 ── Data
    s = prs.slides.add_slide(B); header(s, "4 · Data", "We chose COLET v3 and removed four hidden shortcuts", 7)
    img(s, FIGS / "fig1_feature_pipeline.png", 0.65, 1.2, 12.03, 2.0)
    table(s, 0.65, 3.3, 6.9, 2.15,
          ["Task → class", "Pupil (mm)", "Blinks", "Self-rated effort"],
          [["Task 1 → Low", "3.45", "3.0", "19.4"], ["Task 2 → Medium", "3.62", "2.1", "28.7"],
           ["Task 3 → High", "3.71", "20.3", "45.0"], ["Task 4 → High", "3.79", "18.7", "51.9"]], None, 12)
    card(s, 7.75, 3.3, 4.93, 2.75, "Shortcuts we removed", [
        "Task-1 baseline:: it would unfairly define Low",
        "Tracker confidence and trial length",
        "Raw screen (x, y) position",
        "Test people never touched training"], 12.5, TEAL_SOFT, TEAL, TEAL)
    say(s, SA, "We checked three public datasets and picked COLET v3: 47 people, 240 Hz infrared tracking, real pupil size in millimetres, and effort ratings that rise from Task 1 to Task 4. We also found four shortcuts that could inflate results and removed them.", y=6.15, h=0.9)

    # 8 ── Features
    s = prs.slides.add_slide(B); header(s, "5 · Features", "Each eye recording becomes two simple inputs", 8)
    img(s, FIGS / "eda_colet_distributions.png", 0.65, 1.25, 7.2, 4.8)
    card(s, 8.05, 1.25, 4.63, 4.8, "What the model sees", [
        "For PatchTST:: 9 signals over time (pupil, pupil speed, gaze speed, gaze spread, fixation, saccade, blinks).",
        "For GBDT:: 44 summary numbers per window (averages, counts, rates).",
        "Fair to every person:: each signal is rescaled per person, without using labels.",
        "Chart:: pupil size and blinks rise as load goes Low → High."], 12.5)
    say(s, SA, "From each recording we build two views: nine signals over time for the Transformer, and forty-four summary numbers for the baseline. The chart shows pupil size and blinks rising with load, which confirms the signal is real. Now Osama presents the models.")

    # 9 ── Baseline
    s = prs.slides.add_slide(B); header(s, "6 · Baseline", "Baseline: a strong tree model (GBDT) on summary numbers", 9)
    card(s, 0.65, 1.3, 5.9, 2.9, "How it works", [
        "Gradient-boosted trees:: 250 trees, depth 6.",
        "Balanced class weights:: so Medium is not ignored.",
        "Same test as PatchTST:: same 47 people, same windows.",
        "Fast:: about 10 ms on one CPU thread."], 13.5)
    card(s, 6.78, 1.3, 5.9, 2.9, "Its strength and weakness", [
        "Strength:: 79.2% accuracy and 90.6% F1 on High at 10 s.",
        "Weakness:: summaries lose time order, so Medium is missed.",
        "Result:: Medium recall only 44.7%, Macro-F1 stays under 70%."], 13.5, TEAL_SOFT, TEAL, TEAL)
    table(s, 0.65, 4.35, 12.03, 1.65,
          ["GBDT window", "Accuracy", "Macro-F1", "Per full task: Accuracy / Macro-F1"],
          [["1 second", "68.5%", "57.4%", "76.1% / 70.1%"], ["3 seconds", "72.6%", "60.3%", "73.9% / 67.1%"],
           ["10 seconds", "79.2%", "65.3%", "76.6% / 69.8%"]], None, 12)
    say(s, OS, "Our baseline is a strong tree model. It is great at spotting High load, but because it only sees summary numbers it often misses Medium. It never passes 70% Macro-F1 at 3 or 10 seconds, which leaves room for a sequence model.", y=6.15, h=0.9)

    # 10 ── Proposed
    s = prs.slides.add_slide(B); header(s, "7 · Proposed model", "Our model: PatchTST, changed to suit eye signals", 10)
    img(s, FIGS / "fig2_patchtst_architecture.png", 0.65, 1.2, 12.03, 2.1)
    card(s, 0.65, 3.4, 5.9, 2.65, "Two key changes", [
        "No RevIN:: it subtracts the window average and erases pupil size, our main signal.",
        "Joint-channel patches:: all 9 signals are read together, so pupil, gaze and blinks interact.",
        "Small and fast:: 80,195 parameters."], 12.5)
    card(s, 6.78, 3.4, 5.9, 2.65, "Final system = blend + smoothing", [
        "Blend:: average 3 PatchTST runs with GBDT, 50/50, no tuning.",
        "Why:: PatchTST finds Medium, GBDT is sharp on High.",
        "Smoothing (EMA):: averages recent windows to stop flicker."], 12.5, BLUE_SOFT, BLUE, BLUE)
    say(s, OS, "We kept PatchTST's patch idea but made two changes. We removed RevIN, because it wipes out pupil size, and we feed all nine signals together. Then we blend three PatchTST runs with the tree model and smooth over time. It is tiny: about 80 thousand parameters.", y=6.15, h=0.9)

    # 11 ── Ablation
    s = prs.slides.add_slide(B); header(s, "8 · Ablation study", "Each change was tested alone, and each one helped", 11)
    table(s, 0.65, 1.3, 12.03, 4.1,
          ["Step", "What we changed", "Accuracy", "Macro-F1", "Lesson"],
          [["1", "Raw features, no per-person scaling", "54.3%", "44.9%", "Fails on new people"],
           ["2", "Scale pupil per person", "60.2%", "48.6%", "+5.9 points"],
           ["3", "Scale all 9 signals per person", "68.9%", "57.3%", "+8.7 points"],
           ["4", "PatchTST with default RevIN", "64.7%", "52.9%", "RevIN hurts"],
           ["5", "Turn RevIN off", "69.8%", "59.2%", "+5.2 Acc, +6.4 F1"],
           ["6", "Joint-channel patches (full task F1)", "81.4%", "76.6%", "+4 F1, 9x faster"],
           ["7", "3 runs + GBDT + smoothing", "82.3%", "70.3%", "Passes 70% live"]],
          [0.8, 4.6, 1.8, 1.8, 3.03], 12, True)
    callout(s, 0.65, 5.5, 12.03, 0.55, "All design choices were fixed on a separate 10-fold test, then evaluated once on the 47-person test.", TEAL_SOFT, TEAL, 13)
    say(s, OS, "This table is the story of our improvements. Scaling every signal per person helped a lot. Removing RevIN helped. Reading all signals together helped again, and blending with the tree model plus smoothing pushed us over 70% in live use.", y=6.15, h=0.9)

    # 12 ── Results
    s = prs.slides.add_slide(B); header(s, "9 · Results", "On 47 unseen people we pass 70% accuracy and Macro-F1", 12)
    img(s, FIGS / "fig4_model_comparison.png", 0.5, 1.2, 12.3, 2.75)
    table(s, 0.65, 4.0, 12.03, 2.1,
          ["Model (10 s unless noted)", "Single window", "Live, smoothed (α=0.25)", "Live (α=0.10)", "Whole task (188)"],
          [["GBDT baseline", "79.2% / 65.3%", "81.2% / 67.5%", "81.7% / 68.1%", "76.6% / 69.8%"],
           ["PatchTST alone", "74.8% / 64.5%", "77.3% / 66.8%", "80.7% / 70.1%", "81.4% / 76.9%"],
           ["FINAL: blend of both", "80.8% / 68.4%", "82.3% / 70.3%", "83.8% / 72.4%", "81.9% / 77.3%"]],
          [3.0, 2.2, 2.6, 2.1, 2.13], 12, True)
    say(s, OS, "Numbers are accuracy over Macro-F1 on people the model never saw. Our final blend passes 70% on both when smoothed, and per full task it reaches 81.9% and 77.3%. A raw single window gives 68.4% Macro-F1, so we report that openly.", y=6.18, h=0.86)

    # 13 ── Errors + stats
    s = prs.slides.add_slide(B); header(s, "9 · Results", "The blend removes most High→Medium mistakes, and it is statistically better", 13)
    img(s, FIGS / "fig3_confusion_matrix.png", 0.5, 1.2, 12.3, 2.7)
    table(s, 0.65, 3.98, 7.3, 2.1,
          ["Blend vs GBDT (47 people)", "Gain in F1", "p-value (t-test)", "p-value (Wilcoxon)"],
          [["Single window", "+3.5 pts", "0.00016", "0.00063"], ["Smoothed α=0.25", "+3.5 pts", "0.0071", "0.026"],
           ["Smoothed α=0.10", "+5.4 pts", "0.0020", "0.0023"], ["Whole task", "+9.2 pts", "0.00066", "0.0022"]], None, 12)
    card(s, 8.15, 3.98, 4.53, 2.1, "How to read this", [
        "High→Medium errors:: 456 down to 146 (0 of 94 per task).",
        "p below 0.05:: the gain is not luck."], 12.5, TEAL_SOFT, TEAL, TEAL)
    say(s, OS, "In the matrices, mistakes now sit mainly between Low and Medium, which is expected because they look alike. We compared against the baseline across all 47 people with two tests, and every difference is significant, with p-values below 0.03.", y=6.15, h=0.9)

    # 14 ── Speed + dashboard
    s = prs.slides.add_slide(B); header(s, "10 · Real-time system", "Fast enough for live use: 17.7 ms versus a 50 ms limit", 14)
    img(s, FIGS / "latency_breakdown.png", 0.5, 1.2, 7.3, 3.1)
    card(s, 8.0, 1.2, 4.68, 3.1, "Live dashboard (run_dashboard.bat)", [
        "Green / Amber / Red:: load card with smoothing.",
        "3 inputs:: 47 recorded people, uploaded CSV, or webcam.",
        "Extras:: live charts, history, CSV export."], 12.5)
    table(s, 0.65, 4.4, 12.03, 1.65,
          ["Mode (one CPU thread)", "Average", "Slowest 5%", "Note"],
          [["PatchTST alone", "1.5 ms", "2.5 ms", "323 KB model"], ["Full blend, start to finish", "17.7 ms", "22.7 ms", "Default in the app"],
           ["Webcam eye tracking", "8.6 ms", "10.6 ms", "Proxy, not infrared"]], None, 12)
    say(s, AR, "On one laptop CPU thread, PatchTST alone takes 1.5 milliseconds and the full blend takes 17.7, well under the 50 limit. Now I will show the dashboard live: pick a person, press Run, and the card turns green, amber or red.", y=6.15, h=0.9)

    # 15 ── Discussion
    s = prs.slides.add_slide(B); header(s, "11 · Discussion", "What we learned, and where it still falls short", 15)
    img(s, FIGS / "per_subject_macro_f1.png", 0.65, 1.2, 12.03, 2.0)
    card(s, 0.65, 3.3, 5.9, 2.75, "What we learned", [
        "Do not copy forecasting defaults:: RevIN hides the pupil signal.",
        "Mix model types:: sequence + trees make different mistakes.",
        "Smoothing trades speed for stability.",
        "21 of 47 people:: scored 100% per task."], 12.5)
    card(s, 6.78, 3.3, 5.9, 2.75, "Honest limits", [
        "Raw single windows:: 68.4% Macro-F1 until smoothed.",
        "Smoothing lag:: about 4–10 s.",
        "Warm-up needed:: ~30–60 s to rescale a new person.",
        "Webcams:: only a proxy, not infrared."], 12.5, AMBER_SOFT, AMBER, AMBER)
    say(s, AR, "The main lesson is that forecasting tricks do not transfer blindly to body signals. Blending different model types and smoothing over time helps a lot. The limits are that raw single windows stay near 68%, smoothing adds a short delay, and webcams are only approximate.", y=6.15, h=0.9)

    # 16 ── Conclusion
    s = prs.slides.add_slide(B); header(s, "12 · Conclusion", "We built a working, tested real-time system, and it meets all targets", 16)
    card(s, 0.65, 1.3, 7.3, 4.7, "What we delivered", [
        "Clean data:: 3 datasets checked, four shortcuts removed.",
        "Better model:: PatchTST adapted for eye signals + GBDT blend.",
        "Targets met on unseen people:: 82.3% accuracy and 70.3% Macro-F1 live; 81.9% and 77.3% per task.",
        "Fast:: 17.7 ms end to end on one CPU thread.",
        "Complete package:: dashboard, tests (14 pass), Docker, IEEE paper, GitHub."], 13.5)
    card(s, 8.2, 1.3, 4.48, 4.7, "Future work", [
        "Warm-up:: rescale a new person from just the first minute.",
        "Classroom study:: test adaptive hints with infrared eye trackers.",
        "Webcam calibration:: match webcam proxies to infrared data."], 13.5, BLUE_SOFT, BLUE, BLUE)
    say(s, AR, "To conclude: we built and tested a real-time eye-based cognitive load estimator that meets the accuracy, Macro-F1 and speed targets on new people. Everything is on GitHub. Thank you, we are happy to take questions.", y=6.15, h=0.9)

    # 17 ── Q&A cheat sheet
    s = prs.slides.add_slide(B); header(s, "Backup · Likely questions", "Ready answers if you are asked", 17)
    qa = [("Why not just 70% on one window?", "A single raw window gives 68.4% Macro-F1. Smoothing over recent windows gives 70.3%, and full tasks give 77.3%. We report all three openly."),
          ("How did you avoid data leakage?", "Test people never touch training, scaling or tuning. We removed Task-1 baseline, confidence, raw position and trial length."),
          ("Why turn RevIN off?", "RevIN subtracts each window's average, which erases pupil size. Turning it off gave +5.2 accuracy and +6.4 F1 points."),
          ("Why is INT8 slower than FP32?", "The model is tiny, so conversion overhead (about 0.9 ms) outweighs savings. INT8 is still 1.65x smaller."),
          ("Can a webcam replace infrared?", "No. Webcam values are proxies, labelled in the app and never used for the reported scores.")]
    for i, (q, a) in enumerate(qa):
        y = 1.28 + i * 1.0
        rect(s, 0.65, y, 12.03, 0.92, WHITE, LINE)
        tb = s.shapes.add_textbox(Inches(0.85), Inches(y + 0.04), Inches(11.7), Inches(0.85)); tf = tb.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; r = p.add_run(); r.text = "Q: " + q + "   "
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = HEAD, Pt(12.5), True, BLUE
        p = tf.add_paragraph(); p.text = a
        p.font.name, p.font.size, p.font.color.rgb = BODY, Pt(11.5), INK
    s.notes_slide.notes_text_frame.text = "Backup slide: keep hidden unless asked."

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"Saved {TOTAL}-slide self-explanatory deck: {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    build()
