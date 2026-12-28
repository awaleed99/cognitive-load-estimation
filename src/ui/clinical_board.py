"""Clinical Acuity Board UI components, inline SVG icons, CSS tokens, and Plotly plates.

Designed for projector-distance legibility in a bright university MSc defense hall
as well as close-up podium laptop operation (WCAG AA >= 5.3:1 contrast across all
state blocks, zero emoji glyphs, zero one-sided borders, zero decorative gradients).
"""

from __future__ import annotations

from typing import Dict, List, Optional
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.data.dataset_loader import CLASS_NAMES

# High-acuity semantic state palette (all solid fills >= 5.3:1 contrast against #FFFFFF)
STATE_TOKENS: Dict[str, Dict[str, str]] = {
    "Low": {
        "index": "STATE 1/3",
        "code": "LOW",
        "solid": "#0B7A58",
        "solid_sub": "#D1FAE5",
        "tint_bg": "#E7F6F0",
        "tint_border": "#0B7A58",
        "tint_ink": "#075E43",
        "trace": "#0B7A58",
        "desc": "Optimal / Comfortable Cognitive Workload",
    },
    "Medium": {
        "index": "STATE 2/3",
        "code": "MEDIUM",
        "solid": "#A34E05",
        "solid_sub": "#FEF3C7",
        "tint_bg": "#FDF2E7",
        "tint_border": "#A34E05",
        "tint_ink": "#7C3A03",
        "trace": "#C25E00",
        "desc": "Moderate Sustained Mental Engagement",
    },
    "High": {
        "index": "STATE 3/3",
        "code": "HIGH",
        "solid": "#BE1E26",
        "solid_sub": "#FEE2E2",
        "tint_bg": "#FCEBEC",
        "tint_border": "#BE1E26",
        "tint_ink": "#99181E",
        "trace": "#BE1E26",
        "desc": "Elevated Cognitive Overload & Fatigue Risk",
    },
}

TASK_PHASE_META = {
    "task-1": ("T1", "Task 1", "Low"),
    "task-2": ("T2", "Task 2", "Medium"),
    "task-3": ("T3", "Task 3", "High"),
    "task-4": ("T4", "Task 4", "High"),
}

# Consistent 1.75px-stroke inline SVGs (no Unicode/emoji icons)
SVG_ICONS = {
    "eye": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7Z"/>'
        '<circle cx="12" cy="12" r="3.2"/></svg>'
    ),
    "shield": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10Z"/>'
        '<path d="m9 12 2 2 4-4"/></svg>'
    ),
    "alert": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="m10.3 3.9-8.5 14.2A2 2 0 0 0 3.5 21h17a2 2 0 0 0 1.7-2.9L13.7 3.9a2 2 0 0 0-3.4 0Z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "check": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="9"/><path d="m8.5 12.5 2.3 2.3 4.7-4.8"/></svg>'
    ),
    "camera": (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3Z"/>'
        '<circle cx="12" cy="13" r="3.2"/></svg>'
    ),
}


def get_clinical_stylesheet() -> str:
    """Return full CSS token & component system for the Clinical Acuity Board."""
    return """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Public+Sans:wght@400;500;600;700;800&display=swap');

      :root {
        --cab-bg: #F6F7F9;
        --cab-surface: #FFFFFF;
        --cab-panel-tint: #EAEFF5;
        --cab-rail: #162235;
        --cab-rail-surface: #1F304A;
        --cab-rail-border: #384E6E;
        --cab-rail-ink: #F8FAFC;
        --cab-rail-muted: #CBD5E1;
        --cab-ink: #111827;
        --cab-ink-secondary: #334155;
        --cab-ink-muted: #475569;
        --cab-rule-strong: #162235;
        --cab-rule: #CBD5E1;
        --cab-low: #0B7A58;
        --cab-med: #A34E05;
        --cab-high: #BE1E26;
        --cab-focus: #1D4ED8;
        --cab-font-sans: 'Public Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --cab-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Consolas, monospace;
      }

      html, body, [class*="css"] {
        font-family: var(--cab-font-sans);
        color: var(--cab-ink);
        font-variant-numeric: tabular-nums;
      }
      ::selection { background: #162235; color: #FFFFFF; }
      *:focus-visible { outline: 2px solid var(--cab-focus) !important; outline-offset: 2px !important; }

      .block-container {
        padding-top: 2.45rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1420px !important;
      }
      header[data-testid="stHeader"] { background: rgba(246, 247, 249, 0.92) !important; }
      [data-testid="stStatusWidget"] *,
      header[data-testid="stHeader"] label,
      [data-testid="stAppViewContainer"] label {
        color: #1E293B !important;
      }

      [data-testid="stMain"] label,
      [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
      [data-testid="stMain"] [data-testid="stWidgetLabel"] span {
        color: #1E293B !important;
      }

      /* Committed Clinical Slate Left Control Rail */
      section[data-testid="stSidebar"] {
        background-color: var(--cab-rail) !important;
        border-right: 2px solid #0D1522 !important;
      }
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
      section[data-testid="stSidebar"] [data-testid="stTickBarMin"],
      section[data-testid="stSidebar"] [data-testid="stTickBarMax"],
      section[data-testid="stSidebar"] [data-testid="stThumbValue"],
      section[data-testid="stSidebar"] .stSlider div,
      section[data-testid="stSidebar"] [data-baseweb="slider"] div,
      section[data-testid="stSidebar"] label,
      section[data-testid="stSidebar"] p,
      section[data-testid="stSidebar"] small,
      section[data-testid="stSidebar"] span {
        color: var(--cab-rail-ink) !important;
      }
      section[data-testid="stSidebar"] button svg,
      section[data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: var(--cab-rail-ink) !important;
        color: var(--cab-rail-ink) !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: var(--cab-rail-surface) !important;
        border-color: var(--cab-rail-border) !important;
        color: var(--cab-rail-ink) !important;
        border-radius: 6px !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="select"] span,
      section[data-testid="stSidebar"] [data-baseweb="select"] div {
        color: var(--cab-rail-ink) !important;
      }
      [data-testid="stMain"] [data-baseweb="slider"] [role="slider"] > div,
      [data-testid="stMain"] [data-testid="stThumbValue"] {
        background-color: #F6F7F9 !important;
        color: #111827 !important;
        padding: 0 4px !important;
        border-radius: 3px !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
        background-color: #38BDF8 !important;
        border: 2px solid #FFFFFF !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] > div,
      section[data-testid="stSidebar"] [data-testid="stThumbValue"] {
        background-color: #162235 !important;
        color: #F8FAFC !important;
        padding: 0 4px !important;
        border-radius: 3px !important;
      }
      section[data-testid="stSidebar"] hr {
        border-color: var(--cab-rail-border) !important;
        margin: 1rem 0 !important;
      }

      .rail-title {
        font-size: 1.02rem; font-weight: 800; letter-spacing: -0.01em;
        color: #FFFFFF; padding-bottom: 0.55rem; border-bottom: 1px solid var(--cab-rail-border);
        margin-bottom: 0.75rem; display: flex; align-items: center; gap: 0.5rem;
      }
      .rail-proof {
        background: #0F1826; border: 1px solid var(--cab-rail-border); border-radius: 6px;
        padding: 0.85rem 0.95rem; margin-top: 0.65rem;
      }
      .rail-proof-hd {
        font-size: 0.8rem; font-weight: 700; color: #E2E8F0; letter-spacing: 0.02em;
        padding-bottom: 0.45rem; margin-bottom: 0.45rem; border-bottom: 1px solid #263852;
        display: flex; align-items: center; gap: 0.4rem;
      }
      .rail-kv {
        display: flex; justify-content: space-between; align-items: baseline;
        font-size: 0.8rem; line-height: 1.75; color: #CBD5E1;
      }
      .rail-kv b {
        font-family: var(--cab-font-mono); font-weight: 700; color: #6EE7B7;
      }
      .rail-hw {
        margin-top: 0.75rem; border: 1px solid #293B56; border-radius: 6px;
        padding: 0.7rem 0.85rem; background: #131E30; font-size: 0.79rem;
      }
      .rail-hw-row {
        display: flex; justify-content: space-between; padding: 0.18rem 0; color: #CBD5E1;
      }
      .rail-hw-row code {
        font-family: var(--cab-font-mono); color: #F8FAFC; background: transparent; padding: 0; font-weight: 600;
      }

      /* Top Masthead Strip (no gradient, uniform clinical border) */
      .cab-masthead {
        background: var(--cab-surface);
        border: 1.5px solid var(--cab-rule-strong);
        border-radius: 4px;
        padding: 0.95rem 1.35rem;
        margin-bottom: 0.95rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.85rem;
      }
      .cab-title {
        font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; color: var(--cab-ink); margin: 0;
        line-height: 1.2;
      }
      .cab-authors {
        font-size: 0.84rem; font-weight: 500; color: var(--cab-ink-secondary); margin-top: 0.22rem;
      }
      .cab-spec-strip {
        display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center;
      }
      .cab-spec-tag {
        font-family: var(--cab-font-mono); font-size: 0.78rem; font-weight: 600;
        padding: 0.28rem 0.62rem; border-radius: 4px;
        background: var(--cab-panel-tint); color: var(--cab-ink); border: 1px solid #B8C4D4;
      }
      .cab-spec-tag-pass {
        background: #E7F6F0; color: #075E43; border-color: #0B7A58; font-weight: 700;
      }

      /* Navigation Tabs */
      div[data-baseweb="tab-list"] {
        gap: 0.25rem !important;
        border-bottom: 2px solid var(--cab-rule) !important;
        background: var(--cab-surface);
        padding: 0 0.6rem;
        border-radius: 6px 6px 0 0;
      }
      button[data-baseweb="tab"] {
        font-family: var(--cab-font-sans) !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        color: var(--cab-ink-muted) !important;
        padding: 0.7rem 1.05rem !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--cab-rail) !important;
      }

      /* Standard Buttons & Form Controls */
      div.stButton > button {
        font-family: var(--cab-font-sans) !important;
        font-weight: 700 !important;
        font-size: 0.84rem !important;
        white-space: nowrap !important;
        border-radius: 5px !important;
        border: 1.5px solid #94A3B8 !important;
        padding: 0.48rem 0.8rem !important;
        transition: background-color 160ms ease-out, border-color 160ms ease-out, color 160ms ease-out !important;
      }
      div.stButton > button[kind="primary"] {
        background-color: var(--cab-rail) !important;
        border-color: var(--cab-rail) !important;
        color: #FFFFFF !important;
      }
      div.stButton > button[kind="primary"]:hover {
        background-color: #223552 !important;
        border-color: #223552 !important;
      }
      div.stButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        color: var(--cab-ink) !important;
      }
      div.stButton > button[kind="secondary"]:hover {
        background-color: var(--cab-panel-tint) !important;
        border-color: var(--cab-rail) !important;
      }

      /* Signature Move: Workload Acuity Horizon Board */
      .acuity-board {
        display: grid;
        grid-template-columns: minmax(280px, 340px) 1fr;
        border: 2px solid var(--cab-rule-strong);
        border-radius: 0;
        background: var(--cab-surface);
        overflow: hidden;
        margin: 0.65rem 0 0.9rem 0;
      }
      @media (max-width: 900px) {
        .acuity-board { grid-template-columns: 1fr; }
      }
      .acuity-stamp {
        padding: 1.35rem 1.45rem;
        color: #FFFFFF;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        border-right: 2px solid var(--cab-rule-strong);
      }
      .acuity-stamp-top {
        display: flex; justify-content: space-between; align-items: center;
        font-family: var(--cab-font-mono); font-size: 0.76rem; font-weight: 700;
        letter-spacing: 0.04em;
      }
      .acuity-sensor-tag {
        padding: 0.16rem 0.48rem; border-radius: 3px;
        border: 1px solid rgba(255, 255, 255, 0.55);
        background: rgba(0, 0, 0, 0.16);
      }
      .acuity-showing {
        font-size: 1.05rem; font-weight: 700; color: #FFFFFF; margin-bottom: 0.35rem;
      }
      .acuity-word {
        font-size: 3.35rem; font-weight: 800; letter-spacing: -0.03em;
        line-height: 1.0; margin: 0.55rem 0 0.35rem 0; color: #FFFFFF;
      }
      .acuity-desc {
        font-size: 0.86rem; font-weight: 600; line-height: 1.35; margin-bottom: 0.65rem;
      }
      .acuity-meta {
        font-family: var(--cab-font-mono); font-size: 0.79rem; font-weight: 600;
        padding-top: 0.55rem; border-top: 1px solid rgba(255, 255, 255, 0.32);
        display: flex; justify-content: space-between; gap: 0.5rem; flex-wrap: wrap;
      }

      .acuity-right {
        display: flex; flex-direction: column; justify-content: space-between;
      }
      .phase-ribbon {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
        border-bottom: 1.5px solid var(--cab-rule);
        background: #FAFBFD;
      }
      .phase-cell {
        padding: 0.75rem 0.95rem;
        border-right: 1px solid var(--cab-rule);
        display: flex; flex-direction: column; gap: 0.18rem;
      }
      .phase-cell:last-child { border-right: none; }
      .phase-cell-active {
        outline: 2px solid var(--cab-rule-strong);
        outline-offset: -2px;
      }
      .phase-head {
        display: flex; justify-content: space-between; align-items: center;
        font-family: var(--cab-font-mono); font-size: 0.78rem; font-weight: 700;
        color: var(--cab-ink-secondary);
      }
      .phase-state {
        font-size: 1.15rem; font-weight: 800; letter-spacing: -0.01em;
      }
      .phase-sub {
        font-family: var(--cab-font-mono); font-size: 0.78rem; color: var(--cab-ink-muted);
        white-space: nowrap;
      }

      /* Probability Horizon Bar + Hairline Telemetry Lattice */
      .prob-bar-wrap {
        padding: 0.7rem 1.1rem 0.55rem 1.1rem;
        border-bottom: 1px solid var(--cab-rule);
      }
      .prob-bar-labels {
        display: flex; justify-content: space-between; align-items: center;
        font-family: var(--cab-font-mono); font-size: 0.77rem; font-weight: 600;
        color: var(--cab-ink-secondary); margin-bottom: 0.35rem; flex-wrap: wrap; gap: 0.5rem;
      }
      .prob-track {
        display: flex; width: 100%; height: 11px; border-radius: 3px; overflow: hidden;
        border: 1px solid #94A3B8; background: #E2E8F0;
      }
      .telemetry-lattice {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
      }
      @media (max-width: 780px) {
        .telemetry-lattice { grid-template-columns: repeat(2, 1fr); }
      }
      .tel-cell {
        padding: 0.75rem 1.05rem;
        border-right: 1px solid var(--cab-rule);
        display: flex; flex-direction: column; justify-content: center;
      }
      .tel-cell:last-child { border-right: none; }
      .tel-lbl {
        font-size: 0.78rem; font-weight: 700; color: var(--cab-ink-muted);
      }
      .tel-val {
        font-family: var(--cab-font-mono); font-size: 1.22rem; font-weight: 700;
        color: var(--cab-ink); margin-top: 0.15rem; text-align: right;
      }
      .tel-sub {
        font-family: var(--cab-font-mono); font-size: 0.78rem; color: var(--cab-ink-secondary);
        margin-top: 0.1rem; text-align: right;
      }

      /* Full-border Notice Panels (zero one-sided left bars, <=72ch measure) */
      .cab-notice {
        border-radius: 6px; padding: 0.75rem 1rem; margin: 0.55rem 0;
        font-size: 0.85rem; line-height: 1.48;
        display: flex; align-items: flex-start; gap: 0.65rem;
        border: 1.5px solid var(--cab-rule); background: var(--cab-surface); color: var(--cab-ink);
      }
      .cab-notice > div { max-width: 72ch; }
      .cab-notice-warn {
        background: #FDF6EC; border-color: #A34E05; color: #5C2B02;
      }
      .cab-notice-ok {
        background: #E7F6F0; border-color: #0B7A58; color: #064E38;
      }
      .cab-notice-info {
        background: #EFF4FA; border-color: #384E6E; color: #162235;
      }
      .cab-notice-icon { flex-shrink: 0; margin-top: 0.1rem; }

      .cab-protocol-grid {
        display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.6rem; margin: 0.55rem 0 0.8rem 0;
      }
      @media (max-width: 900px) {
        .cab-protocol-grid { grid-template-columns: repeat(2, 1fr); }
      }
      .cab-step {
        background: var(--cab-surface); border: 1px solid var(--cab-rule); border-radius: 5px;
        padding: 0.65rem 0.8rem; font-size: 0.8rem; line-height: 1.4; color: var(--cab-ink-secondary);
      }
      .cab-step b { color: var(--cab-ink); display: block; margin-bottom: 0.15rem; font-size: 0.82rem; }

      .cab-section-title {
        font-size: 1.05rem; font-weight: 800; color: var(--cab-ink);
        margin: 1.25rem 0 0.55rem 0; padding-bottom: 0.35rem;
        border-bottom: 1.5px solid var(--cab-rule);
      }
    </style>
    """


def render_masthead_html() -> str:
    return (
        '<div class="cab-masthead">'
        '  <div>'
        '    <h1 class="cab-title">Real-Time Cognitive Load Telemetry Console</h1>'
        '    <div class="cab-authors">MSc in Advanced AI (2026) &middot; Abdel Rahman Waleed El Mikaati &middot; Abdallah Salah &middot; Abdallah Osama El Khateeb</div>'
        '  </div>'
        '  <div class="cab-spec-strip">'
        '    <span class="cab-spec-tag">COLET v3 &middot; 47 Subjects &middot; 240 Hz 3D Pupil</span>'
        '    <span class="cab-spec-tag">PatchTST(x3) + GBDT Ensemble</span>'
        '    <span class="cab-spec-tag cab-spec-tag-pass">LOSO EMA: 82.3% Acc / 70.3% F1</span>'
        '    <span class="cab-spec-tag cab-spec-tag-pass">CPU: 1.48 ms PTST &middot; 17.7 ms E2E</span>'
        '  </div>'
        '</div>'
    )


def render_notice_html(body_html: str, tone: str = "info") -> str:
    icon_key = "alert" if tone == "warn" else ("check" if tone == "ok" else "shield")
    cls = f"cab-notice cab-notice-{tone}"
    return (
        f'<div class="{cls}">'
        f'  <span class="cab-notice-icon">{SVG_ICONS[icon_key]}</span>'
        f'  <div>{body_html}</div>'
        f'</div>'
    )


def summarize_recording(sdf: pd.DataFrame) -> pd.Series:
    """Collapse a session into one result: mean model probability, every task weighted equally."""
    cols = ["raw_prob_low", "raw_prob_medium", "raw_prob_high"]
    probs = sdf.groupby("task_block")[cols].mean().mean().to_numpy()
    blocks = sdf["task_block"].unique()
    row = {c: float(sdf[c].mean()) for c in ("pupil_dilation_z", "saccade_freq_hz", "fix_dur_mean_s", "blink_rate_bpm") if c in sdf}
    state = CLASS_NAMES[int(probs.argmax())]
    row.update({
        "smoothed_state": state, "raw_state": state, "confidence": float(probs.max()), "timestamp_s": float(sdf["timestamp_s"].iloc[-1]),
        "task_block": str(blocks[0]) if len(blocks) == 1 else "",
        "prob_low": float(probs[0]), "prob_medium": float(probs[1]), "prob_high": float(probs[2]), "whole_recording": True,
    })
    return pd.Series(row)


def render_acuity_horizon_html(
    sdf: pd.DataFrame,
    cur_row: pd.Series,
    is_proxy: bool,
    frames_total: int,
    sensor: Optional[str] = None,
) -> str:
    """Render the signature Workload Acuity Horizon Board (state block + T1-T4 phase ribbon + tabular telemetry)."""
    state_name = str(cur_row["smoothed_state"])
    raw_state = str(cur_row["raw_state"])
    conf = float(cur_row["confidence"])
    ts = float(cur_row["timestamp_s"])
    st_tok = STATE_TOKENS.get(state_name, STATE_TOKENS["Low"])

    sensor_badge = sensor or ("WEBCAM PROXY" if is_proxy else "INFRARED 3D")
    cur_blk = str(cur_row.get("task_block", ""))

    # Build T1-T4 phase ribbon if COLET tasks exist, else session window distribution ribbon
    phase_cells: List[str] = []
    present_tasks = [tb for tb in ["task-1", "task-2", "task-3", "task-4"] if "task_block" in sdf.columns and tb in set(sdf["task_block"].unique())]
    if present_tasks:
        for tb in present_tasks:
            sub = sdf[sdf["task_block"] == tb]
            t_code, _, gt_name = TASK_PHASE_META.get(tb, (tb.upper(), tb, ""))
            if {"raw_prob_low", "raw_prob_medium", "raw_prob_high"}.issubset(sub.columns):
                p_bar = sub[["raw_prob_low", "raw_prob_medium", "raw_prob_high"]].mean().to_numpy()
            else:
                p_bar = sub[["prob_low", "prob_medium", "prob_high"]].mean().to_numpy()
            p_idx = int(p_bar.argmax())
            p_state = CLASS_NAMES[p_idx]
            p_conf = float(p_bar[p_idx])
            ptok = STATE_TOKENS[p_state]
            is_act = (tb == cur_blk)
            bg_style = f"background:{ptok['tint_bg']};" if is_act else ""
            act_cls = "phase-cell phase-cell-active" if is_act else "phase-cell"
            act_marker = "ACTIVE" if is_act else f"GT: {gt_name.upper()}"
            phase_cells.append(
                f'<div class="{act_cls}" style="{bg_style}">'
                f'  <div class="phase-head"><span>{t_code}</span><span>{act_marker}</span></div>'
                f'  <div class="phase-state" style="color:{ptok["tint_ink"]};">{p_state.upper()}</div>'
                f'  <div class="phase-sub">Conf {p_conf*100:.0f}% &middot; {len(sub)}w</div>'
                f'</div>'
            )
    else:
        dist = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
        n_tot = max(1, len(sdf))
        for cname in CLASS_NAMES:
            ctok = STATE_TOKENS[cname]
            cnt = int(dist[cname])
            is_act = (cname == state_name)
            bg_style = f"background:{ctok['tint_bg']};" if is_act else ""
            act_cls = "phase-cell phase-cell-active" if is_act else "phase-cell"
            phase_cells.append(
                f'<div class="{act_cls}" style="{bg_style}">'
                f'  <div class="phase-head"><span>{ctok["index"]}</span><span>{cnt/n_tot*100:.0f}% OF STREAM</span></div>'
                f'  <div class="phase-state" style="color:{ctok["tint_ink"]};">{cname.upper()}</div>'
                f'  <div class="phase-sub">{cnt} / {len(sdf)} windows</div>'
                f'</div>'
            )

    p_low = max(0.0, min(100.0, float(cur_row["prob_low"]) * 100.0))
    p_med = max(0.0, min(100.0, float(cur_row["prob_medium"]) * 100.0))
    p_high = max(0.0, 100.0 - p_low - p_med)

    pupil_z = float(cur_row.get("pupil_dilation_z", 0.0))
    sac_hz = float(cur_row.get("saccade_freq_hz", 0.0))
    fix_s = float(cur_row.get("fix_dur_mean_s", 0.0))
    blink_bpm = float(cur_row.get("blink_rate_bpm", 0.0))
    mod_ms = float(sdf["model_ms"].mean())
    tot_ms = float(sdf["total_ms"].mean())
    lat_status = "PASS <50ms" if tot_ms < 50.0 else f"P95 {sdf['total_ms'].quantile(0.95):.1f}ms"

    context_tag = f"t = {ts:.1f}s"
    if cur_blk in TASK_PHASE_META:
        tc, _, gtn = TASK_PHASE_META[cur_blk]
        context_tag = f"{tc} (GT {gtn}) &middot; t = {ts:.1f}s"

    # Say plainly whether the large state is one moment or the result of the whole recording
    whole = bool(cur_row.get("whole_recording", False))
    if whole:
        n_tasks = len(present_tasks)
        showing = f"whole recording, all {n_tasks} tasks" if n_tasks > 1 else "whole recording"
        meta_html = f"<span>AVERAGE OF {len(sdf)} MOMENTS</span>"
    else:
        showing = f"moment {sdf.index.get_loc(cur_row.name) + 1} of {len(sdf)}"
        meta_html = f"<span>RAW {raw_state.upper()}</span><span>{context_tag}</span>"
    if cur_blk in TASK_PHASE_META:
        showing = f"Task {cur_blk.split('-')[1]}, {showing}"

    return (
        f'<section class="acuity-board" aria-label="Active Cognitive Load Status">'
        f'  <div class="acuity-stamp" style="background:{st_tok["solid"]};">'
        f'    <div class="acuity-stamp-top">'
        f'      <span>{st_tok["index"]}</span>'
        f'      <span class="acuity-sensor-tag">{sensor_badge}</span>'
        f'    </div>'
        f'    <div>'
        f'      <div class="acuity-showing">Showing: {showing}</div>'
        f'      <div class="acuity-word">{st_tok["code"]}</div>'
        f'      <div class="acuity-desc" style="color:{st_tok["solid_sub"]};">{st_tok["desc"]}</div>'
        f'    </div>'
        f'    <div class="acuity-meta">'
        f'      <span>CONF {conf*100:.1f}%</span>'
        f'      {meta_html}'
        f'    </div>'
        f'  </div>'
        f'  <div class="acuity-right">'
        f'    <div class="phase-ribbon">{"".join(phase_cells)}</div>'
        f'    <div class="prob-bar-wrap">'
        f'      <div class="prob-bar-labels">'
        f'        <span>{"AVERAGE" if whole else "EMA"} PROBABILITY SPLIT &mdash; <b style="color:#075E43;">Low {p_low:.1f}%</b> &middot; <b style="color:#7C3A03;">Medium {p_med:.1f}%</b> &middot; <b style="color:#99181E;">High {p_high:.1f}%</b></span>'
        f'        <span>{len(sdf)} windows ({frames_total:,} samples @ 50 Hz)</span>'
        f'      </div>'
        f'      <div class="prob-track">'
        f'        <div style="width:{p_low:.2f}%;background:#0B7A58;"></div>'
        f'        <div style="width:{p_med:.2f}%;background:#C25E00;"></div>'
        f'        <div style="width:{p_high:.2f}%;background:#BE1E26;"></div>'
        f'      </div>'
        f'    </div>'
        f'    <div class="telemetry-lattice">'
        f'      <div class="tel-cell">'
        f'        <div class="tel-lbl">Pupil Dilation Z</div>'
        f'        <div class="tel-val">{pupil_z:+.2f} &sigma;</div>'
        f'        <div class="tel-sub">{"Iris proxy" if is_proxy else ("From video" if sensor else "3D mm baseline")}</div>'
        f'      </div>'
        f'      <div class="tel-cell">'
        f'        <div class="tel-lbl">Saccade &amp; Fixation</div>'
        f'        <div class="tel-val">{sac_hz:.2f} Hz</div>'
        f'        <div class="tel-sub">Mean fix {fix_s:.2f} s</div>'
        f'      </div>'
        f'      <div class="tel-cell">'
        f'        <div class="tel-lbl">Blink Density</div>'
        f'        <div class="tel-val">{blink_bpm:.1f} /m</div>'
        f'        <div class="tel-sub">{"Adaptive EAR" if is_proxy else ("From video" if sensor else "Pupil Core")}</div>'
        f'      </div>'
        f'      <div class="tel-cell">'
        f'        <div class="tel-lbl">CPU Inference</div>'
        f'        <div class="tel-val">{tot_ms:.1f} ms</div>'
        f'        <div class="tel-sub">Model {mod_ms:.2f} ms &middot; {lat_status}</div>'
        f'      </div>'
        f'    </div>'
        f'  </div>'
        f'</section>'
    )


def apply_clinical_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Public Sans, -apple-system, sans-serif", size=13, color="#111827"),
        margin=dict(l=48, r=22, t=44, b=38),
        hovermode="x unified",
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#94A3B8",
        linewidth=1.2,
        tickfont=dict(family="JetBrains Mono, monospace", size=12, color="#334155"),
        title_font=dict(size=12.5, color="#334155"),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E8F0",
        gridwidth=1,
        zeroline=False,
        linecolor="#94A3B8",
        linewidth=1.2,
        tickfont=dict(family="JetBrains Mono, monospace", size=12, color="#334155"),
        title_font=dict(size=12.5, color="#334155"),
    )
    for ann in fig.layout.annotations:
        ann.font = dict(family="Public Sans, sans-serif", size=13.5, color="#111827", weight=700)
    return fig


def plot_clinical_timeline(history_df: pd.DataFrame, highlight_ts: Optional[float] = None, height: int = 370) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Streaming Class Probabilities (EMA Smoothed)",
            "Cognitive Load State Trajectory (Smoothed vs. Raw & Ground Truth)",
        ),
        row_heights=[0.58, 0.42],
    )
    fig.add_trace(
        go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_low"], name="Low", line=dict(color="#0B7A58", width=2.6)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_medium"], name="Medium", line=dict(color="#C25E00", width=2.6)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_high"], name="High", line=dict(color="#BE1E26", width=2.6)),
        row=1, col=1,
    )

    state_map = {"Low": 0, "Medium": 1, "High": 2}
    if "ground_truth" in history_df.columns and history_df["ground_truth"].isin(CLASS_NAMES).any():
        fig.add_trace(
            go.Scatter(
                x=history_df["timestamp_s"],
                y=history_df["ground_truth"].map(state_map),
                name="Ground Truth",
                line=dict(color="#475569", width=1.8, dash="dot"),
                mode="lines",
            ),
            row=2, col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=history_df["timestamp_s"],
            y=history_df["raw_state"].map(state_map),
            name="Raw Window",
            mode="markers",
            marker=dict(color="#64748B", size=5.5, opacity=0.7),
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["timestamp_s"],
            y=history_df["smoothed_state"].map(state_map),
            name="Smoothed State",
            line=dict(color="#162235", width=2.8),
            mode="lines",
        ),
        row=2, col=1,
    )

    # Mark task block boundaries when multiple tasks are present
    if "task_block" in history_df.columns:
        blks = history_df["task_block"].tolist()
        tss = history_df["timestamp_s"].tolist()
        for idx in range(1, len(blks)):
            if blks[idx] != blks[idx - 1] and blks[idx] in TASK_PHASE_META:
                t_mid = 0.5 * (tss[idx - 1] + tss[idx])
                fig.add_vline(x=t_mid, line_width=1.2, line_dash="dot", line_color="#94A3B8")

    if highlight_ts is not None:
        fig.add_vline(x=highlight_ts, line_width=2.2, line_dash="dash", line_color="#162235")

    fig.update_yaxes(title_text="Probability", range=[0, 1.04], row=1, col=1)
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["Low", "Medium", "High"], range=[-0.32, 2.32], row=2, col=1)
    fig.update_xaxes(title_text="Session Time (seconds)", row=2, col=1)
    apply_clinical_plotly_theme(fig, height=height)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0, font=dict(size=12)),
    )
    return fig


def plot_clinical_oculomotor_grid(df: pd.DataFrame, is_proxy: bool) -> go.Figure:
    p_title = "Calibrated Pupil Proxy (z-score)" if is_proxy else "3D Pupil Dilation (z-score)"
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            p_title,
            "Saccade Frequency (Hz)",
            "Mean Fixation Duration (seconds)",
            "Blink Rate (blinks / min)",
        ),
        vertical_spacing=0.17,
        horizontal_spacing=0.08,
    )
    p_col = "pupil_dilation_z" if "pupil_dilation_z" in df.columns else "pupil_mean"
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df[p_col], line=dict(color="#162235", width=2.3), name="Pupil Z"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df["saccade_freq_hz"], line=dict(color="#0B7A58", width=2.3), name="Saccades"), row=1, col=2)
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df["fix_dur_mean_s"], line=dict(color="#C25E00", width=2.3), name="Fixation"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df["blink_rate_bpm"], line=dict(color="#BE1E26", width=2.3), name="Blinks"), row=2, col=2)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=2)
    apply_clinical_plotly_theme(fig, height=440)
    fig.update_layout(showlegend=False)
    return fig
