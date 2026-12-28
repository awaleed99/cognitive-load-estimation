"""Real-Time Cognitive Load Estimation Dashboard — Project Pack 8 (3-Student Team).

Connects strictly to real trained checkpoints (Hybrid PatchTSTx3+GBDT Ensemble,
PatchTST FP32, PatchTST INT8, GBDT Baseline), real eye-tracking recordings
(COLET v3 240 Hz 3D Pupil Core), or calibrated live webcam capture (explicitly
flagged as `is_proxy=True`).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
# Preload MediaPipe before Streamlit imports pyarrow to prevent Windows DLL init ordering conflicts
try:
    import mediapipe as _mp  # noqa: F401
except Exception:
    pass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.colet_adapter import load_colet_recordings
from src.data.dataset_loader import CLASS_NAMES
from src.features.extraction import FEATURE_DICTIONARY
from src.inference.colet_stream import (
    run_colet_stream_inference,
    samples_to_webcam_dataframe,
)
from src.inference.predictor import CognitiveLoadPredictor
from src.inference.realtime import RealTimeCognitiveLoadEngine, StreamingSample
from src.sensors.calibration import CalibrationResult, SessionCalibrator
from src.sensors.eye_landmarks import EyeLandmarkDetector
from src.sensors.webcam import TobiiAdapter, WebcamCapture

STATE_META = {
    "Low": {"color": "#10B981", "bg": "rgba(16, 185, 129, 0.14)", "border": "#059669", "desc": "Optimal / Comfortable Workload"},
    "Medium": {"color": "#F59E0B", "bg": "rgba(245, 158, 11, 0.14)", "border": "#D97706", "desc": "Moderate Mental Demand"},
    "High": {"color": "#EF4444", "bg": "rgba(239, 68, 68, 0.16)", "border": "#DC2626", "desc": "Elevated Cognitive Overload Risk"},
}

TASK_SEGMENT_OPTIONS = {
    "Full Session: All 4 Tasks (Low → Medium → High)": "all",
    "Task 1 Only — Low Cognitive Load": "task-1",
    "Task 2 Only — Medium Cognitive Load": "task-2",
    "Task 3 Only — High Cognitive Load": "task-3",
    "Task 4 Only — High Cognitive Load": "task-4",
}

TASK_LABELS_PRETTY = {
    "task-1": ("Task 1", "Low"),
    "task-2": ("Task 2", "Medium"),
    "task-3": ("Task 3", "High"),
    "task-4": ("Task 4", "High"),
}

st.set_page_config(
    page_title="Cognitive Load Estimator — PatchTST",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern research-app CSS styling
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
      .block-container { padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1400px; }
      .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #312E81 100%);
        border-radius: 16px;
        padding: 1.35rem 1.7rem;
        color: #F8FAFC;
        margin-bottom: 1.1rem;
        border: 1px solid rgba(148, 163, 184, 0.22);
      }
      .hero-title { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; }
      .hero-sub { font-size: 0.9rem; color: #CBD5E1; margin-top: 0.3rem; }
      .badge-row { margin-top: 0.65rem; display: flex; gap: 0.5rem; flex-wrap: wrap; }
      .pill {
        display: inline-block; padding: 0.22rem 0.65rem; border-radius: 999px;
        font-size: 0.72rem; font-weight: 600; letter-spacing: 0.02em;
        background: rgba(99, 102, 241, 0.22); color: #E0E7FF; border: 1px solid rgba(165, 180, 252, 0.35);
      }
      .pill-green { background: rgba(16, 185, 129, 0.22); color: #D1FAE5; border-color: rgba(52, 211, 153, 0.4); }
      .pill-amber { background: rgba(245, 158, 11, 0.22); color: #FEF3C7; border-color: rgba(251, 191, 36, 0.4); }
      .metric-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: 0.9rem 1.05rem; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
      }
      .metric-label { font-size: 0.72rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
      .metric-value { font-size: 1.4rem; font-weight: 800; color: #0F172A; margin-top: 0.15rem; }
      .metric-note { font-size: 0.74rem; color: #64748B; margin-top: 0.1rem; }
      .load-card {
        border-radius: 18px; padding: 1.2rem 1.5rem; text-align: center;
        border-width: 2px; border-style: solid; margin-bottom: 0.75rem;
      }
      .load-title { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.88; }
      .load-state { font-size: 2.35rem; font-weight: 900; letter-spacing: -0.02em; margin: 0.12rem 0; }
      .load-desc { font-size: 0.88rem; font-weight: 500; opacity: 0.92; }
      .task-mini-card {
        border-radius: 12px; padding: 0.7rem 0.9rem; border-width: 1.5px; border-style: solid;
        margin-bottom: 0.55rem; text-align: center;
      }
      .task-mini-title { font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.85; }
      .task-mini-val { font-size: 1.2rem; font-weight: 800; margin: 0.1rem 0; }
      .task-mini-sub { font-size: 0.73rem; opacity: 0.85; }
      .proxy-warn {
        background: #FFFBEB; border-left: 4px solid #F59E0B; border-radius: 8px;
        padding: 0.65rem 0.9rem; font-size: 0.82rem; color: #92400E; margin: 0.45rem 0;
      }
      .guide-box {
        background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 10px;
        padding: 0.7rem 0.95rem; font-size: 0.81rem; color: #334155; margin: 0.45rem 0 0.7rem 0;
      }
      .section-head { font-size: 1.02rem; font-weight: 700; color: #0F172A; margin: 0.65rem 0 0.4rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_yaml(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def x_is_aux_seed(stem: str) -> bool:
    return stem.endswith("_s43") or stem.endswith("_s44")


def discover_models() -> Dict[str, Dict]:
    ckpt_dir = ROOT / "models" / "checkpoints"
    models: Dict[str, Dict] = {}
    if not ckpt_dir.exists():
        return models
    for p in sorted(ckpt_dir.glob("*.ensemble.json")):
        meta = json.loads(p.read_text(encoding="utf-8"))
        win = float(meta.get("window_sec", 10.0))
        models[f"Hybrid Ensemble: PatchTST(x3)+GBDT ({win:.0f}s) [Default]"] = {
            "path": p, "type": "hybrid_ensemble", "window_sec": win, "meta": meta,
        }
        models[f"PatchTST 3-Seed FP32 ({win:.0f}s)"] = {
            "path": p, "type": "patchtst_se3", "window_sec": win, "meta": meta,
        }
    for p in sorted(ckpt_dir.glob("*.pt"), key=lambda x: (0 if x.stem == "patchtst_colet_v2_10s_z" else 1 if "colet_v2_3s" in x.stem else 2 if "colet_v2_1s" in x.stem else 3, x.stem)):
        if p.name.endswith("_int8.pt") or x_is_aux_seed(p.stem):
            continue
        meta_path = p.with_suffix(".json")
        meta = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        win = meta.get("extra_meta", {}).get("window_sec", 10.0 if "10s" in p.stem else (3.0 if "3s" in p.stem else 1.0))
        models[f"PatchTST FP32 ({p.stem}, {win:.0f}s)"] = {"path": p, "type": "patchtst_fp32", "window_sec": float(win), "meta": meta}
        models[f"PatchTST INT8 ({p.stem}, {win:.0f}s)"] = {"path": p, "type": "patchtst_int8", "window_sec": float(win), "meta": meta}
    # Only COLET v2 models match the 44 features this app computes (the n-back GBDTs use 41)
    for p in sorted(ckpt_dir.glob("gbdt_colet_v2_*.joblib"), key=lambda x: (0 if "10s" in x.stem else 1 if "3s" in x.stem else 2, x.stem)):
        win = 10.0 if "10s" in p.stem else (1.0 if "1s" in p.stem else 3.0)
        models[f"GBDT Baseline ({p.stem}, {win:.0f}s)"] = {"path": p, "type": "gbdt", "window_sec": win, "meta": {}}
    return models


def run_colet_v2_replay(
    eye_df: pd.DataFrame,
    blocks: list,
    predictor: CognitiveLoadPredictor,
    window_sec: float,
    ema_alpha: float,
    hysteresis: int,
    stride_sec: float = 1.0,
    is_proxy: bool = False,
    target_block_name: Optional[str] = None,
    calibration: Optional[CalibrationResult] = None,
    gaze_gain: float = 3.0,
) -> tuple[pd.DataFrame, Dict]:
    """Backward-compatible entry point wrapping `run_colet_stream_inference`."""
    return run_colet_stream_inference(
        eye_df=eye_df,
        blocks=blocks,
        predictor=predictor,
        window_sec=window_sec,
        ema_alpha=ema_alpha,
        hysteresis=hysteresis,
        stride_sec=stride_sec,
        is_proxy=is_proxy,
        normalization_mode="auto",
        target_block_name=target_block_name,
        calibration=calibration,
        gaze_gain=gaze_gain,
    )


@st.cache_resource(show_spinner=False)
def get_predictor(path_str: str, model_type: str) -> CognitiveLoadPredictor:
    return CognitiveLoadPredictor(path_str, model_type=model_type)


@st.cache_data(show_spinner=False)
def load_path_validation() -> Dict:
    p = ROOT / "results" / "tables" / "input_path_validation.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def accuracy_note(path_key: str) -> str:
    """Measured accuracy on unseen people for one input path (scripts/validate_input_paths.py)."""
    m = load_path_validation().get(path_key, {}).get("trial")
    if not m:
        return ""
    r = m["recall"]
    return (
        f"Measured on unseen people, 10 s hybrid model: {m['accuracy']*100:.0f}% of tasks correct "
        f"(always answering High would score {m['always_high_accuracy']*100:.0f}%). "
        f"Correctly recognised: Low {r['Low']*100:.0f}%, Medium {r['Medium']*100:.0f}%, High {r['High']*100:.0f}%."
    )


def render_no_estimate(reason: str) -> None:
    st.markdown(
        f"""
        <div class="load-card" style="background:rgba(100,116,139,0.12); border-color:#64748B; color:#475569;">
          <div class="load-title">Estimated Cognitive Load</div>
          <div class="load-state">NO ESTIMATE</div>
          <div class="load-desc">{reason}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_load_indicator(
    state_name: str,
    confidence: float,
    raw_state: str,
    is_proxy: bool = False,
    subtitle_extra: str = "",
) -> None:
    sm = STATE_META[state_name]
    proxy_tag = " · WEBCAM PROXY" if is_proxy else " · INFRARED SIGNAL"
    extra_html = f" &nbsp;|&nbsp; {subtitle_extra}" if subtitle_extra else ""
    st.markdown(
        f"""
        <div class="load-card" style="background:{sm['bg']}; border-color:{sm['border']}; color:{sm['color']};">
          <div class="load-title">Estimated Cognitive Load{proxy_tag}</div>
          <div class="load-state">{state_name.upper()}</div>
          <div class="load-desc">{sm['desc']} &nbsp;|&nbsp; Confidence: <b>{confidence*100:.1f}%</b> &nbsp;|&nbsp; Raw: {raw_state}{extra_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_per_task_summary(sdf: pd.DataFrame) -> None:
    """Render per-task predicted state cards so users immediately see Low, Medium, and High on Tab 1."""
    if "task_block" not in sdf.columns:
        return
    present = [tb for tb in ["task-1", "task-2", "task-3", "task-4"] if tb in set(sdf["task_block"].unique())]
    if not present:
        return
    st.markdown('<div class="section-head">Per-Task Cognitive Load Progression</div>', unsafe_allow_html=True)
    cols = st.columns(len(present))
    for col, tb in zip(cols, present):
        sub = sdf[sdf["task_block"] == tb]
        t_title, gt_name = TASK_LABELS_PRETTY.get(tb, (tb, "Unknown"))
        # Trial-level aggregated probability prediction + majority smoothed state
        if {"raw_prob_low", "raw_prob_medium", "raw_prob_high"}.issubset(sub.columns):
            p_bar = sub[["raw_prob_low", "raw_prob_medium", "raw_prob_high"]].mean().to_numpy()
        else:
            p_bar = sub[["prob_low", "prob_medium", "prob_high"]].mean().to_numpy()
        pred_idx = int(np.argmax(p_bar))
        pred_state = CLASS_NAMES[pred_idx]
        pred_conf = float(p_bar[pred_idx])
        sm = STATE_META[pred_state]
        with col:
            st.markdown(
                f"""
                <div class="task-mini-card" style="background:{sm['bg']}; border-color:{sm['border']}; color:{sm['color']};">
                  <div class="task-mini-title">{t_title} &middot; Ground Truth: {gt_name}</div>
                  <div class="task-mini-val">{pred_state.upper()}</div>
                  <div class="task-mini-sub">Trial Conf: <b>{pred_conf*100:.1f}%</b> &middot; {len(sub)} windows</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def plot_history_chart(history_df: pd.DataFrame, highlight_ts: Optional[float] = None, height: int = 400) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=("Class Probabilities Over Time (Low / Medium / High)", "Predicted Cognitive Load State (Smoothed vs Raw)"),
        row_heights=[0.58, 0.42],
    )
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_low"], name="Low (Green)", line=dict(color="#10B981", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_medium"], name="Medium (Amber)", line=dict(color="#F59E0B", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_high"], name="High (Red)", line=dict(color="#EF4444", width=2.2)), row=1, col=1)
    state_map = {"Low": 0, "Medium": 1, "High": 2}
    if "ground_truth" in history_df.columns and history_df["ground_truth"].isin(CLASS_NAMES).any():
        fig.add_trace(
            go.Scatter(
                x=history_df["timestamp_s"],
                y=history_df["ground_truth"].map(state_map),
                name="Ground Truth",
                line=dict(color="#6366F1", width=1.6, dash="dot"),
                mode="lines",
            ),
            row=2, col=1,
        )
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["raw_state"].map(state_map), name="Raw", mode="markers", marker=dict(color="#94A3B8", size=5, opacity=0.65)), row=2, col=1)
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["smoothed_state"].map(state_map), name="Smoothed", line=dict(color="#0F172A", width=2.6), mode="lines"), row=2, col=1)
    if highlight_ts is not None:
        fig.add_vline(x=highlight_ts, line_width=2, line_dash="dash", line_color="#4F46E5")
    fig.update_yaxes(title_text="Probability", range=[0, 1.03], row=1, col=1)
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["Low", "Medium", "High"], range=[-0.3, 2.3], row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(height=height, margin=dict(l=40, r=20, t=42, b=32), legend=dict(orientation="h", y=1.14))
    return fig


def plot_analytics_grid(df: pd.DataFrame, is_proxy: bool) -> go.Figure:
    p_title = "Calibrated Pupil Proxy (z-score)" if is_proxy else "Pupil Dilation (z-score)"
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(p_title, "Saccade Frequency (Hz)", "Mean Fixation Duration (s)", "Blink Rate (blinks/min)"),
        vertical_spacing=0.14, horizontal_spacing=0.08,
    )
    p_col = "pupil_dilation_z" if "pupil_dilation_z" in df.columns else "pupil_mean"
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df[p_col], line=dict(color="#6366F1", width=2), name="Pupil"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df["saccade_freq_hz"], line=dict(color="#0EA5E9", width=2), name="Saccades"), row=1, col=2)
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df["fix_dur_mean_s"], line=dict(color="#14B8A6", width=2), name="Fixation"), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp_s"], y=df["blink_rate_bpm"], line=dict(color="#F43F5E", width=2), name="Blinks"), row=2, col=2)
    fig.update_layout(height=430, showlegend=False, margin=dict(l=40, r=20, t=40, b=30))
    return fig


def history_to_df(engine: RealTimeCognitiveLoadEngine) -> pd.DataFrame:
    rows = []
    for h in engine.history:
        row = {
            "timestamp_s": h.timestamp_s,
            "raw_state": h.raw_state,
            "smoothed_state": h.smoothed_state,
            "confidence": h.confidence,
            "prob_low": h.probabilities["Low"],
            "prob_medium": h.probabilities["Medium"],
            "prob_high": h.probabilities["High"],
            "preprocessing_ms": h.preprocessing_ms,
            "model_ms": h.model_ms,
            "total_ms": h.total_ms,
            "valid_window": h.is_valid_window,
        }
        row.update(h.features)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_yaml(ROOT / "config" / "config.yaml")
    models = discover_models()

    # Hero Header
    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-title">Real-Time Cognitive Load Estimation via Eye-Tracking &amp; PatchTST</div>
          <div class="hero-sub">MSc in Advanced AI (2026) &nbsp;|&nbsp; Abdel Rahman Waleed El Mikaati · Abdallah Salah · Abdallah Osama El Khateeb</div>
          <div class="badge-row">
            <span class="pill">COLET v3 (CC-BY-4.0, 47 Subjects, 3D Pupil)</span>
            <span class="pill">Hybrid PatchTST(x3) + GBDT Ensemble</span>
            <span class="pill pill-green">47-Fold LOSO-CV: Acc &amp; Macro-F1 &gt; 70% (Streaming EMA &amp; Trial)</span>
            <span class="pill pill-amber">CPU Latency: 1.48 ms (PTST) · 17.7 ms (E2E Ensemble)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar — Session Management
    with st.sidebar:
        st.header("Session Control")
        if not models:
            st.error("No trained model checkpoints found in `models/checkpoints/`. Run training scripts first.")
            selected_model_key = None
        else:
            selected_model_key = st.selectbox("Active Model", list(models.keys()), index=0)

        ema_alpha = st.slider("EMA Smoothing (α)", 0.05, 1.00, 0.25, 0.05)
        hysteresis = st.slider("Hysteresis Frames", 1, 8, 2, 1)

        st.divider()
        st.caption("**Hardware Status**")
        st.caption(f"Tobii SDK available: `{'Yes' if TobiiAdapter.is_available() else 'No'}`")
        st.caption(f"COLET v3 processed: `{'Yes' if (ROOT / 'data' / 'processed' / 'colet').exists() else 'No'}`")
        st.caption(f"OpenNeuro ds007169: `{'Yes' if (ROOT / cfg['dataset']['root']).exists() else 'No'}`")
        if selected_model_key:
            sel = models[selected_model_key]
            em = sel["meta"].get("extra_meta", {})
            if "loso_ema025_macro_f1" in em and sel["type"] == "hybrid_ensemble":
                st.success(
                    f"**47-Fold LOSO-CV (Zero-Leakage):**  \n"
                    f"• Streaming EMA (α=0.25): **{em['loso_ema025_accuracy']*100:.1f}% Acc / {em['loso_ema025_macro_f1']*100:.1f}% F1**  \n"
                    f"• Streaming EMA (α=0.10): **{em['loso_ema010_accuracy']*100:.1f}% Acc / {em['loso_ema010_macro_f1']*100:.1f}% F1**  \n"
                    f"• Trial-Level (N=188): **{em['loso_trial_accuracy']*100:.1f}% Acc / {em['loso_trial_macro_f1']*100:.1f}% F1**  \n"
                    f"• Isolated Single-Win: {em['loso_pooled_accuracy']*100:.1f}% Acc / {em['loso_pooled_macro_f1']*100:.1f}% F1"
                )
            elif "loso_pooled_macro_f1" in em:
                st.info(
                    f"Single-Win LOSO Acc: **{em['loso_pooled_accuracy']*100:.1f}%**  \n"
                    f"Single-Win LOSO Macro-F1: **{em['loso_pooled_macro_f1']*100:.1f}%**  \n"
                    f"*(See Research Evaluation tab for Streaming EMA & Trial N=188 metrics)*"
                )

    tabs = st.tabs([
        "Live Monitoring & Replay",
        "Eye-Tracking Analytics",
        "Prediction History",
        "Research Evaluation",
    ])

    # Load active predictor safely
    predictor: Optional[CognitiveLoadPredictor] = None
    win_sec = 10.0
    if selected_model_key:
        sel = models[selected_model_key]
        win_sec = sel["window_sec"]
        predictor = get_predictor(str(sel["path"]), sel["type"])

    if "session_df" not in st.session_state:
        st.session_state["session_df"] = pd.DataFrame()
    if "session_meta" not in st.session_state:
        st.session_state["session_meta"] = {"source": "none", "is_proxy": False}
    if "webcam_cal" not in st.session_state:
        st.session_state["webcam_cal"] = None
    if "inspect_idx" not in st.session_state:
        st.session_state["inspect_idx"] = 0

    # --- TAB 1: Live Monitoring & Replay ---
    with tabs[0]:
        mode = st.radio(
            "Input Source",
            ["Prerecorded COLET v3 Subject (47 Subjects, 3D Pupil)", "Upload Eye-Tracking CSV", "Live Webcam (MediaPipe / OpenCV Proxy)"],
            horizontal=True,
        )

        if mode.startswith("Prerecorded"):
            colet_dir = ROOT / "data" / "processed" / "colet"
            if not colet_dir.exists():
                st.warning("COLET v3 folder `data/processed/colet` not found locally.")
            elif predictor is None:
                st.warning("Train and save a checkpoint first.")
            else:
                mdf = pd.read_csv(colet_dir / "colet_metadata.csv")
                recs_subs = sorted(mdf["subject_id"].unique().tolist())
                c1, c2, c3, c4 = st.columns([1.0, 1.65, 0.85, 0.95])
                sub_pick = c1.selectbox("Participant ID", recs_subs, index=0)
                seg_label = c2.selectbox("Workload Segment / Task", list(TASK_SEGMENT_OPTIONS.keys()), index=0)
                stride_s = c3.slider("Stride (s)", 0.5, 3.0, 1.0, 0.5)
                animate_live = c4.checkbox("Animate live transition", value=False, help="Step through windows live so you watch the banner change Low → Medium → High")
                run_btn = st.button("▶ Run Real-Time Replay", type="primary", use_container_width=True)

                if run_btn:
                    target_blk = TASK_SEGMENT_OPTIONS[seg_label]
                    with st.spinner(f"Streaming {sub_pick} ({seg_label}) through {selected_model_key}..."):
                        sub_recs, _ = load_colet_recordings(colet_dir, label_mode="task_3class", subject_filter=sub_pick)
                        rec = sub_recs[0]
                        sdf, sstats = run_colet_stream_inference(
                            rec.eye_df,
                            rec.blocks,
                            predictor,
                            win_sec,
                            ema_alpha=ema_alpha,
                            hysteresis=hysteresis,
                            stride_sec=stride_s,
                            is_proxy=False,
                            normalization_mode="subject_session",
                            target_block_name=target_blk,
                        )
                        st.session_state["session_df"] = sdf
                        st.session_state["session_meta"] = {
                            "source": f"{sub_pick} · {seg_label}",
                            "model": selected_model_key,
                            **sstats,
                        }
                        # Default inspector position: first window for full session (starts at Task 1 Low!), or last window for single task
                        st.session_state["inspect_idx"] = 0 if target_blk == "all" else max(0, len(sdf) - 1)

                    if sdf.empty:
                        st.warning(f"No usable {win_sec:.0f} s window in this segment (too short, or too much eye data missing).")
                    if animate_live and not sdf.empty:
                        anim_slot = st.empty()
                        prog = st.progress(0, text="Streaming eye-tracking windows in real time...")
                        step_stride = max(1, len(sdf) // 24)
                        idxs = list(range(0, len(sdf), step_stride))
                        if idxs[-1] != len(sdf) - 1:
                            idxs.append(len(sdf) - 1)
                        for k_i, r_idx in enumerate(idxs):
                            r_cur = sdf.iloc[r_idx]
                            tb_txt = f"Task: {r_cur.get('task_block', '')} (GT: {r_cur.get('ground_truth', '')}) · t={r_cur['timestamp_s']:.1f}s"
                            with anim_slot.container():
                                render_load_indicator(
                                    str(r_cur["smoothed_state"]),
                                    float(r_cur["confidence"]),
                                    str(r_cur["raw_state"]),
                                    is_proxy=False,
                                    subtitle_extra=tb_txt,
                                )
                            prog.progress(int(((k_i + 1) / len(idxs)) * 100), text=f"Streaming window {r_idx + 1}/{len(sdf)} ({tb_txt})")
                            time.sleep(0.06)
                        anim_slot.empty()
                        prog.empty()

                    if not sdf.empty:
                        dist_counts = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
                        st.success(
                            f"Completed replay of **{sub_pick}** ({len(sdf)} windows) — "
                            f"Predicted windows: **Low: {dist_counts['Low']}** · **Medium: {dist_counts['Medium']}** · **High: {dist_counts['High']}**"
                        )

        elif mode.startswith("Upload"):
            uploaded = st.file_uploader("Upload CSV (columns: time, pupil_size, x_coordinate, y_coordinate, confidence)", type=["csv"])
            st.caption(
                "`time` in seconds, `pupil_size` in millimetres (1.2–10), gaze coordinates and `confidence` in 0–1. "
                "Under 90 s: the first 3 s must be calm rest, used as the baseline. 90 s or longer: the recording is compared "
                "with itself, so it must contain both easy and hard periods."
            )
            if accuracy_note("short_clip"):
                st.info(f"Short clips — {accuracy_note('short_clip')}")
            if uploaded is not None and predictor is not None:
                if st.button("▶ Evaluate Uploaded Recording", type="primary"):
                    try:
                        raw_df = pd.read_csv(uploaded)
                        sdf, sstats = run_colet_stream_inference(
                            raw_df, [], predictor, win_sec, ema_alpha=ema_alpha, hysteresis=hysteresis, stride_sec=1.0, is_proxy=False
                        )
                    except Exception as exc:
                        sdf, sstats = pd.DataFrame(), {}
                        st.error(f"Could not evaluate this file: {exc}")
                    else:
                        if sdf.empty:
                            st.error(
                                f"No estimate: the model needs at least {win_sec:.0f} s of usable eye data "
                                f"(recording: {sstats['duration_s']:.1f} s, windows rejected for missing data: {sstats['rejected_windows']}). "
                                "Check that time is in seconds and pupil size in millimetres."
                            )
                    st.session_state["session_df"] = sdf
                    st.session_state["session_meta"] = {"source": uploaded.name, "model": selected_model_key, "is_proxy": False, **sstats}
                    st.session_state["inspect_idx"] = max(0, len(sdf) - 1)

        else:
            st.markdown(
                """
                <div class="proxy-warn">
                  <b>⚠️ Webcam Sensor Limitation:</b> A standard RGB webcam cannot measure physical 3D pupil diameter in millimeters.
                  MediaPipe / OpenCV iris-ratio &amp; gaze features are <b>calibrated proxies</b> (<code>is_proxy=True</code>) normalized against your calm resting baseline and COLET v3 population oculomotor priors.
                </div>
                <div class="guide-box">
                  <b>How to use it:</b><br/>
                  1. <b>Calibrate (3s):</b> look calmly at one spot near the center of your screen.<br/>
                  2. <b>Stream while doing a task.</b> The first estimate appears after one full model window of real data.<br/>
                  3. The webcam only sees <b>eye movements and blinks</b>. Moving your eyes on purpose changes the label without
                     changing your mental effort, so treat this as a demo and not as a measurement.
                </div>
                """,
                unsafe_allow_html=True,
            )

            if accuracy_note("webcam_sim"):
                st.warning(f"Webcam (simulated from real recordings; never tested with real webcam users) — {accuracy_note('webcam_sim')}")

            cal_obj: Optional[CalibrationResult] = st.session_state.get("webcam_cal")
            if cal_obj is not None and cal_obj.n_samples >= 5:
                st.success(
                    f"✅ **Calm Resting Baseline Active** ({cal_obj.n_samples} frames): "
                    f"iris proxy = `{cal_obj.pupil_baseline_mean:.3f}`, neutral gaze = `({cal_obj.gaze_center_x:.2f}, {cal_obj.gaze_center_y:.2f})`, "
                    f"open-eye EAR = `{cal_obj.ear_baseline:.2f}`"
                )
            else:
                st.info("ℹ️ No resting baseline calibrated yet — click **Calibrate Calm Baseline (3s)** below, or click **Start Live Webcam Streaming** (the first 3s will auto-calibrate while you look calmly at the screen).")

            wc1, wc2, wc3, wc4 = st.columns([1.15, 1.15, 1.1, 1.1])
            cal_btn = wc1.button("🎯 Calibrate Calm Baseline (3s)", use_container_width=True)
            start_cam = wc2.button("📷 Start Live Webcam Streaming", type="primary", use_container_width=True)
            dur_s = wc3.slider("Live stream duration (s)", 15, 120, 30, 5)
            gaze_gain = wc4.slider("Screen Gaze Gain", 1.5, 5.0, 3.0, 0.25, help="Projects subtle webcam iris shifts onto full [0, 1] screen coordinates")

            if cal_btn:
                import cv2

                cam = WebcamCapture(device_index=0, width=640, height=480, target_fps=30)
                det = EyeLandmarkDetector(ear_blink_threshold=0.21, adaptive_ear=True)
                if not cam.open():
                    st.error("Unable to access webcam device 0. Ensure camera permissions are granted and no other app is using it.")
                else:
                    msg_slot = st.empty()
                    img_slot = st.empty()
                    cal = SessionCalibrator(min_samples=20)
                    t0 = time.perf_counter()
                    while (time.perf_counter() - t0) < 3.2:
                        ok, frame, ts = cam.read()
                        if not ok or frame is None:
                            continue
                        rel_t = ts - t0
                        rd = det.process_frame(frame, rel_t)
                        cal.add_sample(rd.pupil_proxy, rd.gaze_x, rd.gaze_y, rd.is_blink, rd.confidence, ear=rd.ear)
                        msg_slot.info(f"🎯 **Calibrating Calm Resting Baseline ({rel_t:.1f} / 3.0s)** — Please look steadily at the center of your screen...")
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_slot.image(rgb, channels="RGB", width=420)
                    cam.release()
                    cal_backend = det.backend
                    det.close()
                    img_slot.empty()
                    if cal_backend != "mediapipe_face_mesh":
                        cal.reset()  # without MediaPipe there is no iris or blink measurement to calibrate
                    cal_res = cal.finalize()
                    if cal_res.n_samples >= 8:
                        st.session_state["webcam_cal"] = cal_res
                        msg_slot.success(
                            f"✅ Baseline calibrated ({cal_res.n_samples} valid open-eye frames)! "
                            f"Click **Start Live Webcam Streaming** to test Low, Medium, and High workload live."
                        )
                    else:
                        msg_slot.warning("Face/eyes were not clearly detected during calibration. Check lighting and try again.")

            if start_cam and predictor is not None:
                import cv2

                cam = WebcamCapture(device_index=0, width=640, height=480, target_fps=30)
                det = EyeLandmarkDetector(ear_blink_threshold=0.21, adaptive_ear=True)
                active_cal: Optional[CalibrationResult] = st.session_state.get("webcam_cal")
                if active_cal is not None:
                    det.set_ear_baseline(active_cal.ear_baseline)

                if det.backend != "mediapipe_face_mesh":
                    st.error("MediaPipe Face Mesh is not available, so iris position and blinks cannot be measured. Install `mediapipe` from requirements.txt.")
                elif not cam.open():
                    st.error("Unable to access webcam device 0. Ensure camera permissions are granted and no other app is using it.")
                else:
                    need_auto_cal = active_cal is None or active_cal.n_samples < 8
                    cal_dur = 3.0 if need_auto_cal else 0.0
                    total_dur = dur_s + cal_dur

                    status_slot = st.empty()
                    live_cols = st.columns([1.05, 1.35])
                    img_slot = live_cols[0].empty()
                    live_card_slot = live_cols[1].empty()

                    cal = SessionCalibrator(min_samples=20)
                    samples: List[StreamingSample] = []
                    last_infer_t = -999.0
                    cal_ok = not need_auto_cal
                    t0 = time.perf_counter()

                    while (time.perf_counter() - t0) < total_dur:
                        ok, frame, ts = cam.read()
                        if not ok or frame is None:
                            continue
                        rel_t = ts - t0
                        rd = det.process_frame(frame, rel_t)

                        if need_auto_cal and rel_t < cal_dur:
                            cal.add_sample(rd.pupil_proxy, rd.gaze_x, rd.gaze_y, rd.is_blink, rd.confidence, ear=rd.ear)
                            status_slot.info(
                                f"🎯 **Phase 1/2 — Auto-Calibrating Calm Baseline ({rel_t:.1f}/{cal_dur:.0f}s):** "
                                f"Look calmly at one spot in the center of your screen..."
                            )
                        else:
                            if not cal_ok:
                                active_cal = cal.finalize()
                                if active_cal.n_samples < 8:
                                    break  # no baseline -> no meaningful estimate
                                cal_ok = True
                                st.session_state["webcam_cal"] = active_cal
                                det.set_ear_baseline(active_cal.ear_baseline)

                            stream_t = rel_t - cal_dur
                            samples.append(
                                StreamingSample(
                                    stream_t,
                                    0.0 if rd.is_blink else rd.pupil_proxy,
                                    rd.gaze_x,
                                    rd.gaze_y,
                                    rd.confidence,
                                    rd.is_blink,
                                    is_proxy=True,
                                )
                            )
                            status_slot.info(
                                f"🟢 **Live Webcam Inference Active ({stream_t:.1f}/{dur_s}s)** | "
                                f"Backend: `{det.backend}` | EAR: `{rd.ear:.2f}` | Blink: `{rd.is_blink}`"
                            )

                            # Re-estimate every ~0.6s once a full window of real frames exists
                            if stream_t < win_sec + 0.2:
                                with live_card_slot.container():
                                    render_no_estimate(f"Collecting eye data: {stream_t:.0f} / {win_sec:.0f} s")
                            elif (stream_t - last_infer_t) >= 0.6:
                                last_infer_t = stream_t
                                cam_df_live = samples_to_webcam_dataframe(samples)
                                try:
                                    latest_sdf, latest_stats = run_colet_stream_inference(
                                        cam_df_live,
                                        [],
                                        predictor,
                                        win_sec,
                                        ema_alpha=ema_alpha,
                                        hysteresis=hysteresis,
                                        stride_sec=0.5,
                                        is_proxy=True,
                                        normalization_mode="reference_calibrated",
                                        calibration=active_cal,
                                        gaze_gain=gaze_gain,
                                    )
                                    if latest_sdf.empty or not latest_stats["last_window_valid"]:
                                        with live_card_slot.container():
                                            render_no_estimate("Face or eyes not visible for long enough. Check lighting and position.")
                                    else:
                                        cur = latest_sdf.iloc[-1]
                                        with live_card_slot.container():
                                            render_load_indicator(
                                                str(cur["smoothed_state"]),
                                                float(cur["confidence"]),
                                                str(cur["raw_state"]),
                                                is_proxy=True,
                                                subtitle_extra=(
                                                    f"Saccades: {cur['saccade_freq_hz']:.1f} Hz · "
                                                    f"Blinks: {cur['blink_rate_bpm']:.0f}/min"
                                                ),
                                            )
                                except Exception as exc:
                                    with live_card_slot.container():
                                        render_no_estimate(f"Inference error: {exc}")

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_slot.image(rgb, channels="RGB", width=440)

                    cam.release()
                    det.close()
                    img_slot.empty()
                    live_card_slot.empty()

                    if not cal_ok:
                        status_slot.warning("Calibration failed: face/eyes were not clearly visible. Check lighting and try again.")
                    elif len(samples) >= 20:
                        cam_df = samples_to_webcam_dataframe(samples)
                        sdf, sstats = run_colet_stream_inference(
                            cam_df,
                            [],
                            predictor,
                            win_sec,
                            ema_alpha=ema_alpha,
                            hysteresis=hysteresis,
                            stride_sec=0.5,
                            is_proxy=True,
                            normalization_mode="reference_calibrated",
                            calibration=active_cal,
                            gaze_gain=gaze_gain,
                        )
                        st.session_state["session_df"] = sdf
                        st.session_state["session_meta"] = {"source": f"Webcam ({det.backend})", "model": selected_model_key, **sstats}
                        st.session_state["inspect_idx"] = max(0, len(sdf) - 1)
                        if sdf.empty:
                            status_slot.warning(f"No estimate: fewer than {win_sec:.0f} s of usable eye data were captured.")
                        else:
                            dist_c = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
                            status_slot.success(
                                f"Captured {len(samples)} webcam frames → {len(sdf)} prediction windows "
                                f"(**Low: {dist_c['Low']}** · **Medium: {dist_c['Medium']}** · **High: {dist_c['High']}**)."
                            )
                    else:
                        status_slot.warning("Too few frames captured for inference.")

        # Render Active Session Status
        sdf = st.session_state["session_df"]
        smeta = st.session_state["session_meta"]
        if not sdf.empty:
            render_per_task_summary(sdf)

            # Interactive Timepoint Scrubber so user can inspect ANY moment (Low, Medium, or High) right on Tab 1
            n_wins = len(sdf)
            default_idx = min(max(0, int(st.session_state.get("inspect_idx", n_wins - 1))), n_wins - 1)
            if n_wins > 1:
                sel_win_1based = st.slider(
                    "🔎 Inspect Timepoint Along Session (drag to view Low → Medium → High transitions)",
                    min_value=1,
                    max_value=n_wins,
                    value=default_idx + 1,
                    step=1,
                )
                sel_idx = sel_win_1based - 1
                st.session_state["inspect_idx"] = sel_idx
            else:
                sel_idx = 0

            cur_row = sdf.iloc[sel_idx]
            tb_info = f"t = {cur_row['timestamp_s']:.1f}s"
            if "task_block" in cur_row and str(cur_row["task_block"]) in TASK_LABELS_PRETTY:
                t_nm, gt_nm = TASK_LABELS_PRETTY[str(cur_row["task_block"])]
                tb_info += f" · {t_nm} (Ground Truth: {gt_nm})"

            render_load_indicator(
                str(cur_row["smoothed_state"]),
                float(cur_row["confidence"]),
                str(cur_row["raw_state"]),
                is_proxy=bool(smeta.get("is_proxy", False)),
                subtitle_extra=tb_info,
            )

            dist_all = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                metric_card(
                    "Predicted Windows (L / M / H)",
                    f"{dist_all['Low']} / {dist_all['Medium']} / {dist_all['High']}",
                    f"Total: {smeta.get('valid_windows', n_wins)} windows",
                )
            with c2:
                metric_card(
                    "Window Class Probs",
                    f"{cur_row['prob_low']*100:.0f}% · {cur_row['prob_medium']*100:.0f}% · {cur_row['prob_high']*100:.0f}%",
                    "Low · Medium · High (EMA)",
                )
            with c3:
                metric_card(
                    "Oculomotor Snapshot",
                    f"{cur_row['saccade_freq_hz']:.1f} Hz · {cur_row['blink_rate_bpm']:.0f}/m",
                    f"Pupil z: {cur_row['pupil_dilation_z']:+.2f} · Fix: {cur_row['fix_dur_mean_s']:.2f}s",
                )
            with c4:
                metric_card("Avg Model Latency", f"{sdf['model_ms'].mean():.2f} ms", f"P95: {sdf['model_ms'].quantile(0.95):.2f} ms")
            with c5:
                metric_card("Avg Total Latency", f"{sdf['total_ms'].mean():.2f} ms", f"Frames: {smeta.get('frames', 0):,} (<50 ms target)")

            st.plotly_chart(
                plot_history_chart(sdf, highlight_ts=float(cur_row["timestamp_s"]), height=350),
                use_container_width=True,
                key="tab1_inline_timeline",
            )

            if "ground_truth" in sdf.columns:
                task_rows = sdf[sdf["ground_truth"].isin(CLASS_NAMES)]
                if not task_rows.empty:
                    acc_s = float((task_rows["smoothed_state"] == task_rows["ground_truth"]).mean())
                    st.info(
                        f"**Session Retrospective Check** *(note: deploy checkpoint was trained on multi-subject data — use the Research Evaluation tab for leak-free 47-fold LOSO-CV metrics!)*: "
                        f"Task-aligned smoothed match = **{acc_s*100:.1f}%** over {len(task_rows)} windows."
                    )

            csv_bytes = sdf.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Export Session Predictions & Features (CSV)",
                data=csv_bytes,
                file_name=f"session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )
        else:
            st.info("Select a workload segment above and click **Run Real-Time Replay** (or use **Live Webcam**) to stream eye-tracking predictions.")

    # --- TAB 2: Eye-Tracking Analytics ---
    with tabs[1]:
        sdf = st.session_state["session_df"]
        if sdf.empty:
            st.info("Run a session replay or webcam capture in the first tab to inspect eye-tracking analytics.")
        else:
            if st.session_state["session_meta"].get("is_proxy"):
                st.warning("Displaying calibrated **webcam proxy** measurements (iris-ratio & projected eye-box gaze), not infrared pupil diameter.")
            st.plotly_chart(plot_analytics_grid(sdf, bool(st.session_state["session_meta"].get("is_proxy"))), use_container_width=True)
            g1, g2 = st.columns(2)
            with g1:
                gfig = go.Figure(go.Scatter(
                    x=sdf["gaze_x_mean"], y=sdf["gaze_y_mean"], mode="markers+lines",
                    marker=dict(size=6, color=sdf["confidence"], colorscale="Viridis", showscale=True, colorbar=dict(title="Conf")),
                    line=dict(color="rgba(100,116,139,0.25)", width=1),
                ))
                gfig.update_layout(title="Gaze Centroid Trajectory (normalized [0,1])", xaxis_title="Gaze X", yaxis_title="Gaze Y", height=320)
                st.plotly_chart(gfig, use_container_width=True)
            with g2:
                vfig = go.Figure(go.Scatter(x=sdf["timestamp_s"], y=sdf["gaze_vel_mean_deg_s"], fill="tozeroy", line=dict(color="#4F46E5")))
                vfig.update_layout(title="Mean Angular Gaze Velocity (deg/s)", xaxis_title="Time (s)", yaxis_title="deg/s", height=320)
                st.plotly_chart(vfig, use_container_width=True)
            with st.expander("Base Feature Dictionary (41 Documented Features; v2 uses 44 zero-leakage features)"):
                st.dataframe(pd.DataFrame(FEATURE_DICTIONARY), use_container_width=True, hide_index=True)

    # --- TAB 3: Prediction History ---
    with tabs[2]:
        sdf = st.session_state["session_df"]
        if sdf.empty:
            st.info("No prediction history yet.")
        else:
            st.plotly_chart(plot_history_chart(sdf), use_container_width=True, key="tab3_full_timeline")
            dist = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0)
            bcol1, bcol2 = st.columns([1, 2])
            with bcol1:
                pie = go.Figure(go.Pie(labels=dist.index, values=dist.values, hole=0.5, marker=dict(colors=["#10B981", "#F59E0B", "#EF4444"])))
                pie.update_layout(title="Load State Distribution", height=300, margin=dict(t=40, b=10, l=10, r=10))
                st.plotly_chart(pie, use_container_width=True)
            with bcol2:
                cols_show = [c for c in ["timestamp_s", "task_block", "ground_truth", "raw_state", "smoothed_state", "confidence", "model_ms", "total_ms"] if c in sdf.columns]
                st.dataframe(sdf[cols_show].round(4), use_container_width=True, height=300, hide_index=True)

    # --- TAB 4: Research Evaluation ---
    with tabs[3]:
        st.markdown('<div class="section-head">Subject-Independent LOSO-CV Experimental Evaluation</div>', unsafe_allow_html=True)
        tables_dir = ROOT / "results" / "tables"
        figs_dir = ROOT / "results" / "figures"

        comp_csv = tables_dir / "model_comparison.csv"
        if comp_csv.exists():
            cdf = pd.read_csv(comp_csv)
            disp = cdf.copy()
            for col in disp.columns:
                if any(k in col for k in ["Acc", "F1", "Precision", "Recall"]) and "AUC" not in col:
                    disp[col] = (disp[col] * 100).round(2)
                elif "AUC" in col:
                    disp[col] = disp[col].round(4)
            st.dataframe(disp, use_container_width=True, hide_index=True)
        else:
            st.warning("Model comparison table not yet generated (`results/tables/model_comparison.csv`).")

        imp_csv = tables_dir / "improvement_ensemble.csv"
        if imp_csv.exists():
            with st.expander("Seed & Hybrid Ensemble Progression (Strict Out-of-Fold LOSO)"):
                idf = pd.read_csv(imp_csv)
                for col in ["Accuracy", "Macro_F1", "F1_Low", "F1_Medium", "F1_High"]:
                    if col in idf.columns:
                        idf[col] = (idf[col] * 100).round(2)
                if "AUC" in idf.columns:
                    idf["AUC"] = idf["AUC"].round(4)
                st.dataframe(idf, use_container_width=True, hide_index=True)

        pc_csv = tables_dir / "per_class_metrics.csv"
        if pc_csv.exists():
            with st.expander("Per-Class Precision, Recall & F1 (Table V)"):
                pdf = pd.read_csv(pc_csv)
                for col in ["Precision", "Recall", "F1"]:
                    pdf[col] = (pdf[col] * 100).round(2)
                st.dataframe(pdf, use_container_width=True, hide_index=True)

        st_json = tables_dir / "paired_statistical_tests.json"
        if st_json.exists():
            with st.expander("Paired Statistical Tests (t-test & Wilcoxon on Per-Subject Macro-F1)"):
                st.json(json.load(open(st_json, "r", encoding="utf-8")))

        lat_csv = tables_dir / "latency_benchmark.csv"
        if lat_csv.exists():
            st.markdown('<div class="section-head">CPU Inference Latency Benchmark (Target &lt; 50 ms)</div>', unsafe_allow_html=True)
            st.dataframe(pd.read_csv(lat_csv)[["label", "mean_ms", "median_ms", "p95_ms", "p99_ms", "meets_50ms"]].round(3), use_container_width=True, hide_index=True)

        fig_pairs = [
            ("fig3_confusion_matrix.png", "Figure 3: Confusion Matrix (47-Fold LOSO-CV)"),
            ("fig4_model_comparison.png", "Figure 4: Model & Window Ablation"),
            ("per_subject_macro_f1.png", "Per-Subject LOSO Macro-F1 (All 47 Subjects)"),
            ("latency_breakdown.png", "CPU Latency Breakdown"),
            ("curves_EXP-PTST-10S.png", "PatchTST 10s Training Curves (LOSO Mean ± SD)"),
            ("eda_colet_distributions.png", "COLET v3 Eye-Tracking Feature Distributions"),
            ("fig1_feature_pipeline.png", "Figure 1: Pipeline Architecture"),
            ("fig2_patchtst_architecture.png", "Figure 2: PatchTST Architecture"),
        ]
        fcols = st.columns(2)
        shown = 0
        for fname, caption in fig_pairs:
            fp = figs_dir / fname
            if fp.exists():
                with fcols[shown % 2]:
                    st.image(str(fp), caption=caption, use_container_width=True)
                shown += 1


if __name__ == "__main__":
    main()
