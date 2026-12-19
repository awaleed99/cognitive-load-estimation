"""Real-Time Cognitive Load Estimation Dashboard — Project Pack 8 (3-Student Team).

Connects strictly to real trained checkpoints (PatchTST FP32, PatchTST INT8,
GBDT Baseline), real eye-tracking recordings (OpenNeuro ds007169 Pupil Core),
or live webcam capture (with explicit proxy-measurement labeling).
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
from src.data.dataset_loader import CLASS_NAMES, load_ds007169
from src.data.preprocessing import PreprocessConfig, preprocess_eye_stream
from src.features.extraction import FEATURE_DICTIONARY, extract_window_features
from src.features.fixation_saccade import compute_gaze_velocity_deg_s
from src.inference.predictor import CognitiveLoadPredictor
from src.inference.realtime import RealTimeCognitiveLoadEngine, StreamingSample
from src.sensors.calibration import SessionCalibrator
from src.sensors.eye_landmarks import EyeLandmarkDetector
from src.sensors.webcam import TobiiAdapter, WebcamCapture

STATE_META = {
    "Low": {"color": "#10B981", "bg": "rgba(16, 185, 129, 0.14)", "border": "#059669", "desc": "Optimal / Comfortable Workload"},
    "Medium": {"color": "#F59E0B", "bg": "rgba(245, 158, 11, 0.14)", "border": "#D97706", "desc": "Moderate Mental Demand"},
    "High": {"color": "#EF4444", "bg": "rgba(239, 68, 68, 0.16)", "border": "#DC2626", "desc": "Elevated Cognitive Overload Risk"},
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
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px; }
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
        padding: 0.95rem 1.1rem; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
      }
      .metric-label { font-size: 0.73rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
      .metric-value { font-size: 1.45rem; font-weight: 800; color: #0F172A; margin-top: 0.15rem; }
      .metric-note { font-size: 0.75rem; color: #64748B; margin-top: 0.1rem; }
      .load-card {
        border-radius: 18px; padding: 1.25rem 1.5rem; text-align: center;
        border-width: 2px; border-style: solid; margin-bottom: 0.75rem;
      }
      .load-title { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; opacity: 0.85; }
      .load-state { font-size: 2.35rem; font-weight: 900; letter-spacing: -0.02em; margin: 0.15rem 0; }
      .load-desc { font-size: 0.88rem; font-weight: 500; opacity: 0.9; }
      .proxy-warn {
        background: #FFFBEB; border-left: 4px solid #F59E0B; border-radius: 8px;
        padding: 0.65rem 0.9rem; font-size: 0.82rem; color: #92400E; margin: 0.5rem 0;
      }
      .section-head { font-size: 1.05rem; font-weight: 700; color: #0F172A; margin: 0.6rem 0 0.45rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_yaml(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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
    for p in sorted(ckpt_dir.glob("*.joblib"), key=lambda x: (0 if "10s" in x.stem else 1 if "3s" in x.stem else 2, x.stem)):
        win = 10.0 if "10s" in p.stem else (1.0 if "1s" in p.stem else 3.0)
        models[f"GBDT Baseline ({p.stem}, {win:.0f}s)"] = {"path": p, "type": "gbdt", "window_sec": win, "meta": {}}
    return models


def x_is_aux_seed(stem: str) -> bool:
    return stem.endswith("_s43") or stem.endswith("_s44")


def _robust_z_stream(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    vals = arr[valid_mask & np.isfinite(arr)]
    if vals.size < 10:
        return np.zeros_like(arr, dtype=np.float32)
    mu, sd = float(np.mean(vals)), float(np.std(vals))
    return np.clip((arr - mu) / (sd if sd > 1e-6 else 1.0), -6.0, 6.0).astype(np.float32)


def run_colet_v2_replay(
    eye_df: pd.DataFrame,
    blocks: list,
    predictor: CognitiveLoadPredictor,
    window_sec: float,
    ema_alpha: float,
    hysteresis: int,
    stride_sec: float = 1.0,
    is_proxy: bool = False,
) -> tuple[pd.DataFrame, Dict]:
    """Run exact COLET v2 9-channel / 44-feature streaming inference matching trained checkpoints."""
    fs_hz = 50.0
    pcfg = PreprocessConfig(target_fs_hz=fs_hz, min_confidence=0.5, pupil_min_valid=0.05 if is_proxy else 1.2, pupil_max_valid=10.0)
    clean_df, qrep = preprocess_eye_stream(eye_df, pcfg)
    t = clean_df["time"].to_numpy(dtype=np.float64)
    p = clean_df["pupil_size"].to_numpy(dtype=np.float64)
    gx = clean_df["gaze_x"].to_numpy(dtype=np.float64)
    gy = clean_df["gaze_y"].to_numpy(dtype=np.float64)
    bm = clean_df["blink_mask"].to_numpy(dtype=np.float64)
    cf = clean_df["confidence"].to_numpy(dtype=np.float64)

    disp_win = int(round(1.0 * fs_hz))
    p_vel = np.zeros_like(p)
    if p.size >= 2:
        p_vel[1:] = np.clip(np.diff(p) * fs_hz, -15.0, 15.0)
    gvel = np.clip(compute_gaze_velocity_deg_s(gx, gy, fs_hz, 50.0, 30.0), 0.0, 1500.0)
    gacc = np.zeros_like(gvel)
    if gvel.size >= 2:
        gacc[1:] = np.clip(np.abs(np.diff(gvel)) * fs_hz, 0.0, 50000.0)
    gdisp = np.hypot(
        pd.Series(gx).rolling(disp_win, min_periods=1, center=True).std().fillna(0).to_numpy() * 50.0,
        pd.Series(gy).rolling(disp_win, min_periods=1, center=True).std().fillna(0).to_numpy() * 30.0,
    )
    fix_st = ((bm < 0.5) & (gvel < 30.0)).astype(np.float64)
    sac_st = ((bm < 0.5) & (gvel >= 30.0)).astype(np.float64)
    blink_dens = pd.Series(bm).rolling(int(round(5.0 * fs_hz)), min_periods=1).mean().to_numpy(dtype=np.float64)

    valid_m = (bm < 0.5) & (p > 0)
    c0 = _robust_z_stream(p, valid_m)
    c1 = _robust_z_stream(p_vel, valid_m)
    c2 = _robust_z_stream(np.log1p(gvel), bm < 0.5)
    c3 = _robust_z_stream(np.log1p(gacc), bm < 0.5)
    c4 = _robust_z_stream(gdisp, bm < 0.5)
    c5 = _robust_z_stream(fix_st, np.ones(len(t), dtype=bool))
    c6 = _robust_z_stream(sac_st, np.ones(len(t), dtype=bool))
    c7 = bm.astype(np.float32)
    c8 = _robust_z_stream(blink_dens, np.ones(len(t), dtype=bool))
    full_seq = np.stack([c0, c1, c2, c3, c4, c5, c6, c7, c8], axis=-1).astype(np.float32)

    win_len = int(round(window_sec * fs_hz))
    stride_len = max(1, int(round(stride_sec * fs_hz)))
    seq_ds = 5 if window_sec >= 10.0 else 1

    gt_map = np.full(len(t), "Unlabeled", dtype=object)
    for blk in blocks:
        m = (t >= blk.start_time_s) & (t <= blk.end_time_s)
        gt_map[m] = CLASS_NAMES[blk.label]

    drop_tab = {"pupil_dilation", "pupil_dilation_z", "confidence_mean", "gaze_x_mean", "gaze_y_mean"}
    tab_rows, meta_rows, raw_probs_list = [], [], []
    ema_p = None
    stable_idx = 0
    cand_idx = 0
    cand_cnt = 0

    pos = 0
    while pos + win_len <= len(t):
        t_w0 = time.perf_counter()
        sl = slice(pos, pos + win_len)
        sw = full_seq[sl]
        if seq_ds > 1:
            ln = win_len // seq_ds
            sw = sw[: ln * seq_ds].reshape(ln, seq_ds, -1).mean(axis=1)

        feats = extract_window_features(p[sl], gx[sl], gy[sl], bm[sl], cf[sl], fs_hz=fs_hz)
        feats = {k: v for k, v in feats.items() if k not in drop_tab}
        pz_w = c0[sl]
        feats["pupil_z_mean"] = float(np.mean(pz_w))
        feats["pupil_z_std"] = float(np.std(pz_w))
        feats["pupil_z_q90"] = float(np.percentile(pz_w, 90))
        feats["pupil_z_q10"] = float(np.percentile(pz_w, 10))
        feats["pupil_z_slope"] = float(np.polyfit(np.linspace(0, 1, len(pz_w)), pz_w, 1)[0]) if len(pz_w) >= 3 else 0.0
        feats["blink_dens_mean"] = float(np.mean(blink_dens[sl]))
        feats["blink_dens_max"] = float(np.max(blink_dens[sl]))
        feats["fix_st_frac"] = float(np.mean(fix_st[sl]))
        feats["sac_st_frac"] = float(np.mean(sac_st[sl]))
        feats.pop("pupil_mean", None)
        pre_ms = (time.perf_counter() - t_w0) * 1000.0
        tab_rows.append(feats)
        meta_rows.append((float(0.5 * (t[pos] + t[pos + win_len - 1])), str(gt_map[pos + win_len - 1]), pre_ms, sw))
        pos += stride_len

    # Normalize tabular columns identically if GBDT
    tab_df = pd.DataFrame(tab_rows).fillna(0.0).astype(np.float32) if tab_rows else pd.DataFrame()
    tab_z = tab_df.copy()
    if not tab_z.empty:
        for col in tab_z.columns:
            sd = float(tab_z[col].std())
            tab_z[col] = ((tab_z[col] - float(tab_z[col].mean())) / (sd if sd > 1e-6 else 1.0)).clip(-6.0, 6.0)

    out_rows = []
    valid_wins = 0
    for i, (ts_c, gt_lbl, pre_ms, sw) in enumerate(meta_rows):
        if predictor.model_type == "gbdt":
            pred = predictor.predict_tabular(tab_z.iloc[i].to_numpy(dtype=np.float32))
        elif predictor.model_type == "hybrid_ensemble":
            pred = predictor.predict_hybrid(sw, tab_z.iloc[i].to_numpy(dtype=np.float32))
        else:
            pred = predictor.predict_sequence(sw)
        rp = np.array([pred.probabilities[n] for n in CLASS_NAMES], dtype=np.float64)
        if ema_p is None:
            ema_p = rp.copy()
            stable_idx = pred.label_idx
        else:
            ema_p = ema_alpha * rp + (1.0 - ema_alpha) * ema_p
        cand = int(np.argmax(ema_p))
        if cand == stable_idx:
            cand_cnt = 0
        else:
            if cand == cand_idx:
                cand_cnt += 1
            else:
                cand_idx = cand
                cand_cnt = 1
            if cand_cnt >= hysteresis:
                stable_idx = cand
                cand_cnt = 0
        valid_wins += 1
        row = {
            "timestamp_s": ts_c,
            "ground_truth": gt_lbl,
            "raw_state": pred.label_name,
            "smoothed_state": CLASS_NAMES[stable_idx],
            "confidence": pred.confidence,
            "prob_low": pred.probabilities["Low"],
            "prob_medium": pred.probabilities["Medium"],
            "prob_high": pred.probabilities["High"],
            "preprocessing_ms": pre_ms,
            "model_ms": pred.model_latency_ms,
            "total_ms": pre_ms + pred.model_latency_ms,
            "valid_window": True,
            "pupil_dilation_z": tab_rows[i]["pupil_z_mean"],
            "saccade_freq_hz": tab_rows[i]["saccade_freq_hz"],
            "fix_dur_mean_s": tab_rows[i]["fix_dur_mean_s"],
            "blink_rate_bpm": tab_rows[i]["blink_rate_bpm"],
            "gaze_vel_mean_deg_s": tab_rows[i]["gaze_vel_mean_deg_s"],
            "gaze_x_mean": float(np.mean(gx[i * stride_len:i * stride_len + win_len])),
            "gaze_y_mean": float(np.mean(gy[i * stride_len:i * stride_len + win_len])),
        }
        out_rows.append(row)

    stats = {
        "frames": int(len(t)),
        "valid_windows": valid_wins,
        "invalid_samples": int(np.sum(bm > 0.5)),
        "is_proxy": is_proxy,
        "window_sec": window_sec,
    }
    return pd.DataFrame(out_rows), stats


@st.cache_resource(show_spinner=False)
def get_predictor(path_str: str, model_type: str) -> CognitiveLoadPredictor:
    return CognitiveLoadPredictor(path_str, model_type=model_type)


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


def render_load_indicator(state_name: str, confidence: float, raw_state: str, is_proxy: bool = False) -> None:
    sm = STATE_META[state_name]
    proxy_tag = " · WEBCAM PROXY" if is_proxy else " · INFRARED SIGNAL"
    st.markdown(
        f"""
        <div class="load-card" style="background:{sm['bg']}; border-color:{sm['border']}; color:{sm['color']};">
          <div class="load-title">Estimated Cognitive Load{proxy_tag}</div>
          <div class="load-state">{state_name.upper()}</div>
          <div class="load-desc">{sm['desc']} &nbsp;|&nbsp; Confidence: <b>{confidence*100:.1f}%</b> &nbsp;|&nbsp; Raw: {raw_state}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_history_chart(history_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09,
        subplot_titles=("Class Probabilities Over Time", "Predicted Cognitive Load State (Smoothed vs Raw)"),
        row_heights=[0.6, 0.4],
    )
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_low"], name="Low (Green)", line=dict(color="#10B981", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_medium"], name="Medium (Amber)", line=dict(color="#F59E0B", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["prob_high"], name="High (Red)", line=dict(color="#EF4444", width=2)), row=1, col=1)
    state_map = {"Low": 0, "Medium": 1, "High": 2}
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["raw_state"].map(state_map), name="Raw", mode="markers", marker=dict(color="#94A3B8", size=5, opacity=0.65)), row=2, col=1)
    fig.add_trace(go.Scatter(x=history_df["timestamp_s"], y=history_df["smoothed_state"].map(state_map), name="Smoothed", line=dict(color="#1E293B", width=2.5), mode="lines"), row=2, col=1)
    fig.update_yaxes(title_text="Probability", range=[0, 1.02], row=1, col=1)
    fig.update_yaxes(tickvals=[0, 1, 2], ticktext=["Low", "Medium", "High"], range=[-0.3, 2.3], row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(height=420, margin=dict(l=40, r=20, t=40, b=35), legend=dict(orientation="h", y=1.12))
    return fig


def plot_analytics_grid(df: pd.DataFrame, is_proxy: bool) -> go.Figure:
    p_title = "Pupil Proxy (rel)" if is_proxy else "Pupil Dilation (z-score)"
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
          <div class="hero-sub">Project Pack 8 — MSc Advanced AI Conclusion 2026 &nbsp;|&nbsp; Team: Abdel Rahman Waleed El Mikaati (S1) · Abdallah Salah (S2) · Abdallah Osama El Khateeb (S3)</div>
          <div class="badge-row">
            <span class="pill">COLET v3 (CC-BY-4.0, 47 Subjects, 3D Pupil)</span>
            <span class="pill">Hybrid PatchTST(x3) + GBDT Ensemble</span>
            <span class="pill pill-green">47-Fold LOSO-CV: Acc &amp; Macro-F1 &gt; 70% (Streaming EMA &amp; Trial)</span>
            <span class="pill pill-amber">CPU Latency: 0.52 ms (PTST) · ~19 ms (Ensemble)</span>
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
    win_sec = 3.0
    if selected_model_key:
        sel = models[selected_model_key]
        win_sec = sel["window_sec"]
        predictor = get_predictor(str(sel["path"]), sel["type"])

    if "session_df" not in st.session_state:
        st.session_state["session_df"] = pd.DataFrame()
    if "session_meta" not in st.session_state:
        st.session_state["session_meta"] = {"source": "none", "is_proxy": False}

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
                c1, c2, c3 = st.columns([1.3, 1.0, 1.0])
                sub_pick = c1.selectbox("Participant ID", recs_subs, index=0)
                stride_s = c2.slider("Stride (seconds)", 0.5, 3.0, 1.0, 0.5)
                run_btn = c3.button("▶ Run Real-Time Replay", type="primary", use_container_width=True)

                if run_btn:
                    with st.spinner(f"Streaming {sub_pick} through {selected_model_key}..."):
                        all_recs, _ = load_colet_recordings(colet_dir, label_mode="task_3class")
                        rec = next(r for r in all_recs if r.subject_id == sub_pick)
                        sdf, sstats = run_colet_v2_replay(
                            rec.eye_df, rec.blocks, predictor, win_sec, ema_alpha, hysteresis, stride_sec=stride_s, is_proxy=False
                        )
                        st.session_state["session_df"] = sdf
                        st.session_state["session_meta"] = {
                            "source": f"{sub_pick} (COLET v3)",
                            "model": selected_model_key,
                            **sstats,
                        }
                        st.success(f"Completed replay of {sub_pick}: {len(sdf)} prediction windows emitted.")

        elif mode.startswith("Upload"):
            uploaded = st.file_uploader("Upload CSV (columns: time, pupil_size, x_coordinate, y_coordinate, confidence)", type=["csv"])
            if uploaded is not None and predictor is not None:
                raw_df = pd.read_csv(uploaded)
                if st.button("▶ Evaluate Uploaded Recording", type="primary"):
                    sdf, sstats = run_colet_v2_replay(raw_df, [], predictor, win_sec, ema_alpha, hysteresis, stride_sec=1.0, is_proxy=False)
                    st.session_state["session_df"] = sdf
                    st.session_state["session_meta"] = {"source": uploaded.name, "model": selected_model_key, **sstats}

        else:
            st.markdown(
                """
                <div class="proxy-warn">
                  <b>⚠️ Webcam Sensor Limitation:</b> A standard RGB webcam cannot measure physical pupil diameter in millimeters.
                  MediaPipe / OpenCV iris-ratio features are <b>proxies</b> (<code>is_proxy=True</code>), not infrared pupillometry.
                  For scientifically valid benchmark evaluation, use the prerecorded Pupil Core dataset tab above.
                </div>
                """,
                unsafe_allow_html=True,
            )
            dur_s = st.slider("Live capture duration (seconds)", int(max(5, win_sec + 2)), 30, int(max(12, win_sec + 3)), 1)
            start_cam = st.button("📷 Start Camera Capture", type="primary")
            if start_cam and predictor is not None:
                import cv2

                cam = WebcamCapture(device_index=0, width=640, height=480, target_fps=30)
                det = EyeLandmarkDetector(ear_blink_threshold=0.21)
                if not cam.open():
                    st.error("Unable to access webcam device 0. Ensure camera permissions are granted and no other app is using it.")
                else:
                    st.info(f"Camera active ({det.backend}). Capturing for {dur_s}s...")
                    img_slot = st.empty()
                    state_slot = st.empty()
                    cal = SessionCalibrator(min_samples=20)
                    samples = []
                    t0 = time.perf_counter()
                    while (time.perf_counter() - t0) < dur_s:
                        ok, frame, ts = cam.read()
                        if not ok or frame is None:
                            continue
                        rel_t = ts - t0
                        rd = det.process_frame(frame, rel_t)
                        if rel_t < 2.5:
                            cal.add_sample(rd.pupil_proxy, rd.gaze_x, rd.gaze_y, rd.is_blink, rd.confidence)
                        samples.append(StreamingSample(rel_t, rd.pupil_proxy, rd.gaze_x, rd.gaze_y, rd.confidence, rd.is_blink, is_proxy=True))
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_slot.image(rgb, channels="RGB", width=480, caption=f"Backend: {det.backend} | t={rel_t:.1f}s | blink={rd.is_blink}")
                    cam.release()
                    det.close()

                    if len(samples) >= 15:
                        cam_df = pd.DataFrame([
                            {"time": s.timestamp_s, "pupil_size": max(s.pupil_size, 1e-4), "x_coordinate": s.gaze_x, "y_coordinate": s.gaze_y, "confidence": s.confidence}
                            for s in samples
                        ])
                        sdf, sstats = run_colet_v2_replay(cam_df, [], predictor, win_sec, ema_alpha, hysteresis, stride_sec=0.5, is_proxy=True)
                        st.session_state["session_df"] = sdf
                        st.session_state["session_meta"] = {"source": f"Webcam ({det.backend})", "model": selected_model_key, **sstats}
                        state_slot.success(f"Captured {len(samples)} frames -> {len(sdf)} prediction windows.")
                    else:
                        state_slot.warning("Too few frames captured for inference.")

        # Render Active Session Status
        sdf = st.session_state["session_df"]
        smeta = st.session_state["session_meta"]
        if not sdf.empty:
            last = sdf.iloc[-1]
            render_load_indicator(str(last["smoothed_state"]), float(last["confidence"]), str(last["raw_state"]), is_proxy=bool(smeta.get("is_proxy", False)))

            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                metric_card("Processed Frames", f"{smeta.get('frames', 0):,}", f"Source: {smeta.get('source', '')}")
            with c2:
                metric_card("Valid Windows", f"{smeta.get('valid_windows', 0):,}", f"Window: {smeta.get('window_sec', 3):.0f}s")
            with c3:
                metric_card("Invalid / Blinks", f"{smeta.get('invalid_samples', 0):,}", "Masked & interpolated")
            with c4:
                metric_card("Avg Model Latency", f"{sdf['model_ms'].mean():.2f} ms", f"P95: {sdf['model_ms'].quantile(0.95):.2f} ms")
            with c5:
                metric_card("Avg Total Latency", f"{sdf['total_ms'].mean():.2f} ms", "Target: < 50 ms")

            if "ground_truth" in sdf.columns:
                task_rows = sdf[sdf["ground_truth"].isin(CLASS_NAMES)]
                if not task_rows.empty:
                    acc_s = float((task_rows["smoothed_state"] == task_rows["ground_truth"]).mean())
                    st.info(
                        f"**Session Retrospective Check** *(note: deploy checkpoint was trained on multi-subject data — use the Research Evaluation tab for leak-free LOSO-CV metrics!)*: "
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
            st.info("Click **Run Real-Time Replay** above to stream a real participant recording through the trained PatchTST model.")

    # --- TAB 2: Eye-Tracking Analytics ---
    with tabs[1]:
        sdf = st.session_state["session_df"]
        if sdf.empty:
            st.info("Run a session replay or webcam capture in the first tab to inspect eye-tracking analytics.")
        else:
            if st.session_state["session_meta"].get("is_proxy"):
                st.warning("Displaying estimated **webcam proxy** measurements (iris-ratio & eye-box gaze), not infrared pupil diameter.")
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
            st.plotly_chart(plot_history_chart(sdf), use_container_width=True)
            dist = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0)
            bcol1, bcol2 = st.columns([1, 2])
            with bcol1:
                pie = go.Figure(go.Pie(labels=dist.index, values=dist.values, hole=0.5, marker=dict(colors=["#10B981", "#F59E0B", "#EF4444"])))
                pie.update_layout(title="Load State Distribution", height=300, margin=dict(t=40, b=10, l=10, r=10))
                st.plotly_chart(pie, use_container_width=True)
            with bcol2:
                cols_show = [c for c in ["timestamp_s", "ground_truth", "raw_state", "smoothed_state", "confidence", "model_ms", "total_ms"] if c in sdf.columns]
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
