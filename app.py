"""Real-Time Cognitive Load Telemetry Console — Project Pack 8 (3-Student Team).

Connects strictly to real trained checkpoints (Hybrid PatchTSTx3+GBDT Ensemble,
PatchTST FP32, PatchTST INT8, GBDT Baseline), real eye-tracking recordings
(COLET v3 240 Hz 3D Pupil Core), or baseline-calibrated live webcam capture
(explicitly flagged as `is_proxy=True`).
"""

from __future__ import annotations

import html
import io
import json
import tempfile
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
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.colet_adapter import load_colet_recordings
from src.data.dataset_loader import CLASS_NAMES
from src.features.extraction import FEATURE_DICTIONARY
from src.data.eye_video import read_eye_video, split_rest
from src.inference.colet_stream import (
    run_colet_stream_inference,
    samples_to_webcam_dataframe,
)
from src.inference.predictor import CognitiveLoadPredictor
from src.inference.realtime import RealTimeCognitiveLoadEngine, StreamingSample
from src.sensors.calibration import CalibrationResult, SessionCalibrator
from src.sensors.eye_landmarks import EyeLandmarkDetector
from src.sensors.webcam import TobiiAdapter, WebcamCapture
from src.ui.clinical_board import (
    SVG_ICONS,
    TASK_PHASE_META,
    apply_clinical_plotly_theme,
    get_clinical_stylesheet,
    plot_clinical_oculomotor_grid,
    plot_clinical_timeline,
    render_acuity_horizon_html,
    render_masthead_html,
    render_notice_html,
    summarize_recording,
)

TASK_SEGMENT_OPTIONS = {
    "Full Session: All 4 Tasks (Low -> Medium -> High)": "all",
    "Task 1 Only — Low Cognitive Load": "task-1",
    "Task 2 Only — Medium Cognitive Load": "task-2",
    "Task 3 Only — High Cognitive Load": "task-3",
    "Task 4 Only — High Cognitive Load": "task-4",
}

st.set_page_config(
    page_title="Cognitive Load Telemetry Console — PatchTST",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_clinical_stylesheet(), unsafe_allow_html=True)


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


@st.cache_data(show_spinner=False, max_entries=24)
def cached_colet_subject_replay(
    colet_dir_str: str,
    sub_pick: str,
    target_blk: str,
    stride_s: float,
    model_path_str: str,
    model_type: str,
    win_sec: float,
    ema_alpha: float,
    hysteresis: int,
) -> tuple[pd.DataFrame, Dict]:
    pred = get_predictor(model_path_str, model_type)
    sub_recs, _ = load_colet_recordings(Path(colet_dir_str), label_mode="task_3class", subject_filter=sub_pick)
    rec = sub_recs[0]
    return run_colet_stream_inference(
        rec.eye_df,
        rec.blocks,
        pred,
        win_sec,
        ema_alpha=ema_alpha,
        hysteresis=hysteresis,
        stride_sec=stride_s,
        is_proxy=False,
        normalization_mode="subject_session",
        target_block_name=target_blk,
    )


@st.cache_data(show_spinner=False)
def load_path_validation() -> Dict:
    p = ROOT / "results" / "tables" / "input_path_validation.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def accuracy_note(path_key: str) -> str:
    """Measured accuracy on unseen people for one input path (scripts/validate_input_paths.py)."""
    m = load_path_validation().get(path_key, {}).get("trial")
    if not m:
        return ""
    rec = m["recall"]
    return (
        f"Measured on unseen people, 10 s hybrid model: <b>{m['accuracy']*100:.0f}%</b> of tasks correct "
        f"(always answering High would score {m['always_high_accuracy']*100:.0f}%). "
        f"Correctly recognised: Low {rec['Low']*100:.0f}%, Medium {rec['Medium']*100:.0f}%, High {rec['High']*100:.0f}%."
    )


def render_participant_table() -> None:
    """Held-out Low / Medium / High result of every COLET participant."""
    p = ROOT / "results" / "tables" / "participant_results.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    n_high = int((df["whole_recording"] == "High").sum())
    correct = df["tasks_correct"].astype(str) + " / " + df["tasks_scored"].astype(str)
    view = pd.DataFrame({
        "Participant": df["participant"],
        "Task 1 (Low)": df["task_1"],
        "Task 2 (Medium)": df["task_2"],
        "Task 3 (High)": df["task_3"],
        "Task 4 (High)": df["task_4"],
        "Whole recording": df["whole_recording"],
        "Tasks correct": correct,
    })
    colors = {"Low": "#075E43", "Medium": "#7C3A03", "High": "#99181E"}
    st.markdown(f'<div class="cab-section-title">Result for Every Participant ({len(df)})</div>', unsafe_allow_html=True)
    st.dataframe(
        view.style.map(lambda v: f"color:{colors[v]};font-weight:700" if v in colors else ""),
        use_container_width=True, hide_index=True, height=420,
    )
    show_notice(
        st,
        f"<b>How to read this:</b> the correct level is in brackets in each task heading. Each row comes from models that never saw that person, so it can differ from the replay above. "
        f"The whole recording is High for {n_high} of {len(df)} people because everyone did the same four tasks and two of them are hard. "
        "Compare people by their task columns.",
        tone="info",
    )


SAMPLE_CSVS = {"Low sample": "low.csv", "Medium sample": "medium.csv", "High sample": "high.csv"}
SAMPLE_VIDEOS = {"Low sample": "low.mp4", "Medium sample": "medium.mp4", "High sample": "high.mp4"}


def render_eye_video_input(predictor, model_key: str, win_sec: float, ema_alpha: float, hysteresis: int) -> None:
    """Pick a saved sample or upload a close-up eye video, then classify what is measured in it."""
    choice = st.radio("Video", [*SAMPLE_VIDEOS, "Upload my own video"], horizontal=True, key="eye_video_choice")
    if choice in SAMPLE_VIDEOS:
        path = ROOT / "samples" / "eye_videos" / SAMPLE_VIDEOS[choice]
        name, data = path.name, path.read_bytes() if path.exists() else None
        show_notice(
            st,
            "<b>Sample videos:</b> the eye is drawn, but its pupil size, eye movements and blinks are real measurements of one COLET participant. "
            "The model sees only what is measured in the video, not its name.",
            tone="info",
        )
    else:
        up = st.file_uploader("Upload a close-up video of one eye", type=["mp4", "mov", "avi", "m4v", "webm"])
        name, data = (up.name, up.getvalue()) if up is not None else ("", None)
        show_notice(
            st,
            "<b>What works:</b> one eye filling the picture, the black pupil clearly darker than the iris, at least 20 frames per second. "
            f"Start with 3 s of calm rest, then at least {win_sec:.0f} s of a task. An infrared eye camera works best; "
            "a normal phone video of a dark eye usually cannot show the pupil. Your video is not stored.",
            tone="info",
        )

    sig = (choice, name, len(data) if data else 0)
    if st.session_state.get("eye_video_sig") != sig:
        clear_session()
        st.session_state["eye_video_sig"] = sig
    if not data:
        return
    v_col, _ = st.columns([1, 1.6])
    v_col.video(data)
    if predictor is None or not st.button("Analyze Eye Video", type="primary"):
        return
    clear_session()
    try:
        with st.spinner("Measuring the pupil in every frame..."), tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / f"video{Path(name).suffix}"
            f.write_bytes(data)
            eye_df, info = read_eye_video(f)
        cal, task_df = split_rest(eye_df)
        if task_df.empty:
            raise ValueError("The video ends before the 3 s of rest are over.")
        sdf, stats = run_colet_stream_inference(
            task_df, [], predictor, win_sec, ema_alpha=ema_alpha, hysteresis=hysteresis,
            normalization_mode="reference_calibrated", calibration=cal,
        )
    except Exception as exc:
        show_notice(st, f"<b>Could not analyze this video:</b> {html.escape(str(exc))}")
        return
    if sdf.empty:
        show_notice(st, f"<b>No Estimate:</b> After the 3 s of rest, the video needs at least {win_sec:.0f} s with the pupil visible.")
        return
    st.session_state["session_df"] = sdf
    st.session_state["session_meta"] = {"source": name, "model": model_key, "is_proxy": False, "sensor": "EYE VIDEO", **stats}
    show_notice(
        st,
        f"<b>Video measured:</b> pupil found in {info['tracked_fraction'] * 100:.0f}% of frames, resting pupil {cal.pupil_baseline_mean:.1f} mm.",
        tone="ok",
    )


def show_notice(slot, body_html: str, tone: str = "warn") -> None:
    slot.markdown(render_notice_html(body_html, tone=tone), unsafe_allow_html=True)


def clear_session() -> None:
    """Drop the displayed result so it can never be mistaken for the output of another input."""
    st.session_state["session_df"] = pd.DataFrame()
    st.session_state["session_meta"] = {"source": "none", "is_proxy": False}
    st.session_state["last_replay_sig"] = None
    st.session_state["inspect_idx"] = 0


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


def render_sidebar(cfg: Dict, models: Dict[str, Dict]) -> tuple[Optional[str], float, int]:
    with st.sidebar:
        st.markdown(f'<div class="rail-title">{SVG_ICONS["eye"]}<span>Telemetry Control Rail</span></div>', unsafe_allow_html=True)
        if not models:
            st.error("No trained checkpoints found in models/checkpoints/. Execute training scripts first.")
            selected_model_key = None
        else:
            selected_model_key = st.selectbox("Active Model Checkpoint", list(models.keys()), index=0)

        ema_alpha = st.slider("EMA Probability Smoothing (α)", 0.05, 1.00, 0.25, 0.05)
        hysteresis = st.slider("State Hysteresis (windows)", 1, 8, 2, 1)

        if selected_model_key:
            sel = models[selected_model_key]
            em = sel["meta"].get("extra_meta", {})
            if "loso_ema025_macro_f1" in em and sel["type"] == "hybrid_ensemble":
                st.markdown(
                    f"""
                    <div class="rail-proof">
                      <div class="rail-proof-hd">{SVG_ICONS["shield"]}<span>47-Fold LOSO-CV (Zero-Leakage)</span></div>
                      <div class="rail-kv"><span>Streaming EMA (α=0.25)</span><b>{em['loso_ema025_accuracy']*100:.1f}% / {em['loso_ema025_macro_f1']*100:.1f}% F1</b></div>
                      <div class="rail-kv"><span>Streaming EMA (α=0.10)</span><b>{em['loso_ema010_accuracy']*100:.1f}% / {em['loso_ema010_macro_f1']*100:.1f}% F1</b></div>
                      <div class="rail-kv"><span>Trial-Level (N=188)</span><b>{em['loso_trial_accuracy']*100:.1f}% / {em['loso_trial_macro_f1']*100:.1f}% F1</b></div>
                      <div class="rail-kv"><span>Isolated Single-Win</span><b>{em['loso_pooled_accuracy']*100:.1f}% / {em['loso_pooled_macro_f1']*100:.1f}% F1</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif "loso_pooled_macro_f1" in em:
                st.markdown(
                    f"""
                    <div class="rail-proof">
                      <div class="rail-proof-hd">{SVG_ICONS["shield"]}<span>47-Fold LOSO-CV Benchmark</span></div>
                      <div class="rail-kv"><span>Single-Window Acc</span><b>{em['loso_pooled_accuracy']*100:.1f}%</b></div>
                      <div class="rail-kv"><span>Single-Window Macro-F1</span><b>{em['loso_pooled_macro_f1']*100:.1f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        colet_ok = (ROOT / "data" / "processed" / "colet").exists()
        ds_ok = (ROOT / cfg["dataset"]["root"]).exists()
        tobii_ok = TobiiAdapter.is_available()
        st.markdown(
            f"""
            <div class="rail-hw">
              <div class="rail-hw-row"><span>COLET v3 (47 subj)</span><code>{"READY" if colet_ok else "MISSING"}</code></div>
              <div class="rail-hw-row"><span>OpenNeuro ds007169</span><code>{"READY" if ds_ok else "ABSENT"}</code></div>
              <div class="rail-hw-row"><span>Tobii Pro Hardware</span><code>{"CONNECTED" if tobii_ok else "NOT DETECTED"}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected_model_key, ema_alpha, hysteresis


def main() -> None:
    cfg = load_yaml(ROOT / "config" / "config.yaml")
    models = discover_models()
    selected_model_key, ema_alpha, hysteresis = render_sidebar(cfg, models)

    st.markdown(render_masthead_html(), unsafe_allow_html=True)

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
    if "last_replay_sig" not in st.session_state:
        st.session_state["last_replay_sig"] = None

    tabs = st.tabs([
        "Live Monitor & Replay",
        "Oculomotor Signals",
        "Session Window Log",
        "47-Subject LOSO Benchmark",
    ])

    # --- TAB 1: Live Monitor & Replay ---
    with tabs[0]:
        mode = st.radio(
            "Input Source",
            [
                "Prerecorded COLET v3 Subject (47 Subjects, 3D Pupil)",
                "Live Webcam (MediaPipe / OpenCV Proxy)",
                "Upload Eye-Tracking CSV",
                "Eye Video (Close-up)",
            ],
            horizontal=True,
        )

        if st.session_state.get("session_mode") != mode:
            clear_session()
            st.session_state["session_mode"] = mode

        if mode.startswith("Prerecorded"):
            colet_dir = ROOT / "data" / "processed" / "colet"
            if not colet_dir.exists():
                st.markdown(
                    render_notice_html("<b>COLET v3 dataset directory missing:</b> Expected processed recordings in <code>data/processed/colet</code>.", tone="warn"),
                    unsafe_allow_html=True,
                )
            elif predictor is None:
                st.markdown(
                    render_notice_html("<b>No active model checkpoint:</b> Train or place checkpoints in <code>models/checkpoints/</code>.", tone="warn"),
                    unsafe_allow_html=True,
                )
            else:
                mdf = pd.read_csv(colet_dir / "colet_metadata.csv")
                recs_subs = sorted(mdf["subject_id"].unique().tolist())
                stride_choices = {"0.5 s": 0.5, "1.0 s": 1.0, "1.5 s": 1.5, "2.0 s": 2.0, "3.0 s": 3.0}
                c1, c2, c3, c4 = st.columns([0.82, 1.62, 0.63, 1.63], vertical_alignment="bottom")
                sub_pick = c1.selectbox("Participant ID", recs_subs, index=0)
                seg_label = c2.selectbox("Workload Segment", list(TASK_SEGMENT_OPTIONS.keys()), index=0)
                stride_lbl = c3.selectbox("Stride", list(stride_choices.keys()), index=1)
                stride_s = stride_choices[stride_lbl]
                with c4:
                    b_col1, b_col2 = st.columns([1.45, 0.85])
                    run_btn = b_col1.button("Run Real-Time Replay", type="primary", use_container_width=True)
                    anim_btn = b_col2.button("Animate", type="secondary", use_container_width=True)

                target_blk = TASK_SEGMENT_OPTIONS[seg_label]
                cur_sig = (sub_pick, target_blk, float(stride_s), selected_model_key, float(ema_alpha), int(hysteresis))
                need_compute = (
                    run_btn
                    or anim_btn
                    or st.session_state["session_df"].empty
                    or st.session_state.get("last_replay_sig") != cur_sig
                    or bool(st.session_state["session_meta"].get("is_proxy", False))
                )

                if need_compute:
                    sel_info = models[selected_model_key]
                    sdf_new, sstats = cached_colet_subject_replay(
                        str(colet_dir),
                        sub_pick,
                        target_blk,
                        float(stride_s),
                        str(sel_info["path"]),
                        str(sel_info["type"]),
                        float(win_sec),
                        float(ema_alpha),
                        int(hysteresis),
                    )
                    st.session_state["session_df"] = sdf_new
                    st.session_state["session_meta"] = {
                        "source": f"{sub_pick} · {seg_label}",
                        "model": selected_model_key,
                        **sstats,
                    }
                    st.session_state["last_replay_sig"] = cur_sig
                    st.session_state["inspect_idx"] = 0 if target_blk == "all" else max(0, len(sdf_new) - 1)

                if st.session_state["session_df"].empty:
                    show_notice(st, f"<b>No Estimate:</b> No usable {win_sec:.0f} s window in this segment (too short, or too much eye data missing).")

                if anim_btn and not st.session_state["session_df"].empty:
                    sdf_anim = st.session_state["session_df"]
                    anim_slot = st.empty()
                    prog = st.progress(0, text="Streaming 50 Hz oculomotor windows in chronological order...")
                    step_stride = max(1, len(sdf_anim) // 24)
                    idxs = list(range(0, len(sdf_anim), step_stride))
                    if idxs[-1] != len(sdf_anim) - 1:
                        idxs.append(len(sdf_anim) - 1)
                    f_tot = int(st.session_state["session_meta"].get("frames", 0))
                    for k_i, r_idx in enumerate(idxs):
                        r_cur = sdf_anim.iloc[r_idx]
                        anim_slot.markdown(
                            render_acuity_horizon_html(sdf_anim, r_cur, is_proxy=False, frames_total=f_tot),
                            unsafe_allow_html=True,
                        )
                        prog.progress(
                            int(((k_i + 1) / len(idxs)) * 100),
                            text=f"Window {r_idx + 1}/{len(sdf_anim)} (t = {r_cur['timestamp_s']:.1f}s · {r_cur['smoothed_state'].upper()})",
                        )
                        time.sleep(0.065)
                    anim_slot.empty()
                    prog.empty()

        elif mode.startswith("Upload"):
            csv_choice = st.radio("Recording", [*SAMPLE_CSVS, "Upload my own CSV"], horizontal=True, key="csv_choice")
            if csv_choice in SAMPLE_CSVS:
                sample = ROOT / "samples" / "eye_tracking_csv" / SAMPLE_CSVS[csv_choice]
                csv_name, csv_data = sample.name, sample.read_bytes() if sample.exists() else None
            else:
                up = st.file_uploader(
                    "Upload Eye-Tracking CSV (required columns: time, pupil_size, x_coordinate, y_coordinate, confidence)",
                    type=["csv"],
                )
                csv_name, csv_data = (up.name, up.getvalue()) if up is not None else ("", None)
            csv_sig = (csv_choice, csv_name, len(csv_data) if csv_data else 0)
            if st.session_state.get("csv_sig") != csv_sig:
                clear_session()
                st.session_state["csv_sig"] = csv_sig
            show_notice(
                st,
                "<b>Sample recordings:</b> real measurements of one COLET participant (3 s of rest, then one task). "
                "The model works out the level from the measurements; the file does not contain the answer."
                if csv_choice in SAMPLE_CSVS else
                "<b>Format:</b> time in seconds, pupil size in millimetres (1.2 to 10), gaze and confidence in 0 to 1. "
                "Under 90 s, the first 3 s must be calm rest (used as the baseline). From 90 s, the recording is compared with itself, "
                f"so it must contain both easy and hard periods.<br/><b>Short clips:</b> {accuracy_note('short_clip')}",
                tone="info",
            )
            if csv_data is not None and predictor is not None:
                if st.button("Evaluate Recording", type="primary"):
                    try:
                        raw_df = pd.read_csv(io.BytesIO(csv_data))
                        sdf, sstats = run_colet_stream_inference(
                            raw_df, [], predictor, win_sec, ema_alpha=ema_alpha, hysteresis=hysteresis, stride_sec=1.0, is_proxy=False
                        )
                    except Exception as exc:
                        sdf, sstats = pd.DataFrame(), {}
                        show_notice(st, f"<b>Could not evaluate this file:</b> {html.escape(str(exc))}")
                    else:
                        if sdf.empty:
                            show_notice(
                                st,
                                f"<b>No Estimate:</b> The model needs at least {win_sec:.0f} s of usable eye data "
                                f"(recording: {sstats['duration_s']:.1f} s; windows rejected for missing data: {sstats['rejected_windows']}).",
                            )
                    st.session_state["session_df"] = sdf
                    st.session_state["session_meta"] = {"source": csv_name, "model": selected_model_key, "is_proxy": False, **sstats}
                    st.session_state["last_replay_sig"] = None
                    st.session_state["inspect_idx"] = max(0, len(sdf) - 1)

        elif mode.startswith("Eye Video"):
            render_eye_video_input(predictor, selected_model_key, win_sec, ema_alpha, hysteresis)

        else:
            st.markdown(
                render_notice_html(
                    "<b>RGB Webcam Sensor Disclosure (<code>is_proxy=True</code>):</b> Standard webcams cannot measure physical 3D pupil diameter in millimeters. "
                    "MediaPipe iris-ratio &amp; eye-box gaze signals are anchored to your 3-second calm resting baseline and normalized against 47-subject COLET v3 oculomotor priors.",
                    tone="warn",
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                """
                <div class="cab-protocol-grid">
                  <div class="cab-step"><b>1. Baseline Calibration (3s)</b>Sit naturally and gaze steadily at the center of your screen for 3 seconds.</div>
                  <div class="cab-step"><b>2. Stream During a Task</b>Work on something real. The first estimate appears after one full model window.</div>
                  <div class="cab-step"><b>3. What It Sees</b>Eye movements and blinks only. It cannot see pupil dilation.</div>
                  <div class="cab-step"><b>4. Demo, Not Measurement</b>Moving your eyes on purpose changes the label without changing your mental effort.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            cal_obj: Optional[CalibrationResult] = st.session_state.get("webcam_cal")
            if cal_obj is None or cal_obj.n_samples < 5:
                st.markdown(
                    render_notice_html(
                        "<b>Baseline Not Yet Calibrated:</b> Click <b>Calibrate Calm Baseline (3s)</b> first, or click <b>Start Live Webcam Streaming</b> to auto-calibrate during the initial 3 seconds.",
                        tone="info",
                    ),
                    unsafe_allow_html=True,
                )

            wc1, wc2, wc3, wc4 = st.columns([1.15, 1.2, 1.05, 1.05])
            cal_btn = wc1.button("Calibrate Calm Baseline (3s)", use_container_width=True)
            start_cam = wc2.button("Start Live Webcam Streaming", type="primary", use_container_width=True)
            dur_s = wc3.slider("Stream Duration (s)", 15, 120, 30, 5)
            gaze_gain = wc4.slider("Screen Gaze Gain", 1.5, 5.0, 3.0, 0.25)

            if cal_btn:
                import cv2

                cam = WebcamCapture(device_index=0, width=640, height=480, target_fps=30)
                det = EyeLandmarkDetector(ear_blink_threshold=0.21, adaptive_ear=True)
                if not cam.open():
                    st.markdown(
                        render_notice_html("<b>Camera Unavailable:</b> Unable to open webcam device 0. Verify OS camera permissions and close competing video apps.", tone="warn"),
                        unsafe_allow_html=True,
                    )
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
                        msg_slot.markdown(
                            render_notice_html(f"<b>Calibrating Calm Resting Baseline ({rel_t:.1f} / 3.0s):</b> Hold a steady gaze near the center of your display.", tone="info"),
                            unsafe_allow_html=True,
                        )
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_slot.image(rgb, channels="RGB", width=420)
                    cam.release()
                    if det.backend != "mediapipe_face_mesh":
                        cal.reset()  # without MediaPipe there is no iris or blink measurement to calibrate
                    det.close()
                    img_slot.empty()
                    cal_res = cal.finalize()
                    if cal_res.n_samples >= 8:
                        st.session_state["webcam_cal"] = cal_res
                        msg_slot.markdown(
                            render_notice_html(
                                f"<b>Calibration Complete ({cal_res.n_samples} open-eye frames):</b> Click <b>Start Live Webcam Streaming</b> to begin.",
                                tone="ok",
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        msg_slot.markdown(
                            render_notice_html("<b>Insufficient Landmark Confidence:</b> Face/iris landmarks were not stably detected. Face a front light source and retry.", tone="warn"),
                            unsafe_allow_html=True,
                        )

            if start_cam and predictor is not None:
                import cv2

                clear_session()

                cam = WebcamCapture(device_index=0, width=640, height=480, target_fps=30)
                det = EyeLandmarkDetector(ear_blink_threshold=0.21, adaptive_ear=True)
                active_cal: Optional[CalibrationResult] = st.session_state.get("webcam_cal")
                if active_cal is not None:
                    det.set_ear_baseline(active_cal.ear_baseline)

                if det.backend != "mediapipe_face_mesh":
                    show_notice(st, "<b>MediaPipe Unavailable:</b> Iris position and blinks cannot be measured. Install <code>mediapipe</code> from requirements.txt.")
                elif not cam.open():
                    st.markdown(
                        render_notice_html("<b>Camera Unavailable:</b> Unable to open webcam device 0. Verify OS camera permissions and close competing video apps.", tone="warn"),
                        unsafe_allow_html=True,
                    )
                else:
                    need_auto_cal = active_cal is None or active_cal.n_samples < 8
                    cal_dur = 3.0 if need_auto_cal else 0.0
                    total_dur = dur_s + cal_dur

                    status_slot = st.empty()
                    live_cols = st.columns([0.95, 1.55])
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
                            status_slot.markdown(
                                render_notice_html(
                                    f"<b>Phase 1/2 — Auto-Calibrating Resting Baseline ({rel_t:.1f}/{cal_dur:.0f}s):</b> Gaze steadily at the center of your display.",
                                    tone="info",
                                ),
                                unsafe_allow_html=True,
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
                            status_slot.markdown(
                                render_notice_html(
                                    f"<b>Live Webcam Inference ({stream_t:.1f}/{dur_s}s)</b> &middot; Backend: <code>{det.backend}</code> &middot; "
                                    f"EAR: <code>{rd.ear:.2f}</code> &middot; Blink: <code>{rd.is_blink}</code>",
                                    tone="ok",
                                ),
                                unsafe_allow_html=True,
                            )

                            # Re-estimate every ~0.6s once a full window of real frames exists
                            if stream_t < win_sec + 0.2:
                                show_notice(live_card_slot, f"<b>Collecting Eye Data:</b> {stream_t:.0f} / {win_sec:.0f} s", tone="info")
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
                                        show_notice(live_card_slot, "<b>No Estimate:</b> Face or eyes not visible for long enough. Check lighting and position.")
                                    else:
                                        cur = latest_sdf.iloc[-1]
                                        live_card_slot.markdown(
                                            render_acuity_horizon_html(
                                                latest_sdf, cur, is_proxy=True, frames_total=int(latest_stats.get("frames", len(samples)))
                                            ),
                                            unsafe_allow_html=True,
                                        )
                                except Exception as exc:
                                    show_notice(live_card_slot, f"<b>Inference Error:</b> {html.escape(str(exc))}")

                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img_slot.image(rgb, channels="RGB", width=420)

                    cam.release()
                    det.close()
                    img_slot.empty()
                    live_card_slot.empty()

                    if not cal_ok:
                        show_notice(status_slot, "<b>Calibration Failed:</b> Face or eyes were not clearly visible. Check lighting and retry.")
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
                        st.session_state["last_replay_sig"] = None
                        st.session_state["inspect_idx"] = max(0, len(sdf) - 1)
                        if sdf.empty:
                            show_notice(status_slot, f"<b>No Estimate:</b> Fewer than {win_sec:.0f} s of usable eye data were captured.")
                        else:
                            dist_c = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_dict()
                            status_slot.markdown(
                                render_notice_html(
                                    f"<b>Webcam Session Complete ({len(samples)} frames &rarr; {len(sdf)} windows):</b> "
                                    f"Low: <b>{dist_c['Low']}</b> &middot; Medium: <b>{dist_c['Medium']}</b> &middot; High: <b>{dist_c['High']}</b>",
                                    tone="ok",
                                ),
                                unsafe_allow_html=True,
                            )
                    else:
                        status_slot.markdown(
                            render_notice_html("<b>Capture Too Short:</b> Fewer than 20 valid frames were captured; increase Stream Duration and retry.", tone="warn"),
                            unsafe_allow_html=True,
                        )

        # Render Active Session Acuity Board & Timeline Inspector
        sdf = st.session_state["session_df"]
        smeta = st.session_state["session_meta"]
        if not sdf.empty:
            n_wins = len(sdf)
            default_idx = min(max(0, int(st.session_state.get("inspect_idx", 0))), n_wins - 1)
            cur_row = sdf.iloc[default_idx]

            # Render Signature Workload Acuity Horizon Board right in the primary viewport!
            acuity_slot = st.empty()

            board_view = st.radio(
                "Result to show", ["Whole recording", "One moment"], horizontal=True, key="board_view",
            )
            whole_view = board_view == "Whole recording"

            if n_wins > 1 and not whole_view:
                sc_col1, sc_col2 = st.columns([3.5, 1.0], vertical_alignment="bottom")
                with sc_col1:
                    sel_win_1based = st.slider(
                        "Timeline Window Cursor (drag across session to inspect Low, Medium, and High phases)",
                        min_value=1,
                        max_value=n_wins,
                        value=default_idx + 1,
                        step=1,
                    )
                sel_idx = sel_win_1based - 1
                st.session_state["inspect_idx"] = sel_idx
                cur_row = sdf.iloc[sel_idx]
                with sc_col2:
                    csv_bytes = sdf.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Export Session CSV",
                        data=csv_bytes,
                        file_name=f"session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            else:
                csv_bytes = sdf.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export Session CSV",
                    data=csv_bytes,
                    file_name=f"session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )

            if whole_view:
                cur_row = summarize_recording(sdf)

            acuity_slot.markdown(
                render_acuity_horizon_html(
                    sdf,
                    cur_row,
                    is_proxy=bool(smeta.get("is_proxy", False)),
                    frames_total=int(smeta.get("frames", 0)),
                    sensor=smeta.get("sensor"),
                ),
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                plot_clinical_timeline(sdf, highlight_ts=None if whole_view else float(cur_row["timestamp_s"]), height=365),
                use_container_width=True,
                key="tab1_clinical_timeline",
            )

            if "ground_truth" in sdf.columns:
                task_rows = sdf[sdf["ground_truth"].isin(CLASS_NAMES)]
                if not task_rows.empty:
                    acc_s = float((task_rows["smoothed_state"] == task_rows["ground_truth"]).mean())
                    st.markdown(
                        render_notice_html(
                            f"<b>Single-Session Alignment Check:</b> Smoothed task-window agreement = <b>{acc_s*100:.1f}%</b> across {len(task_rows)} windows "
                            f"(deployment checkpoint is trained across subjects; refer to the <b>47-Subject LOSO Benchmark</b> tab for strict held-out cross-validation metrics).",
                            tone="info",
                        ),
                        unsafe_allow_html=True,
                    )

        if mode.startswith("Prerecorded"):
            render_participant_table()

    # --- TAB 2: Oculomotor Signals ---
    with tabs[1]:
        sdf = st.session_state["session_df"]
        if sdf.empty:
            st.markdown(
                render_notice_html("<b>No Active Stream:</b> Run a COLET v3 replay or calibrated webcam capture on the first tab to populate physiological traces.", tone="info"),
                unsafe_allow_html=True,
            )
        else:
            is_px = bool(st.session_state["session_meta"].get("is_proxy"))
            if is_px:
                st.markdown(
                    render_notice_html("<b>Calibrated Webcam Proxy Signals:</b> Displaying baseline-referenced iris-ratio and projected eye-box coordinates, not physical infrared millimeters.", tone="warn"),
                    unsafe_allow_html=True,
                )
            st.plotly_chart(plot_clinical_oculomotor_grid(sdf, is_px), use_container_width=True)

            g1, g2 = st.columns(2)
            with g1:
                gfig = go.Figure(
                    go.Scatter(
                        x=sdf["gaze_x_mean"],
                        y=sdf["gaze_y_mean"],
                        mode="markers+lines",
                        marker=dict(
                            size=6.5,
                            color=sdf["confidence"],
                            colorscale=[[0.0, "#CBD5E1"], [0.5, "#0B7A58"], [1.0, "#162235"]],
                            showscale=True,
                            colorbar=dict(title="Conf"),
                        ),
                        line=dict(color="rgba(22, 34, 53, 0.25)", width=1.2),
                    )
                )
                gfig.update_layout(title="Gaze Centroid Scanpath (Normalized [0, 1])", xaxis_title="Horizontal Gaze X", yaxis_title="Vertical Gaze Y")
                apply_clinical_plotly_theme(gfig, height=330)
                st.plotly_chart(gfig, use_container_width=True)
            with g2:
                vfig = go.Figure(
                    go.Scatter(
                        x=sdf["timestamp_s"],
                        y=sdf["gaze_vel_mean_deg_s"],
                        fill="tozeroy",
                        fillcolor="rgba(22, 34, 53, 0.10)",
                        line=dict(color="#162235", width=2.3),
                    )
                )
                vfig.update_layout(title="Mean Angular Gaze Velocity (deg / s)", xaxis_title="Session Time (s)", yaxis_title="deg / s")
                apply_clinical_plotly_theme(vfig, height=330)
                st.plotly_chart(vfig, use_container_width=True)

            with st.expander("Oculomotor & Pupillometry Feature Dictionary (44 Zero-Leakage Features)"):
                st.dataframe(pd.DataFrame(FEATURE_DICTIONARY), use_container_width=True, hide_index=True)

    # --- TAB 3: Session Window Log ---
    with tabs[2]:
        sdf = st.session_state["session_df"]
        if sdf.empty:
            st.markdown(
                render_notice_html("<b>No Window History Yet:</b> Stream a participant session or live webcam capture on the first tab.", tone="info"),
                unsafe_allow_html=True,
            )
        else:
            st.plotly_chart(plot_clinical_timeline(sdf, height=390), use_container_width=True, key="tab3_full_timeline")
            dist = sdf["smoothed_state"].value_counts().reindex(CLASS_NAMES, fill_value=0)
            bcol1, bcol2 = st.columns([1.0, 2.2])
            with bcol1:
                pie = go.Figure(
                    go.Pie(
                        labels=dist.index,
                        values=dist.values,
                        hole=0.54,
                        marker=dict(colors=["#0B7A58", "#C25E00", "#BE1E26"], line=dict(color="#FFFFFF", width=2)),
                        textinfo="label+percent",
                    )
                )
                pie.update_layout(title="Smoothed Workload Share")
                apply_clinical_plotly_theme(pie, height=310)
                pie.update_layout(margin=dict(t=46, b=16, l=16, r=16), showlegend=False)
                st.plotly_chart(pie, use_container_width=True)
            with bcol2:
                cols_show = [
                    c for c in [
                        "timestamp_s", "task_block", "ground_truth", "raw_state",
                        "smoothed_state", "confidence", "pupil_dilation_z",
                        "saccade_freq_hz", "blink_rate_bpm", "model_ms", "total_ms",
                    ] if c in sdf.columns
                ]
                st.dataframe(sdf[cols_show].round(3), use_container_width=True, height=310, hide_index=True)

    # --- TAB 4: 47-Subject LOSO Benchmark ---
    with tabs[3]:
        st.markdown('<div class="cab-section-title">Zero-Leakage 47-Subject Leave-One-Subject-Out Cross-Validation (COLET v3)</div>', unsafe_allow_html=True)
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
            st.markdown(render_notice_html("Comparison table <code>results/tables/model_comparison.csv</code> not found.", tone="warn"), unsafe_allow_html=True)

        e1, e2, e3 = st.columns(3)
        imp_csv = tables_dir / "improvement_ensemble.csv"
        with e1:
            if imp_csv.exists():
                with st.expander("Ensemble Progression (Out-of-Fold)"):
                    idf = pd.read_csv(imp_csv)
                    for col in ["Accuracy", "Macro_F1", "F1_Low", "F1_Medium", "F1_High"]:
                        if col in idf.columns:
                            idf[col] = (idf[col] * 100).round(2)
                    if "AUC" in idf.columns:
                        idf["AUC"] = idf["AUC"].round(4)
                    st.dataframe(idf, use_container_width=True, hide_index=True)
        pc_csv = tables_dir / "per_class_metrics.csv"
        with e2:
            if pc_csv.exists():
                with st.expander("Per-Class Precision, Recall & F1"):
                    pdf = pd.read_csv(pc_csv)
                    for col in ["Precision", "Recall", "F1"]:
                        pdf[col] = (pdf[col] * 100).round(2)
                    st.dataframe(pdf, use_container_width=True, hide_index=True)
        st_json = tables_dir / "paired_statistical_tests.json"
        with e3:
            if st_json.exists():
                with st.expander("Paired t-test & Wilcoxon Results"):
                    st.json(json.load(open(st_json, "r", encoding="utf-8")))

        lat_csv = tables_dir / "latency_benchmark.csv"
        if lat_csv.exists():
            st.markdown('<div class="cab-section-title">Single-Thread CPU Inference Latency Benchmark (&lt; 50 ms Target)</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.read_csv(lat_csv)[["label", "mean_ms", "median_ms", "p95_ms", "p99_ms", "meets_50ms"]].round(3),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown('<div class="cab-section-title">Experimental &amp; Architectural Plates</div>', unsafe_allow_html=True)
        fig_pairs = [
            ("fig3_confusion_matrix.png", "Figure 3: Out-of-Fold Confusion Matrix (47-Subject LOSO-CV)"),
            ("fig4_model_comparison.png", "Figure 4: Model & Temporal Window Ablation (1s vs 3s vs 10s)"),
            ("per_subject_macro_f1.png", "Per-Subject Held-Out Macro-F1 Across All 47 Participants"),
            ("latency_breakdown.png", "Single-Thread CPU Latency Breakdown"),
            ("curves_EXP-PTST-10S.png", "PatchTST 10s Convergence Curves (LOSO Mean ± SD)"),
            ("eda_colet_distributions.png", "COLET v3 Physiological Signal Distributions by Workload Class"),
            ("fig1_feature_pipeline.png", "Figure 1: Zero-Leakage Eye-Tracking Feature Extraction Pipeline"),
            ("fig2_patchtst_architecture.png", "Figure 2: Multivariate PatchTST Architecture"),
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
