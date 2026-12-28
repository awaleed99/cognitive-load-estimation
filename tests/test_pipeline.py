"""Comprehensive test suite (14 required checks) for Project Pack 8.

Uses explicitly labeled SYNTHETIC smoke data where needed so tests run fast
and deterministically without requiring a physical webcam.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import itertools
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_adapter import (
    build_windowed_dataset_from_recordings,
    create_synthetic_smoke_recordings,
)
from src.data.preprocessing import (
    PreprocessConfig,
    SequenceScaler,
    detect_blinks_and_invalid,
    preprocess_eye_stream,
    validate_eye_dataframe,
)
from src.evaluation.latency import benchmark_callable
from src.evaluation.loso_cv import run_loso_gbdt, select_inner_val_subjects
from src.evaluation.metrics import compute_classification_metrics, paired_f1_test
from src.features.extraction import (
    FEATURE_DICTIONARY,
    SEQUENCE_CHANNELS,
    build_sequence_tensor,
    extract_window_features,
)
from src.inference.optimization import quantize_patchtst_dynamic_int8
from src.inference.predictor import CognitiveLoadPredictor
from src.inference.realtime import RealTimeCognitiveLoadEngine, StreamingSample
from src.models.patchtst import PatchTSTClassifier, PatchTSTConfig
from src.models.trainer import TrainConfig, load_checkpoint, save_checkpoint, train_patchtst


# 1. Dataset loading & synthetic smoke dataset structure
def test_dataset_loading_and_windowing():
    recs = create_synthetic_smoke_recordings(n_subjects=3, block_dur_sec=8.0, fs_hz=50.0, seed=7)
    ds = build_windowed_dataset_from_recordings(
        recs, window_sec=3.0, stride_sec=1.0, preprocess_cfg=PreprocessConfig(target_fs_hz=50.0), is_synthetic=True
    )
    assert ds.is_synthetic is True
    assert ds.X_seq.ndim == 3 and ds.X_seq.shape[1] == 150 and ds.X_seq.shape[2] == len(SEQUENCE_CHANNELS)
    assert ds.X_tab.shape[1] == len(FEATURE_DICTIONARY)
    assert set(np.unique(ds.y)) == {0, 1, 2}
    assert len(np.unique(ds.subjects)) == 3


# 2. Data validation catches missing columns
def test_data_validation():
    bad_df = pd.DataFrame({"time": [0.0, 0.1], "pupil_size": [4.0, 4.1]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_eye_dataframe(bad_df)


# 3. Missing-value handling
def test_missing_value_handling():
    t = np.arange(0, 4.0, 0.02)
    p = np.full_like(t, 15.0)
    p[10:20] = np.nan
    df = pd.DataFrame({
        "time": t,
        "x_coordinate": np.full_like(t, 0.5),
        "y_coordinate": np.full_like(t, 0.5),
        "pupil_size": p,
        "confidence": np.full_like(t, 0.95),
    })
    clean, rep = preprocess_eye_stream(df, PreprocessConfig(target_fs_hz=50.0))
    assert np.all(np.isfinite(clean["pupil_size"].to_numpy()))
    assert rep.invalid_fraction > 0


# 4. Blink detection and handling
def test_blink_detection():
    t = np.arange(0, 2.0, 0.02)
    p = np.full_like(t, 16.0)
    c = np.full_like(t, 0.95)
    p[20:28] = 0.0
    c[20:28] = 0.1
    blink, art = detect_blinks_and_invalid(p, c, t, min_confidence=0.6)
    assert blink[20:28].all()
    assert not blink[:15].any()


# 5. Feature extraction completeness & finiteness
def test_feature_extraction():
    fs = 50.0
    n = 150
    t = np.arange(n) / fs
    p = 18.0 + 0.5 * np.sin(2 * np.pi * 0.5 * t)
    gx = 0.5 + 0.1 * np.sin(2 * np.pi * 1.2 * t)
    gy = 0.5 + 0.05 * np.cos(2 * np.pi * 0.8 * t)
    bm = np.zeros(n, dtype=np.float32)
    bm[40:46] = 1.0
    cf = np.full(n, 0.95, dtype=np.float32)
    feats = extract_window_features(p, gx, gy, bm, cf, fs_hz=fs, baseline_pupil_mean=17.5, baseline_pupil_std=0.5)
    assert len(feats) == len(FEATURE_DICTIONARY)
    assert all(np.isfinite(v) for v in feats.values())
    seq = build_sequence_tensor(p, gx, gy, bm, cf, fs_hz=fs, baseline_pupil_mean=17.5, baseline_pupil_std=0.5)
    assert seq.shape == (n, len(SEQUENCE_CHANNELS))
    assert np.all(np.isfinite(seq))


# 6. Fold-strict normalization
def test_normalization_no_leakage():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(5.0, 2.0, size=(20, 50, 9)).astype(np.float32)
    Xte = rng.normal(50.0, 10.0, size=(5, 50, 9)).astype(np.float32)
    scaler = SequenceScaler("standard").fit(Xtr)
    tr_norm = scaler.transform(Xtr)
    assert np.allclose(tr_norm.mean(axis=(0, 1)), 0.0, atol=1e-4)
    # Center must reflect training mean (~5), never test mean (~50)
    assert np.all(np.abs(scaler.center_ - 5.0) < 1.0)
    _ = scaler.transform(Xte)


# 7. Sliding window configurations (1 s vs 3 s)
def test_sliding_window_1s_and_3s():
    recs = create_synthetic_smoke_recordings(n_subjects=2, block_dur_sec=8.0, fs_hz=50.0, seed=1)
    ds1 = build_windowed_dataset_from_recordings(recs, window_sec=1.0, stride_sec=1.0, is_synthetic=True)
    ds3 = build_windowed_dataset_from_recordings(recs, window_sec=3.0, stride_sec=1.0, is_synthetic=True)
    assert ds1.X_seq.shape[1] == 50
    assert ds3.X_seq.shape[1] == 150
    assert ds1.X_seq.shape[0] > ds3.X_seq.shape[0]


# 8 & 9. PatchTST dimensions, forward pass, and quantization
def test_patchtst_dimensions_forward_and_quantization():
    cfg = PatchTSTConfig(seq_len=150, n_channels=9, num_classes=3, patch_len=16, stride=8, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    model = PatchTSTClassifier(cfg)
    x = torch.randn(4, 150, 9)
    logits = model(x)
    assert logits.shape == (4, 3)
    assert torch.isfinite(logits).all()
    q_model = quantize_patchtst_dynamic_int8(model)
    q_logits = q_model(x[:1])
    assert q_logits.shape == (1, 3)


# 10. Checkpoint save & load round-trip
def test_checkpoint_roundtrip():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(24, 50, 9)).astype(np.float32)
    y = np.tile([0, 1, 2], 8)
    mcfg = PatchTSTConfig(seq_len=50, n_channels=9, patch_len=10, stride=5, d_model=16, n_heads=4, n_layers=1, d_ff=32)
    tcfg = TrainConfig(epochs=2, batch_size=8, early_stopping_patience=2, device="cpu")
    model, scaler, _, _ = train_patchtst(X[:18], y[:18], X[18:], y[18:], mcfg, tcfg)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.pt"
        save_checkpoint(model, scaler, mcfg, tcfg, p, {"is_synthetic": True})
        m2, s2, c2, meta = load_checkpoint(p)
        assert meta["is_synthetic"] is True
        assert c2.seq_len == 50
        p1 = model(torch.from_numpy(scaler.transform(X[:2])))
        p2 = m2(torch.from_numpy(s2.transform(X[:2])))
        assert torch.allclose(p1, p2, atol=1e-5)


# 11. Subject-independent splits (zero overlap)
def test_subject_independent_splits():
    subs = [f"sub-{i:03d}" for i in range(1, 19)]
    for fold_idx, test_sub in enumerate(subs):
        remaining = [s for s in subs if s != test_sub]
        val_subs = select_inner_val_subjects(remaining, fold_idx, val_count=2)
        assert test_sub not in val_subs
        assert test_sub not in remaining
        assert len(set(val_subs) & {test_sub}) == 0


# 12. Metrics and paired statistical tests
def test_metrics_and_paired_ttest():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 2])
    m = compute_classification_metrics(y_true, y_pred)
    assert np.isclose(m["accuracy"], 5 / 6)
    assert 0.0 <= m["macro_f1"] <= 1.0
    st = paired_f1_test([0.72, 0.78, 0.80, 0.75], [0.60, 0.65, 0.68, 0.62], "PatchTST", "GBDT")
    assert st["p_value_ttest"] < 0.05 and st["significant_ttest"] is True


# 13. Real-time streaming engine & CPU latency smoke check
def test_realtime_engine_and_latency():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(18, 50, 9)).astype(np.float32)
    y = np.tile([0, 1, 2], 6)
    mcfg = PatchTSTConfig(seq_len=50, n_channels=9, patch_len=10, stride=5, d_model=16, n_heads=4, n_layers=1, d_ff=32)
    tcfg = TrainConfig(epochs=1, batch_size=6, device="cpu")
    model, scaler, _, _ = train_patchtst(X[:12], y[:12], X[12:], y[12:], mcfg, tcfg)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "rt.pt"
        save_checkpoint(model, scaler, mcfg, tcfg, p)
        pred = CognitiveLoadPredictor(p, model_type="patchtst_fp32")
        engine = RealTimeCognitiveLoadEngine(pred, window_sec=1.0, fs_hz=50.0, baseline_pupil_mean=18.0, baseline_pupil_std=1.0)
        out = None
        for k in range(55):
            out = engine.push_sample(StreamingSample(k * 0.02, 18.2, 0.5, 0.5, 0.95, False), run_predict=(k >= 49))
        assert out is not None and out.smoothed_state in {"Low", "Medium", "High"}
        bench = benchmark_callable(lambda: pred.predict_sequence(X[0]), warmup_runs=5, timed_runs=30)
        assert bench["mean_ms"] < 50.0


# 14. GBDT LOSO smoke check & dashboard module syntax check
def test_gbdt_loso_and_dashboard_import():
    recs = create_synthetic_smoke_recordings(n_subjects=3, block_dur_sec=7.0, fs_hz=50.0, seed=9)
    ds = build_windowed_dataset_from_recordings(recs, window_sec=3.0, stride_sec=1.0, is_synthetic=True)
    res = run_loso_gbdt(ds.X_tab, ds.y, ds.subjects)
    assert res["pooled_metrics"]["n_samples"] == len(ds.y)
    app_path = ROOT / "app.py"
    if app_path.exists():
        import ast

        ast.parse(app_path.read_text(encoding="utf-8"))


# 15. Hybrid Ensemble (3-Seed PatchTST + GBDT) manifest & fast GBDT numerical equivalence test
def test_hybrid_ensemble_predictor():
    import json
    from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig

    rng = np.random.default_rng(7)
    X_seq = rng.normal(size=(24, 50, 9)).astype(np.float32)
    X_tab = rng.normal(size=(24, 44)).astype(np.float32)
    y = np.tile([0, 1, 2], 8)
    mcfg = PatchTSTConfig(seq_len=50, n_channels=9, patch_len=10, stride=5, d_model=16, n_heads=4, n_layers=1, d_ff=32, channel_independent=False, use_revin=False, pooling="stats")
    tcfg = TrainConfig(epochs=1, batch_size=8, device="cpu")
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        pt_names = []
        for s in (1, 2, 3):
            m, sc, _, _ = train_patchtst(X_seq[:18], y[:18], X_seq[18:], y[18:], mcfg, TrainConfig(epochs=1, batch_size=8, seed=s, device="cpu"))
            fn = f"pt_s{s}.pt"
            save_checkpoint(m, sc, mcfg, tcfg, tdir / fn)
            pt_names.append(fn)
        gb = GBDTBaseline(GBDTConfig(max_iter=20, min_samples_leaf=3, random_state=42)).fit(X_tab, y)
        gb.save(tdir / "gb.joblib")
        manifest_p = tdir / "test.ensemble.json"
        manifest_p.write_text(
            json.dumps({"window_sec": 1.0, "patchtst_checkpoints": pt_names, "gbdt_checkpoint": "gb.joblib", "patchtst_weight": 0.5, "gbdt_weight": 0.5}),
            encoding="utf-8",
        )
        se3 = CognitiveLoadPredictor(manifest_p, model_type="patchtst_se3")
        r_se3 = se3.predict_sequence(X_seq[0])
        assert np.isclose(sum(r_se3.probabilities.values()), 1.0)

        hyb = CognitiveLoadPredictor(manifest_p, model_type="hybrid_ensemble")
        r_hyb = hyb.predict_hybrid(X_seq[0], X_tab[0])
        assert r_hyb.label_name in {"Low", "Medium", "High"}
        assert np.isclose(sum(r_hyb.probabilities.values()), 1.0)
        assert r_hyb.model_latency_ms < 50.0


# 16. Per-task COLET replay & calibrated webcam stream produce Low, Medium, and High genuinely
def test_colet_per_task_and_calibrated_webcam_all_three_classes():
    from src.data.colet_adapter import load_colet_recordings
    from src.inference.colet_stream import run_colet_stream_inference, samples_to_webcam_dataframe
    from src.sensors.calibration import SessionCalibrator

    ens_manifest = ROOT / "models" / "checkpoints" / "hybrid_ensemble_colet_v2_10s_z.ensemble.json"
    colet_dir = ROOT / "data" / "processed" / "colet"
    if not ens_manifest.exists() or not colet_dir.exists():
        pytest.skip("Trained COLET checkpoints or processed data not present.")

    pred = CognitiveLoadPredictor(ens_manifest, model_type="hybrid_ensemble")
    recs, _ = load_colet_recordings(colet_dir, label_mode="task_3class", subject_filter="colet-01")
    rec = recs[0]

    sdf_all, _ = run_colet_stream_inference(rec.eye_df, rec.blocks, pred, 10.0, target_block_name="all")
    assert set(sdf_all["smoothed_state"].unique()) == {"Low", "Medium", "High"}

    sdf_t1, _ = run_colet_stream_inference(rec.eye_df, rec.blocks, pred, 10.0, target_block_name="task-1")
    sdf_t2, _ = run_colet_stream_inference(rec.eye_df, rec.blocks, pred, 10.0, target_block_name="task-2")
    sdf_t3, _ = run_colet_stream_inference(rec.eye_df, rec.blocks, pred, 10.0, target_block_name="task-3")
    assert sdf_t1.iloc[-1]["smoothed_state"] == "Low"
    assert sdf_t2.iloc[-1]["smoothed_state"] == "Medium"
    assert sdf_t3.iloc[-1]["smoothed_state"] == "High"

    # Scripted synthetic eye movements only: shows the webcam path can emit all 3 labels, NOT that it is accurate
    # (accuracy per input path is measured by scripts/validate_input_paths.py)
    rng = np.random.default_rng(123)
    cal = SessionCalibrator(min_samples=20)
    for _ in range(60):
        cal.add_sample(0.39 + rng.normal(0, 0.002), 0.51 + rng.normal(0, 0.001), 0.49 + rng.normal(0, 0.001), False, 0.9, ear=0.24)
    cal_res = cal.finalize()

    ts = np.arange(0, 14.0, 1.0 / 30.0)
    calm_samples = [
        StreamingSample(float(t), 0.0 if (120 <= i <= 124) else float(0.39 + rng.normal(0, 0.002)),
                        float(0.51 + rng.normal(0, 0.0012)), float(0.49 + rng.normal(0, 0.0012)),
                        0.1 if (120 <= i <= 124) else 0.9, (120 <= i <= 124), is_proxy=True)
        for i, t in enumerate(ts)
    ]
    read_samples = [
        StreamingSample(float(t), 0.0 if (180 <= i <= 183) else float(0.397 + rng.normal(0, 0.002)),
                        float(0.51 + 0.18 * (((int(t / 0.30) % 6) / 5.0) - 0.5) + rng.normal(0, 0.0015)),
                        float(0.49 + 0.09 * ((((int(t / 0.30) // 6) % 4) / 3.0) - 0.5) + rng.normal(0, 0.0015)),
                        0.1 if (180 <= i <= 183) else 0.9, (180 <= i <= 183), is_proxy=True)
        for i, t in enumerate(ts)
    ]
    high_samples = [
        StreamingSample(float(t), 0.0 if (((i % 62) < 6) and i > 20) else float(0.412 + rng.normal(0, 0.004)),
                        float(0.51 + 0.11 * np.sin(int(t / 0.18) * 2.3) + rng.normal(0, 0.003)),
                        float(0.49 + 0.09 * np.cos(int(t / 0.18) * 1.9) + rng.normal(0, 0.003)),
                        0.1 if (((i % 62) < 6) and i > 20) else 0.9, (((i % 62) < 6) and i > 20), is_proxy=True)
        for i, t in enumerate(ts)
    ]

    for samps, expected in [(calm_samples, "Low"), (read_samples, "Medium"), (high_samples, "High")]:
        df_c = samples_to_webcam_dataframe(samps)
        sdf_c, _ = run_colet_stream_inference(df_c, [], pred, 10.0, stride_sec=0.5, is_proxy=True, calibration=cal_res, gaze_gain=3.0)
        assert sdf_c.iloc[-1]["smoothed_state"] == expected


def _deployed_hybrid():
    manifest = ROOT / "models" / "checkpoints" / "hybrid_ensemble_colet_v2_10s_z.ensemble.json"
    return CognitiveLoadPredictor(manifest, model_type="hybrid_ensemble")


# 17. Missing face / closed eyes must give "no estimate", never a workload label
def test_no_face_gives_no_estimate():
    from src.inference.colet_stream import run_colet_stream_inference, samples_to_webcam_dataframe
    from src.sensors.calibration import CalibrationResult

    cal = CalibrationResult(0.39, 0.003, (0.4, 0.6), (0.4, 0.6), 60, True)
    rng = np.random.default_rng(0)
    ts = np.arange(0, 26.0, 1.0 / 30.0)

    def stream(lost_after):
        return samples_to_webcam_dataframe([
            StreamingSample(float(t), 0.0, 0.5, 0.5, 0.0, True, True) if t >= lost_after
            else StreamingSample(float(t), 0.39 + rng.normal(0, 0.002), 0.5 + rng.normal(0, 0.001), 0.5, 0.9, False, True)
            for t in ts
        ])

    pred = _deployed_hybrid()
    sdf, stats = run_colet_stream_inference(stream(0.0), [], pred, 10.0, is_proxy=True, calibration=cal)
    assert sdf.empty and stats["rejected_windows"] > 0 and not stats["last_window_valid"]
    sdf, stats = run_colet_stream_inference(stream(13.0), [], pred, 10.0, is_proxy=True, calibration=cal)
    assert not sdf.empty and not stats["last_window_valid"]


# 18. Webcam conversion must not invent samples, and too-short recordings give no estimate
def test_short_recording_gives_no_estimate_and_no_padding():
    from src.inference.colet_stream import run_colet_stream_inference, samples_to_webcam_dataframe

    samples = [StreamingSample(k / 30.0, 0.39, 0.5, 0.5, 0.9, False, True) for k in range(120)]
    df = samples_to_webcam_dataframe(samples)
    assert len(df) == len(samples) and df["time"].min() >= 0.0
    sdf, stats = run_colet_stream_inference(df, [], _deployed_hybrid(), 10.0, is_proxy=True)
    assert sdf.empty and stats["valid_windows"] == 0
    # Pupil in pixels instead of millimetres must be refused, not classified
    with pytest.raises(ValueError, match="millimetres"):
        run_colet_stream_inference(df.assign(pupil_size=52.0), [], _deployed_hybrid(), 10.0)


# 19. Every model offered in the dashboard must run on the features the dashboard computes
def test_every_dashboard_model_runs():
    import app
    from src.inference.colet_stream import run_colet_stream_inference

    rng = np.random.default_rng(0)
    t = np.arange(0, 15.0, 1.0 / 60.0)
    df = pd.DataFrame({
        "time": t, "pupil_size": 3.5 + rng.normal(0, 0.03, t.size), "x_coordinate": 0.5 + rng.normal(0, 0.002, t.size),
        "y_coordinate": 0.5 + rng.normal(0, 0.002, t.size), "confidence": 0.95,
    })
    models = app.discover_models()
    assert models
    for name, m in models.items():
        sdf, _ = run_colet_stream_inference(df, [], CognitiveLoadPredictor(m["path"], model_type=m["type"]), m["window_sec"])
        assert set(sdf["smoothed_state"]) <= {"Low", "Medium", "High"} and len(sdf) > 0, name


# 20. Switching the input source must not leave another input's result on screen
def test_switching_input_clears_previous_result():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.session_state["session_df"] = pd.DataFrame({"smoothed_state": ["Low"]})
    webcam = next(o for o in at.radio[0].options if "Webcam" in o)
    at.radio[0].set_value(webcam).run()
    assert not at.exception
    assert at.session_state["session_df"].empty


# 21. The large state card must say which single moment it shows
def test_state_card_names_the_moment_shown():
    from src.ui.clinical_board import render_acuity_horizon_html

    row = {"smoothed_state": "High", "raw_state": "High", "confidence": 0.8, "prob_low": 0.1, "prob_medium": 0.1,
           "prob_high": 0.8, "model_ms": 1.0, "total_ms": 2.0}
    replay = pd.DataFrame([{**row, "timestamp_s": float(i), "task_block": f"task-{i + 1}"} for i in range(4)])
    live = pd.DataFrame([{**row, "timestamp_s": float(i), "task_block": "live"} for i in range(4)])
    assert "Showing: Task 3, moment 3 of 4" in render_acuity_horizon_html(replay, replay.iloc[2], False, 10)
    assert "Showing: moment 4 of 4" in render_acuity_horizon_html(live, live.iloc[3], True, 10)


# 22. The whole-recording result averages the model output, with every task weighted equally
def test_whole_recording_result():
    from src.ui.clinical_board import render_acuity_horizon_html, summarize_recording

    def rows(task, n, probs):
        return [{"task_block": task, "timestamp_s": float(i), "smoothed_state": "Low", "raw_prob_low": probs[0], "raw_prob_medium": probs[1],
                 "raw_prob_high": probs[2], "model_ms": 1.0, "total_ms": 2.0} for i in range(n)]

    sdf = pd.DataFrame(rows("task-1", 2, (0.9, 0.1, 0.0)) + rows("task-3", 20, (0.2, 0.1, 0.7)))
    res = summarize_recording(sdf)
    assert res["smoothed_state"] == "Low" and np.isclose(res["prob_low"], 0.55)  # length of a task must not matter
    assert "Showing: whole recording, all 2 tasks" in render_acuity_horizon_html(sdf, res, False, 10)
    one = sdf[sdf["task_block"] == "task-3"].reset_index(drop=True)
    assert summarize_recording(one)["smoothed_state"] == "High"
    assert "Showing: Task 3, whole recording" in render_acuity_horizon_html(one, summarize_recording(one), False, 10)


# 23. Pupil size, eye movement and blinks survive the round trip through eye images
def test_eye_video_measurement():
    from src.data.eye_video import measure_frames, render_eye_frame

    t = np.arange(0, 6, 1 / 50)
    pupil, gaze, closed = 4 + 0.5 * np.sin(t), 0.5 + 0.1 * np.sin(2 * t), (t > 2) & (t < 2.2)
    df, info = measure_frames((ti, render_eye_frame(p, g, 0.5, c)) for ti, p, g, c in zip(t, pupil, gaze, closed))
    seen = df["pupil_size"].to_numpy() > 0
    assert np.array_equal(seen, ~closed)
    assert np.abs(df["pupil_size"].to_numpy() - pupil)[seen].max() < 0.2
    assert np.corrcoef(df["x_coordinate"][seen], gaze[seen])[0, 1] > 0.99


# 24. Videos without a measurable pupil are refused, never labelled
def test_unusable_eye_videos_are_refused():
    from src.data.eye_video import measure_frames, read_eye_video, render_eye_frame

    rng = np.random.default_rng(0)
    dark_eye = render_eye_frame(4.0, 0.5, 0.5, False)
    dark_eye[dark_eye == 115] = 30  # iris almost as dark as the pupil
    for frame in (rng.integers(0, 255, (300, 400), np.uint8), render_eye_frame(4.0, 0.5, 0.5, True), dark_eye):
        with pytest.raises(ValueError):
            measure_frames((i / 50, frame) for i in range(100))
    with pytest.raises(ValueError):
        read_eye_video(ROOT / "README.md")


# 25. The bundled sample videos give their own level through the full video path
def test_sample_eye_videos():
    from src.data.eye_video import read_eye_video, split_rest
    from src.inference.colet_stream import run_colet_stream_inference
    from src.inference.predictor import CognitiveLoadPredictor
    from src.ui.clinical_board import summarize_recording

    model = CognitiveLoadPredictor(ROOT / "models/checkpoints/hybrid_ensemble_colet_v2_10s_z.ensemble.json", model_type="hybrid_ensemble")
    for folder, level in itertools.product(("eye_videos", "upload_videos"), ("Low", "Medium", "High")):
        cal, clip = split_rest(read_eye_video(ROOT / "samples" / folder / f"{level.lower()}.mp4")[0])
        sdf, _ = run_colet_stream_inference(clip, [], model, 10.0, normalization_mode="reference_calibrated", calibration=cal)
        assert summarize_recording(sdf)["smoothed_state"] == level


# 26. Each bundled CSV holds measurements only, and uploading it gives its level (same call as the upload page)
def test_sample_csvs():
    from src.inference.colet_stream import run_colet_stream_inference
    from src.inference.predictor import CognitiveLoadPredictor
    from src.ui.clinical_board import summarize_recording

    model = CognitiveLoadPredictor(ROOT / "models/checkpoints/hybrid_ensemble_colet_v2_10s_z.ensemble.json", model_type="hybrid_ensemble")
    for level in ("Low", "Medium", "High"):
        df = pd.read_csv(ROOT / "samples" / "eye_tracking_csv" / f"{level.lower()}.csv")
        assert list(df.columns) == ["time", "pupil_size", "x_coordinate", "y_coordinate", "confidence"]
        sdf, _ = run_colet_stream_inference(df, [], model, 10.0, stride_sec=1.0, is_proxy=False)
        assert summarize_recording(sdf)["smoothed_state"] == level


# 27. The two-level webcam answers High / Not high everywhere on the board
def test_two_level_webcam_output():
    from src.inference.colet_stream import NOT_HIGH, to_two_levels
    from src.ui.clinical_board import plot_clinical_timeline, render_acuity_horizon_html, summarize_recording

    def session(p_high):
        p = np.array(p_high)
        return pd.DataFrame({
            "task_block": "live", "timestamp_s": np.arange(len(p)) * 0.5, "ground_truth": "Unlabeled",
            "smoothed_state": "Medium", "raw_state": "Medium", "confidence": 0.5, "model_ms": 1.0, "total_ms": 2.0,
            **{f"{pre}prob_{c}": v for pre in ("", "raw_") for c, v in (("low", (1 - p) / 2), ("medium", (1 - p) / 2), ("high", p))},
        })

    # 0.45 is the most likely single class, but Low and Medium together are more likely: Not high
    calm, hard = to_two_levels(session([0.45] * 5)), to_two_levels(session([0.8] * 5))
    assert set(calm["smoothed_state"]) == {NOT_HIGH} and np.allclose(calm["confidence"], 0.55)
    assert set(hard["smoothed_state"]) == {"High"} and np.allclose(hard["confidence"], 0.8)
    # one stray window does not flip the state, two in a row do
    assert list(to_two_levels(session([0.2, 0.9, 0.2, 0.9, 0.9]), hysteresis=2)["smoothed_state"]) == [NOT_HIGH] * 4 + ["High"]
    assert to_two_levels(pd.DataFrame()).empty
    for sdf, word in ((calm, "NOT HIGH"), (hard, "HIGH")):
        res = summarize_recording(sdf)
        html = render_acuity_horizon_html(sdf, res, True, 10)
        assert f'acuity-word">{word}</div>' in html and "/2</span>" in html
        assert "MEDIUM" not in html and "Medium 2" not in html and "WEBCAM PROXY" in html
        assert [t.name for t in plot_clinical_timeline(sdf).data[:2]] == [NOT_HIGH, "High"]
        assert "prob_low" not in sdf.columns  # an unknown split must not reach the exported CSV


# 28. The two-level webcam model runs in the live engine and does not look at the pupil
def test_two_level_webcam_model():
    from src.data.webcam_sim import SIM_CALIBRATION
    from src.inference.colet_stream import WebcamHighPredictor, run_colet_stream_inference, to_two_levels

    model = WebcamHighPredictor(ROOT / "models" / "checkpoints" / "webcam_two_level.joblib")
    rng, t = np.random.default_rng(0), np.arange(0, 20, 1 / 30)

    def run(pupil):
        cam = pd.DataFrame({"time": t, "pupil_size": pupil, "x_coordinate": x, "y_coordinate": 0.5, "confidence": 0.9})
        sdf, _ = run_colet_stream_inference(cam, [], model, 10.0, is_proxy=True, normalization_mode="reference_calibrated", calibration=SIM_CALIBRATION)
        return to_two_levels(sdf)

    x = 0.5 + rng.normal(0, 0.02, t.size)
    a, b = run(0.39 + rng.normal(0, 0.001, t.size)), run(0.39 + 0.03 * np.sin(t))
    assert len(a) >= 10 and set(a["smoothed_state"]) <= {"High", "Not high"}
    assert np.allclose(a["raw_prob_high"], b["raw_prob_high"])
