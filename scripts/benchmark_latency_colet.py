"""CPU single-window latency benchmark specifically aligned to COLET v2 9-ch / 44-feat checkpoints."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import mediapipe as _mp  # noqa: F401 — preload before other native extensions on Windows
except Exception:
    pass

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.latency import benchmark_callable, get_hardware_info
from src.features.extraction import extract_window_features
from src.features.fixation_saccade import compute_gaze_velocity_deg_s
from src.inference.optimization import export_quantized_checkpoint, optimize_cpu_runtime
from src.inference.predictor import CognitiveLoadPredictor
from src.models.trainer import load_checkpoint
from src.utils.visualization import plot_latency_breakdown


def main() -> None:
    optimize_cpu_runtime(num_threads=1)
    hw = get_hardware_info()
    print("Hardware:", json.dumps(hw, indent=2), flush=True)

    ckpt_pt = ROOT / "models" / "checkpoints" / "patchtst_colet_v2_10s_z.pt"
    ckpt_gbdt = ROOT / "models" / "checkpoints" / "gbdt_colet_v2_10s_z.joblib"
    ckpt_ens = ROOT / "models" / "checkpoints" / "hybrid_ensemble_colet_v2_10s_z.ensemble.json"

    fp32_pred = CognitiveLoadPredictor(ckpt_pt, model_type="patchtst_fp32")
    int8_pred = CognitiveLoadPredictor(ckpt_pt, model_type="patchtst_int8")
    gbdt_pred = CognitiveLoadPredictor(ckpt_gbdt, model_type="gbdt")
    se3_pred = CognitiveLoadPredictor(ckpt_ens, model_type="patchtst_se3") if ckpt_ens.exists() else None
    ens_pred = CognitiveLoadPredictor(ckpt_ens, model_type="hybrid_ensemble") if ckpt_ens.exists() else None

    raw_model, _, mcfg, _ = load_checkpoint(ckpt_pt, map_location="cpu")
    q_path = ckpt_pt.with_name(ckpt_pt.stem + "_int8.pt")
    q_stats = export_quantized_checkpoint(raw_model, q_path)
    q_stats["n_parameters"] = int(raw_model.count_parameters())
    print(f"Params={q_stats['n_parameters']:,} | FP32={q_stats['fp32_size_kb']:.1f} KB -> INT8={q_stats['int8_size_kb']:.1f} KB ({q_stats['compression_ratio']:.2f}x)", flush=True)

    rng = np.random.default_rng(42)
    L, C = mcfg.seq_len, mcfg.n_channels
    dummy_seq = rng.standard_normal((L, C)).astype(np.float32)
    dummy_tab = rng.standard_normal((44,)).astype(np.float32)

    # Simulate realistic 10 s @ 50 Hz = 500-sample preprocessing buffer -> pooled L=100 x 9
    buf_p = rng.uniform(3.0, 4.5, size=500).astype(np.float64)
    buf_gx = rng.uniform(0.2, 0.8, size=500).astype(np.float64)
    buf_gy = rng.uniform(0.2, 0.8, size=500).astype(np.float64)
    buf_bm = np.zeros(500, dtype=np.float64)
    buf_cf = np.full(500, 0.95, dtype=np.float64)

    def _pre_seq_only() -> np.ndarray:
        pv = np.zeros_like(buf_p); pv[1:] = np.diff(buf_p) * 50.0
        gv = compute_gaze_velocity_deg_s(buf_gx, buf_gy, 50.0, 50.0, 30.0)
        ga = np.zeros_like(gv); ga[1:] = np.abs(np.diff(gv)) * 50.0
        seq = np.stack([buf_p, pv, np.log1p(gv), np.log1p(ga), gv * 0.1, (gv < 30).astype(float), (gv >= 30).astype(float), buf_bm, buf_bm], axis=-1)
        return seq.reshape(100, 5, 9).mean(axis=1).astype(np.float32)

    def _pre_tab_and_seq() -> tuple:
        f = extract_window_features(buf_p, buf_gx, buf_gy, buf_bm, buf_cf, fs_hz=50.0)
        return f, _pre_seq_only()

    rows = [
        benchmark_callable(lambda: fp32_pred.predict_sequence(dummy_seq), 50, 500, "PatchTST FP32 (model only)"),
        benchmark_callable(lambda: int8_pred.predict_sequence(dummy_seq), 50, 500, "PatchTST INT8 (model only)"),
        benchmark_callable(lambda: gbdt_pred.predict_tabular(dummy_tab), 50, 500, "GBDT Baseline (model only)"),
    ]
    if se3_pred is not None:
        rows.append(benchmark_callable(lambda: se3_pred.predict_sequence(dummy_seq), 50, 500, "PatchTST 3-Seed FP32 (model only)"))
    if ens_pred is not None:
        rows.append(benchmark_callable(lambda: ens_pred.predict_hybrid(dummy_seq, dummy_tab), 25, 250, "Hybrid Ensemble PTSTx3+GBDT (model only)"))
    rows.extend([
        benchmark_callable(_pre_seq_only, 50, 500, "Preproc -> Sequence (10s)"),
        benchmark_callable(lambda: fp32_pred.predict_sequence(_pre_seq_only()), 50, 500, "End-to-End FP32 (no cam)"),
        benchmark_callable(lambda: int8_pred.predict_sequence(_pre_seq_only()), 50, 500, "End-to-End INT8 (no cam)"),
        benchmark_callable(_pre_tab_and_seq, 25, 200, "Full 44-Feat + Seq Preproc"),
    ])
    if ens_pred is not None:
        def _e2e_hybrid():
            _, sq = _pre_tab_and_seq()
            return ens_pred.predict_hybrid(sq, dummy_tab)
        rows.append(benchmark_callable(_e2e_hybrid, 20, 150, "End-to-End Hybrid Ensemble (no cam)"))

    # Measure webcam frame-capture + OpenCV/MediaPipe landmark detection latency if camera opens!
    cam_bench = None
    try:
        from src.sensors.eye_landmarks import EyeLandmarkDetector
        from src.sensors.webcam import WebcamCapture

        cam = WebcamCapture(device_index=0, width=640, height=480, target_fps=30)
        det = EyeLandmarkDetector()
        if cam.open():
            ok, frame, ts = cam.read()
            if ok and frame is not None:
                cam_bench = benchmark_callable(lambda: det.process_frame(frame, 0.0), 5, 30, f"Eye Landmarks ({det.backend})")
                cam_bench["camera_tested"] = True
                rows.append(cam_bench)
            cam.release()
        det.close()
    except Exception as e:
        print(f"Camera benchmark skipped: {e}", flush=True)

    df = pd.DataFrame(rows)
    tdir = ROOT / "results" / "tables"
    fdir = ROOT / "results" / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tdir / "latency_benchmark.csv", index=False)
    with open(tdir / "latency_benchmark.json", "w", encoding="utf-8") as f:
        json.dump({"hardware": hw, "quantization": q_stats, "benchmarks": rows}, f, indent=2)
    plot_latency_breakdown(rows, fdir / "latency_breakdown.png")

    print("\n=== CPU Latency Benchmark Results ===")
    print(df[["label", "mean_ms", "median_ms", "p95_ms", "p99_ms", "meets_50ms"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
