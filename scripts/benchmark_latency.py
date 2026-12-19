"""Benchmark CPU single-window latency (model-only, preprocessing, end-to-end, FP32 vs INT8)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.latency import benchmark_callable, get_hardware_info
from src.features.extraction import build_sequence_tensor, extract_window_features
from src.inference.optimization import export_quantized_checkpoint, optimize_cpu_runtime
from src.inference.predictor import CognitiveLoadPredictor
from src.models.trainer import load_checkpoint
from src.utils.visualization import plot_latency_breakdown


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patchtst-ckpt", required=True)
    parser.add_argument("--gbdt-ckpt", required=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    args = parser.parse_args()

    optimize_cpu_runtime(num_threads=1)
    hw = get_hardware_info()
    print("Hardware:", json.dumps(hw, indent=2))

    # Load PatchTST FP32 & INT8
    fp32_pred = CognitiveLoadPredictor(args.patchtst_ckpt, model_type="patchtst_fp32")
    int8_pred = CognitiveLoadPredictor(args.patchtst_ckpt, model_type="patchtst_int8")
    gbdt_pred = CognitiveLoadPredictor(args.gbdt_ckpt, model_type="gbdt")

    # Export quantized checkpoint and measure size reduction
    raw_model, _, mcfg, meta = load_checkpoint(args.patchtst_ckpt, map_location="cpu")
    q_path = Path(args.patchtst_ckpt).with_name(Path(args.patchtst_ckpt).stem + "_int8.pt")
    q_stats = export_quantized_checkpoint(raw_model, q_path)
    print(f"Quantization stats: FP32={q_stats['fp32_size_kb']:.1f} KB -> INT8={q_stats['int8_size_kb']:.1f} KB ({q_stats['compression_ratio']:.2f}x)")

    L = mcfg.seq_len
    C = mcfg.n_channels
    fs_hz = float(meta.get("fs_hz", 50.0))
    rng = np.random.default_rng(42)

    dummy_seq = rng.standard_normal((L, C)).astype(np.float32)
    dummy_p = rng.uniform(15.0, 22.0, size=L).astype(np.float32)
    dummy_gx = rng.uniform(0.2, 0.8, size=L).astype(np.float32)
    dummy_gy = rng.uniform(0.2, 0.8, size=L).astype(np.float32)
    dummy_bm = np.zeros(L, dtype=np.float32)
    dummy_cf = np.full(L, 0.95, dtype=np.float32)
    dummy_tab = rng.standard_normal((41,)).astype(np.float32)

    def _pre_seq() -> np.ndarray:
        return build_sequence_tensor(dummy_p, dummy_gx, dummy_gy, dummy_bm, dummy_cf, fs_hz=fs_hz, baseline_pupil_mean=18.0, baseline_pupil_std=1.0)

    def _pre_full() -> tuple:
        f = extract_window_features(dummy_p, dummy_gx, dummy_gy, dummy_bm, dummy_cf, fs_hz=fs_hz, baseline_pupil_mean=18.0, baseline_pupil_std=1.0)
        s = _pre_seq()
        return f, s

    rows = [
        benchmark_callable(lambda: fp32_pred.predict_sequence(dummy_seq), args.warmup, args.runs, "PatchTST FP32 (model only)"),
        benchmark_callable(lambda: int8_pred.predict_sequence(dummy_seq), args.warmup, args.runs, "PatchTST INT8 (model only)"),
        benchmark_callable(lambda: gbdt_pred.predict_tabular(dummy_tab), args.warmup, args.runs, "GBDT Baseline (model only)"),
        benchmark_callable(_pre_seq, args.warmup, args.runs, "Preproc -> Sequence Tensor"),
        benchmark_callable(lambda: fp32_pred.predict_sequence(_pre_seq()), args.warmup, args.runs, "End-to-End FP32 (no cam)"),
        benchmark_callable(lambda: int8_pred.predict_sequence(_pre_seq()), args.warmup, args.runs, "End-to-End INT8 (no cam)"),
        benchmark_callable(_pre_full, args.warmup, min(args.runs, 200), "Full Analytics + Seq Preproc"),
    ]

    df = pd.DataFrame(rows)
    tables_dir = ROOT / "results" / "tables"
    figs_dir = ROOT / "results" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables_dir / "latency_benchmark.csv", index=False)

    summary = {"hardware": hw, "quantization": q_stats, "benchmarks": rows}
    with open(tables_dir / "latency_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_latency_breakdown(rows, figs_dir / "latency_breakdown.png")
    print("\n=== CPU Latency Benchmark Results ===")
    print(df[["label", "mean_ms", "median_ms", "p95_ms", "meets_50ms"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
