"""CPU inference latency benchmarking with hardware reporting."""

from __future__ import annotations

import platform
import time
from typing import Callable, Dict, Optional
import numpy as np


def get_hardware_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count": None,
        "cuda_available": False,
        "gpu_name": None,
    }
    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:
        pass
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def benchmark_callable(
    fn: Callable[[], object],
    warmup_runs: int = 50,
    timed_runs: int = 500,
    label: str = "model",
) -> Dict[str, object]:
    """Measure single-sample call latency in milliseconds using perf_counter."""
    for _ in range(warmup_runs):
        fn()
    times_ms = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        t0 = time.perf_counter()
        fn()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "label": label,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "mean_ms": float(np.mean(times_ms)),
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "min_ms": float(np.min(times_ms)),
        "max_ms": float(np.max(times_ms)),
        "std_ms": float(np.std(times_ms)),
        "meets_50ms": bool(np.percentile(times_ms, 95) < 50.0),
        "meets_100ms": bool(np.percentile(times_ms, 95) < 100.0),
    }
