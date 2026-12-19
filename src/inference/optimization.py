"""Model optimization for low-latency CPU inference (dynamic INT8 quantization + size audit)."""

from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Dict
import torch
import torch.nn as nn


def get_model_size_kb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return float(buf.tell() / 1024.0)


def quantize_patchtst_dynamic_int8(model: nn.Module) -> nn.Module:
    """Apply PyTorch dynamic INT8 quantization to Linear layers for faster CPU inference."""
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    # Select supported CPU quantization engine cleanly
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    if "fbgemm" in engines:
        torch.backends.quantized.engine = "fbgemm"
    elif "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
    q_model = torch.ao.quantization.quantize_dynamic(
        cpu_model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    q_model.eval()
    return q_model


def export_quantized_checkpoint(
    model: nn.Module,
    out_path: str | Path,
) -> Dict[str, object]:
    """Quantize and serialize model artifact, returning size comparison stats."""
    fp32_kb = get_model_size_kb(model)
    q_model = quantize_patchtst_dynamic_int8(model)
    int8_kb = get_model_size_kb(q_model)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(q_model, out)
    return {
        "fp32_size_kb": fp32_kb,
        "int8_size_kb": int8_kb,
        "compression_ratio": float(fp32_kb / max(int8_kb, 1e-6)),
        "path": str(out),
    }


def optimize_cpu_runtime(num_threads: int = 1) -> None:
    """Set single-threaded or tuned BLAS/Torch CPU thread count for minimal small-batch latency."""
    torch.set_num_threads(num_threads)
