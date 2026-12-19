"""Unified predictor wrapper for FP32 PatchTST, INT8 quantized PatchTST, and GBDT."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from src.data.preprocessing import SequenceScaler
from src.evaluation.metrics import CLASS_NAMES
from src.inference.optimization import quantize_patchtst_dynamic_int8
from src.models.baseline_gbdt import GBDTBaseline
from src.models.trainer import load_checkpoint


@dataclass
class PredictionResult:
    label_idx: int
    label_name: str
    probabilities: Dict[str, float]
    confidence: float
    model_latency_ms: float
    model_name: str


class CognitiveLoadPredictor:
    """Loads trained model checkpoint(s) once and runs fast CPU single-window inference.

    Supported model_type values:
      - 'patchtst_fp32': Single FP32 PatchTST checkpoint (.pt)
      - 'patchtst_int8': Dynamic INT8 quantized PatchTST checkpoint (.pt)
      - 'gbdt': Scikit-learn GBDT checkpoint (.joblib)
      - 'patchtst_se3': 3-seed FP32 PatchTST ensemble loaded from .ensemble.json manifest
      - 'hybrid_ensemble': 0.5 * PatchTST(3-seed) + 0.5 * GBDT loaded from .ensemble.json manifest
    """

    def __init__(
        self,
        model_path: str | Path,
        model_type: str = "patchtst_fp32",
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_type = model_type
        self.class_names = class_names or CLASS_NAMES
        self.scaler: Optional[SequenceScaler] = None
        self.model_config = None
        self.extra_meta: Dict[str, Any] = {}
        self.pt_members: List[Tuple[torch.nn.Module, SequenceScaler]] = []
        self.gbdt_member: Optional[GBDTBaseline] = None
        self._gbdt_fast: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Any, np.ndarray]] = None
        self.pt_weight: float = 0.5
        self.gbdt_weight: float = 0.5

        if model_type in ("patchtst_fp32", "patchtst_int8"):
            model, scaler, mcfg, meta = load_checkpoint(self.model_path, map_location="cpu")
            self.scaler = scaler
            self.model_config = mcfg
            self.extra_meta = meta
            if model_type == "patchtst_int8":
                self.model = quantize_patchtst_dynamic_int8(model)
            else:
                self.model = model
            self.model.eval()
        elif model_type == "gbdt":
            self.model = GBDTBaseline.load(self.model_path)
            self._gbdt_fast = self._prepare_fast_gbdt(self.model)
        elif model_type in ("patchtst_se3", "hybrid_ensemble"):
            manifest = json.loads(self.model_path.read_text(encoding="utf-8"))
            ckpt_dir = self.model_path.parent
            self.extra_meta = manifest
            self.pt_weight = float(manifest.get("patchtst_weight", 0.5))
            self.gbdt_weight = float(manifest.get("gbdt_weight", 0.5))
            for rel_pt in manifest["patchtst_checkpoints"]:
                m, sc, mcfg, _ = load_checkpoint(ckpt_dir / rel_pt, map_location="cpu")
                m.eval()
                self.pt_members.append((m, sc))
                if self.model_config is None:
                    self.model_config = mcfg
                    self.scaler = sc
            if model_type == "hybrid_ensemble":
                self.gbdt_member = GBDTBaseline.load(ckpt_dir / manifest["gbdt_checkpoint"])
                self._gbdt_fast = self._prepare_fast_gbdt(self.gbdt_member)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

    @staticmethod
    def _prepare_fast_gbdt(gbdt_obj: GBDTBaseline) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Any, np.ndarray]]:
        """Cache NumPy imputer/scaler arrays and raw predictor to bypass sklearn per-call Pipeline validation."""
        try:
            pipe = gbdt_obj.pipeline
            imp = pipe.named_steps["imputer"]
            sc = pipe.named_steps["scaler"]
            clf = pipe.named_steps["clf"]
            if not hasattr(clf, "_raw_predict"):
                return None
            med = np.asarray(imp.statistics_, dtype=np.float64)
            center = np.asarray(sc.center_, dtype=np.float64)
            scale = np.asarray(sc.scale_, dtype=np.float64)
            classes = np.asarray(clf.classes_, dtype=np.int64)
            # Self-verify numerical equivalence against pipeline.predict_proba
            test_x = np.zeros((1, med.shape[0]), dtype=np.float64)
            ref = pipe.predict_proba(test_x)[0]
            xs = (np.where(np.isnan(test_x), med, test_x) - center) / scale
            raw = clf._raw_predict(xs)[0]
            raw_s = raw - np.max(raw)
            exp_r = np.exp(raw_s)
            fast_p = exp_r / np.sum(exp_r)
            if not np.allclose(ref, fast_p, atol=1e-5):
                return None
            return (med, center, scale, clf, classes)
        except Exception:
            return None

    def _predict_gbdt_probs(self, arr2d: np.ndarray, gbdt_obj: GBDTBaseline) -> np.ndarray:
        if self._gbdt_fast is not None:
            med, center, scale, clf, classes = self._gbdt_fast
            x64 = np.asarray(arr2d, dtype=np.float64)
            if np.isnan(x64).any():
                x64 = np.where(np.isnan(x64), med, x64)
            xs = (x64 - center) / scale
            raw = clf._raw_predict(xs)[0]
            raw_s = raw - float(np.max(raw))
            exp_r = np.exp(raw_s)
            raw_probs = exp_r / float(np.sum(exp_r))
        else:
            raw_probs = gbdt_obj.predict_proba(arr2d)[0]
            classes = gbdt_obj.pipeline.named_steps["clf"].classes_
        aligned = np.zeros(len(self.class_names), dtype=np.float64)
        for ci, cls in enumerate(classes):
            aligned[int(cls)] = float(raw_probs[ci])
        return aligned

    def _probs_from_pt_members(self, arr3d: np.ndarray) -> np.ndarray:
        probs_acc = np.zeros(len(self.class_names), dtype=np.float64)
        with torch.inference_mode():
            for m, sc in self.pt_members:
                xs = sc.transform(arr3d)
                logits = m(torch.from_numpy(xs))
                probs_acc += torch.softmax(logits, dim=-1).numpy()[0]
        return (probs_acc / len(self.pt_members)).astype(np.float64)

    def predict_sequence(self, seq_window: np.ndarray) -> PredictionResult:
        """Predict cognitive load from a single (L, C) float32 sequence window."""
        arr = np.asarray(seq_window, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if self.model_type == "patchtst_se3":
            t0 = time.perf_counter()
            probs = self._probs_from_pt_members(arr)
            dt_ms = (time.perf_counter() - t0) * 1000.0
        else:
            if self.scaler is None:
                raise RuntimeError("Sequence prediction requires a PatchTST model with scaler.")
            xs = self.scaler.transform(arr)
            t0 = time.perf_counter()
            with torch.inference_mode():
                logits = self.model(torch.from_numpy(xs))
                probs = torch.softmax(logits, dim=-1).numpy()[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
        idx = int(np.argmax(probs))
        return PredictionResult(
            label_idx=idx,
            label_name=self.class_names[idx],
            probabilities={self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
            confidence=float(probs[idx]),
            model_latency_ms=dt_ms,
            model_name=self.model_type,
        )

    def predict_tabular(self, feat_vector: np.ndarray) -> PredictionResult:
        """Predict cognitive load from a single (F,) tabular feature vector."""
        if self.model_type != "gbdt":
            raise RuntimeError("Tabular prediction requires a GBDT model.")
        arr = np.asarray(feat_vector, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        t0 = time.perf_counter()
        probs = self._predict_gbdt_probs(arr, self.model)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        idx = int(np.argmax(probs))
        return PredictionResult(
            label_idx=idx,
            label_name=self.class_names[idx],
            probabilities={self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
            confidence=float(probs[idx]),
            model_latency_ms=dt_ms,
            model_name=self.model_type,
        )

    def predict_hybrid(self, seq_window: np.ndarray, feat_vector: np.ndarray) -> PredictionResult:
        """Predict cognitive load using the 3-seed PatchTST + GBDT probability ensemble."""
        if self.model_type != "hybrid_ensemble" or self.gbdt_member is None:
            raise RuntimeError("predict_hybrid requires model_type='hybrid_ensemble'.")
        arr_seq = np.asarray(seq_window, dtype=np.float32)
        if arr_seq.ndim == 2:
            arr_seq = arr_seq[None, :, :]
        arr_tab = np.asarray(feat_vector, dtype=np.float32)
        if arr_tab.ndim == 1:
            arr_tab = arr_tab[None, :]

        t0 = time.perf_counter()
        p_pt = self._probs_from_pt_members(arr_seq)
        p_gb = self._predict_gbdt_probs(arr_tab, self.gbdt_member)
        probs = self.pt_weight * p_pt + self.gbdt_weight * p_gb
        dt_ms = (time.perf_counter() - t0) * 1000.0

        idx = int(np.argmax(probs))
        return PredictionResult(
            label_idx=idx,
            label_name=self.class_names[idx],
            probabilities={self.class_names[i]: float(probs[i]) for i in range(len(self.class_names))},
            confidence=float(probs[idx]),
            model_latency_ms=dt_ms,
            model_name=self.model_type,
        )
