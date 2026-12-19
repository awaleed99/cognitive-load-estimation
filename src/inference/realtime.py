"""Streaming real-time inference engine with ring buffer and state hysteresis."""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Deque, Dict, List, Optional
import numpy as np
import pandas as pd

from src.evaluation.metrics import CLASS_NAMES
from src.features.extraction import (
    FEATURE_DICTIONARY,
    build_sequence_tensor,
    extract_window_features,
)
from src.inference.predictor import CognitiveLoadPredictor


@dataclass
class StreamingSample:
    timestamp_s: float
    pupil_size: float
    gaze_x: float
    gaze_y: float
    confidence: float
    is_blink: bool
    is_proxy: bool = False


@dataclass
class StreamingOutput:
    timestamp_s: float
    raw_state: str
    raw_state_idx: int
    smoothed_state: str
    smoothed_state_idx: int
    probabilities: Dict[str, float]
    smoothed_probabilities: Dict[str, float]
    confidence: float
    preprocessing_ms: float
    model_ms: float
    total_ms: float
    features: Dict[str, float]
    is_valid_window: bool
    buffer_fill_ratio: float


class RealTimeCognitiveLoadEngine:
    """Bounded ring-buffer streaming inference pipeline (no full-history reprocessing)."""

    def __init__(
        self,
        predictor: CognitiveLoadPredictor,
        window_sec: float = 3.0,
        fs_hz: float = 50.0,
        ema_alpha: float = 0.35,
        hysteresis_frames: int = 3,
        baseline_pupil_mean: Optional[float] = None,
        baseline_pupil_std: Optional[float] = None,
        min_valid_fraction: float = 0.4,
    ) -> None:
        self.predictor = predictor
        self.window_sec = window_sec
        self.fs_hz = fs_hz
        self.win_len = int(round(window_sec * fs_hz))
        self.ema_alpha = ema_alpha
        self.hysteresis_frames = hysteresis_frames
        self.baseline_pupil_mean = baseline_pupil_mean
        self.baseline_pupil_std = baseline_pupil_std
        self.min_valid_fraction = min_valid_fraction

        self._buf: Deque[StreamingSample] = collections.deque(maxlen=self.win_len)
        self._ema_probs: Optional[np.ndarray] = None
        self._stable_idx: int = 0
        self._candidate_idx: int = 0
        self._candidate_count: int = 0

        self.frames_processed: int = 0
        self.valid_windows: int = 0
        self.invalid_samples: int = 0
        self.history: List[StreamingOutput] = []
        self._feat_names = [f["name"] for f in FEATURE_DICTIONARY]

    def reset(self) -> None:
        self._buf.clear()
        self._ema_probs = None
        self._stable_idx = 0
        self._candidate_idx = 0
        self._candidate_count = 0
        self.frames_processed = 0
        self.valid_windows = 0
        self.invalid_samples = 0
        self.history.clear()

    def set_baseline(self, mean: float, std: float) -> None:
        self.baseline_pupil_mean = float(mean)
        self.baseline_pupil_std = max(float(std), 1e-4)

    def push_sample(self, sample: StreamingSample, run_predict: bool = True) -> Optional[StreamingOutput]:
        """Append one eye-tracking sample to ring buffer; predict if buffer is full."""
        t_start = time.perf_counter()
        self.frames_processed += 1
        if sample.is_blink or sample.confidence < 0.3:
            self.invalid_samples += 1
        self._buf.append(sample)

        if not run_predict or len(self._buf) < self.win_len:
            return None

        t_pre0 = time.perf_counter()
        p = np.fromiter((s.pupil_size for s in self._buf), dtype=np.float32, count=self.win_len)
        gx = np.fromiter((s.gaze_x for s in self._buf), dtype=np.float32, count=self.win_len)
        gy = np.fromiter((s.gaze_y for s in self._buf), dtype=np.float32, count=self.win_len)
        bm = np.fromiter((1.0 if s.is_blink else 0.0 for s in self._buf), dtype=np.float32, count=self.win_len)
        cf = np.fromiter((s.confidence for s in self._buf), dtype=np.float32, count=self.win_len)

        valid_frac = float(1.0 - np.mean(bm))
        is_valid = valid_frac >= self.min_valid_fraction

        # Lightweight online blink interpolation (avoid full-history reprocessing)
        if np.any(bm > 0.5) and np.any(bm <= 0.5):
            idx = np.arange(self.win_len)
            good = bm <= 0.5
            p = np.interp(idx, idx[good], p[good]).astype(np.float32)
            gx = np.interp(idx, idx[good], gx[good]).astype(np.float32)
            gy = np.interp(idx, idx[good], gy[good]).astype(np.float32)

        feats = extract_window_features(
            pupil=p,
            gaze_x=gx,
            gaze_y=gy,
            blink_mask=bm,
            confidence=cf,
            fs_hz=self.fs_hz,
            baseline_pupil_mean=self.baseline_pupil_mean,
            baseline_pupil_std=self.baseline_pupil_std,
        )

        if self.predictor.model_type == "gbdt":
            vec = np.array([feats[k] for k in self._feat_names], dtype=np.float32)
            pre_ms = (time.perf_counter() - t_pre0) * 1000.0
            pred = self.predictor.predict_tabular(vec)
        else:
            seq = build_sequence_tensor(
                pupil=p,
                gaze_x=gx,
                gaze_y=gy,
                blink_mask=bm,
                confidence=cf,
                fs_hz=self.fs_hz,
                baseline_pupil_mean=self.baseline_pupil_mean,
                baseline_pupil_std=self.baseline_pupil_std,
            )
            pre_ms = (time.perf_counter() - t_pre0) * 1000.0
            pred = self.predictor.predict_sequence(seq)

        raw_probs = np.array([pred.probabilities[n] for n in CLASS_NAMES], dtype=np.float64)
        if self._ema_probs is None:
            self._ema_probs = raw_probs.copy()
            self._stable_idx = pred.label_idx
        else:
            self._ema_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self._ema_probs
        cand = int(np.argmax(self._ema_probs))
        if cand == self._stable_idx:
            self._candidate_count = 0
        else:
            if cand == self._candidate_idx:
                self._candidate_count += 1
            else:
                self._candidate_idx = cand
                self._candidate_count = 1
            if self._candidate_count >= self.hysteresis_frames:
                self._stable_idx = cand
                self._candidate_count = 0

        if is_valid:
            self.valid_windows += 1
        total_ms = (time.perf_counter() - t_start) * 1000.0

        out = StreamingOutput(
            timestamp_s=sample.timestamp_s,
            raw_state=pred.label_name,
            raw_state_idx=pred.label_idx,
            smoothed_state=CLASS_NAMES[self._stable_idx],
            smoothed_state_idx=self._stable_idx,
            probabilities=pred.probabilities,
            smoothed_probabilities={CLASS_NAMES[i]: float(self._ema_probs[i]) for i in range(3)},
            confidence=pred.confidence,
            preprocessing_ms=pre_ms,
            model_ms=pred.model_latency_ms,
            total_ms=total_ms,
            features=feats,
            is_valid_window=is_valid,
            buffer_fill_ratio=len(self._buf) / float(self.win_len),
        )
        self.history.append(out)
        return out

    def export_session_csv(self, path: str | Path) -> Path:
        rows = []
        for h in self.history:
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
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
        return out
