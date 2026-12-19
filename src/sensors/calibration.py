"""Per-user baseline calibration (pupil baseline + gaze bounds) for live sessions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class CalibrationResult:
    pupil_baseline_mean: float
    pupil_baseline_std: float
    gaze_x_range: Tuple[float, float]
    gaze_y_range: Tuple[float, float]
    n_samples: int
    quality_ok: bool


class SessionCalibrator:
    """Collects neutral resting-fixation samples to establish subject baseline stats."""

    def __init__(self, min_samples: int = 30) -> None:
        self.min_samples = min_samples
        self._pupils: List[float] = []
        self._gx: List[float] = []
        self._gy: List[float] = []

    def reset(self) -> None:
        self._pupils.clear()
        self._gx.clear()
        self._gy.clear()

    def add_sample(self, pupil_val: float, gaze_x: float, gaze_y: float, is_blink: bool, confidence: float) -> None:
        if is_blink or confidence < 0.5 or not np.isfinite(pupil_val) or pupil_val <= 0:
            return
        self._pupils.append(float(pupil_val))
        self._gx.append(float(gaze_x))
        self._gy.append(float(gaze_y))

    def finalize(self) -> CalibrationResult:
        n = len(self._pupils)
        if n < 5:
            return CalibrationResult(1.0, 1.0, (0.0, 1.0), (0.0, 1.0), n, False)
        p = np.asarray(self._pupils, dtype=np.float64)
        gx = np.asarray(self._gx, dtype=np.float64)
        gy = np.asarray(self._gy, dtype=np.float64)
        med = float(np.median(p))
        mad = float(np.median(np.abs(p - med))) * 1.4826
        std = max(mad if mad > 1e-4 else float(np.std(p)), 1e-4)
        return CalibrationResult(
            pupil_baseline_mean=med,
            pupil_baseline_std=std,
            gaze_x_range=(float(np.percentile(gx, 5)), float(np.percentile(gx, 95))),
            gaze_y_range=(float(np.percentile(gy, 5)), float(np.percentile(gy, 95))),
            n_samples=n,
            quality_ok=(n >= self.min_samples),
        )
