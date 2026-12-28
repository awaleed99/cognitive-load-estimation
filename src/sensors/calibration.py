"""Per-user baseline calibration (pupil baseline, resting gaze center, and open-eye EAR) for live sessions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class CalibrationResult:
    pupil_baseline_mean: float
    pupil_baseline_std: float
    gaze_x_range: Tuple[float, float]
    gaze_y_range: Tuple[float, float]
    n_samples: int
    quality_ok: bool
    gaze_center_x: float = 0.5
    gaze_center_y: float = 0.5
    ear_baseline: float = 0.28

    def project_gaze(
        self,
        gaze_x: float,
        gaze_y: float,
        gain_x: float = 3.0,
        gain_y: float = 3.0,
    ) -> Tuple[float, float]:
        """Project subtle iris-in-eye-box ratios onto [0, 1] screen gaze coordinates around neutral center."""
        px = 0.5 + (float(gaze_x) - self.gaze_center_x) * gain_x
        py = 0.5 + (float(gaze_y) - self.gaze_center_y) * gain_y
        return (float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0)))

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class SessionCalibrator:
    """Collects neutral resting-fixation samples to establish subject baseline stats."""

    def __init__(self, min_samples: int = 20) -> None:
        self.min_samples = min_samples
        self._pupils: List[float] = []
        self._gx: List[float] = []
        self._gy: List[float] = []
        self._ears: List[float] = []

    def reset(self) -> None:
        self._pupils.clear()
        self._gx.clear()
        self._gy.clear()
        self._ears.clear()

    def add_sample(
        self,
        pupil_val: float,
        gaze_x: float,
        gaze_y: float,
        is_blink: bool,
        confidence: float,
        ear: Optional[float] = None,
    ) -> None:
        if is_blink or confidence < 0.5 or not np.isfinite(pupil_val) or pupil_val <= 0:
            return
        self._pupils.append(float(pupil_val))
        self._gx.append(float(gaze_x))
        self._gy.append(float(gaze_y))
        if ear is not None and np.isfinite(ear) and ear > 0.12:
            self._ears.append(float(ear))

    def finalize(self) -> CalibrationResult:
        n = len(self._pupils)
        if n < 5:
            return CalibrationResult(1.0, 1.0, (0.0, 1.0), (0.0, 1.0), n, False, 0.5, 0.5, 0.28)
        p = np.asarray(self._pupils, dtype=np.float64)
        gx = np.asarray(self._gx, dtype=np.float64)
        gy = np.asarray(self._gy, dtype=np.float64)
        med = float(np.median(p))
        mad = float(np.median(np.abs(p - med))) * 1.4826
        std = max(mad if mad > 1e-4 else float(np.std(p)), 1e-4)
        ear_base = float(np.percentile(self._ears, 70)) if len(self._ears) >= 5 else 0.28
        return CalibrationResult(
            pupil_baseline_mean=med,
            pupil_baseline_std=std,
            gaze_x_range=(float(np.percentile(gx, 5)), float(np.percentile(gx, 95))),
            gaze_y_range=(float(np.percentile(gy, 5)), float(np.percentile(gy, 95))),
            n_samples=n,
            quality_ok=(n >= self.min_samples),
            gaze_center_x=float(np.median(gx)),
            gaze_center_y=float(np.median(gy)),
            ear_baseline=float(np.clip(ear_base, 0.17, 0.40)),
        )
