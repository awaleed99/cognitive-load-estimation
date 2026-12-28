"""Degrade real COLET recordings to what a calibrated RGB webcam can actually observe.

The webcam path has no labelled recordings of its own, so its accuracy is estimated on
real COLET eye movements passed through this sensor model (see scripts/validate_input_paths.py):
  - 30 fps instead of 240 Hz
  - NO pupil information (the iris does not dilate, so the iris ratio is only noise)
  - gaze compressed into the eye box, landmark jitter, and the detector's own EMA filter
Gain and jitter vary per trial so the estimate does not depend on one exact camera setup.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.sensors.calibration import CalibrationResult

WEBCAM_GAZE_GAIN = 3.0
SIM_IRIS_RATIO = 0.39
SIM_CALIBRATION = CalibrationResult(SIM_IRIS_RATIO, 0.002, (0.0, 1.0), (0.0, 1.0), 50, True)


def simulate_webcam(eye_df: pd.DataFrame, rng: np.random.Generator, fps: float = 30.0) -> pd.DataFrame:
    """Return a webcam-like eye_df (iris-ratio pupil proxy, eye-box gaze) from an infrared recording."""
    t_src = eye_df["time"].to_numpy(dtype=np.float64)
    t = np.arange(t_src[0], t_src[-1], 1.0 / fps)
    idx = np.clip(np.searchsorted(t_src, t), 0, len(t_src) - 1)
    blink = (eye_df["pupil_size"].to_numpy()[idx] <= 1.2) | (eye_df["confidence"].to_numpy()[idx] < 0.5)
    gain = WEBCAM_GAZE_GAIN * float(rng.uniform(0.75, 1.33))
    jitter = float(rng.uniform(0.001, 0.007))

    def _gaze(col: str) -> np.ndarray:
        raw = 0.5 + (eye_df[col].to_numpy(dtype=np.float64)[idx] - 0.5) / gain + rng.normal(0.0, jitter, t.size)
        return pd.Series(raw).ewm(alpha=0.55, adjust=False).mean().to_numpy()

    iris = SIM_IRIS_RATIO + pd.Series(rng.normal(0.0, 0.004, t.size)).ewm(alpha=0.40, adjust=False).mean().to_numpy()
    return pd.DataFrame({
        "time": t,
        "pupil_size": np.where(blink, 0.0, iris),
        "x_coordinate": _gaze("x_coordinate"),
        "y_coordinate": _gaze("y_coordinate"),
        "confidence": np.where(blink, 0.1, 0.9),
    })
