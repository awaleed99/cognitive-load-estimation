"""Close-up eye video <-> eye-tracking data.

`read_eye_video` measures pupil size, eye rotation and blinks from a video of ONE eye filling the frame.
`render_eye_frame` draws the opposite direction: an eye image from recorded measurements. No labelled
eye videos are public for COLET, so the bundled samples are drawn from its real measurements.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

IRIS_DIAMETER_MM = 11.7  # nearly constant between adults, so the iris gives the image scale
EYE_RADIUS_MM = 12.0
FOV_X_DEG, FOV_Y_DEG = 50.0, 30.0  # gaze convention of the inference engine
REST_SEC = 3.0
MIN_FPS = 20.0
MIN_TRACKED_FRACTION = 0.4
_W, _H, _PX_MM = 400, 300, 10.0
_SHIFT = 5


def _background() -> np.ndarray:
    yy, xx = np.mgrid[0:_H, 0:_W].astype(np.float32)
    img = 165.0 - 30.0 * np.hypot((xx - _W / 2) / _W, (yy - _H / 2) / _H)
    img += np.random.default_rng(0).normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


_SKIN = _background()
_OPENING = np.zeros((_H, _W), np.uint8)
cv2.ellipse(_OPENING, (_W // 2, _H // 2), (180, 95), 0, 0, 360, 255, -1)


def _disc(img: np.ndarray, cx: float, cy: float, r: float, val: int) -> None:
    k = 1 << _SHIFT
    cv2.circle(img, (round(cx * k), round(cy * k)), round(r * k), val, -1, cv2.LINE_AA, _SHIFT)


def render_eye_frame(pupil_mm: float, gaze_x: float, gaze_y: float, closed: bool) -> np.ndarray:
    """Grey-scale image of one eye. Gaze is 0..1 across the engine's field of view."""
    img = _SKIN.copy()
    if closed:
        cv2.ellipse(img, (_W // 2, _H // 2), (180, 40), 0, 0, 180, 70, 4, cv2.LINE_AA)
        return img
    ball = np.full((_H, _W), 205, np.uint8)
    cx = _W / 2 + EYE_RADIUS_MM * _PX_MM * np.sin(np.radians((gaze_x - 0.5) * FOV_X_DEG))
    cy = _H / 2 + EYE_RADIUS_MM * _PX_MM * np.sin(np.radians((gaze_y - 0.5) * FOV_Y_DEG))
    _disc(ball, cx, cy, IRIS_DIAMETER_MM * _PX_MM / 2, 115)
    _disc(ball, cx, cy, pupil_mm * _PX_MM / 2, 18)
    np.copyto(img, ball, where=_OPENING > 0)
    cv2.ellipse(img, (_W // 2, _H // 2), (180, 95), 0, 180, 360, 60, 5, cv2.LINE_AA)
    return img


def recording_frames(eye_df: pd.DataFrame, fps: float = 50.0, render=render_eye_frame) -> Iterable[Tuple[float, np.ndarray]]:
    """Draw a recorded eye table as (time, image) pairs."""
    src = eye_df["time"].to_numpy(dtype=np.float64)
    t = np.arange(src[0], src[-1], 1.0 / fps)
    p, x, y, c = (np.interp(t, src, eye_df[k]) for k in ("pupil_size", "x_coordinate", "y_coordinate", "confidence"))
    for row in zip(t, p, x, y, (p < 1.2) | (c < 0.5)):
        yield row[0], render(*row[1:])


def find_pupil(gray: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """(centre x, centre y, diameter) in pixels of the dark round pupil, or None when it is not visible."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    h, w = g.shape
    dark = float(np.percentile(g, 0.5))
    mid = float(np.median(g))
    if mid - dark < 40:
        return None
    best = None
    for frac in (0.25, 0.4):
        _, mask = cv2.threshold(g, dark + frac * (mid - dark), 255, cv2.THRESH_BINARY_INV)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 20:
                continue
            c = cv2.convexHull(c)  # closes the notch a lamp reflection cuts into the pupil edge
            area = cv2.contourArea(c)
            if len(c) < 5 or not 0.0008 * h * w < area < 0.15 * h * w:
                continue
            (cx, cy), (d1, d2), _ = cv2.fitEllipse(c)
            lo, hi = min(d1, d2), max(d1, d2)
            if lo < 0.7 * hi or abs(area / (np.pi * d1 * d2 / 4) - 1) > 0.08:
                continue
            if not (hi / 2 < cx < w - hi / 2 and hi / 2 < cy < h - hi / 2):
                continue
            ring = np.zeros_like(g)
            cv2.circle(ring, (round(cx), round(cy)), round(hi * 0.62) + 2, 255, 2)
            if float(np.median(g[ring > 0])) - float(g[int(cy), int(cx)]) < 25:
                continue  # no clear pupil/iris border (dark eyes in normal light)
            if best is None or area > best[0]:
                best = (area, cx, cy, hi)
        if best:
            return best[1:]
    return None


def _iris_diameter(gray: np.ndarray, cx: float, cy: float, pupil_d: float) -> Optional[float]:
    """Width of the iris from its brightness step to the white of the eye, left and right."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    r = np.arange(pupil_d * 0.62 + 4, min(pupil_d * 3.0, g.shape[1] / 2))
    if r.size < 12:
        return None
    edges = []
    for side in (0.0, np.pi):
        prof = np.zeros(r.size)
        for a in np.radians((-15, 0, 15)):
            xs = (cx + r * np.cos(side + a)).astype(np.float32)[None]
            ys = (cy + r * np.sin(side + a)).astype(np.float32)[None]
            prof += cv2.remap(g, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        step = prof[6:] - prof[:-6]
        if step.max() / 3 < 15:
            return None
        edges.append(r[int(step.argmax()) + 3])
    d = float(sum(edges))
    # An "iris" as tall as the picture is the eye opening: a dark iris was mistaken for the pupil
    return d if min(edges) > 0.7 * max(edges) and d < 0.8 * g.shape[0] else None


def measure_frames(frames: Iterable[Tuple[float, np.ndarray]]) -> Tuple[pd.DataFrame, Dict]:
    """Turn (time, grey image) pairs into the engine's eye table (pupil in mm, gaze 0..1)."""
    rows, iris = [], []
    for i, (t, g) in enumerate(frames):
        hit = find_pupil(g)
        rows.append((t, *(hit or (np.nan, np.nan, np.nan))))
        if hit and i % 10 == 0:
            iris.append(_iris_diameter(g, *hit))
    raw = pd.DataFrame(rows, columns=["time", "cx", "cy", "d"])
    if raw.empty:
        raise ValueError("The video could not be read or has no frames.")
    raw["time"] -= raw["time"].iloc[0]
    seen = raw["d"].notna()
    tracked = float(seen.mean())
    if tracked < MIN_TRACKED_FRACTION:
        raise ValueError(
            f"The pupil was found in only {tracked * 100:.0f}% of the frames. Use a close-up of one eye in which "
            "the black pupil is clearly darker than the iris (an infrared eye camera works best)."
        )
    good_iris = [d for d in iris if d]
    if len(good_iris) < 0.3 * len(iris):
        raise ValueError("The pupil cannot be told apart from the iris, or the edge of the iris is not visible. A dark eye needs an infrared camera.")
    px_mm = float(np.median(good_iris)) / IRIS_DIAMETER_MM
    x0, y0 = raw["cx"].median(), raw["cy"].median()
    rot = lambda v: np.degrees(np.arcsin(np.clip(v / px_mm / EYE_RADIUS_MM, -1, 1)))  # noqa: E731
    out = pd.DataFrame({
        "time": raw["time"],
        "pupil_size": (raw["d"] / px_mm).fillna(0.0),
        "x_coordinate": (0.5 + rot(raw["cx"] - x0) / FOV_X_DEG).ffill().bfill().clip(0, 1),
        "y_coordinate": (0.5 + rot(raw["cy"] - y0) / FOV_Y_DEG).ffill().bfill().clip(0, 1),
        "confidence": np.where(seen, 0.95, 0.1),
    })
    return out, {"tracked_fraction": tracked, "pixels_per_mm": px_mm}


def read_eye_video(path: str | Path) -> Tuple[pd.DataFrame, Dict]:
    """Measure a video file. Raises ValueError with a readable reason when it cannot be used."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("The video could not be read or has no frames.")
    if fps < MIN_FPS:
        cap.release()
        raise ValueError(f"The video has {fps:.0f} frames per second; at least {MIN_FPS:.0f} are needed to see eye movements.")

    def frames():
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                return
            if img.shape[1] > 640:
                img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])), interpolation=cv2.INTER_AREA)
            yield i / fps, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            i += 1

    try:
        df, info = measure_frames(frames())
    finally:
        cap.release()
    return df, {**info, "fps": fps}


def split_rest(df: pd.DataFrame):
    """First 3 s = resting baseline, the rest = what gets classified."""
    from src.sensors.calibration import CalibrationResult

    rest = df[(df["time"] < REST_SEC) & (df["pupil_size"] > 0)]
    if len(rest) < 20:
        raise ValueError("The pupil must be visible during the first 3 seconds (calm rest, used as the baseline).")
    cal = CalibrationResult(float(rest["pupil_size"].median()), 0.1, (0.0, 1.0), (0.0, 1.0), len(rest), True)
    return cal, df[df["time"] >= REST_SEC].reset_index(drop=True)
