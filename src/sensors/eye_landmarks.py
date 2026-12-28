"""Eye-landmark detection via MediaPipe Face Mesh with safe OpenCV fallback.

IMPORTANT SCIENTIFIC NOTE:
Standard RGB webcams CANNOT measure physical pupil diameter in millimeters
with the precision of an infrared eye tracker (e.g., Pupil Labs Core / Tobii).
All iris/pupil measurements produced by this module are explicitly flagged
as `is_proxy=True` (iris-ratio / dark-core contrast / gaze-position proxies).
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Deque, Optional
import numpy as np


# MediaPipe Face Mesh (468 + 10 iris = 478 landmarks) indices
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


@dataclass
class EyeLandmarkReading:
    timestamp_s: float
    detected: bool
    gaze_x: float
    gaze_y: float
    pupil_proxy: float
    ear: float
    is_blink: bool
    confidence: float
    backend: str
    is_proxy: bool = True


def _compute_ear(pts: np.ndarray, idx: list[int]) -> float:
    p1, p2, p3, p4, p5, p6 = [pts[i] for i in idx]
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    h = np.linalg.norm(p1 - p4)
    return float((v1 + v2) / (2.0 * h + 1e-6))


def _iris_dark_core_contrast(gray: np.ndarray, center_xy: np.ndarray, iris_diam_px: float) -> float:
    """Estimate normalized dark-pupil core contrast inside the iris disc (fast ROI slice, [0, 0.35])."""
    r = max(int(round(0.48 * iris_diam_px)), 3)
    cx, cy = int(round(float(center_xy[0]))), int(round(float(center_xy[1])))
    h, w = gray.shape[:2]
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    if (x1 - x0) < 5 or (y1 - y0) < 5:
        return 0.0
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    r_in2 = max((0.42 * r) ** 2, 1.5)
    r_out_lo2 = (0.55 * r) ** 2
    r_out_hi2 = (0.95 * r) ** 2
    inner = patch[dist2 <= r_in2]
    outer = patch[(dist2 >= r_out_lo2) & (dist2 <= r_out_hi2)]
    if inner.size < 2 or outer.size < 4:
        return 0.0
    outer_med = float(np.median(outer))
    inner_q30 = float(np.percentile(inner, 30))
    contrast = (outer_med - inner_q30) / (outer_med + 12.0)
    return float(np.clip(contrast, 0.0, 0.35))


class EyeLandmarkDetector:
    """Detects gaze position proxy, iris/dark-core proxy, and adaptive EAR blink state."""

    def __init__(
        self,
        ear_blink_threshold: float = 0.21,
        adaptive_ear: bool = True,
        gaze_ema_alpha: float = 0.55,
        pupil_ema_alpha: float = 0.40,
    ) -> None:
        self.ear_blink_threshold = ear_blink_threshold
        self.adaptive_ear = adaptive_ear
        self.gaze_ema_alpha = gaze_ema_alpha
        self.pupil_ema_alpha = pupil_ema_alpha
        self._calibrated_ear_base: Optional[float] = None
        self._ear_hist: Deque[float] = collections.deque(maxlen=90)
        self._ema_gx: Optional[float] = None
        self._ema_gy: Optional[float] = None
        self._ema_pupil: Optional[float] = None
        self.backend = "none"
        self._mp_mesh = None
        self._cascade = None
        self._init_backend()

    def set_ear_baseline(self, ear_baseline: float) -> None:
        if np.isfinite(ear_baseline) and ear_baseline > 0.14:
            self._calibrated_ear_base = float(np.clip(ear_baseline, 0.17, 0.40))

    def _effective_blink_threshold(self) -> float:
        if not self.adaptive_ear:
            return self.ear_blink_threshold
        if self._calibrated_ear_base is not None:
            return float(np.clip(0.68 * self._calibrated_ear_base, 0.135, 0.245))
        if len(self._ear_hist) >= 12:
            ear_open = float(np.percentile(np.asarray(self._ear_hist, dtype=np.float64), 75))
            return float(np.clip(0.68 * ear_open, 0.135, 0.245))
        return self.ear_blink_threshold

    def _init_backend(self) -> None:
        try:
            import mediapipe as mp  # type: ignore

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
                self._mp_mesh = mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.backend = "mediapipe_face_mesh"
                return
        except Exception:
            pass

        try:
            import cv2  # type: ignore

            cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
            casc = cv2.CascadeClassifier(cascade_path)
            if not casc.empty():
                self._cascade = casc
                self.backend = "opencv_haar_fallback"
                return
        except Exception:
            pass

        self.backend = "unavailable"

    def process_frame(self, frame_bgr: np.ndarray, timestamp_s: float) -> EyeLandmarkReading:
        """Extract normalized gaze/iris proxy and adaptive blink indicator from one BGR frame."""
        if self._mp_mesh is not None:
            import cv2  # type: ignore

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._mp_mesh.process(rgb)
            if not res.multi_face_landmarks:
                self._ema_gx = None
                self._ema_gy = None
                return EyeLandmarkReading(timestamp_s, False, 0.5, 0.5, 0.0, 0.0, True, 0.0, self.backend, True)

            lm = res.multi_face_landmarks[0].landmark
            h, w = frame_bgr.shape[:2]
            pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

            ear_l = _compute_ear(pts, LEFT_EYE_EAR)
            ear_r = _compute_ear(pts, RIGHT_EYE_EAR)
            ear = 0.5 * (ear_l + ear_r)
            thresh = self._effective_blink_threshold()
            is_blink = ear < thresh
            if ear > 0.14 and not is_blink:
                self._ear_hist.append(ear)

            # Iris center normalized inside eye bounding box -> raw gaze ratio [0, 1]
            l_outer, l_inner = pts[33], pts[133]
            r_inner, r_outer = pts[362], pts[263]
            l_iris_c = pts[468]
            r_iris_c = pts[473]

            l_rx = (l_iris_c[0] - l_outer[0]) / (l_inner[0] - l_outer[0] + 1e-6)
            r_rx = (r_iris_c[0] - r_inner[0]) / (r_outer[0] - r_inner[0] + 1e-6)
            raw_gx = float(np.clip(0.5 * (l_rx + r_rx), 0.0, 1.0))

            l_mid_y = 0.5 * (pts[159][1] + pts[145][1])
            r_mid_y = 0.5 * (pts[386][1] + pts[374][1])
            l_eye_w = float(np.linalg.norm(l_inner - l_outer))
            r_eye_w = float(np.linalg.norm(r_outer - r_inner))
            # Normalize vertical iris offset by stable horizontal canthus span (immune to upper-eyelid movement!)
            l_ry = 0.5 + (l_iris_c[1] - l_mid_y) / (0.45 * l_eye_w + 1e-6)
            r_ry = 0.5 + (r_iris_c[1] - r_mid_y) / (0.45 * r_eye_w + 1e-6)
            raw_gy = float(np.clip(0.5 * (l_ry + r_ry), 0.0, 1.0))

            # Scale-invariant iris-to-canthus width ratio + subtle dark-pupil core contrast inside iris ROI
            l_iris_d = float(np.linalg.norm(pts[469] - pts[471]))
            r_iris_d = float(np.linalg.norm(pts[474] - pts[476]))
            iris_ratio = 0.5 * (l_iris_d / (l_eye_w + 1e-6) + r_iris_d / (r_eye_w + 1e-6))

            if is_blink:
                self._ema_gx = None
                self._ema_gy = None
                return EyeLandmarkReading(
                    timestamp_s=timestamp_s,
                    detected=True,
                    gaze_x=raw_gx,
                    gaze_y=raw_gy,
                    pupil_proxy=0.0,
                    ear=ear,
                    is_blink=True,
                    confidence=0.1,
                    backend=self.backend,
                    is_proxy=True,
                )

            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            dc_l = _iris_dark_core_contrast(gray, l_iris_c, l_iris_d)
            dc_r = _iris_dark_core_contrast(gray, r_iris_c, r_iris_d)
            raw_pupil_proxy = float(iris_ratio * (1.0 + 0.30 * 0.5 * (dc_l + dc_r)))

            if self._ema_gx is None or self._ema_gy is None:
                self._ema_gx, self._ema_gy = raw_gx, raw_gy
            else:
                a = self.gaze_ema_alpha
                self._ema_gx = a * raw_gx + (1.0 - a) * self._ema_gx
                self._ema_gy = a * raw_gy + (1.0 - a) * self._ema_gy

            if self._ema_pupil is None:
                self._ema_pupil = raw_pupil_proxy
            else:
                ap = self.pupil_ema_alpha
                self._ema_pupil = ap * raw_pupil_proxy + (1.0 - ap) * self._ema_pupil

            return EyeLandmarkReading(
                timestamp_s=timestamp_s,
                detected=True,
                gaze_x=float(self._ema_gx),
                gaze_y=float(self._ema_gy),
                pupil_proxy=float(self._ema_pupil),
                ear=ear,
                is_blink=False,
                confidence=0.9,
                backend=self.backend,
                is_proxy=True,
            )

        if self._cascade is not None:
            import cv2  # type: ignore

            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]
            eyes = self._cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
            if len(eyes) == 0:
                return EyeLandmarkReading(timestamp_s, False, 0.5, 0.5, 0.0, 0.0, True, 0.0, self.backend, True)
            eyes = sorted(eyes, key=lambda b: b[2] * b[3], reverse=True)[:2]
            cx = float(np.mean([(ex + ew / 2.0) / w for (ex, ey, ew, eh) in eyes]))
            cy = float(np.mean([(ey + eh / 2.0) / h for (ex, ey, ew, eh) in eyes]))
            dark_ratios = []
            for (ex, ey, ew, eh) in eyes:
                roi = gray[ey:ey + eh, ex:ex + ew]
                if roi.size > 10:
                    dark_ratios.append(float(np.mean(roi < np.percentile(roi, 20))))
            proxy = float(np.mean(dark_ratios)) if dark_ratios else 0.0
            return EyeLandmarkReading(timestamp_s, True, float(np.clip(cx, 0, 1)), float(np.clip(cy, 0, 1)), proxy, 0.3, False, 0.65, self.backend, True)

        return EyeLandmarkReading(timestamp_s, False, 0.5, 0.5, 0.0, 0.0, True, 0.0, self.backend, True)

    def close(self) -> None:
        if self._mp_mesh is not None:
            try:
                self._mp_mesh.close()
            except Exception:
                pass
            self._mp_mesh = None
