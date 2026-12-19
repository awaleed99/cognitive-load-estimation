"""Eye-landmark detection via MediaPipe Face Mesh with safe OpenCV fallback.

IMPORTANT SCIENTIFIC NOTE:
Standard RGB webcams CANNOT measure physical pupil diameter in millimeters
with the precision of an infrared eye tracker (e.g., Pupil Labs Core / Tobii).
All iris/pupil measurements produced by this module are explicitly flagged
as `is_proxy=True` (iris-ratio / gaze-position proxies).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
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


class EyeLandmarkDetector:
    """Detects gaze position proxy, iris-width proxy, and EAR blink state."""

    def __init__(self, ear_blink_threshold: float = 0.21) -> None:
        self.ear_blink_threshold = ear_blink_threshold
        self.backend = "none"
        self._mp_mesh = None
        self._cascade = None
        self._init_backend()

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
        """Extract normalized gaze/iris proxy and blink indicator from one BGR frame."""
        if self._mp_mesh is not None:
            import cv2  # type: ignore

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self._mp_mesh.process(rgb)
            if not res.multi_face_landmarks:
                return EyeLandmarkReading(timestamp_s, False, 0.5, 0.5, 0.0, 0.0, True, 0.0, self.backend, True)

            lm = res.multi_face_landmarks[0].landmark
            h, w = frame_bgr.shape[:2]
            pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

            ear_l = _compute_ear(pts, LEFT_EYE_EAR)
            ear_r = _compute_ear(pts, RIGHT_EYE_EAR)
            ear = 0.5 * (ear_l + ear_r)
            is_blink = ear < self.ear_blink_threshold

            # Iris center normalized inside eye bounding box -> rough gaze proxy [0, 1]
            l_outer, l_inner = pts[33], pts[133]
            r_inner, r_outer = pts[362], pts[263]
            l_iris_c = pts[468]
            r_iris_c = pts[473]

            l_rx = (l_iris_c[0] - l_outer[0]) / (l_inner[0] - l_outer[0] + 1e-6)
            r_rx = (r_iris_c[0] - r_inner[0]) / (r_outer[0] - r_inner[0] + 1e-6)
            gaze_x = float(np.clip(0.5 * (l_rx + r_rx), 0.0, 1.0))

            l_mid_y = 0.5 * (pts[159][1] + pts[145][1])
            r_mid_y = 0.5 * (pts[386][1] + pts[374][1])
            l_ry = 0.5 + (l_iris_c[1] - l_mid_y) / (np.linalg.norm(pts[159] - pts[145]) * 2.0 + 1e-6)
            r_ry = 0.5 + (r_iris_c[1] - r_mid_y) / (np.linalg.norm(pts[386] - pts[374]) * 2.0 + 1e-6)
            gaze_y = float(np.clip(0.5 * (l_ry + r_ry), 0.0, 1.0))

            # Relative iris-diameter-to-eye-width proxy (scale-invariant, NOT mm pupil diameter)
            l_iris_d = np.linalg.norm(pts[469] - pts[471])
            r_iris_d = np.linalg.norm(pts[474] - pts[476])
            l_eye_w = np.linalg.norm(l_inner - l_outer)
            r_eye_w = np.linalg.norm(r_outer - r_inner)
            pupil_proxy = float(0.5 * (l_iris_d / (l_eye_w + 1e-6) + r_iris_d / (r_eye_w + 1e-6)))

            # If closed eyelid, mark pupil proxy zero and low confidence
            conf = 0.1 if is_blink else 0.9
            if is_blink:
                pupil_proxy = 0.0
            return EyeLandmarkReading(
                timestamp_s=timestamp_s,
                detected=True,
                gaze_x=gaze_x,
                gaze_y=gaze_y,
                pupil_proxy=pupil_proxy,
                ear=ear,
                is_blink=is_blink,
                confidence=conf,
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
            # Use up to 2 largest eye boxes for rough center/radius proxy
            eyes = sorted(eyes, key=lambda b: b[2] * b[3], reverse=True)[:2]
            cx = float(np.mean([(ex + ew / 2.0) / w for (ex, ey, ew, eh) in eyes]))
            cy = float(np.mean([(ey + eh / 2.0) / h for (ex, ey, ew, eh) in eyes]))
            # Rough relative pupil proxy from darkest quantile intensity ratio inside eye ROI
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
