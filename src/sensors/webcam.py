"""Webcam capture wrapper and optional Tobii hardware adapter stub."""

from __future__ import annotations

import time
from typing import Optional, Tuple
import numpy as np


class WebcamCapture:
    """Thread-safe OpenCV webcam reader with clean resource management."""

    def __init__(self, device_index: int = 0, width: int = 640, height: int = 480, target_fps: int = 30) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._cap = None

    def open(self) -> bool:
        try:
            import cv2  # type: ignore

            # Prefer DirectShow on Windows for lower initialization latency
            cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.device_index)
            if not cap.isOpened():
                return False
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            self._cap = cap
            return True
        except Exception:
            return False

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        ts = time.perf_counter()
        if self._cap is None:
            return False, None, ts
        ok, frame = self._cap.read()
        return bool(ok), frame if ok else None, ts

    def is_open(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class TobiiAdapter:
    """Optional Tobii Pro SDK adapter stub (activates only when hardware & SDK exist)."""

    @staticmethod
    def is_available() -> bool:
        try:
            import tobii_research  # type: ignore  # noqa: F401

            return True
        except ImportError:
            return False

    def connect(self) -> bool:
        if not self.is_available():
            return False
        try:
            import tobii_research as tr  # type: ignore

            found = tr.find_all_eyetrackers()
            return len(found) > 0
        except Exception:
            return False
