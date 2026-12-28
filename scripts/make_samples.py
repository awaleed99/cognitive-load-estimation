"""Make the bundled samples (eye_tracking_csv, eye_videos and upload_videos in samples/) from real COLET v3 measurements.

Each sample is 3 s of the participant's resting start of Task 1 (the baseline), then 27 s of one task.
The CSVs hold the recorded values. In the videos the eye is drawn; its pupil size, gaze and blinks are the recorded ones. Needs ffmpeg with libx264.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd

from src.data.colet_adapter import load_colet_recordings
from src.data.eye_video import EYE_RADIUS_MM, FOV_X_DEG, FOV_Y_DEG, IRIS_DIAMETER_MM, REST_SEC, recording_frames

PARTICIPANT = "colet-25"  # one of 5 people whose three clips are also classified correctly by models that never saw them
UPLOAD_PARTICIPANT = "colet-10"  # chosen by the same rule
TASK_SEC, FPS = 27.0, 50
CSV_COLUMNS = ["time", "pupil_size", "x_coordinate", "y_coordinate", "confidence"]
SAMPLES = {"low": "task-1", "medium": "task-2", "high": "task-3"}


def sample_clip(eye: pd.DataFrame, blocks: list, task: str) -> pd.DataFrame:
    first = blocks[0].start_time_s
    blk = next(b for b in blocks if b.block_name == task)
    start = blk.start_time_s + (REST_SEC if blk is blocks[0] else 0.0)
    rest = eye[(eye["time"] >= first) & (eye["time"] < first + REST_SEC)].copy()
    work = eye[(eye["time"] >= start) & (eye["time"] < min(start + TASK_SEC, blk.end_time_s))].copy()
    rest["time"] -= first
    work["time"] += REST_SEC - start
    return pd.concat([rest, work], ignore_index=True)


class ColorEye:
    """Colour illustration of an eye: same measurements as `render_eye_frame`, different look."""

    W, H, PX_MM = 640, 480, 14.0

    def __init__(self) -> None:
        w, h, rng = self.W, self.H, np.random.default_rng(3)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
        shade = 1.0 - 0.22 * np.clip(u**2 + v**2, 0, 1.5)
        grain = cv2.GaussianBlur(rng.normal(0, 6, (h, w)).astype(np.float32), (0, 0), 1.5)
        self.skin = np.clip(np.array([150, 182, 226], np.float32) * shade[..., None] + grain[..., None], 0, 255).astype(np.uint8)
        c, self.ax = (w // 2, h // 2), (270, 142)
        cv2.ellipse(self.skin, (c[0], c[1] - 14), (292, 172), 0, 195, 345, (105, 135, 185), 3, cv2.LINE_AA)
        cv2.ellipse(self.skin, (c[0], c[1] - 150), (285, 60), 0, 195, 345, (60, 80, 110), 20, cv2.LINE_AA)
        self.closed = self.skin.copy()
        self._lashes(self.closed, (270, 70), 1)
        cv2.ellipse(self.closed, c, (270, 70), 0, 0, 180, (45, 55, 80), 5, cv2.LINE_AA)
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, c, self.ax, 0, 0, 360, 255, -1, cv2.LINE_AA)
        self.mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None].astype(np.float32) / 255
        # Eyeball texture, twice the frame size so that it can move under the lids
        yy, xx = np.mgrid[0 : 2 * h, 0 : 2 * w].astype(np.float32)
        dx, dy = xx - w, yy - h
        rad, ang = np.hypot(dx, dy), np.arctan2(dy, dx)
        ball = np.full((2 * h, 2 * w, 3), (232, 236, 240), np.float32)
        r_iris = IRIS_DIAMETER_MM * self.PX_MM / 2
        fibres = 12 * np.sin(38 * ang + 2 * np.sin(5 * ang)) + 8 * np.sin(71 * ang)
        iris = np.array([190, 140, 80], np.float32) + fibres[..., None] - 25 * np.clip(rad / r_iris, 0, 1)[..., None] ** 6
        a = np.clip(r_iris - rad + 0.5, 0, 1)[..., None]
        self.ball = np.clip(ball * (1 - a) + iris * a, 0, 255).astype(np.uint8)

    def _lashes(self, img: np.ndarray, ax: tuple, sign: int) -> None:
        for deg in range(20, 161, 7):
            t = np.radians(deg)
            x, y = self.W / 2 + ax[0] * np.cos(t), self.H / 2 + sign * ax[1] * np.sin(t)
            tip = (round(x + 30 * np.cos(t)), round(y + sign * 34 * np.sin(t)))
            cv2.line(img, (round(x), round(y)), tip, (45, 55, 80), 3, cv2.LINE_AA)

    def __call__(self, pupil_mm: float, gaze_x: float, gaze_y: float, closed: bool) -> np.ndarray:
        if closed:
            return self.closed
        dx = EYE_RADIUS_MM * self.PX_MM * np.sin(np.radians((gaze_x - 0.5) * FOV_X_DEG))
        dy = EYE_RADIUS_MM * self.PX_MM * np.sin(np.radians((gaze_y - 0.5) * FOV_Y_DEG))
        ball = cv2.warpAffine(self.ball, np.float32([[1, 0, dx - self.W / 2], [0, 1, dy - self.H / 2]]), (self.W, self.H))
        cx, cy, rad = self.W / 2 + dx, self.H / 2 + dy, pupil_mm * self.PX_MM / 2
        for x, y, r_px, col in ((cx, cy, rad, (14, 12, 12)), (cx - 0.42 * rad, cy - 0.42 * rad, 0.2 * rad, (250, 250, 250))):
            cv2.circle(ball, (round(x * 32), round(y * 32)), round(r_px * 32), col, -1, cv2.LINE_AA, 5)
        img = (ball * self.mask + self.skin * (1 - self.mask)).astype(np.uint8)
        self._lashes(img, self.ax, -1)
        cv2.ellipse(img, (self.W // 2, self.H // 2), self.ax, 0, 180, 360, (45, 55, 80), 7, cv2.LINE_AA)
        return img


def write_video(frames: list, path: Path) -> None:
    h, w = frames[0].shape[:2]
    fmt = "gray" if frames[0].ndim == 2 else "bgr24"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-metadata", "comment=Illustration drawn from COLET v3 measurements (CC-BY-4.0)", str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def main() -> None:
    out, csv_out = ROOT / "samples" / "eye_videos", ROOT / "samples" / "eye_tracking_csv"
    out.mkdir(parents=True, exist_ok=True)
    csv_out.mkdir(parents=True, exist_ok=True)
    rec = load_colet_recordings(ROOT / "data" / "processed" / "colet", subject_filter=PARTICIPANT)[0][0]
    for name, task in SAMPLES.items():
        clip = sample_clip(rec.eye_df, rec.blocks, task)
        clip[CSV_COLUMNS].round(4).to_csv(csv_out / f"{name}.csv", index=False, lineterminator="\n")
        frames = [g for _, g in recording_frames(clip, FPS)]
        write_video(frames, out / f"{name}.mp4")
        print(name, len(frames) / FPS, "s")

    up_out, eye = ROOT / "samples" / "upload_videos", ColorEye()
    up_out.mkdir(parents=True, exist_ok=True)
    rec = load_colet_recordings(ROOT / "data" / "processed" / "colet", subject_filter=UPLOAD_PARTICIPANT)[0][0]
    for name, task in SAMPLES.items():
        clip = sample_clip(rec.eye_df, rec.blocks, task)
        write_video([g for _, g in recording_frames(clip, FPS, eye)], up_out / f"{name}.mp4")


if __name__ == "__main__":
    main()
