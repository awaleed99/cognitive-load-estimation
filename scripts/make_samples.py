"""Make the bundled samples (samples/eye_tracking_csv and samples/eye_videos) from real COLET v3 measurements.

Each sample is 3 s of the participant's resting start of Task 1 (the baseline), then 27 s of one task.
The CSVs hold the recorded values. In the videos the eye is drawn; its pupil size, gaze and blinks are the recorded ones. Needs ffmpeg with libx264.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.colet_adapter import load_colet_recordings
from src.data.eye_video import REST_SEC, recording_frames

PARTICIPANT = "colet-25"  # one of 5 people whose three clips are also classified correctly by models that never saw them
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


def main() -> None:
    out, csv_out = ROOT / "samples" / "eye_videos", ROOT / "samples" / "eye_tracking_csv"
    out.mkdir(parents=True, exist_ok=True)
    csv_out.mkdir(parents=True, exist_ok=True)
    rec = load_colet_recordings(ROOT / "data" / "processed" / "colet", subject_filter=PARTICIPANT)[0][0]
    for name, task in SAMPLES.items():
        clip = sample_clip(rec.eye_df, rec.blocks, task)
        clip[CSV_COLUMNS].round(4).to_csv(csv_out / f"{name}.csv", index=False, lineterminator="\n")
        frames = [g for _, g in recording_frames(clip, FPS)]
        h, w = frames[0].shape
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(FPS),
               "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")]
        subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
        print(name, len(frames) / FPS, "s")


if __name__ == "__main__":
    main()
