"""Subject-independent accuracy of each dashboard input path, using the app's own inference engine.

The headline LOSO numbers only cover full-session replay. Short uploads and the webcam use a
different (baseline-calibrated) normalization, so they are scored here separately:
  replay      full 4-task infrared session, normalized over the whole session
  short_clip  one infrared task at a time, normalized to a 3 s resting baseline
  webcam_sim  one task at a time, degraded to webcam quality (src/data/webcam_sim.py)
  eye_video   short_clip drawn as an eye video and measured back from the images (src/data/eye_video.py)
Models (one PatchTST seed + GBDT) are trained on replay inputs of other people only, 10-fold.
Writes results/tables/input_path_validation.json and participant_results.csv (replay, per person). Runtime: about 9 minutes on 4 CPU cores.
"""

from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.data.colet_adapter import load_colet_recordings
from src.data.dataset_loader import CLASS_NAMES
from src.data.eye_video import measure_frames, recording_frames
from src.data.webcam_sim import SIM_CALIBRATION, WEBCAM_GAZE_GAIN, simulate_webcam
from src.evaluation.metrics import compute_classification_metrics
from src.inference.colet_stream import run_colet_stream_inference
from src.inference.predictor import PredictionResult
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig
from src.models.patchtst import PatchTSTConfig
from src.models.trainer import TrainConfig, predict_proba_torch, train_patchtst
from src.sensors.calibration import CalibrationResult

torch.set_num_threads(1)
WIN, FOLDS, SEED, REST_SEC = 10.0, 10, 42, 3.0
PATHS = ("replay", "short_clip", "webcam_sim", "eye_video")
REF = json.loads((ROOT / "models" / "checkpoints" / "patchtst_colet_v2_10s_z.json").read_text(encoding="utf-8"))
DATA: dict = {}


class _InputRecorder:
    """Stands in for the predictor to capture exactly what the live engine feeds the model."""

    model_type = "hybrid_ensemble"

    def __init__(self) -> None:
        self.seq, self.tab = [], []

    def predict_hybrid(self, seq, tab):
        self.seq.append(np.array(seq))
        self.tab.append(np.array(tab))
        return PredictionResult(0, "Low", {"Low": 1.0, "Medium": 0.0, "High": 0.0}, 1.0, 0.0, "recorder")


def extract(sub: str):
    rec = load_colet_recordings(ROOT / "data" / "processed" / "colet", subject_filter=sub)[0][0]
    eye, rng = rec.eye_df, np.random.default_rng(SEED + int(sub.split("-")[1]))
    r = _InputRecorder()
    sdf, _ = run_colet_stream_inference(eye, rec.blocks, r, WIN, normalization_mode="subject_session")
    label = {n: i for i, n in enumerate(CLASS_NAMES)}
    out = {"replay": (np.array(r.seq), np.array(r.tab), sdf["ground_truth"].map(label).to_numpy(), sdf["task_block"].to_numpy())}

    good = eye[(eye["pupil_size"] > 1.2) & (eye["confidence"] > 0.5)]
    rest = good[good["time"] <= rec.blocks[0].start_time_s + REST_SEC]
    base = (rest if len(rest) >= 20 else good.iloc[:200])["pupil_size"].median()
    cal = CalibrationResult(float(base), 0.1, (0.0, 1.0), (0.0, 1.0), 50, True)
    for path in PATHS[1:]:
        cam = path == "webcam_sim"
        seqs, tabs, ys, trials = [], [], [], []
        for k, blk in enumerate(rec.blocks):
            t0 = blk.start_time_s + (REST_SEC if k == 0 else 0.0)  # never score the calibration seconds
            clip = eye[(eye["time"] >= t0) & (eye["time"] <= blk.end_time_s)]
            if len(clip) < 50 or clip["time"].iloc[-1] - clip["time"].iloc[0] < WIN + 0.1:
                continue
            clip_cal = SIM_CALIBRATION if cam else cal
            if cam:
                clip = simulate_webcam(clip, rng)
            elif path == "eye_video":
                clip = measure_frames(recording_frames(clip))[0]
            r = _InputRecorder()
            run_colet_stream_inference(
                clip, [], r, WIN, is_proxy=cam,
                normalization_mode="reference_calibrated",
                calibration=clip_cal, gaze_gain=WEBCAM_GAZE_GAIN,
            )
            seqs += r.seq
            tabs += r.tab
            ys += [blk.label] * len(r.seq)
            trials += [blk.block_name] * len(r.seq)
        out[path] = (np.array(seqs), np.array(tabs), np.array(ys), np.array(trials))
    return sub, out


def run_fold(k: int):
    subs = sorted(DATA)
    test = subs[k::FOLDS]
    tr = [s for s in subs if s not in test]
    val = [tr[(k * 3 + j) % len(tr)] for j in range(5)]
    cat = lambda ss: tuple(np.concatenate([DATA[s]["replay"][i] for s in ss]) for i in range(3))
    full, a, v = cat(tr), cat([s for s in tr if s not in val]), cat(val)
    gb = GBDTBaseline(GBDTConfig(min_samples_leaf=15, random_state=SEED)).fit(full[1], full[2])
    t_cfg = TrainConfig(**{**REF["train_config"], "seed": SEED + k, "device": "cpu"})
    net, sc, _, _ = train_patchtst(a[0], a[2], v[0], v[2], PatchTSTConfig(**REF["model_config"]), t_cfg)
    return [
        ((s, p), 0.5 * gb.predict_proba(DATA[s][p][1]) + 0.5 * predict_proba_torch(net, DATA[s][p][0], sc, device="cpu"))
        for s in test for p in PATHS
    ]


def summarize(path: str, oof: dict) -> dict:
    y, p, ty, tp = [], [], [], []
    for s in sorted(DATA):
        _, _, ys, tr = DATA[s][path]
        y.append(ys)
        p.append(oof[(s, path)])
        for b in np.unique(tr):
            ty.append(ys[tr == b][0])
            tp.append(oof[(s, path)][tr == b].mean(0))
    out = {}
    for name, yy, pp in (("window", np.concatenate(y), np.concatenate(p)), ("trial", np.array(ty), np.array(tp))):
        m = compute_classification_metrics(yy, pp.argmax(1), CLASS_NAMES)
        out[name] = {
            "n": int(len(yy)), "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
            "recall": {c: round(m["per_class"][c]["recall"], 4) for c in CLASS_NAMES},
            "always_high_accuracy": round(float(np.mean(yy == 2)), 4),
        }
    return out


def participant_table(oof: dict) -> pd.DataFrame:
    """Held-out replay result of every participant: one label per task plus the whole recording."""
    rows = []
    for s in sorted(DATA):
        _, _, ys, tr = DATA[s]["replay"]
        tasks = np.unique(tr)
        probs = np.array([oof[(s, "replay")][tr == b].mean(0) for b in tasks])
        row = {"participant": s}
        row.update({f"task_{b.split('-')[1]}": CLASS_NAMES[int(p.argmax())] for b, p in zip(tasks, probs)})
        row["whole_recording"] = CLASS_NAMES[int(probs.mean(0).argmax())]
        row["tasks_correct"] = int(sum(p.argmax() == ys[tr == b][0] for b, p in zip(tasks, probs)))
        row["tasks_scored"] = len(tasks)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    subs = [f"colet-{i:02d}" for i in range(1, 48)]
    workers = max(1, min(4, os.cpu_count() or 1))
    with Pool(workers) as pool:
        DATA.update(dict(pool.imap_unordered(extract, subs)))
    with Pool(workers, initializer=DATA.update, initargs=(dict(DATA),)) as pool:
        oof = dict(x for fold in pool.map(run_fold, range(FOLDS), chunksize=1) for x in fold)
    res = {"protocol": "10-fold subject-independent CV, COLET v3, app inference engine, 1 PatchTST seed + GBDT",
           **{p: summarize(p, oof) for p in PATHS}}
    (ROOT / "results" / "tables" / "input_path_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    participant_table(oof).to_csv(ROOT / "results" / "tables" / "participant_results.csv", index=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
