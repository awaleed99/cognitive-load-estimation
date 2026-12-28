"""Train and score the High / Not high webcam model.

A webcam cannot see pupil size, so this model is trained only on what it can see: gaze movement and blinks of
real COLET recordings degraded to webcam quality (src/data/webcam_sim.py, 4 random sensors per person).
Scores come from 10-fold CV on unseen people; the saved model is then trained on everyone.
Writes models/checkpoints/webcam_two_level.joblib and results/tables/webcam_two_level_validation.json.
Runtime: about 1 minute on 4 CPU cores.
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

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data.colet_adapter import load_colet_recordings
from src.data.webcam_sim import SIM_CALIBRATION, WEBCAM_GAZE_GAIN, simulate_webcam
from src.inference.colet_stream import load_reference_priors, run_colet_stream_inference
from src.inference.predictor import PredictionResult

WIN, REST_SEC, FOLDS, DRAWS, SEED = 10.0, 3.0, 10, 4, 42
HIGH = 2
COLUMNS = list(load_reference_priors()["tab_col_order"])
FEATURES = [c for c in COLUMNS if "pupil" not in c]


class _FeatureRecorder:
    """Stands in for the model to capture exactly the features the live engine computes."""

    model_type = "gbdt"

    def __init__(self) -> None:
        self.rows = []

    def predict_tabular(self, tab):
        self.rows.append(np.array(tab))
        return PredictionResult(0, "Low", {"Low": 1.0, "Medium": 0.0, "High": 0.0}, 1.0, 0.0, "recorder")


def extract(job: tuple) -> list:
    sub, draw = job
    rec = load_colet_recordings(ROOT / "data" / "processed" / "colet", subject_filter=sub)[0][0]
    eye, out = rec.eye_df, []
    keep = [COLUMNS.index(c) for c in FEATURES]
    for k, blk in enumerate(rec.blocks):
        t0 = blk.start_time_s + (REST_SEC if k == 0 else 0.0)
        clip = eye[(eye["time"] >= t0) & (eye["time"] <= blk.end_time_s)]
        if clip["time"].iloc[-1] - clip["time"].iloc[0] < WIN + 0.1:
            continue
        cam = simulate_webcam(clip, np.random.default_rng([SEED, int(sub.split("-")[1]), draw]))  # one camera per person and draw
        r = _FeatureRecorder()
        run_colet_stream_inference(cam, [], r, WIN, is_proxy=True, normalization_mode="reference_calibrated",
                                   calibration=SIM_CALIBRATION, gaze_gain=WEBCAM_GAZE_GAIN)
        if r.rows:
            out.append((sub, blk.block_name, blk.label, np.array(r.rows)[:, keep]))
    return out


def fit(tasks: list) -> HistGradientBoostingClassifier:
    x = np.vstack([t[3] for t in tasks])
    y = np.concatenate([[int(t[2] == HIGH)] * len(t[3]) for t in tasks])
    w = np.concatenate([[1.0 / len(t[3])] * len(t[3]) for t in tasks])  # a long task must not count more
    for c in (0, 1):
        w[y == c] /= w[y == c].sum()
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, random_state=SEED
    ).fit(x, y, sample_weight=w / w.mean())


def run_fold(args: tuple) -> list:
    k, tasks = args
    held_out = set(sorted({t[0] for t in tasks})[k::FOLDS])
    model = fit([t for t in tasks if t[0] not in held_out])
    return [(t[2], model.predict_proba(t[3])[:, 1]) for t in tasks if t[0] in held_out]


def score(preds: list, windows: int | None) -> dict:
    used = [(y, p[:windows].mean() > 0.5) for y, p in preds if windows is None or len(p) >= windows]
    y, said_high = np.array([u[0] for u in used]), np.array([u[1] for u in used])
    return {
        "accuracy": round(float(np.mean((y == HIGH) == said_high)), 4),
        "always_one_answer_accuracy": round(float(max(np.mean(y == HIGH), np.mean(y != HIGH))), 4),
        "high_recognised": round(float(said_high[y == HIGH].mean()), 4),
        "not_high_recognised": {n: round(float(1 - said_high[y == i].mean()), 4) for i, n in enumerate(("Low", "Medium"))},
    }


def main() -> None:
    jobs = [(f"colet-{i:02d}", d) for i in range(1, 48) for d in range(DRAWS)]
    with Pool(max(1, min(4, os.cpu_count() or 1))) as pool:
        tasks = [t for part in pool.map(extract, jobs, chunksize=4) for t in part]
        preds = [p for part in pool.map(run_fold, [(k, tasks) for k in range(FOLDS)], chunksize=1) for p in part]
    res = {
        "protocol": f"{FOLDS}-fold subject-independent CV, COLET v3 degraded to webcam quality, {DRAWS} random sensors per person",
        "first_estimate_10s": score(preds, 1), "after_20s": score(preds, 11), "whole_task": score(preds, None),
    }
    (ROOT / "results" / "tables" / "webcam_two_level_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    joblib.dump({"model": fit(tasks), "features": FEATURES}, ROOT / "models" / "checkpoints" / "webcam_two_level.joblib", compress=3)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
