"""OpenNeuro ds007169 (n-back) and ds007262 (arithmetic) BIDS pupil loader.

Loads only eye-tracking/pupillometry and task-event markers (EEG/ECG are
deliberately excluded to respect Project Pack 8 scope boundaries).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


CLASS_NAMES = ["Low", "Medium", "High"]


@dataclass
class TaskBlock:
    subject_id: str
    block_name: str
    raw_level: str
    label: int  # 0=Low, 1=Medium, 2=High
    start_time_s: float
    end_time_s: float
    is_tutorial: bool = False
    mean_accuracy: Optional[float] = None


@dataclass
class SubjectRecording:
    subject_id: str
    eye_df: pd.DataFrame          # Aligned to EEG/events time base (`time` column)
    events_df: pd.DataFrame
    blocks: List[TaskBlock]
    baseline_interval: Optional[Tuple[float, float]]
    sampling_freq_hz: float
    demographics: Dict[str, object]


def _align_pupil_columns(pupil_path: Path, eyetrack_json_path: Path) -> tuple[pd.DataFrame, float, float]:
    """Read headerless BIDS *_pupil.tsv using column schema from *_eyetrack.json."""
    with open(eyetrack_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    cols = meta["Columns"]
    start_time = float(meta.get("StartTime", 0.0))
    fs_hz = float(meta.get("SamplingFrequency", 249.1))
    df = pd.read_csv(pupil_path, sep="\t", header=None, names=cols, na_values=["n/a", "NaN"])
    # Align eye-tracking stream time onto events.tsv onset time axis via StartTime
    df["time_stream"] = df["time"]
    df["time"] = df["time"] + start_time
    return df, fs_hz, start_time


def _map_nback_level(level: str, mode: str = "nback_3class_v1") -> Optional[int]:
    """Map n-back difficulty level into 3 cognitive load classes (0=Low, 1=Medium, 2=High)."""
    lvl = str(level).strip().lower()
    if mode == "nback_3class_v1":
        # 1-back -> Low, 2-back -> Medium, 3-back & 4-back -> High
        if lvl in ("1", "1-back", "1_back"):
            return 0
        if lvl in ("2", "2-back", "2_back"):
            return 1
        if lvl in ("3", "3-back", "3_back", "4", "4-back", "4_back"):
            return 2
        return None
    if mode == "nback_1_2_4":
        # Strictly separated difficulties: 1-back=Low, 2-back=Medium, 4-back=High
        if lvl in ("1", "1-back", "1_back"):
            return 0
        if lvl in ("2", "2-back", "2_back"):
            return 1
        if lvl in ("4", "4-back", "4_back"):
            return 2
        return None
    if mode == "nback_base_2_4":
        # Baseline fixation=Low, 1/2-back=Medium, 3/4-back=High
        if lvl in ("baseline", "fixation"):
            return 0
        if lvl in ("1", "1-back", "1_back", "2", "2-back", "2_back"):
            return 1
        if lvl in ("3", "3-back", "3_back", "4", "4-back", "4_back"):
            return 2
        return None
    if mode == "nback_base_1_34":
        # Baseline=Low, 1/2-back? No, baseline=0, 1-back=0? Kept configurable for ablation
        if lvl in ("baseline", "fixation", "1", "1-back", "1_back"):
            return 0
        if lvl in ("2", "2-back", "2_back"):
            return 1
        if lvl in ("3", "3-back", "3_back", "4", "4-back", "4_back"):
            return 2
        return None
    raise ValueError(f"Unknown class_mapping_mode: {mode}")


def extract_nback_blocks(
    subject_id: str,
    events_df: pd.DataFrame,
    class_mapping_mode: str = "nback_3class_v1",
    include_tutorial: bool = False,
) -> tuple[List[TaskBlock], Optional[Tuple[float, float]]]:
    """Parse task-nback_events.tsv into clean labeled cognitive-load blocks."""
    ev = events_df[events_df["marker_stream"] == "n-backMarkers"].copy() if "marker_stream" in events_df.columns else events_df.copy()
    ev = ev.sort_values("onset").reset_index(drop=True)

    # Identify baseline / fixation interval (used strictly for causal baseline normalization)
    baseline_interval: Optional[Tuple[float, float]] = None
    t_types = ev["trial_type"].astype(str).str.lower()
    marker_col = ev["marker"].astype(str).str.lower() if "marker" in ev.columns else pd.Series([""] * len(ev), index=ev.index)

    # Look for explicit fixation/baseline start/end markers, or pre-tutorial 60 s fixation window
    fix_starts = ev[t_types.str.contains("fixation|baseline") | marker_col.str.contains("fixation|baseline")]
    if not fix_starts.empty:
        start_onsets = fix_starts["onset"].to_numpy(dtype=np.float64)
        b_start = float(start_onsets[0])
        if len(fix_starts) >= 2 and (start_onsets[-1] - start_onsets[0]) > 20.0:
            b_end = float(start_onsets[-1])
        else:
            later = ev[(ev["onset"] > b_start + 15.0) & (~t_types.str.contains("dropped|fixation|baseline"))]
            b_end = float(later["onset"].iloc[0]) if not later.empty else b_start + 60.0
        if b_end - b_start >= 10.0:
            baseline_interval = (b_start, min(b_end, b_start + 60.0))
    else:
        # ds007169 protocol: 60 s fixation precedes the first tutorial trial right after started_tutorial_n_back
        tut_start = ev[t_types.str.contains("started_tutorial")]
        first_trial = ev[ev["nback_level"].notna()] if "nback_level" in ev.columns else pd.DataFrame()
        if not tut_start.empty and not first_trial.empty:
            b_start = float(tut_start["onset"].iloc[0])
            b_end = float(first_trial["onset"].min()) - 6.5  # exclude 6 s instruction screen
            if b_end - b_start >= 15.0:
                baseline_interval = (b_start, min(b_end, b_start + 60.0))

    blocks: List[TaskBlock] = []

    # Optional baseline as class 0 if mapping mode includes baseline
    if baseline_interval is not None:
        base_lbl = _map_nback_level("baseline", class_mapping_mode)
        if base_lbl is not None:
            blocks.append(
                TaskBlock(
                    subject_id=subject_id,
                    block_name="baseline",
                    raw_level="baseline",
                    label=base_lbl,
                    start_time_s=baseline_interval[0],
                    end_time_s=baseline_interval[1],
                    is_tutorial=False,
                )
            )

    # Group contiguous non-tutorial (or tutorial) trials sharing the same nback_level
    if "nback_level" not in ev.columns:
        return blocks, baseline_interval

    trial_ev = ev[ev["nback_level"].notna()].copy()
    if trial_ev.empty:
        return blocks, baseline_interval

    # Determine tutorial flag cleanly
    if "istutorial" in trial_ev.columns:
        is_tut = trial_ev["istutorial"].astype(str).str.lower().isin(["true", "1", "yes"])
    else:
        is_tut = pd.Series(False, index=trial_ev.index)

    if not include_tutorial:
        trial_ev = trial_ev[~is_tut].copy()
        is_tut = pd.Series(False, index=trial_ev.index)

    trial_ev = trial_ev.sort_values("onset").reset_index(drop=True)
    if trial_ev.empty:
        return blocks, baseline_interval

    levels = trial_ev["nback_level"].astype(str).str.replace(".0", "", regex=False).tolist()
    onsets = trial_ev["onset"].to_numpy(dtype=np.float64)
    tut_list = trial_ev["istutorial"].astype(str).str.lower().isin(["true", "1", "yes"]).tolist() if "istutorial" in trial_ev.columns else [False] * len(levels)
    accs = pd.to_numeric(trial_ev["response_accuracy"], errors="coerce").to_numpy(dtype=np.float64) if "response_accuracy" in trial_ev.columns else np.full(len(levels), np.nan)

    # Segment contiguous runs with same level and gap <= 15 s (handles 6s instruction screens)
    i = 0
    while i < len(levels):
        lvl = levels[i]
        tut_flag = tut_list[i]
        j = i + 1
        while j < len(levels) and levels[j] == lvl and tut_list[j] == tut_flag and (onsets[j] - onsets[j - 1]) < 15.0:
            j += 1
        mapped = _map_nback_level(lvl, class_mapping_mode)
        if mapped is not None and (j - i) >= 5:
            # Each trial spans ~1.7 s (1.0 s stimulus + 0.7 s blank)
            b_start = float(onsets[i])
            b_end = float(onsets[j - 1] + 1.7)
            valid_acc = accs[i:j]
            mean_acc = float(np.nanmean(valid_acc)) if np.any(np.isfinite(valid_acc)) else None
            blocks.append(
                TaskBlock(
                    subject_id=subject_id,
                    block_name=f"{'tut_' if tut_flag else ''}{lvl}-back",
                    raw_level=f"{lvl}-back",
                    label=mapped,
                    start_time_s=b_start,
                    end_time_s=b_end,
                    is_tutorial=tut_flag,
                    mean_accuracy=mean_acc,
                )
            )
        i = j

    return blocks, baseline_interval


def load_ds007169(
    root: str | Path = "data/raw/ds007169",
    class_mapping_mode: str = "nback_3class_v1",
    include_tutorial: bool = False,
    only_included: bool = True,
) -> List[SubjectRecording]:
    """Load all QC-passed OpenNeuro ds007169 subjects' eye-tracking & task blocks."""
    root_path = Path(root)
    participants_path = root_path / "participants.tsv"
    if not participants_path.exists():
        raise FileNotFoundError(f"participants.tsv not found at {participants_path}")
    p_df = pd.read_csv(participants_path, sep="\t")

    recordings: List[SubjectRecording] = []
    for _, row in p_df.iterrows():
        sub = str(row["participant_id"])
        inc = str(row.get("analysis_included", "true")).lower() == "true"
        if only_included and not inc:
            continue
        pupil_tsv = root_path / sub / "pupil" / f"{sub}_task-nback_pupil.tsv"
        eyetrack_json = root_path / sub / "pupil" / f"{sub}_task-nback_eyetrack.json"
        events_tsv = root_path / sub / "eeg" / f"{sub}_task-nback_events.tsv"
        if not (pupil_tsv.exists() and eyetrack_json.exists() and events_tsv.exists()):
            continue

        eye_df, fs_hz, _ = _align_pupil_columns(pupil_tsv, eyetrack_json)
        events_df = pd.read_csv(events_tsv, sep="\t", na_values=["n/a", "NaN"])
        blocks, baseline_iv = extract_nback_blocks(
            subject_id=sub,
            events_df=events_df,
            class_mapping_mode=class_mapping_mode,
            include_tutorial=include_tutorial,
        )
        # Fallback baseline: first 30s before first task block if no explicit marker found
        if baseline_iv is None and blocks:
            first_start = min(b.start_time_s for b in blocks)
            t0 = float(eye_df["time"].min())
            if first_start - t0 >= 15.0:
                baseline_iv = (t0, min(first_start - 2.0, t0 + 60.0))

        demo = {
            "age": row.get("age", None),
            "sex": row.get("sex", None),
            "handedness": row.get("handedness", None),
            "data_quality_overall": row.get("data_quality_overall", None),
        }
        recordings.append(
            SubjectRecording(
                subject_id=sub,
                eye_df=eye_df,
                events_df=events_df,
                blocks=blocks,
                baseline_interval=baseline_iv,
                sampling_freq_hz=fs_hz,
                demographics=demo,
            )
        )
    return recordings
