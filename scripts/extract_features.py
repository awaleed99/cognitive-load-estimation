"""Extract and persist preprocessed feature CSV and sequence tensors for 1s and 3s windows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset_loader import load_ds007169
from src.data.dataset_adapter import build_windowed_dataset_from_recordings, save_windowed_dataset
from src.data.preprocessing import PreprocessConfig
from src.features.extraction import FEATURE_DICTIONARY
from src.utils.visualization import plot_feature_distributions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument("--mapping", default=None, help="Override class_mapping_mode")
    parser.add_argument("--windows", nargs="+", type=float, default=None, help="Window sizes in seconds (e.g. 1.0 3.0)")
    parser.add_argument("--stride", type=float, default=None)
    parser.add_argument("--include-tutorial", action="store_true")
    parser.add_argument("--tag-suffix", default="")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mapping_mode = args.mapping or cfg["dataset"]["class_mapping_mode"]
    windows = args.windows or cfg["windowing"]["ablation_windows_sec"]
    stride_sec = args.stride or cfg["windowing"]["stride_sec"]
    inc_tut = args.include_tutorial or cfg["dataset"].get("include_tutorial", False)

    print(f"Loading ds007169 | mapping={mapping_mode} | include_tutorial={inc_tut}")
    recs = load_ds007169(
        root=ROOT / cfg["dataset"]["root"],
        class_mapping_mode=mapping_mode,
        include_tutorial=inc_tut,
    )
    print(f"Loaded {len(recs)} subjects.")

    pcfg = PreprocessConfig(
        target_fs_hz=cfg["dataset"]["target_fs_hz"],
        min_confidence=cfg["preprocessing"]["blink_confidence_threshold"],
        pupil_velocity_mad_multiplier=cfg["preprocessing"]["pupil_velocity_mad_multiplier"],
        max_interp_gap_sec=cfg["preprocessing"]["max_interp_gap_sec"],
        savgol_window_sec=cfg["preprocessing"]["savgol_window_sec"],
        savgol_polyorder=cfg["preprocessing"]["savgol_polyorder"],
    )

    # Export feature dictionary CSV
    fd_path = ROOT / cfg["paths"]["features_dir"] / "feature_dictionary.csv"
    fd_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(FEATURE_DICTIONARY).to_csv(fd_path, index=False)

    for w_sec in windows:
        tag = f"{mapping_mode}_{int(w_sec) if w_sec.is_integer() else w_sec}s{args.tag_suffix}"
        print(f"\nExtracting windows: window={w_sec}s, stride={stride_sec}s, fs={pcfg.target_fs_hz} Hz -> tag={tag}")
        ds = build_windowed_dataset_from_recordings(
            recordings=recs,
            window_sec=w_sec,
            stride_sec=stride_sec,
            preprocess_cfg=pcfg,
            min_valid_fraction=cfg["windowing"]["min_valid_fraction"],
            subject_baseline_norm=cfg["preprocessing"]["subject_baseline_norm"],
        )
        paths = save_windowed_dataset(ds, ROOT / cfg["paths"]["features_dir"], tag=tag)
        counts = pd.Series(ds.y).value_counts().sort_index().to_dict()
        print(f"  X_seq={ds.X_seq.shape}, X_tab={ds.X_tab.shape}, class_counts={counts}")
        print(f"  Saved: {paths['sequences'].name}, {paths['features_csv'].name}")

        if abs(w_sec - 3.0) < 1e-6:
            fdf = pd.read_csv(paths["features_csv"])
            fig_path = ROOT / cfg["paths"]["figures_dir"] / "eda_feature_distributions.png"
            plot_feature_distributions(fdf, fig_path)
            print(f"  Saved EDA plot: {fig_path.name}")

    # Save extraction manifest
    manifest = {
        "dataset": cfg["dataset"]["name"],
        "mapping_mode": mapping_mode,
        "windows_sec": windows,
        "stride_sec": stride_sec,
        "n_subjects": len(recs),
        "n_tabular_features": len(FEATURE_DICTIONARY),
    }
    with open(ROOT / cfg["paths"]["features_dir"] / f"manifest_{mapping_mode}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
