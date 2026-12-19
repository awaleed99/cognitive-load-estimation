"""Build zero-leakage LOSO-CV evaluation logs and deployable checkpoints for:
1. EXP-PTST-10S-SE3: 3-Seed PatchTST Joint-Ch (10s, seeds 42/43/44)
2. EXP-ENS-10S: Hybrid Ensemble — 0.5 * PatchTST-10s(x3) + 0.5 * GBDT-10s (fixed untuned weights)

Also trains & saves deployable checkpoints for seeds 43 and 44 plus an ensemble JSON manifest
so the live Streamlit dashboard and latency benchmark execute the exact 3-seed + GBDT ensemble.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_colet_experiments import _compute_agg_metrics, _save_eval, load_colet_tag
from src.evaluation.metrics import CLASS_NAMES, compute_classification_metrics
from src.models.patchtst import PatchTSTConfig
from src.models.trainer import TrainConfig, save_checkpoint, train_patchtst
from src.utils.seed import set_seed


def _ema_metrics_at_alpha(tag: str, mode: str, oof_proba: np.ndarray, alpha: float) -> Dict[str, Any]:
    csv_path = ROOT / "data" / "features" / f"colet_v3_{tag}_{mode}_features.csv"
    df = pd.read_csv(csv_path, usecols=["subject_id", "timestamp_s", "raw_level", "label"])
    df["p0"], df["p1"], df["p2"] = oof_proba[:, 0], oof_proba[:, 1], oof_proba[:, 2]
    d_ema = df.sort_values(["subject_id", "raw_level", "timestamp_s"]).copy()
    for col in ("p0", "p1", "p2"):
        d_ema[col] = d_ema.groupby(["subject_id", "raw_level"])[col].transform(
            lambda s: s.ewm(alpha=alpha, adjust=False).mean()
        )
    ema_probs = d_ema[["p0", "p1", "p2"]].to_numpy()
    ema_pred = np.argmax(ema_probs, axis=1)
    y_sorted = d_ema["label"].to_numpy()
    m = compute_classification_metrics(y_sorted, ema_pred, CLASS_NAMES)
    # Per-subject streaming EMA metrics for paired statistical testing
    sub_m = []
    for s in sorted(d_ema["subject_id"].unique()):
        sm = (d_ema["subject_id"] == s).to_numpy()
        sfm = compute_classification_metrics(y_sorted[sm], ema_pred[sm], CLASS_NAMES)
        sub_m.append({"subject_id": str(s), "accuracy": sfm["accuracy"], "macro_f1": sfm["macro_f1"]})
    m["subject_metrics"] = sub_m
    return m


def _build_oof_record(
    exp_id: str,
    model_name: str,
    tag: str,
    mode: str,
    y: np.ndarray,
    subs: np.ndarray,
    oof_proba: np.ndarray,
    extra_fields: Dict[str, Any],
) -> Dict[str, Any]:
    oof_pred = np.argmax(oof_proba, axis=1)
    unique_subs = sorted(np.unique(subs).tolist())
    fold_results: List[Dict[str, Any]] = []
    sub_metrics: List[Dict[str, Any]] = []
    for fi, s in enumerate(unique_subs):
        sm = subs == s
        fm = compute_classification_metrics(y[sm], oof_pred[sm], CLASS_NAMES)
        fold_results.append({
            "fold": fi,
            "subject_id": s,
            "n_test": int(sm.sum()),
            "accuracy": fm["accuracy"],
            "macro_f1": fm["macro_f1"],
            "weighted_f1": fm["weighted_f1"],
            "balanced_accuracy": fm["balanced_accuracy"],
        })
        sub_metrics.append({"subject_id": s, "accuracy": fm["accuracy"], "macro_f1": fm["macro_f1"]})

    pooled = compute_classification_metrics(y, oof_pred, CLASS_NAMES)
    agg = _compute_agg_metrics(tag, mode, y, subs, oof_proba, ema_alpha=0.25)
    ema025_full = _ema_metrics_at_alpha(tag, mode, oof_proba, alpha=0.25)
    ema010_full = _ema_metrics_at_alpha(tag, mode, oof_proba, alpha=0.10)

    res = {
        "experiment_id": exp_id,
        "model_name": model_name,
        "tag": tag,
        "norm_mode": mode,
        "cv_mode": "loso",
        "pooled_metrics": pooled,
        **agg,
        "causal_ema_025_subject_metrics": ema025_full["subject_metrics"],
        "causal_ema_010_metrics": {k: v for k, v in ema010_full.items() if k != "subject_metrics"},
        "causal_ema_010_subject_metrics": ema010_full["subject_metrics"],
        "cv_mean_accuracy": float(np.mean([f["accuracy"] for f in fold_results])),
        "cv_std_accuracy": float(np.std([f["accuracy"] for f in fold_results], ddof=1)),
        "cv_mean_macro_f1": float(np.mean([f["macro_f1"] for f in fold_results])),
        "cv_std_macro_f1": float(np.std([f["macro_f1"] for f in fold_results], ddof=1)),
        "fold_results": fold_results,
        "subject_metrics": sub_metrics,
        "y_true": y.tolist(),
        "y_pred": oof_pred.tolist(),
        "y_proba": oof_proba.tolist(),
        "subjects": subs.tolist(),
        **extra_fields,
    }
    _save_eval(res, None, exp_id)
    tm = agg["trial_metrics"]
    em25 = agg["causal_ema_metrics"]
    em10 = res["causal_ema_010_metrics"]
    print(
        f"[{exp_id}] {model_name}\n"
        f"  Single-Win : Acc={pooled['accuracy']*100:.2f}% F1={pooled['macro_f1']*100:.2f}% AUC={agg['window_macro_auc']:.4f} "
        f"| F1s={[round(pooled['per_class'][c]['f1']*100,1) for c in CLASS_NAMES]}\n"
        f"  EMA(0.25)  : Acc={em25['accuracy']*100:.2f}% F1={em25['macro_f1']*100:.2f}% "
        f"| F1s={[round(em25['per_class'][c]['f1']*100,1) for c in CLASS_NAMES]}\n"
        f"  EMA(0.10)  : Acc={em10['accuracy']*100:.2f}% F1={em10['macro_f1']*100:.2f}% "
        f"| F1s={[round(em10['per_class'][c]['f1']*100,1) for c in CLASS_NAMES]}\n"
        f"  Trial(188) : Acc={tm['accuracy']*100:.2f}% F1={tm['macro_f1']*100:.2f}% AUC={agg['trial_macro_auc']:.4f} "
        f"| F1s={[round(tm['per_class'][c]['f1']*100,1) for c in CLASS_NAMES]}",
        flush=True,
    )
    return res


def main() -> None:
    logs_dir = ROOT / "results" / "logs"
    ckpt_dir = ROOT / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    r42 = json.load(open(logs_dir / "loso_EXP-PTST-10S.json", "r", encoding="utf-8"))
    r43 = json.load(open(logs_dir / "loso_EXP-PTST-10S-S43.json", "r", encoding="utf-8"))
    r44 = json.load(open(logs_dir / "loso_EXP-PTST-10S-S44.json", "r", encoding="utf-8"))
    rgb = json.load(open(logs_dir / "loso_EXP-GBDT-10S.json", "r", encoding="utf-8"))

    y = np.asarray(r42["y_true"], dtype=np.int64)
    subs = np.asarray(r42["subjects"], dtype=str)
    for r in (r43, r44, rgb):
        assert np.array_equal(y, np.asarray(r["y_true"], dtype=np.int64)), "y mismatch!"
        assert np.array_equal(subs, np.asarray(r["subjects"], dtype=str)), "subjects mismatch!"

    p42 = np.asarray(r42["y_proba"], dtype=np.float64)
    p43 = np.asarray(r43["y_proba"], dtype=np.float64)
    p44 = np.asarray(r44["y_proba"], dtype=np.float64)
    pgb = np.asarray(rgb["y_proba"], dtype=np.float64)

    # 1. 3-Seed PatchTST Joint-Ch (10s)
    p_se3 = ((p42 + p43 + p44) / 3.0).astype(np.float32)
    res_se3 = _build_oof_record(
        exp_id="EXP-PTST-10S-SE3",
        model_name="PatchTST Joint-Ch 3-Seed (10s)",
        tag="v2_10s",
        mode="z",
        y=y,
        subs=subs,
        oof_proba=p_se3,
        extra_fields={
            "elapsed_s": round(r42["elapsed_s"] + r43["elapsed_s"] + r44["elapsed_s"], 1),
            "member_experiments": ["EXP-PTST-10S", "EXP-PTST-10S-S43", "EXP-PTST-10S-S44"],
            "weights": [1 / 3, 1 / 3, 1 / 3],
            "model_config": r42["model_config"],
        },
    )

    # 2. Hybrid Ensemble: 0.5 * PatchTST-10s(x3) + 0.5 * GBDT-10s
    p_ens = (0.5 * p_se3 + 0.5 * pgb).astype(np.float32)
    res_ens = _build_oof_record(
        exp_id="EXP-ENS-10S",
        model_name="Hybrid Ensemble: PatchTST(x3)+GBDT (10s)",
        tag="v2_10s",
        mode="z",
        y=y,
        subs=subs,
        oof_proba=p_ens,
        extra_fields={
            "elapsed_s": round(r42["elapsed_s"] + r43["elapsed_s"] + r44["elapsed_s"] + rgb["elapsed_s"], 1),
            "member_experiments": ["EXP-PTST-10S-SE3", "EXP-GBDT-10S"],
            "weights": [0.5, 0.5],
            "model_config": r42["model_config"],
        },
    )

    # Also backfill EMA(0.25) & EMA(0.10) subject metrics on EXP-PTST-10S and EXP-GBDT-10S if needed for paired tests
    for eid, prob in [("EXP-PTST-10S", p42), ("EXP-GBDT-10S", pgb)]:
        p = logs_dir / f"loso_{eid}.json"
        rec = json.load(open(p, "r", encoding="utf-8"))
        e25 = _ema_metrics_at_alpha("v2_10s", "z", prob, 0.25)
        e10 = _ema_metrics_at_alpha("v2_10s", "z", prob, 0.10)
        rec["causal_ema_025_subject_metrics"] = e25["subject_metrics"]
        rec["causal_ema_010_metrics"] = {k: v for k, v in e10.items() if k != "subject_metrics"}
        rec["causal_ema_010_subject_metrics"] = e10["subject_metrics"]
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)

    # 3. Train & save deployable checkpoints for seeds 43 & 44 (fast ~15s on GPU)
    X_seq, _, y_all, subs_all, _, fs_hz = load_colet_tag("v2_10s", "z")
    all_subs = sorted(np.unique(subs_all).tolist())
    val_subs = all_subs[-6:]
    vm = np.isin(subs_all, val_subs)
    tm = ~vm

    p_cfg = PatchTSTConfig(**r42["model_config"])
    for seed, r_seed in [(43, r43), (44, r44)]:
        ckpt_p = ckpt_dir / f"patchtst_colet_v2_10s_z_s{seed}.pt"
        set_seed(seed)
        t_cfg = TrainConfig(**{**r42["train_config"], "seed": seed})
        t0 = time.time()
        dep_m, dep_sc, _, dep_best = train_patchtst(X_seq[tm], y_all[tm], X_seq[vm], y_all[vm], p_cfg, t_cfg, verbose=False)
        save_checkpoint(
            dep_m, dep_sc, p_cfg, t_cfg, ckpt_p,
            extra_meta={
                "experiment_id": f"EXP-PTST-10S-S{seed}",
                "label": f"PatchTST Joint-Ch (10s, seed {seed})",
                "tag": "v2_10s",
                "norm_mode": "z",
                "dataset": "COLET_v3",
                "window_sec": 10.0,
                "fs_hz": fs_hz,
                "loso_pooled_accuracy": r_seed["pooled_metrics"]["accuracy"],
                "loso_pooled_macro_f1": r_seed["pooled_metrics"]["macro_f1"],
                "cv_mode": "loso",
                "deploy_val_subjects": val_subs,
                "deploy_best": dep_best,
                "is_synthetic": False,
            },
        )
        print(f"Saved deploy checkpoint {ckpt_p.name} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Write Hybrid Ensemble deployable manifest JSON
    manifest = {
        "ensemble_id": "EXP-ENS-10S",
        "name": "Hybrid Ensemble: PatchTST(3-seed) + GBDT (10s)",
        "window_sec": 10.0,
        "fs_hz": fs_hz,
        "patchtst_checkpoints": [
            "patchtst_colet_v2_10s_z.pt",
            "patchtst_colet_v2_10s_z_s43.pt",
            "patchtst_colet_v2_10s_z_s44.pt",
        ],
        "gbdt_checkpoint": "gbdt_colet_v2_10s_z.joblib",
        "patchtst_weight": 0.5,
        "gbdt_weight": 0.5,
        "recommended_ema_alpha": 0.10,
        "conservative_ema_alpha": 0.25,
        "extra_meta": {
            "window_sec": 10.0,
            "loso_pooled_accuracy": res_ens["pooled_metrics"]["accuracy"],
            "loso_pooled_macro_f1": res_ens["pooled_metrics"]["macro_f1"],
            "loso_ema025_accuracy": res_ens["causal_ema_metrics"]["accuracy"],
            "loso_ema025_macro_f1": res_ens["causal_ema_metrics"]["macro_f1"],
            "loso_ema010_accuracy": res_ens["causal_ema_010_metrics"]["accuracy"],
            "loso_ema010_macro_f1": res_ens["causal_ema_010_metrics"]["macro_f1"],
            "loso_trial_accuracy": res_ens["trial_metrics"]["accuracy"],
            "loso_trial_macro_f1": res_ens["trial_metrics"]["macro_f1"],
            "loso_trial_auc": res_ens["trial_macro_auc"],
            "is_synthetic": False,
        },
    }
    manifest_p = ckpt_dir / "hybrid_ensemble_colet_v2_10s_z.ensemble.json"
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved ensemble manifest: {manifest_p.name}", flush=True)


if __name__ == "__main__":
    main()
