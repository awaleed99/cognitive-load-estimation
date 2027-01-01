"""Fast parallelized remaining Step 2 sklearn baselines (SVM, RF, gkf10-tuned GBDT)."""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from scripts.run_reviewer_ablations_and_baselines import (
    _fast_macro_f1_np,
    load_colet_v2,
    summarize_oof,
)
from src.models.baseline_gbdt import GBDTBaseline, GBDTConfig


def _fit_one_svm(tr_idx, te_idx, X, y):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
    ])
    pipe.fit(X[tr_idx], y[tr_idx])
    return te_idx, pipe.predict_proba(X[te_idx]).astype(np.float32)


def _fit_one_rf(tr_idx, te_idx, X, y):
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10, class_weight="balanced", n_jobs=1, random_state=42)),
    ])
    pipe.fit(X[tr_idx], y[tr_idx])
    return te_idx, pipe.predict_proba(X[te_idx]).astype(np.float32)


def _fit_one_gbdt(tr_idx, te_idx, X, y, cfg_dict):
    m = GBDTBaseline(GBDTConfig(**cfg_dict)).fit(X[tr_idx], y[tr_idx])
    return te_idx, m.predict_proba(X[te_idx]).astype(np.float32)


def main() -> None:
    _, X_tab10_df, meta10, y10, subs10 = load_colet_v2("v2_10s")
    X = X_tab10_df.to_numpy(dtype=np.float32)
    ldir = ROOT / "results" / "logs"
    unique_subs = sorted(np.unique(subs10).tolist())
    splits = [(np.where(subs10 != s)[0], np.where(subs10 == s)[0]) for s in unique_subs]

    def _save(res: Dict[str, Any]) -> None:
        with open(ldir / f"rev_{res['experiment_id']}.json", "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in res.items() if k != "oof_proba"}, f, indent=2)

    # 1. Parallel RBF-SVM (balanced, probability=True)
    if not (ldir / "rev_LOSO-BASE-SVM-10S.json").exists():
        t0 = time.time()
        print("Running parallel 47-fold LOSO RBF-SVM (n_jobs=8)...", flush=True)
        out = Parallel(n_jobs=8)(delayed(_fit_one_svm)(tr, te, X, y10) for tr, te in splits)
        oof = np.zeros((len(y10), 3), dtype=np.float32)
        for te, pr in out:
            oof[te] = pr
        _save(summarize_oof("LOSO-BASE-SVM-10S", "RBF-SVM 10s (44 feat, balanced)", meta10, y10, subs10, oof, extra={"elapsed_s": round(time.time() - t0, 1)}))

    # 2. Parallel Random Forest (300 trees, depth 12, balanced)
    if not (ldir / "rev_LOSO-BASE-RF-10S.json").exists():
        t0 = time.time()
        print("Running parallel 47-fold LOSO Random Forest (n_jobs=8)...", flush=True)
        out = Parallel(n_jobs=8)(delayed(_fit_one_rf)(tr, te, X, y10) for tr, te in splits)
        oof = np.zeros((len(y10), 3), dtype=np.float32)
        for te, pr in out:
            oof[te] = pr
        _save(summarize_oof("LOSO-BASE-RF-10S", "Random Forest 10s (300t, d12, balanced)", meta10, y10, subs10, oof, extra={"elapsed_s": round(time.time() - t0, 1)}))

    # 3. Parallel symmetric 10-fold GroupKFold GBDT hyperparameter search -> 47-fold LOSO
    if not (ldir / "rev_LOSO-BASE-GBDT-TUNED-10S.json").exists():
        t0 = time.time()
        print("Running symmetric 10-fold GroupKFold GBDT grid search (27+2 configs)...", flush=True)
        gkf_splits = list(GroupKFold(n_splits=10).split(X, y10, subs10))
        stage1 = list(itertools.product([0.03, 0.05, 0.10], [4, 6, 8], [10, 15, 25]))

        def _eval_cfg(lr_g, md_g, ml_g, l2_g):
            oof_p = np.zeros((len(y10), 3), dtype=np.float32)
            gc = GBDTConfig(implementation="hist_gbdt", max_iter=250, learning_rate=lr_g, max_depth=md_g, min_samples_leaf=ml_g, l2_regularization=l2_g, class_weight="balanced", random_state=42)
            for tr_i, te_i in gkf_splits:
                oof_p[te_i] = GBDTBaseline(gc).fit(X[tr_i], y10[tr_i]).predict_proba(X[te_i])
            wf1 = _fast_macro_f1_np(y10, np.argmax(oof_p, axis=1), 3)
            gdf = meta10.copy(); gdf["p0"], gdf["p1"], gdf["p2"] = oof_p[:, 0], oof_p[:, 1], oof_p[:, 2]
            gg = gdf.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
            tf1 = _fast_macro_f1_np(gg["label"].to_numpy(), np.argmax(gg[["p0", "p1", "p2"]].to_numpy(), axis=1), 3)
            return {"lr": lr_g, "max_depth": md_g, "min_samples_leaf": ml_g, "l2": l2_g, "gkf10_win_f1": wf1, "gkf10_trial_f1": tf1, "gkf10_mean_f1": 0.5 * (wf1 + tf1)}

        s1_rows = Parallel(n_jobs=6)(delayed(_eval_cfg)(lr_g, md_g, ml_g, 1.0) for lr_g, md_g, ml_g in stage1)
        best_s1 = max(s1_rows, key=lambda r: r["gkf10_mean_f1"])
        s2_rows = Parallel(n_jobs=2)(delayed(_eval_cfg)(best_s1["lr"], best_s1["max_depth"], best_s1["min_samples_leaf"], l2_g) for l2_g in [0.2, 5.0])
        search_rows = s1_rows + s2_rows
        best_cfg = max(search_rows, key=lambda r: r["gkf10_mean_f1"])
        print(f"Best gkf10 GBDT config ({time.time()-t0:.1f}s): {best_cfg}", flush=True)

        cfg_d = GBDTConfig(
            implementation="hist_gbdt", max_iter=250,
            learning_rate=best_cfg["lr"], max_depth=best_cfg["max_depth"],
            min_samples_leaf=best_cfg["min_samples_leaf"], l2_regularization=best_cfg["l2"],
            class_weight="balanced", random_state=42,
        ).to_dict()
        t1 = time.time()
        out = Parallel(n_jobs=6)(delayed(_fit_one_gbdt)(tr, te, X, y10, cfg_d) for tr, te in splits)
        oof = np.zeros((len(y10), 3), dtype=np.float32)
        for te, pr in out:
            oof[te] = pr
        r_tg = summarize_oof("LOSO-BASE-GBDT-TUNED-10S", "GBDT 10s (gkf10-Tuned)", meta10, y10, subs10, oof, extra={"elapsed_s": round(time.time() - t1, 1), "tuned_config": best_cfg, "gkf10_grid_size": len(search_rows)})
        _save(r_tg)
        with open(ldir / "rev_gbdt_grid_search.json", "w", encoding="utf-8") as f:
            json.dump({"search": search_rows, "best": best_cfg}, f, indent=2)

        se3_log = json.load(open(ldir / "loso_EXP-PTST-10S-SE3.json", "r", encoding="utf-8"))
        P_se3 = np.asarray(se3_log["y_proba"], dtype=np.float64)
        _save(summarize_oof("LOSO-ENS-TUNED-GBDT-10S", "Hybrid PTST(x3)+Tuned GBDT (10s)", meta10, y10, subs10, 0.5 * P_se3 + 0.5 * oof))

    print("ALL fast sklearn baselines COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
