"""Leak-free post-hoc improvement on strictly out-of-fold (OOF) LOSO predictions.

Integrity rules:
- Only OOF probabilities from 47-fold LOSO-CV are used (each subject's predictions
  come from a model that never saw that subject).
- Any tunable scalar (ensemble weight, class log-bias, EMA alpha) is chosen in a
  NESTED fashion: for held-out subject s, parameters are selected using ONLY the
  other 46 subjects' OOF predictions/labels, then applied to subject s.
- Fixed (untuned) variants are reported alongside nested-tuned ones.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "logs"


def load(eid):
    r = json.load(open(LOGS / f"loso_{eid}.json", "r", encoding="utf-8"))
    return np.asarray(r["y_true"]), np.asarray(r["y_proba"], dtype=np.float64), np.asarray(r["subjects"])


def meta(tag):
    return pd.read_csv(ROOT / "data" / "features" / f"colet_v3_{tag}_z_features.csv",
                       usecols=["subject_id", "timestamp_s", "raw_level", "label"])


def mf1(y, p):
    return f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)


def apply_bias(P, b):
    return np.argmax(np.log(np.clip(P, 1e-9, 1)) + b[None, :], axis=1)


BIAS_GRID = [np.array([a, m, 0.0]) for a, m in itertools.product(np.arange(-1.0, 1.01, 0.25), np.arange(-1.0, 1.51, 0.25))]


def nested_bias_predict(y, P, subs):
    """Per held-out subject, pick log-bias maximizing Macro-F1 on other subjects."""
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    for s in np.unique(subs):
        tr = subs != s
        best_b, best_f = BIAS_GRID[0], -1
        for b in BIAS_GRID:
            f = mf1(y[tr], apply_bias(P[tr], b))
            if f > best_f:
                best_f, best_b = f, b
        pred[~tr] = apply_bias(P[~tr], best_b)
        chosen.append(best_b)
    return pred, np.mean(chosen, axis=0)


def ema_probs(df, P, alpha):
    d = df.copy()
    d[["p0", "p1", "p2"]] = P
    d["_i"] = np.arange(len(d))
    d = d.sort_values(["subject_id", "raw_level", "timestamp_s"])
    for c in ("p0", "p1", "p2"):
        d[c] = d.groupby(["subject_id", "raw_level"])[c].transform(lambda s: s.ewm(alpha=alpha, adjust=False).mean())
    d = d.sort_values("_i")
    return d[["p0", "p1", "p2"]].to_numpy()


def trial_agg(df, P):
    d = df.copy()
    d[["p0", "p1", "p2"]] = P
    g = d.groupby(["subject_id", "raw_level", "label"], as_index=False)[["p0", "p1", "p2"]].mean()
    return g, g[["p0", "p1", "p2"]].to_numpy()


def report(name, y, pred, P=None):
    auc = float("nan")
    if P is not None:
        try:
            auc = roc_auc_score(y, P, multi_class="ovr", average="macro")
        except Exception:
            pass
    pc = f1_score(y, pred, average=None, labels=[0, 1, 2], zero_division=0)
    row = {"Variant": name, "Accuracy": accuracy_score(y, pred), "Macro_F1": mf1(y, pred), "AUC": auc,
           "F1_Low": pc[0], "F1_Medium": pc[1], "F1_High": pc[2], "N": len(y)}
    print(f"{name:62s} Acc={row['Accuracy']*100:6.2f}%  F1={row['Macro_F1']*100:6.2f}%  AUC={auc:.4f}  "
          f"[L={pc[0]*100:.1f} M={pc[1]*100:.1f} H={pc[2]*100:.1f}]", flush=True)
    return row


def main():
    rows = []
    df10 = meta("v2_10s")
    y, Pp, subs = load("EXP-PTST-10S")
    y2, Pg, subs2 = load("EXP-GBDT-10S")
    assert (y == y2).all() and (subs == subs2).all() and (df10["label"].to_numpy() == y).all()

    seed_ids = [e for e in ["EXP-PTST-10S-S43", "EXP-PTST-10S-S44"] if (LOGS / f"loso_{e}.json").exists()]
    Pseeds = [Pp] + [load(e)[1] for e in seed_ids]
    Pp_se = np.mean(Pseeds, axis=0)
    print(f"Seed-ensemble members available: {1 + len(seed_ids)}  ({['EXP-PTST-10S'] + seed_ids})\n")

    print("=== SINGLE-WINDOW (10 s, N=7,380) ===")
    rows.append({**report("Baseline PatchTST 10s", y, Pp.argmax(1), Pp), "Level": "Window"})
    rows.append({**report("Baseline GBDT 10s", y, Pg.argmax(1), Pg), "Level": "Window"})
    if seed_ids:
        rows.append({**report(f"PatchTST seed-ensemble x{len(Pseeds)}", y, Pp_se.argmax(1), Pp_se), "Level": "Window"})

    Pbase = Pp_se
    Pens = 0.5 * Pbase + 0.5 * Pg
    rows.append({**report("Ensemble PatchTST+GBDT (fixed 0.5/0.5)", y, Pens.argmax(1), Pens), "Level": "Window"})

    pred_b, mb = nested_bias_predict(y, Pens, subs)
    rows.append({**report(f"Ensemble + nested class log-bias (mean b={np.round(mb,2).tolist()})", y, pred_b, Pens), "Level": "Window"})

    # Causal EMA (alpha fixed 0.25 as in main pipeline) on ensemble, then nested bias
    Pens_ema = ema_probs(df10, Pens, 0.25)
    rows.append({**report("Ensemble + causal EMA(0.25)", y, Pens_ema.argmax(1), Pens_ema), "Level": "Window (causal EMA)"})
    pred_eb, mb2 = nested_bias_predict(y, Pens_ema, subs)
    rows.append({**report(f"Ensemble + causal EMA(0.25) + nested bias (b={np.round(mb2,2).tolist()})", y, pred_eb, Pens_ema), "Level": "Window (causal EMA)"})

    # Causal EMA with stronger smoothing (fixed alpha=0.1, untuned)
    Pens_ema2 = ema_probs(df10, Pens, 0.10)
    rows.append({**report("Ensemble + causal EMA(0.10)", y, Pens_ema2.argmax(1), Pens_ema2), "Level": "Window (causal EMA)"})
    pred_eb2, mb3 = nested_bias_predict(y, Pens_ema2, subs)
    rows.append({**report(f"Ensemble + causal EMA(0.10) + nested bias (b={np.round(mb3,2).tolist()})", y, pred_eb2, Pens_ema2), "Level": "Window (causal EMA)"})

    print("\n=== TRIAL-AGGREGATED (N=188) ===")
    trial_sets = {}
    for eid, tag in [("EXP-PTST-1S", "v2_1s"), ("EXP-PTST-3S", "v2_3s"), ("EXP-GBDT-1S", "v2_1s"),
                     ("EXP-GBDT-3S", "v2_3s"), ("EXP-GBDT-10S", "v2_10s")]:
        _, P_, _ = load(eid)
        g, Pt = trial_agg(meta(tag), P_)
        trial_sets[eid] = g.set_index(["subject_id", "raw_level"])[["p0", "p1", "p2"]]
    g10, Pt10 = trial_agg(df10, Pbase)
    trial_sets["PTST-10S" + ("-SE" if seed_ids else "")] = g10.set_index(["subject_id", "raw_level"])[["p0", "p1", "p2"]]
    key = g10.set_index(["subject_id", "raw_level"]).index
    yt = g10["label"].to_numpy()
    st = g10["subject_id"].to_numpy()

    def stack(ids):
        return np.mean([trial_sets[i].loc[key].to_numpy() for i in ids], axis=0)

    ptst_ids = ["EXP-PTST-1S", "EXP-PTST-3S", [k for k in trial_sets if k.startswith("PTST-10S")][0]]
    gbdt_ids = ["EXP-GBDT-1S", "EXP-GBDT-3S", "EXP-GBDT-10S"]
    rows.append({**report("Baseline PatchTST 10s (trial)", yt, Pt10.argmax(1), Pt10), "Level": "Trial"})
    Pms = stack(ptst_ids)
    rows.append({**report("Multi-scale PatchTST 1s+3s+10s (fixed equal)", yt, Pms.argmax(1), Pms), "Level": "Trial"})
    Pall = stack(ptst_ids + gbdt_ids)
    rows.append({**report("Multi-scale PatchTST+GBDT, 6 models (fixed equal)", yt, Pall.argmax(1), Pall), "Level": "Trial"})
    pms_b, mb4 = nested_bias_predict(yt, Pms, st)
    rows.append({**report(f"Multi-scale PatchTST + nested bias (b={np.round(mb4,2).tolist()})", yt, pms_b, Pms), "Level": "Trial"})

    out = ROOT / "results" / "tables" / "improvement_ensemble.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
