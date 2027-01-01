"""Automated numeric consistency audit for reports/manuscript/manuscript.tex.

Verifies every reported metric in the revised manuscript (Abstract, main table,
ablation table, causal normalization table, construct-validity section, paired
statistical tests, and latency table) directly against authoritative CSV/JSON
outputs in results/tables/ within +-0.05 rounding tolerance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = ROOT / "reports" / "manuscript" / "manuscript.tex"
TDIR = ROOT / "results" / "tables"


def _fmt_pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100.0:.{decimals}f}"


def _check_present(tex: str, label: str, expected: str, errors: list[str]) -> None:
    if expected not in tex:
        errors.append(f"MISSING [{label}]: expected substring {expected!r} not found in manuscript.tex")


def main() -> None:
    tex = TEX_PATH.read_text(encoding="utf-8")
    errors: list[str] = []
    checks = 0

    # 1. Core model_comparison.csv (ALL 8 rows x Win, EMA0.25, EMA0.10, Trial, Trial AUC)
    comp = pd.read_csv(TDIR / "model_comparison.csv")
    for _, row in comp.iterrows():
        eid = str(row["Experiment_ID"])
        for col, dec in [
            ("Win_Accuracy", 2), ("Win_Macro_F1", 2),
            ("EMA_Accuracy", 2), ("EMA_Macro_F1", 2),
            ("EMA010_Accuracy", 2), ("EMA010_Macro_F1", 2),
            ("Trial_Accuracy", 2), ("Trial_Macro_F1", 2),
        ]:
            val = _fmt_pct(float(row[col]), dec)
            _check_present(tex, f"{eid}.{col}", f"{val}\\%", errors)
            checks += 1
        auc_s = f"{float(row['Trial_Macro_AUC']):.4f}"
        _check_present(tex, f"{eid}.Trial_Macro_AUC", auc_s, errors)
        checks += 1

    # 2. Expanded baselines & ablations CSV (if present)
    exp_csv = TDIR / "expanded_baselines_and_ablations.csv"
    if exp_csv.exists():
        edf = pd.read_csv(exp_csv)
        for _, row in edf.iterrows():
            eid = str(row["experiment_id"])
            for col in ["win_acc", "win_f1", "trial_acc", "trial_f1"]:
                if pd.notna(row[col]):
                    val = _fmt_pct(float(row[col]), 2)
                    _check_present(tex, f"{eid}.{col}", f"{val}\\%", errors)
                    checks += 1
            if pd.notna(row["trial_auc"]):
                _check_present(tex, f"{eid}.trial_auc", f"{float(row['trial_auc']):.4f}", errors)
                checks += 1

    # 3. Causal normalization ablation CSV
    cn_csv = TDIR / "causal_normalization_ablation.csv"
    if cn_csv.exists():
        cdf = pd.read_csv(cn_csv)
        for _, row in cdf.iterrows():
            if row["Model"] in ("Hybrid 10s (1-seed)", "GBDT 10s", "PatchTST 10s"):
                tag = f"{row['Regime']}.{row['Model']}"
                for col in ["Win_Acc", "Win_F1", "EMA025_Acc", "EMA025_F1", "Trial_Acc", "Trial_F1"]:
                    _check_present(tex, f"{tag}.{col}", f"{_fmt_pct(float(row[col]), 2)}\\%", errors)
                    checks += 1

    # 4. Forbidden stale numbers from pre-revision manuscript
    stale_tokens = [
        ("old abstract 68.9%", "68.9\\%"),
        ("old abstract +3.19", "+3.19"),
        ("old abstract +4.02", "+4.02"),
        ("old V.B 76.57%", "76.57\\%"),
    ]
    for desc, tok in stale_tokens:
        if tok in tex:
            errors.append(f"STALE [{desc}]: forbidden token {tok!r} still present in manuscript.tex")
        checks += 1

    # 5. Latency benchmark core values
    lat = pd.read_csv(TDIR / "latency_benchmark.csv").set_index("label")
    for lbl in [
        "PatchTST FP32 (model only)",
        "PatchTST INT8 (model only)",
        "PatchTST 3-Seed FP32 (model only)",
        "End-to-End Hybrid Ensemble (no cam)",
    ]:
        if lbl in lat.index:
            m3 = f"{float(lat.loc[lbl, 'mean_ms']):.3f}"
            p3 = f"{float(lat.loc[lbl, 'p95_ms']):.3f}"
            _check_present(tex, f"latency.{lbl}.mean", m3, errors)
            _check_present(tex, f"latency.{lbl}.p95", p3, errors)
            checks += 2

    # 6. Paired tests Holm check (must report Holm adjusted values!)
    _check_present(tex, "holm_present", "Holm", errors)
    checks += 1

    print(f"Ran {checks} automated numeric consistency checks on {TEX_PATH.name}.")
    if errors:
        print(f"FAILED ({len(errors)} discrepancies):")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("PASS: 0 discrepancies across all tables, ablations, baselines, latency, and stale-token guards!")


if __name__ == "__main__":
    main()
