---
version: 1
slug: "app-py"
primary_target: "app.py"
related_targets: []
---

# Surface Brief: Cognitive Load Telemetry Console (`app.py`)

- **Scope:** Full Streamlit web application (`app.py` and `.streamlit/config.toml`)
- **Mode:** `operate`
- **Audience:** MSc AI defense examiners viewing a classroom projector from 4–8 meters away, plus student operators running live COLET v3 replay and baseline-calibrated webcam sessions at a podium laptop.
- **Job:** Stream real eye-tracking recordings or live calibrated webcam frames through trained PatchTST / Hybrid Ensemble checkpoints, inspect `Low`, `Medium`, and `High` workload transitions instantaneously, and audit 47-subject LOSO-CV benchmark proof.
- **Proof:** 47-subject COLET v3 zero-leakage LOSO-CV (`82.30%` Acc / `70.28%` Macro-F1 streaming EMA `α=0.25`; `81.91%` Acc / `77.31%` Macro-F1 trial-level; `17.70 ms` end-to-end CPU latency).
- **Constraints:** Real checkpoint inference only; explicit `is_proxy=True` disclosure on RGB webcam mode; zero emoji or decorative SaaS gradients; ≥4.5:1 body contrast and ≥3:1 room-distance state contrast.

## Direction contract

- **THESIS:** An eye-tracking workload console designed like a high-luminance clinical acuity status board for a bright university defense room, refusing the dark-gradient SaaS hero banner and floating drop-shadow KPI card grid.
- **OWN-WORLD:** Deep clinical slate rail (`#162235`) framing a matte porcelain work plane (`#F6F7F9`) divided by crisp `1px–2px` slate rules (`#162235` / `#CBD5E1`), solid high-acuity state blocks (`#0B7A58` emerald, `#B85A08` amber, `#C9252D` vermilion), Public Sans UI typography, and flush-right tabular JetBrains Mono measurement strips.
- **STORY:** Examiners across the room read the active cognitive state (`LOW`, `MEDIUM`, `HIGH`), its probability split, and the `T1→T4` trial progression in two seconds, while the presenter switches tasks, scrubs the timeline, or calibrates live webcam streaming in one click.
- **FIRST VIEWPORT:** Left clinical slate control rail (checkpoint selector, EMA/hysteresis controls, and pinned 47-fold LOSO verification stamp) beside a bright porcelain main workspace topped by a clean masthead strip, a compact 4-control source/segment action bar with primary right-aligned run trigger, the signature full-width Workload Acuity Horizon band (solid state stamp + `T1–T4` index cells + flush-right tabular oculomotor/latency strip), and the live multi-trace probability & state timeline chart.
- **FORM:** Clinical Acuity Board, ordered-list position 5, `seed:2e77f5b9d578d4e2`.
- **FINISH:** "unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance"
