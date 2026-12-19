# Defense Guide

**Deck:** [defense_presentation.pptx](defense_presentation.pptx) (17 slides). Slide 3 is a plain-English glossary and slide 17 holds ready answers to likely questions.
**Paper:** [manuscript/manuscript.pdf](manuscript/manuscript.pdf)

## Who presents what

| Slides | Topic | Speaker |
|---|---|---|
| 1-6 | Title, roadmap, glossary, problem, challenges, gap analysis | Abdel Rahman |
| 7-8 | Data and features | Abdallah Salah |
| 9-13 | Baseline, proposed model, ablation, results, statistics | Abdallah Osama |
| 14-16 | Speed, live demo, discussion, conclusion | Abdel Rahman |
| 17 | Backup answers (open only if asked) | whoever is asked |

## Live demo (slide 14, about 2 minutes)

1. Double-click `run_dashboard.bat` before you start.
2. Pick a participant (for example `colet-10`) and press **Run Real-Time Replay**.
3. Point at the Green / Amber / Red card and the latency number (about 15-18 ms).
4. Open the **Research Evaluation** tab to show the result tables.

## The only numbers worth remembering

- **Live, smoothed:** 82.3% accuracy, 70.3% Macro-F1.
- **Per full task:** 81.9% accuracy, 77.3% Macro-F1.
- **Speed:** 17.7 ms (limit 50 ms).
- **Test:** 47 people, each one unseen when tested.
