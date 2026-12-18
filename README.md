# Cheap but Confused? The Accuracy Cost of Cache-Optimized Context Layouts in LLM Agents

Mohammed Abraar, Prathamesh Dinesh Joshi, Naman Dwivedi

AAAI 2027 Workshop on Deployable AI (DAI). Paper: [`paper.pdf`](paper.pdf)

Prompt caching gives a large discount only when a request starts with exactly the bytes of an earlier one, so
agent builders keep the context append-only: when a value changes, the old value stays in the context next to the
new one. This repository holds the StaleTrap testbed, the code that replays its episodes under four context
layouts with the information held fixed, every billed and cache-metered API call, and the scripts that turn those
logs into every number, table and figure in the paper.

## Main result (Gemini 3.1 Flash-Lite, 144 episodes per layout)

| | L1 append-only | L2 reordered | L3 stale values redacted | L4 append-only + note |
|---|---|---|---|---|
| External-update questions correct | 65.5% | 70.5% | **96.0%** | 73.5% |
| Own-update and neutral questions correct | 100% | 100% | 100% | 100% |
| Cents per episode (billed) | **1.05** | 1.35 | 1.16 | 1.60 |
| Cents per correct episode | 1.52 | 1.85 | **1.22** | 2.07 |

## Repository layout

```
corpus/             frozen StaleTrap testbed: tasks.json, tasks_2x2.json, tools.json, FROZEN.json (SHA-256 manifest)
experiments/        env.py (tool executor), layouts.py (L1-L4 serialisers), prompts.py, runner.py,
                    cost_tracker.py (spend cap), build_corpus.py, build_2x2.py,
                    analyze.py, analyze_followup.py, breakeven_ci.py, audit_view.py, run_*.sh
experiments/t2_bfcl BFCL v3 multi-turn arm (layout adapters, handler, scores)
results/raw/        every scored episode of the main grid, with per-call provider usage and billed cost (JSONL)
results/followup/   follow-up runs (schema-free pruner, source x format control)
results/            analysis.json, analysis_followup.json, breakeven_ci.json, audit files, spend logs
figures/            build_figures.py (paper figures from results/analysis.json), style.py
paper/              figure scripts for Figure 1 and the transcript figure, icon assets
paper/src/          LaTeX source (AAAI-27 author kit), generated tables and macros, figure PDFs
```

## Reproduce the paper from the logs (no API calls)

```bash
pip install numpy matplotlib pillow
python3 experiments/analyze.py              # results/analysis.json from results/raw
python3 experiments/analyze_followup.py     # results/analysis_followup.json
python3 experiments/breakeven_ci.py         # results/breakeven_ci.json
python3 figures/build_figures.py
python3 paper/src/gen_tables.py && python3 paper/src/gen_followup_tables.py && python3 paper/src/gen_appendix_assets.py
cd paper/src && pdflatex paper_camera_ready && bibtex paper_camera_ready && pdflatex paper_camera_ready && pdflatex paper_camera_ready
```

Every analysis step is seeded and rebuilds its JSON byte-identically from the logs. The paper needs pdfLaTeX
(the AAAI style refuses XeTeX). No number in the tables or macros is typed by hand.

## Re-run episodes (API calls, costs money)

Copy `.env.example` to `.env` and add an OpenRouter key. The spend tracker refuses calls past its cap.

```bash
python3 experiments/runner.py --model google/gemini-3.1-flash-lite --layouts L1,L2,L3,L4 --workers 4
```

## Citation

```bibtex
@inproceedings{abraar2027cheap,
  title     = {Cheap but Confused? The Accuracy Cost of Cache-Optimized Context Layouts in LLM Agents},
  author    = {Abraar, Mohammed and Joshi, Prathamesh Dinesh and Dwivedi, Naman},
  booktitle = {AAAI 2027 Workshop on Deployable AI},
  year      = {2027}
}
```
