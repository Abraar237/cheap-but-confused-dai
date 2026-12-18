#!/bin/bash
# Post-review follow-up (2026-11-12), Gemini 3.1 Flash-Lite on Google's direct endpoint (the OpenRouter key was revoked).
# 1) source x format 2x2: 40 external-update tasks (seed 0) x 4 variants x L1/L3 = 320 episodes
# 2) deployable pruner L5 and marker-free oracle L6 on the 40 original (EL) tasks = 80 episodes
# Separate ledger: results/spend_followup.json, cap $20 (estimated from token counts; Google returns no billed amount).
cd "$(dirname "$0")"
export SPEND_FILE=spend_followup.json SPEND_CAP=20
# corpus already built: python3 build_2x2.py
python3 runner.py --model google/gemini-3.1-flash-lite --route google --corpus corpus/tasks_2x2.json --outdir results/followup --layouts L1,L3 --workers 12
python3 runner.py --model google/gemini-3.1-flash-lite --route google --corpus corpus/tasks_2x2.json --outdir results/followup --layouts L5,L6 --tasks "~EL$" --workers 12
echo FOLLOWUP DONE
