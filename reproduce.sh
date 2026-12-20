#!/usr/bin/env bash
# Reproduce every number, table and figure of the paper, then build the PDF.
#
#   bash reproduce.sh            reuse cached cross-validation predictions if present (minutes)
#   bash reproduce.sh --fresh    refit every model from scratch (about one hour on 8 parallel jobs)
#
# Needs: Python 3.12 environment in .venv (see README), and latexmk + TeX Live for the last step.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-$(pwd)/.venv/bin/python}"
FLAG=""
[[ "${1:-}" == "--fresh" ]] && FLAG="--recompute"

cd src
"$PY" download_data.py                 # UCI 350 (Taiwan) and UCI 144 (German) into data/raw/
"$PY" study_a.py $FLAG                 # Taiwan: leakage, benchmark, calibration, costs, explanations, fairness
"$PY" study_ext.py $FLAG               # German data, nested tuning, EOD noise floor
"$PY" study_abl.py                     # preprocessing ablation
"$PY" study_rev.py                     # review checks: permutation test, F-test, raw cost-tuned threshold -> R1
"$PY" study_b7.py                      # B7 cost-optimal randomized baseline + cost-EOD frontier -> R7
"$PY" summary_stats.py                 # trivial baselines + 95% CIs -> results/E5_summary.json
"$PY" paper_figs.py                    # paper figures   -> paper/figures/fig_*.pdf
"$PY" make_tables.py                   # ablation table  -> paper/tables/ablation.tex
cd ../paper
if command -v latexmk >/dev/null; then
  latexmk -pdf -interaction=nonstopmode main.tex >/dev/null && echo "paper/main.pdf built"
else
  echo "latexmk not found: build paper/main.tex with any LaTeX distribution"
fi
