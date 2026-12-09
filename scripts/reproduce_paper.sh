#!/usr/bin/env bash
# Regenerate every table, figure and in-text number of the AAAI-27 paper from released artifacts.
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --frozen --extra dev --extra paper
PYTHONPATH=src:. uv run --no-sync python -m pytest -q -p no:warnings
uv run --no-sync python scripts/recompute_headline_metrics.py --root . --output "${TMPDIR:-/tmp}/probe_hygiene_headline_metric_check.json"
uv run --no-sync python scripts/generate_aaai27_canonical_metrics.py
uv run --no-sync python scripts/cr_selection_cluster_intervals.py
uv run --no-sync python scripts/cr_cross_procedure_near_optimality.py
uv run --no-sync python scripts/cr_make_camera_ready_assets.py
uv run --no-sync python scripts/generate_aaai27_supplement_tables.py
uv run --no-sync python scripts/make_phase38_paper_figures.py
uv run --no-sync python scripts/make_phase41_readout_construct_figure.py
if command -v pdflatex >/dev/null 2>&1; then
  cd paper
  for doc in main supplementary; do
    pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
    bibtex "$doc" >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
    pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  done
  echo "Built paper/main.pdf and paper/supplementary.pdf"
else
  echo "pdflatex not found; skipped PDF build"
fi
