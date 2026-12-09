#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(pwd)}
PHASE38_CANDIDATE_JOBS=${PHASE38_CANDIDATE_JOBS:-8}
export PHASE38_CANDIDATE_JOBS

cd "$ROOT"
mkdir -p \
  artifacts/checkpoints/phase57_fever_page_inner4cv_selection_v1 \
  artifacts/logs/phase57 \
  artifacts/predictions \
  artifacts/results \
  reports

PYTHONPATH=src uv run python -m probe_hygiene.fever_nested_selection \
  --config configs/phase57_fever_page_inner4cv_selection_v1.json \
  --base-dir . \
  --checkpoint-dir artifacts/checkpoints/phase57_fever_page_inner4cv_selection_v1 \
  --output-json artifacts/results/phase57_fever_page_inner4cv_selection_v1.json \
  --predictions-jsonl artifacts/predictions/phase57_fever_page_inner4cv_selection_v1_predictions.jsonl \
  --report-md reports/phase57_fever_page_inner4cv_selection_v1.md \
  --quiet

printf '[phase57] page-component true inner-4-fold CV audit complete\n'
