#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(pwd)}
cd "$ROOT"

mkdir -p artifacts/logs/phase58 artifacts/results reports

RESULT=artifacts/results/phase57_fever_page_inner4cv_selection_v1.json
PREDICTIONS=artifacts/predictions/phase57_fever_page_inner4cv_selection_v1_predictions.jsonl
CONFIG=configs/phase57_fever_page_inner4cv_selection_v1.json
MANIFEST=data/manifests/phase38_fever_all_evidence_page_component_disjoint_v2.jsonl

PYTHONPATH=src uv run python -m probe_hygiene.fever_selection_margin_audit \
  --nested-result "$RESULT" \
  --predictions "$PREDICTIONS" \
  --output-json artifacts/results/phase58_fever_selection_margin_sensitivity_v1.json \
  --report-md reports/phase58_fever_selection_margin_sensitivity_v1.md \
  --bootstrap-samples 20000 \
  --seed 5801 \
  --quiet \
  > artifacts/logs/phase58/p58_selection_margin.log 2>&1

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

status=0

PYTHONPATH=src uv run python -m probe_hygiene.fever_convergence_audit \
  --config "$CONFIG" \
  --nested-result "$RESULT" \
  --predictions "$PREDICTIONS" \
  --base-dir . \
  --protocol phase58_true_inner4_selected_configuration_convergence_v1 \
  --output-json artifacts/results/phase58_fever_inner4_selected_convergence_v1.json \
  --report-md reports/phase58_fever_inner4_selected_convergence_v1.md \
  --require-stable \
  > artifacts/logs/phase58/p58_inner4_convergence.log 2>&1 &
convergence_pid=$!

PYTHONPATH=src uv run python -m probe_hygiene.fever_nested_calibration_audit \
  --nested-result "$RESULT" \
  --manifest "$MANIFEST" \
  --activations artifacts/activations/qwen25_7b_fever_factuality_phase24_three_template.npz \
  --model-id qwen25_7b \
  --audit-context phase58_inner4 \
  --output-json artifacts/results/phase58_fever_inner4_qwen25_7b_calibration_v1.json \
  --report-md reports/phase58_fever_inner4_qwen25_7b_calibration_v1.md \
  --seed 5802 \
  --ece-bins 10 \
  --quiet \
  > artifacts/logs/phase58/p58_inner4_qwen_calibration.log 2>&1 &
qwen_pid=$!

PYTHONPATH=src uv run python -m probe_hygiene.fever_nested_calibration_audit \
  --nested-result "$RESULT" \
  --manifest "$MANIFEST" \
  --activations artifacts/activations/llama31_8b_fever_factuality_phase27_three_template.npz \
  --model-id llama31_8b \
  --audit-context phase58_inner4 \
  --output-json artifacts/results/phase58_fever_inner4_llama31_8b_calibration_v1.json \
  --report-md reports/phase58_fever_inner4_llama31_8b_calibration_v1.md \
  --seed 5803 \
  --ece-bins 10 \
  --quiet \
  > artifacts/logs/phase58/p58_inner4_llama_calibration.log 2>&1 &
llama_pid=$!

for pid in "$convergence_pid" "$qwen_pid" "$llama_pid"; do
  if ! wait "$pid"; then
    status=1
  fi
done

if ((status != 0)); then
  printf '[phase58] one or more low-cost audits failed; inspect phase58 logs\n' >&2
  exit "$status"
fi

printf '[phase58] margin, convergence, and calibration audits complete\n'
