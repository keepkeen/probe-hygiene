#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(pwd)}
QWEN_MODEL=${QWEN_MODEL:-}
LLAMA_MODEL=${LLAMA_MODEL:-}
MODE=${1:-help}

usage() {
  cat <<'EOF'
Usage: QWEN_MODEL=/path/to/qwen LLAMA_MODEL=/path/to/llama \
  bash scripts/run_phase38_from_weights.sh MODE

MODE is one of:
  extract-three-template  Extract last-prompt-token activations for the nested audit.
  nested                 Run semantic-group and evidence-page nested selection.
  extract-factorial      Extract all four factorial readouts.
  factorial              Run the 13-template factorial audit.
  all                    Run all stages in dependency order.

This is a full-data reproduction entry point. It does not download models and
does not run the unfinished Monte Carlo null. Expect the extraction and nested
search stages to require an 80 GB-class accelerator and substantial wall time.
EOF
}

require_models() {
  if [[ -z "$QWEN_MODEL" || -z "$LLAMA_MODEL" ]]; then
    printf 'QWEN_MODEL and LLAMA_MODEL must be set.\n' >&2
    exit 2
  fi
}

inflate_manifest() {
  local path=$1
  if [[ ! -f "$path" ]]; then
    gzip -dc "${path}.gz" > "$path"
  fi
}

prepare() {
  cd "$ROOT"
  mkdir -p artifacts/activations artifacts/checkpoints artifacts/predictions artifacts/results reports
  inflate_manifest data/manifests/fever_factuality_phase24_three_template.jsonl
  inflate_manifest data/manifests/phase38_fever_all_evidence_page_component_disjoint_v2.jsonl
  inflate_manifest data/manifests/phase38_fever_template_readout_factorial.jsonl
}

extract_three_template() {
  require_models
  prepare
  PYTHONPATH=src uv run --extra llm python -m probe_hygiene.activations \
    --manifest data/manifests/fever_factuality_phase24_three_template.jsonl \
    --model "$QWEN_MODEL" \
    --output artifacts/activations/qwen25_7b_fever_factuality_phase24_three_template.npz \
    --metadata-output artifacts/activations/qwen25_7b_fever_factuality_phase24_three_template.metadata.jsonl \
    --layers 0,14,28 --batch-size 8 --max-length 512 --dtype bfloat16 \
    --representation last_prompt_token --fail-on-truncation
  PYTHONPATH=src uv run --extra llm python -m probe_hygiene.activations \
    --manifest data/manifests/fever_factuality_phase24_three_template.jsonl \
    --model "$LLAMA_MODEL" \
    --output artifacts/activations/llama31_8b_fever_factuality_phase27_three_template.npz \
    --metadata-output artifacts/activations/llama31_8b_fever_factuality_phase27_three_template.metadata.jsonl \
    --layers 0,14,28,32 --batch-size 8 --max-length 512 --dtype bfloat16 \
    --representation last_prompt_token --fail-on-truncation
}

run_nested() {
  prepare
  PYTHONPATH=src uv run python -m probe_hygiene.fever_nested_selection \
    --config configs/phase38_fever_nested_selection.json --base-dir . \
    --checkpoint-dir artifacts/checkpoints/phase38_fever_nested_selection_v2 \
    --output-json artifacts/results/phase38_fever_nested_selection_v2.json \
    --predictions-jsonl artifacts/predictions/phase38_fever_nested_selection_predictions.jsonl \
    --report-md reports/phase38_fever_nested_selection_v2.md --quiet
  PYTHONPATH=src uv run python -m probe_hygiene.fever_nested_selection \
    --config configs/phase38_fever_page_nested_selection_v2.json --base-dir . \
    --checkpoint-dir artifacts/checkpoints/phase38_fever_page_nested_selection_v2 \
    --output-json artifacts/results/phase38_fever_page_nested_selection_v2.json \
    --predictions-jsonl artifacts/predictions/phase38_fever_page_nested_selection_v2_predictions.jsonl \
    --report-md reports/phase38_fever_page_nested_selection_v2.md --quiet
}

extract_factorial() {
  require_models
  prepare
  PYTHONPATH=src uv run --extra llm python -m probe_hygiene.activations \
    --manifest data/manifests/phase38_fever_template_readout_factorial.jsonl \
    --model "$QWEN_MODEL" \
    --output artifacts/activations/phase38_fever_factorial_qwen25_7b.npy \
    --layers 0,6,12,14,21,28 --batch-size 4 --max-length 512 --dtype bfloat16 \
    --representation last_prompt_token,claim_final_token,mean_claim,mean_prompt \
    --storage memmap --reuse-manifest-metadata --fail-on-truncation
  PYTHONPATH=src uv run --extra llm python -m probe_hygiene.activations \
    --manifest data/manifests/phase38_fever_template_readout_factorial.jsonl \
    --model "$LLAMA_MODEL" \
    --output artifacts/activations/phase38_fever_factorial_llama31_8b.npy \
    --layers 0,6,12,14,20,28,32 --batch-size 4 --max-length 512 --dtype bfloat16 \
    --representation last_prompt_token,claim_final_token,mean_claim,mean_prompt \
    --storage memmap --reuse-manifest-metadata --fail-on-truncation
}

run_factorial() {
  prepare
  PYTHONPATH=src uv run python -m probe_hygiene.fever_factorial_audit \
    --config configs/phase38_fever_factorial_audit.json --base-dir . \
    --checkpoint-dir artifacts/checkpoints/phase38_fever_factorial_audit \
    --output-json artifacts/results/phase38_fever_factorial_audit.json \
    --predictions-jsonl artifacts/predictions/phase38_fever_factorial_audit_predictions.jsonl \
    --report-md reports/phase38_fever_factorial_audit.md --quiet
}

case "$MODE" in
  extract-three-template) extract_three_template ;;
  nested) run_nested ;;
  extract-factorial) extract_factorial ;;
  factorial) run_factorial ;;
  all)
    extract_three_template
    run_nested
    extract_factorial
    run_factorial
    ;;
  help|-h|--help) usage ;;
  *) usage >&2; exit 2 ;;
esac
