#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-$(pwd)}
cd "$ROOT"

SEEDS=(40001 40002 40003 40004 40005)
SOURCE_CONFIG_DIR=artifacts/configs/phase40_repeated_nested_v1
CONFIG_DIR=artifacts/configs/phase58_repeated_inner4_v1

mkdir -p \
  "$CONFIG_DIR" \
  artifacts/checkpoints/phase58_repeated_inner4_v1 \
  artifacts/logs/phase58/repeated_inner4 \
  artifacts/predictions/phase58_repeated_inner4_v1 \
  artifacts/results/phase58_repeated_inner4_v1 \
  reports/phase58_repeated_inner4_v1

uv run python - "$SOURCE_CONFIG_DIR" "$CONFIG_DIR" <<'PY'
import hashlib
import json
import pathlib
import sys

source_dir = pathlib.Path(sys.argv[1])
output_dir = pathlib.Path(sys.argv[2])
for seed in (40001, 40002, 40003, 40004, 40005):
    source = source_dir / f"phase40_fever_repeated_nested_seed_{seed}_v1.json"
    if not source.is_file():
        raise SystemExit(f"Missing frozen Phase 40 source config: {source}")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    config = json.loads(source.read_text(encoding="utf-8"))
    if int(config.get("assignment_seed", -1)) != seed:
        raise SystemExit(f"Assignment seed mismatch in {source}")
    config.pop("protocol", None)
    config["nested_selection_protocol"] = "true_inner_4fold_cv_v1"
    config["protocol_amendment_status"] = (
        "post_audit_pre_frozen_true_inner4_sensitivity"
    )
    config["source_single_inner_config"] = str(source)
    config["source_single_inner_config_sha256"] = source_sha256
    output = output_dir / f"phase58_fever_repeated_inner4_seed_{seed}_v1.json"
    output.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
PY

run_seed() {
  local seed=$1
  local result="artifacts/results/phase58_repeated_inner4_v1/phase58_fever_repeated_inner4_seed_${seed}_v1.json"
  if [[ -s "$result" ]]; then
    printf '[phase58-inner4-repeat] seed %s result already exists; preserving it\n' "$seed"
    return
  fi
  PHASE38_CANDIDATE_JOBS=${PHASE38_CANDIDATE_JOBS:-8} \
    uv run python -m probe_hygiene.fever_nested_selection \
      --config "$CONFIG_DIR/phase58_fever_repeated_inner4_seed_${seed}_v1.json" \
      --base-dir . \
      --checkpoint-dir "artifacts/checkpoints/phase58_repeated_inner4_v1/seed_${seed}" \
      --output-json "$result" \
      --predictions-jsonl "artifacts/predictions/phase58_repeated_inner4_v1/phase58_fever_repeated_inner4_seed_${seed}_v1_predictions.jsonl" \
      --report-md "reports/phase58_repeated_inner4_v1/phase58_fever_repeated_inner4_seed_${seed}_v1.md" \
      --quiet
}

run_pair() {
  local first=$1
  local second=${2:-}
  run_seed "$first" \
    >"artifacts/logs/phase58/repeated_inner4/p58_inner4_seed_${first}.log" 2>&1 &
  local first_pid=$!
  local second_pid=
  if [[ -n "$second" ]]; then
    run_seed "$second" \
      >"artifacts/logs/phase58/repeated_inner4/p58_inner4_seed_${second}.log" 2>&1 &
    second_pid=$!
  fi
  local pair_status=0
  if ! wait "$first_pid"; then
    pair_status=1
  fi
  if [[ -n "$second_pid" ]] && ! wait "$second_pid"; then
    pair_status=1
  fi
  if ((pair_status != 0)); then
    printf '[phase58-inner4-repeat] failed seed pair: %s %s\n' "$first" "$second" >&2
    return "$pair_status"
  fi
}

run_pair 40001 40002
run_pair 40003 40004
run_pair 40005

aggregate_args=()
for seed in "${SEEDS[@]}"; do
  aggregate_args+=(
    --result
    "${seed}=artifacts/results/phase58_repeated_inner4_v1/phase58_fever_repeated_inner4_seed_${seed}_v1.json"
  )
done

uv run python -m probe_hygiene.fever_repeated_inner4_selection \
  --prepare-summary artifacts/results/phase40_fever_repeated_nested_prepare_v1.json \
  "${aggregate_args[@]}" \
  --historical-canonical artifacts/results/phase38_fever_page_nested_selection_v2.json \
  --inner4-canonical artifacts/results/phase57_fever_page_inner4cv_selection_v1.json \
  --historical-repeated artifacts/results/phase40_fever_repeated_nested_selection_v1.json \
  --output-json artifacts/results/phase58_fever_repeated_inner4_selection_v1.json \
  --report-md reports/phase58_fever_repeated_inner4_selection_v1.md \
  --quiet

printf '[phase58-inner4-repeat] five frozen assignments and aggregate complete\n'
