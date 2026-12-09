#!/usr/bin/env bash
# Fully nested joint text/output/activation stacker (camera-ready Tables 30-31, Figure 5C).
# Requires the full-data artifacts that are not redistributed here: activation caches
# (artifacts/activations/*.npz), E5 claim embeddings (artifacts/embeddings/), output-feature arrays
# (artifacts/logits/), logit-margin predictions, and uncompressed manifests. See docs/REPRODUCTION.md.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$ROOT"
mkdir -p artifacts/logs/cr artifacts/results artifacts/predictions
for v in v1 v2; do
  PYTHONPATH=src python -m probe_hygiene.fever_joint_output_stacker_nested \
    --config "configs/cr_fever_joint_output_stacker_nested_${v}.json" --base-dir . \
    --output-json "artifacts/results/cr_fever_joint_output_stacker_nested_${v}.json" \
    --output-predictions "artifacts/predictions/cr_fever_joint_output_stacker_nested_${v}.jsonl" \
    > "artifacts/logs/cr/nested_${v}.log" 2>&1
done
