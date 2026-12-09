# Model Download and Byte Verification

The evaluated checkpoints were copied locally before upstream revisions were
recorded. Consequently, a repository name alone cannot guarantee byte identity.
Download the current upstream snapshot, then compare every file hash with
`artifacts/results/phase38_model_provenance.json`. A mismatch means the model is
the same named release but not the exact evaluated byte snapshot.

## Download

Install the Hugging Face command-line client in an isolated `uv` environment:

```bash
uvx --from huggingface-hub hf download \
  Qwen/Qwen2.5-7B-Instruct \
  --local-dir models/Qwen2.5-7B-Instruct

# Requires prior license acceptance and an authenticated Hugging Face token.
uvx --from huggingface-hub hf download \
  meta-llama/Meta-Llama-3.1-8B-Instruct \
  --local-dir models/Meta-Llama-3.1-8B-Instruct

uvx --from huggingface-hub hf download \
  intfloat/e5-large-v2 \
  --local-dir models/e5-large-v2
```

Do not commit these directories; they are covered by `.gitignore`.

## Verify

The project utility hashes metadata, chat templates, the safetensors index, and
every weight shard:

```bash
cp configs/phase38_model_provenance.example.json \
  configs/phase38_model_provenance.local.json
# Edit only the two local paths in the .local.json file.

PYTHONPATH=src uv run --extra llm python -m probe_hygiene.model_provenance \
  --config configs/phase38_model_provenance.local.json \
  --output-json artifacts/results/model_provenance_local.json \
  --report-md reports/model_provenance_local.md
```

Compare the resulting `weight_shards`, `metadata_files`, and
`chat_template_sha256` fields with the frozen provenance JSON. The recorded
upstream commit field is deliberately `not_recorded`; it must not be replaced by
an inferred revision.
