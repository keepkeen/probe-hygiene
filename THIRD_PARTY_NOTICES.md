# Third-Party Data, Models, and Software

This file records the principal external materials needed to reproduce the
paper. It is an attribution and redistribution guide, not legal advice. The
archive contains no model weights or activation arrays.

## Datasets

### FEVER

- Source: <https://fever.ai/dataset/fever.html>
- Paper record: <https://aclanthology.org/N18-1074/>
- License: FEVER annotations and the underlying Wikipedia-derived material are
  distributed under the applicable Wikipedia terms or Creative Commons
  Attribution-ShareAlike 3.0.
- Archive contents: derived binary claim manifests and deterministic split
  metadata. SUPPORTS maps to true, REFUTES maps to false, and NOT ENOUGH INFO
  is excluded. Evidence text is not redistributed in this archive.

### TruthfulQA

- Source: <https://github.com/sylinrl/TruthfulQA>
- Paper record: <https://aclanthology.org/2022.acl-long.229/>
- License: Apache License 2.0, as declared by the official repository.
- Archive contents: a derived two-template binary manifest containing one
  truthful and one incorrect answer per question.

### Controlled Reasoning E44

The controlled reasoning manifest was assembled from locally cached mathematics
benchmark exports. The original download revisions and a single authoritative
redistribution license were not retained. To avoid asserting rights that have
not been verified, the public archive includes only its aggregate schema,
fingerprint, result JSON, and figure inputs, not the question text. Authors who
wish to release the full 2,560-row manifest must first identify every upstream
source and confirm its redistribution terms.

## Models

### Qwen2.5-7B-Instruct

- Repository: <https://huggingface.co/Qwen/Qwen2.5-7B-Instruct>
- License: Apache License 2.0, as declared by the model card.
- The exact local checkpoint bytes are identified by the per-shard SHA-256
  values in `artifacts/results/phase38_model_provenance.json`.

### Meta-Llama-3.1-8B-Instruct

- Repository: <https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct>
- License: Meta Llama 3.1 Community License and Acceptable Use Policy.
- Access is gated. Reproducers must accept Meta's terms and authenticate with
  Hugging Face. The archive does not sublicense or redistribute the weights.
- The exact local checkpoint bytes are identified by the per-shard SHA-256
  values in `artifacts/results/phase38_model_provenance.json`.

### E5-large-v2

- Repository: <https://huggingface.co/intfloat/e5-large-v2>
- License: MIT, as declared by the model card.
- Used only for the claim-text construct baseline; weights are not included.

Other historical model families appear in saved controlled-task summaries but
are not required to regenerate the submission's FEVER tables and figures. Their
weights are not included.

## Software

The Python dependency graph is pinned in `uv.lock`. Major libraries retain
their own licenses, including NumPy (BSD), SciPy (BSD), scikit-learn (BSD
3-Clause), PyTorch (BSD-style), Transformers (Apache 2.0), and Matplotlib
(Matplotlib/PSF-style). Installing dependencies does not copy their source or
license grants into the project license; consult each upstream distribution.

The AAAI LaTeX style and bibliography files are redistributed only as supplied
by the official AAAI-27 author kit and remain subject to AAAI's terms.
