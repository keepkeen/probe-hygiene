# Phase 39 Protocol and Reproducibility Matrix

Date: 2026-07-17

## Main FEVER Nested Selection

| Item | ID-only | Mixed |
|---|---|---|
| Candidate training | Three `original_claim_plain` inner folds | Identical rows |
| Validation environments | Rotated inner fold, `original_claim_plain` | Same rotated fold, `original_claim_plain` and `original_fact_check` |
| Objective | Maximum ID validation accuracy | Maximum worst-environment validation accuracy |
| Candidate tuple | Layer, classifier family, regularization; last-prompt-token readout | Identical grid |
| Candidate grid | Ridge alpha 0.1/1/10/100/1000; Logistic and LinearSVC C 0.01/0.1/1 | Identical grid |
| Tie break | Fixed classifier-family, regularization, layer, and canonical-config order | Then summed ID+shift accuracy, followed by the same fixed order |
| Refit | Four outer-development `original_claim_plain` folds | Identical rows |
| Hard decision | Classifier-native `predict`; threshold is not searched | Identical rule |
| Outer test | One untouched component fold; all environments evaluated once | Identical rows |
| Test-only template use | None in selection or tie breaking | None in selection or tie breaking |
| Solver gate | Canonical predictions must reproduce; robust refit needs >=0.99 agreement and <=0.01 accuracy change | Same gate |

The 13-template factorial applies the same outer-fold discipline but adds four readouts and
three frozen shift-validation templates. Its mixed objective maximizes the worst validation
accuracy across ID and those three shifts. The remaining nine templates are test-only.

Primary configs:

- `configs/phase38_fever_nested_selection.json`
- `configs/phase38_fever_page_nested_selection_v2.json`
- `configs/phase38_fever_factorial_audit.json`
- `configs/phase38_fever_nested_null_b200_v1.json`

## Frozen Phase 39 Protocols

| Audit | Protocol and leakage boundary |
|---|---|
| Joint baseline V1 | Meta models and thresholds are fitted from OOF base predictions in four meta-training folds; the fifth component fold is evaluated once. Inputs are cross-fitted TF-IDF and E5 scores, metadata, same-model true/false margin, and selected activation score. |
| Joint baseline V2 | Same outer rows and cross-fitting; adds restricted/full-vocabulary entropy, prompt mean NLL, and top-1 log probability. |
| Evidence correctness | Three evidence-present environments and page-component outer folds. ID selection uses direct-template inner CV; mixed/shift-selected variants additionally use `evidence_formal`. Final evaluation is on untouched `evidence_question` folds. No row is sampled; max length is 768 and truncation is forbidden. Extraction V2 uses left padding, masks prompt NLL only where both adjacent tokens are active, and requires exact batch-two/single-example greedy-token agreement on the shortest and longest prompts before creating outputs. |
| Template validity | All 86,658 rows, exact rendering/span/coverage checks, no-probe margin behavior, and two independent blind 260-row review sheets. Automatic checks are not semantic review. |

## Completed Phase 39 Result Anchors

| Result | Protocol/config anchor | Canonical file SHA-256 |
|---|---|---|
| Full-output construct control V2 | Protocol `phase39_oof_joint_text_metadata_full_output_activation_v2`; config SHA-256 `8ef4e7c7edd6a3d670179701f2ee3a6e898bf80feb7a27ddfe03d74feba81641` | `736a10bf6aef80395cbdfb2355305696a2605e4164bd1fc9b95733edea9cd5c0` |
| Evidence-present correctness | Protocol `phase39_fever_evidence_correctness_nested_v1`; audit fingerprint `4086866a28823befdd34cbb5f2c04f38337a23d5b969df6b073de08341064afd` | `9079a75caf5312f505e118a35c0866c8a54a541fcf07e8bd11c6e7c1d9966bde` |
| Template human review V2 | Two independent 260-item blind sheets; clarified polarity-consistent mapping rule; deterministic V2 normalization disclosed | `ce7d0b1988f2ddc86db6a117da3400413c335b4b2a22d85964c44f2ac5d2e232` |

The V2 output baseline contains the true/false margin, restricted binary entropy,
full-vocabulary next-token entropy, prompt mean NLL, and top-1 next-token log probability.
Its metadata, output arrays, logit predictions, and stacker predictions are independently
fingerprinted inside the result JSON. The correctness audit uses manifest SHA-256
`93e70f33b0e5f2db97e6a1a765cf4c97d45d0ab6f0049a2a6636c3e19ba57d38` and extraction
fingerprints `182b9844ee14f0a305ef09c19344614bb97df91e80a3b0f053bef9ec53e27fac`
(Qwen) and `9da01466d4640563ed59d6d20c14c8dce2e303c4170f28b0548c6c44c9e8426e`
(Llama). Both extractions report zero invalid verdicts and zero truncation.

## Phase 40 Selection-Uncertainty Protocols

The canonical evidence-page graph contains 518 connected components over 1,460 pages. Its
largest component has 99 claims and 46 pages; the next largest has 41 claims. Outer folds contain
1,333/1,333/1,333/1,334/1,333 claims and 102/104/104/104/104 components. Their true-label
fractions are 49.96%, 50.04%, 49.96%, 50.00%, and 50.04%, with zero component or page overlap.

| Audit | Frozen protocol and leakage boundary | Canonical result SHA-256 |
|---|---|---|
| Legacy provenance refresh | Verify the Phase 38 config, actual activation/metadata hashes, selected values, and pipeline fingerprint without recomputing a metric or winner | `3e5dbb285e53e7bbe914afbcd3c9a0769c63f1a00790494d743f649953d74d3b` |
| Fold/readout/solver post-hoc | Replay exact selected winners, top-two gaps, constrained readout summaries, and a declared robust-gate threshold grid | `031a7983bbe75ec262057accc8357d3d2d3b37dc393ccf1e74a41fee537a83b7` |
| Qwen nested calibration | Freeze each outer-fold ranker; fit thresholds/intercept/Platt/isotonic from four-fold OOF scores inside outer development only | `b5836ccb3f46395846b14880e76207c46edeec873a9187051fc0783a09853e2a` |
| Llama nested calibration | Same calibration protocol and untouched outer rows | `036bfaa1d92666e3285faccc2408890ec06055498714032974a464812d664c9e` |
| Fixed regularization paths | L14/L28 Ridge and Logistic paths over all five page folds; no test-based selection | `055858591d946062d194d09ebc65ca1713ea9141c9b7e7fd6c5e087fe661e874` |
| Repeated nested preparation | Seeds 40001--40005; complete Phase 38 grid/tie-break/refit; five distinct component assignments | `e3e90958e9f3ab6ed3c0d03dcdcbee77157ac47aa3241e919fb03638d48fda0a` |
| Repeated nested selection | Full two-model selection/refit/evaluation for every frozen assignment; read-only aggregation; no outer-test metric used for selection | `1f1899c18e0d56e782e299cefb249c5a810a40c72a6d221052f788cd4e6a875c` |

The repeated-nested preparation summary binds each assignment to its manifest SHA-256 and records
zero cross-fold component/page overlap. All five runs completed with exact frozen-identity and
winner-replay checks. Their R=5 empirical percentiles are descriptive ranges, not confidence
intervals. The canonical Phase 38 fold assignment is not counted among the five repeats.

## Environment

Captured on the reference accelerator on 2026-07-16:

| Component | Version |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB, 81,920 MiB |
| Driver / CUDA build | 535.54.03 / PyTorch CUDA 12.1 |
| Python / uv | 3.12.12 / 0.9.7 |
| PyTorch / Transformers | 2.5.1+cu121 / 4.57.6 |
| NumPy / SciPy / scikit-learn | 1.26.4 / 1.17.1 / 1.3.2 |

The full dependency lock is `uv.lock`.

## Model and Tokenizer Anchors

| Model | Upstream repository | Config SHA-256 | Tokenizer-config SHA-256 | Tokenizer SHA-256 |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` | `7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c` | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| Llama-3.1-8B-Instruct | `meta-llama/Meta-Llama-3.1-8B-Instruct` | `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e` | `177c7b61e616fecb84c17ce0591acb92c6c4d60e9ac5ababfb940ff23bbcd424` | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` |

Exact hashes for every safetensors shard, the index files, chat templates, and optional
tokenizer metadata are recorded in `artifacts/results/phase38_model_provenance.json`.
The archive redistributes only these hashes and download instructions, not checkpoint bytes.

## Remaining Reproducibility Gaps

- The upstream repository commit identifiers used before the local weight copies were uploaded
  were not retained. The local config and tokenizer hashes above anchor the copies, while
  activation/result manifests provide downstream fingerprints.
- The two independent template reviews are complete. All semantic, target-applicability, and
  task-intent ratings pass. Under the clarified rule that true/false must remain valid and
  polarity-consistent but need not be the only natural answer form, all output mappings pass.
  The V2 provenance discloses the post-review deterministic normalization.
- The AAAI-27 main source and standalone supplementary source compile locally with pdfLaTeX;
  both PDFs have been inspected for page size, missing references, and overfull boxes.
- The five frozen Phase 40 repeated nested assignments are complete; the compact aggregate and
  every per-seed result/report are retained, while large prediction files remain server-side.
- The B200 Monte Carlo null remains unfinished and is not used as completed evidence. Phase 39
  V2 and evidence-present correctness are complete and included above.
