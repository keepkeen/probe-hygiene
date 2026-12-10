<div align="center">

# Probe Hygiene: Same Hidden States, Opposite Probe Conclusions

**Liming Liu**  
Northeastern University, Shenyang, China

**AAAI 2027 (Main Technical Track)**

[[Paper (arXiv)](https://arxiv.org/abs/TO-BE-FILLED)] ·
[[Supplementary material](paper/supplementary.pdf)] ·
[[Reproduce in minutes](#reproduce-the-paper-cpu-minutes)] ·
[[Citation](#citation)]

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![Tests](https://img.shields.io/badge/tests-97%20passed-brightgreen.svg)

</div>

Linear probes on LLM hidden states are routinely read as evidence about what a model represents.
This repository contains the code, frozen protocols, data manifests, prediction-level artifacts, and
paper sources for **Probe Hygiene**, a three-stage audit showing that probe conclusions are properties of
the *whole evaluation pipeline* (data construction, readout, selection rule, solver, threshold), not of a
hidden-state layer alone.

<p align="center"><img src="docs/assets/framework.png" width="95%" alt="Probe Hygiene framework"></p>

## Highlights

- **Shortcut diagnosis.** Paired, label-balanced prompt interventions collapse planted-shortcut accuracy
  from 0.76–0.97 to at most 0.009, exposing shortcuts that semantic grouping misses.
- **Selection stability.** On claim-only FEVER with Llama-3.1-8B, two defensible inner-validation rules give
  shift-aware probe selection a locked-test effect of −1.74 or +1.56 points on identical outer folds
  (evidence-page-component 95% CIs [−2.31, −1.21] and [+0.87, +2.25]). The gain shrinks to +0.17 points
  once a 0.2-point validation margin is required, coincides with lower AUROC, and averages −0.07 / +0.46
  points over five further fold assignments.
- **Construct bounding.** Readout choice alone can reverse the sign of a shift-selection effect; under a
  fully nested stacker, activation gains over text-plus-output baselines are positive on the training
  prompt but small in AUROC and negative in balanced accuracy on an unseen prompt.

<p align="center"><img src="docs/assets/selection_forest.png" width="90%" alt="Selection comparison"></p>

## Repository layout

```text
src/probe_hygiene/   library: manifests, activation extraction, probes, nested selection, audits, stackers
scripts/             paper asset generation, metric replay, full-data pipelines
configs/             frozen protocol configurations (selection, factorial, stackers)
data/manifests/      gzip-compressed FEVER / TruthfulQA manifests and summaries
artifacts/results/   canonical result JSON behind every table and figure
artifacts/predictions/ compact out-of-fold predictions used for metric replay
paper/               LaTeX sources of the camera-ready paper and supplement
reports/             protocol and result reports
tests/               unit and regression tests
docs/                reproduction guide, model download/verification guide
```

## Installation

We use [uv](https://docs.astral.sh/uv/) with a locked dependency graph (`uv.lock`).

```bash
git clone https://github.com/keepkeen/probe-hygiene.git
cd probe-hygiene
uv sync --frozen --extra dev --extra paper          # CPU analysis + figures (no PyTorch)
uv sync --frozen --extra dev --extra paper --extra llm   # adds PyTorch/Transformers for extraction
```

## Reproduce the paper (CPU, minutes)

All tables, figures, and in-text numbers are regenerated from the released results and predictions:

```bash
bash scripts/reproduce_paper.sh            # tests, metric replay, tables, figures, PDFs (needs pdflatex)
```

The script runs the test suite, replays 924 headline metric checks from prediction-level files,
recomputes the page-component clustered intervals and the cross-procedure near-optimality audit, and
regenerates `paper/generated/*.tex` and `paper/figures/*`. See [docs/REPRODUCTION.md](docs/REPRODUCTION.md)
for the individual commands.

## Full pipeline from model weights

Activation caches and model weights are not redistributed. To rerun extraction and selection from weights
(one 80 GB GPU), download and verify the checkpoints with [docs/MODEL_DOWNLOADS.md](docs/MODEL_DOWNLOADS.md), then:

```bash
QWEN_MODEL=models/Qwen2.5-7B-Instruct LLAMA_MODEL=models/Meta-Llama-3.1-8B-Instruct \
  bash scripts/run_phase38_from_weights.sh all
bash scripts/cr_run_nested_stacker.sh       # fully nested joint stacker (supplement Tables 28-29)
```

## Main components

| Stage | Module(s) | Paper |
|---|---|---|
| Manifests and paired prompt interventions | `manifest.py`, `fever.py`, `truthfulness.py` | Q1, Fig. 3 |
| Activation extraction (four readouts) | `activations.py` | Setup |
| Nested ID-only vs. shift-aware selection | `fever_nested_selection.py`, `fever_page_folds.py`, `fever_repeated_nested_selection.py` | Q2, Fig. 4, Table 1 |
| Near-tie, calibration, solver replay | `fever_selection_margin_audit.py`, `fever_nested_calibration_audit.py`, `fever_convergence_audit.py` | Q2, supplement |
| 13-environment readout factorial | `fever_factorial.py`, `fever_factorial_audit.py` | Q3a, Fig. 5A–B |
| Text / output / activation stackers | `fever_score_stacker.py`, `fever_joint_output_stacker_nested.py` | Q3b, Fig. 5C |

**Camera-ready correction.** The joint text/output/activation stacker of the reviewed version trained its
meta-classifier on base scores that had seen the meta test fold and fit one meta-classifier per prompt.
`fever_joint_output_stacker_nested.py` replaces it with a fully nested design (selection, base models, and
meta-classifier for each outer fold use only the other four folds; the meta-classifier is fit on the ID
prompt only). `tests/test_fever_joint_output_stacker_nested.py` checks that flipping the labels of an outer
fold leaves that fold's predictions unchanged.

## Data and licenses

Code is released under the [MIT License](LICENSE). Derived FEVER (CC BY-SA 3.0) and TruthfulQA
(Apache 2.0) manifests are redistributed under their upstream terms; the controlled-reasoning question text
is not redistributed. Model weights are not included. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@inproceedings{liu2027probehygiene,
  title     = {Probe Hygiene: Same Hidden States, Opposite Probe Conclusions},
  author    = {Liu, Liming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

Questions and issues: please open a GitHub issue.
