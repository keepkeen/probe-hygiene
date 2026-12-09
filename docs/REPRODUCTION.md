# Reproduction Guide

All commands run from the repository root. `bash scripts/reproduce_paper.sh` runs steps 2-6 in order.

## 1. Create the Locked Environment

Install `uv`, then create the CPU analysis/paper environment:

```bash
uv sync --frozen --extra dev --extra paper
```

The full model-extraction environment is separate:

```bash
uv sync --frozen --extra dev --extra paper --extra llm
```

## 2. Replay Headline Metrics

```bash
uv run python scripts/recompute_headline_metrics.py --root .   --output /tmp/probe_hygiene_headline_metric_check.json
uv run python scripts/generate_aaai27_canonical_metrics.py --check
```

This replays 924 accuracy, balanced-accuracy, fold-weighted AUROC, and
predicted-positive-rate checks from the compact Phase 21, nested-selection,
page-component, inner-four-fold, and factorial predictions. It compares them with
canonical JSON and exits nonzero on any discrepancy above 1e-12.

## 3. Camera-Ready Audits

```bash
uv run python scripts/cr_selection_cluster_intervals.py        # page-component clustered headline intervals
uv run python scripts/cr_cross_procedure_near_optimality.py    # cross-procedure development gaps
uv run python scripts/cr_make_camera_ready_assets.py           # paper/generated/cr_*.tex
```

The fully nested joint stacker (`artifacts/results/cr_fever_joint_output_stacker_nested_v{1,2}.json`)
needs activation caches and is rerun with `bash scripts/cr_run_nested_stacker.sh` after the full-data
pipeline (step 7).

## 4. Regenerate Figures and Supplement Tables

```bash
uv run --extra paper python scripts/make_phase38_paper_figures.py
uv run --extra paper python scripts/make_phase41_readout_construct_figure.py
uv run python scripts/generate_aaai27_supplement_tables.py
```

All raw numeric inputs are under `artifacts/results/`; outputs go to `paper/figures/` and
`paper/generated/`.

## 5. Compile Main and Supplementary PDFs

The commands require a standard pdfLaTeX/BibTeX installation:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex

pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
bibtex supplementary
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
```

## 6. Run Tests

```bash
cd ..
PYTHONPATH=src:. uv run --extra dev python -m pytest -q
```

## 7. Full FEVER Reproduction from Weights

Download and verify Qwen/Llama checkpoints as described in `MODEL_DOWNLOADS.md`,
then run the explicit full-data stages:

```bash
QWEN_MODEL=models/Qwen2.5-7B-Instruct LLAMA_MODEL=models/Meta-Llama-3.1-8B-Instruct bash scripts/run_phase38_from_weights.sh all
```

This path inflates the bundled manifests, extracts activations, and reruns nested
and factorial selection. Activations are deliberately not bundled. Exact byte
reproduction additionally requires checkpoint hashes, dependency versions, and
hardware numerics matching the recorded provenance. The unfinished B200 null is
not launched by this script.
