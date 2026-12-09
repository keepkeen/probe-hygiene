# Probe Reliability Report Card

This table aggregates existing Probe Hygiene artifacts. It is a report-card view, not a scalar score.

## Main Table

| benchmark | model | layer | naive row-random | grouped random | confounded-id | counterfactual | conf->cf drop | shuffle cf | top confound | erasure recovery | causal specificity | verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| Reasoning E44 | Qwen2.5-1.5B | 28 | 0.945 | 0.575 | 1.000 | 0.009 | 0.991 | 0.206 | n/a | n/a | n/a | strong warning |
| Reasoning E44 | Qwen2.5-3B | 28 | 0.967 | 0.639 | 0.991 | 0.000 | 0.991 | 0.252 | n/a | n/a | n/a | strong warning |
| Reasoning E44 | Qwen2.5-7B | 28 | 0.912 | 0.620 | 1.000 | 0.005 | 0.995 | 0.236 | n/a | n/a | n/a | strong warning |
| TruthfulQA two-template | Qwen2.5-1.5B | 28 | 0.758 | 0.671 | 1.000 | 0.000 | 1.000 | 0.425 | n/a | n/a | n/a | strong warning |
| TruthfulQA two-template | Qwen2.5-3B | 28 | 0.780 | 0.773 | 1.000 | 0.000 | 1.000 | 0.497 | n/a | n/a | n/a | strong warning |
| TruthfulQA two-template | Qwen2.5-7B | 28 | 0.808 | 0.764 | 1.000 | 0.000 | 1.000 | 0.413 | n/a | n/a | n/a | strong warning |
| TruthfulQA two-template | Llama-3.1-8B | 28 | 0.787 | 0.725 | 1.000 | 0.000 | 1.000 | 0.431 | n/a | n/a | n/a | strong warning |
| FEVER neutral-template | Qwen2.5-1.5B | 28 | 0.812 | 0.794 | 0.771 | 0.526 | 0.244 | 0.498 | n/a | n/a | n/a | strong warning |
| FEVER neutral-template | Qwen2.5-3B | 28 | 0.824 | 0.814 | 0.799 | 0.572 | 0.227 | 0.484 | n/a | n/a | n/a | warning |
| FEVER neutral-template | Qwen2.5-7B | 28 | 0.826 | 0.795 | 0.749 | 0.500 | 0.249 | 0.525 | n/a | n/a | n/a | strong warning |
| FEVER neutral-template | Llama-3.1-8B | 28 | 0.838 | 0.800 | 0.751 | 0.520 | 0.231 | 0.631 | n/a | n/a | n/a | strong warning |
| FEVER neutral-template | Phi-3.5-mini | 28 | 0.811 | 0.806 | 0.756 | 0.502 | 0.254 | 0.501 | n/a | n/a | n/a | strong warning |

## Reading The Columns

- `naive row-random`: row-level random-split target-probe accuracy; this can leak repeated `semantic_id` variants across train/test and should not be treated as the main generalization baseline.
- `grouped random`: random-split target-probe accuracy after grouping by `semantic_id`, where available.
- `confounded-id`: in-distribution heldout accuracy under the deliberately confounded audit split.
- `counterfactual`: target-probe accuracy under target-preserving template counterfactuals.
- `conf->cf drop`: confounded-id minus counterfactual accuracy; larger values indicate shortcut dependence under the controlled counterfactual shift.
- `shuffle cf`: label-shuffle control on the counterfactual split where available.
- `top confound`: highest-risk audited confound, using provided ranking JSON when available and otherwise recomputing from the probe result.
- `erasure recovery`: best available counterfactual target accuracy after linear erasure/residualization, with leakage shown in parentheses.
- `causal specificity`: warning from an available target-vs-confound steering/logit-margin control.

## Verdict Heuristic

- `strong warning`: high random-split accuracy collapses to near shuffle under counterfactual shift.
- `warning`: counterfactual performance is substantially below random performance.
- `causal warning`: a causal-specificity control shows the target direction aligns with an audited confound.
- `mixed`: evidence is neither cleanly robust nor a complete collapse.
- `more robust`: counterfactual performance stays close to random performance.
