# FEVER Selection-Margin Sensitivity

Status: **post-audit fixed-epsilon retention sensitivity**.

This path is not a preregistered selector and does not estimate algorithm-level uncertainty. It tests amplification by the exact mixed-vs-ID argmax decision.

## Fold Margins

| model | fold | configurations differ | worst gain (pp) | mean gain (pp) | ID gain (pp) |
| --- | ---: | --- | ---: | ---: | ---: |
| qwen25_7b | 0 | False | +0.0000 | +0.0000 | +0.0000 |
| qwen25_7b | 1 | False | +0.0000 | +0.0000 | +0.0000 |
| qwen25_7b | 2 | False | +0.0000 | +0.0000 | +0.0000 |
| qwen25_7b | 3 | False | +0.0000 | +0.0000 | +0.0000 |
| qwen25_7b | 4 | False | +0.0000 | +0.0000 | +0.0000 |
| llama31_8b | 0 | False | +0.0000 | +0.0000 | +0.0000 |
| llama31_8b | 1 | True | +0.0185 | -0.1689 | -0.3563 |
| llama31_8b | 2 | True | +0.1500 | -1.0031 | -2.1562 |
| llama31_8b | 3 | True | +1.0690 | +0.2719 | -0.5251 |
| llama31_8b | 4 | False | +0.0000 | +0.0000 | +0.0000 |

## Retention Path

| model | epsilon (pp) | template | mixed folds | BAcc | AUROC | Pred.+ | delta vs ID (pp) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| qwen25_7b | 0.0 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 0.0 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 0.0 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 0.1 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 0.1 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 0.1 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 0.2 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 0.2 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 0.2 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 0.5 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 0.5 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 0.5 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 1.0 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 1.0 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 1.0 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 1.1 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 1.1 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 1.1 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 1.5 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 1.5 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 1.5 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| qwen25_7b | 2.0 | claim_plain | 0 | 0.8317 | 0.9117 | 0.5111 | +0.000 |
| qwen25_7b | 2.0 | fact_check | 0 | 0.7928 | 0.8657 | 0.5362 | +0.000 |
| qwen25_7b | 2.0 | verification_question | 0 | 0.7205 | 0.8555 | 0.7168 | +0.000 |
| llama31_8b | 0.0 | claim_plain | 3 | 0.8549 | 0.9315 | 0.5077 | -0.765 |
| llama31_8b | 0.0 | fact_check | 3 | 0.8189 | 0.9135 | 0.6052 | -0.375 |
| llama31_8b | 0.0 | verification_question | 3 | 0.7822 | 0.9065 | 0.6608 | +1.560 |
| llama31_8b | 0.1 | claim_plain | 2 | 0.8566 | 0.9322 | 0.5102 | -0.600 |
| llama31_8b | 0.1 | fact_check | 2 | 0.8203 | 0.9133 | 0.6074 | -0.240 |
| llama31_8b | 0.1 | verification_question | 2 | 0.7832 | 0.9076 | 0.6706 | +1.665 |
| llama31_8b | 0.2 | claim_plain | 1 | 0.8608 | 0.9341 | 0.5132 | -0.180 |
| llama31_8b | 0.2 | fact_check | 1 | 0.8234 | 0.9202 | 0.6055 | +0.075 |
| llama31_8b | 0.2 | verification_question | 1 | 0.7682 | 0.9179 | 0.6976 | +0.165 |
| llama31_8b | 0.5 | claim_plain | 1 | 0.8608 | 0.9341 | 0.5132 | -0.180 |
| llama31_8b | 0.5 | fact_check | 1 | 0.8234 | 0.9202 | 0.6055 | +0.075 |
| llama31_8b | 0.5 | verification_question | 1 | 0.7682 | 0.9179 | 0.6976 | +0.165 |
| llama31_8b | 1.0 | claim_plain | 1 | 0.8608 | 0.9341 | 0.5132 | -0.180 |
| llama31_8b | 1.0 | fact_check | 1 | 0.8234 | 0.9202 | 0.6055 | +0.075 |
| llama31_8b | 1.0 | verification_question | 1 | 0.7682 | 0.9179 | 0.6976 | +0.165 |
| llama31_8b | 1.1 | claim_plain | 0 | 0.8626 | 0.9343 | 0.5126 | +0.000 |
| llama31_8b | 1.1 | fact_check | 0 | 0.8227 | 0.9210 | 0.6242 | +0.000 |
| llama31_8b | 1.1 | verification_question | 0 | 0.7666 | 0.9189 | 0.7025 | +0.000 |
| llama31_8b | 1.5 | claim_plain | 0 | 0.8626 | 0.9343 | 0.5126 | +0.000 |
| llama31_8b | 1.5 | fact_check | 0 | 0.8227 | 0.9210 | 0.6242 | +0.000 |
| llama31_8b | 1.5 | verification_question | 0 | 0.7666 | 0.9189 | 0.7025 | +0.000 |
| llama31_8b | 2.0 | claim_plain | 0 | 0.8626 | 0.9343 | 0.5126 | +0.000 |
| llama31_8b | 2.0 | fact_check | 0 | 0.8227 | 0.9210 | 0.6242 | +0.000 |
| llama31_8b | 2.0 | verification_question | 0 | 0.7666 | 0.9189 | 0.7025 | +0.000 |
