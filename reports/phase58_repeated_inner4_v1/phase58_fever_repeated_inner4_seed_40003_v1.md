# Phase 38 FEVER Nested Selection Audit

Nested selection protocol: `true_inner_4fold_cv` version 1.

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | nested | claim_plain | 6666 | 0.861 | 0.858 | -0.003 | [-0.005, -0.000] | 43/25 | 0.038 | 0.192 | 0.039 |
| llama31_8b | nested | fact_check | 6666 | 0.817 | 0.823 | 0.006 | [0.004, 0.008] | 13/53 | <0.001 | <0.001 | <0.001 |
| llama31_8b | nested | verification_question | 6666 | 0.777 | 0.780 | 0.003 | [0.000, 0.005] | 28/45 | 0.060 | 0.241 | 0.061 |
| qwen25_7b | nested | claim_plain | 6666 | 0.830 | 0.830 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | fact_check | 6666 | 0.767 | 0.767 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | verification_question | 6666 | 0.711 | 0.711 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.861 | 0.935 | 0.930 | 0.007 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.817 | 0.921 | 0.910 | 0.115 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.777 | 0.918 | 0.911 | 0.196 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.858 | 0.934 | 0.930 | 0.004 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.823 | 0.921 | 0.911 | 0.107 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.780 | 0.916 | 0.908 | 0.187 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.686 | 0.728 | 0.699 | 0.023 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.596 | 0.693 | 0.666 | 0.099 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.603 | 0.655 | 0.633 | 0.130 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.830 | 0.910 | 0.903 | 0.004 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.767 | 0.864 | 0.847 | 0.024 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.711 | 0.851 | 0.831 | 0.212 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.830 | 0.910 | 0.903 | 0.004 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.767 | 0.864 | 0.847 | 0.024 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.711 | 0.851 | 0.831 | 0.212 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.692 | 0.733 | 0.696 | 0.008 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.503 | 0.493 | 0.516 | 0.067 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.616 | 0.657 | 0.632 | <0.001 |

## Nested Selection Frequencies

| model | protocol | layer | config | folds selected |
| --- | --- | ---: | --- | ---: |
| llama31_8b | id_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| llama31_8b | mixed_selected | 14 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | mixed_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 4 |
| qwen25_7b | id_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| qwen25_7b | mixed_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |

Protocol notes:

- `current_split` reproduces train folds 0/1/2, validation fold 3, test fold 4
  without refitting on validation data.
- `nested` rotates the outer test fold and selects by true inner four-fold CV;
  it refits the chosen configuration on all four outer-development ID folds.
- Mixed selection changes only configuration validation; training remains
  `claim_plain` for a controlled comparison with ordinary ID development.
- Holm correction covers both models, both runs, and all three environments.
