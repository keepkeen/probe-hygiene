# Phase 38 FEVER Nested Selection Audit

Nested selection protocol: `true_inner_4fold_cv` version 1.

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | nested | claim_plain | 6666 | 0.864 | 0.862 | -0.002 | [-0.004, 0.001] | 35/24 | 0.193 | 0.770 | 0.193 |
| llama31_8b | nested | fact_check | 6666 | 0.822 | 0.830 | 0.008 | [0.005, 0.011] | 28/81 | <0.001 | <0.001 | <0.001 |
| llama31_8b | nested | verification_question | 6666 | 0.767 | 0.773 | 0.006 | [0.003, 0.008] | 21/59 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | nested | claim_plain | 6666 | 0.833 | 0.833 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | fact_check | 6666 | 0.773 | 0.773 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | verification_question | 6666 | 0.722 | 0.722 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.864 | 0.935 | 0.930 | 0.015 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.822 | 0.921 | 0.910 | 0.125 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.767 | 0.921 | 0.916 | 0.205 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.862 | 0.935 | 0.929 | 0.015 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.830 | 0.921 | 0.909 | 0.110 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.773 | 0.921 | 0.913 | 0.195 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.683 | 0.725 | 0.686 | 0.020 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.620 | 0.711 | 0.687 | 0.049 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.607 | 0.686 | 0.664 | 0.098 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.833 | 0.911 | 0.902 | 0.002 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.773 | 0.866 | 0.848 | 0.033 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.722 | 0.856 | 0.831 | 0.215 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.833 | 0.911 | 0.902 | 0.002 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.773 | 0.866 | 0.848 | 0.033 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.722 | 0.856 | 0.831 | 0.215 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.693 | 0.733 | 0.687 | 0.002 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.495 | 0.510 | 0.530 | 0.078 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.609 | 0.646 | 0.611 | 0.009 |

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
