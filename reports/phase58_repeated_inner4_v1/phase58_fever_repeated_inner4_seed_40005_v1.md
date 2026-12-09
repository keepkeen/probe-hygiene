# Phase 38 FEVER Nested Selection Audit

Nested selection protocol: `true_inner_4fold_cv` version 1.

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | nested | claim_plain | 6666 | 0.858 | 0.854 | -0.004 | [-0.008, 0.000] | 123/96 | 0.079 | 0.315 | 0.079 |
| llama31_8b | nested | fact_check | 6666 | 0.818 | 0.825 | 0.006 | [0.002, 0.011] | 92/134 | 0.006 | 0.031 | 0.006 |
| llama31_8b | nested | verification_question | 6666 | 0.766 | 0.783 | 0.017 | [0.012, 0.022] | 85/199 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | nested | claim_plain | 6666 | 0.830 | 0.830 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | fact_check | 6666 | 0.781 | 0.781 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | verification_question | 6666 | 0.724 | 0.724 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.858 | 0.934 | 0.930 | 0.012 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.818 | 0.921 | 0.909 | 0.135 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.766 | 0.918 | 0.911 | 0.197 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.854 | 0.932 | 0.926 | 0.006 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.825 | 0.920 | 0.909 | 0.114 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.783 | 0.915 | 0.907 | 0.168 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.674 | 0.718 | 0.688 | 0.022 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.600 | 0.684 | 0.664 | 0.065 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.616 | 0.689 | 0.663 | 0.079 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.830 | 0.910 | 0.903 | 0.011 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.781 | 0.867 | 0.848 | 0.054 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.724 | 0.855 | 0.831 | 0.212 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.830 | 0.910 | 0.903 | 0.011 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.781 | 0.867 | 0.848 | 0.054 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.724 | 0.855 | 0.831 | 0.212 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.690 | 0.730 | 0.692 | 0.012 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.496 | 0.503 | 0.537 | 0.031 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.626 | 0.668 | 0.638 | 0.006 |

## Nested Selection Frequencies

| model | protocol | layer | config | folds selected |
| --- | --- | ---: | --- | ---: |
| llama31_8b | id_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| llama31_8b | mixed_selected | 14 | `{"C": 0.01, "classifier": "logistic"}` | 4 |
| llama31_8b | mixed_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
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
