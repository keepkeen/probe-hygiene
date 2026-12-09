# Phase 38 FEVER Nested Selection Audit

Nested selection protocol: `true_inner_4fold_cv` version 1.

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | nested | claim_plain | 6666 | 0.860 | 0.859 | -0.001 | [-0.005, 0.002] | 86/77 | 0.531 | 1.000 | 0.531 |
| llama31_8b | nested | fact_check | 6666 | 0.821 | 0.828 | 0.006 | [0.003, 0.010] | 70/113 | 0.002 | 0.009 | 0.002 |
| llama31_8b | nested | verification_question | 6666 | 0.778 | 0.790 | 0.012 | [0.008, 0.017] | 68/149 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | nested | claim_plain | 6666 | 0.831 | 0.831 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | fact_check | 6666 | 0.788 | 0.788 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | verification_question | 6666 | 0.719 | 0.719 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.860 | 0.935 | 0.930 | 0.017 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.821 | 0.921 | 0.909 | 0.121 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.778 | 0.919 | 0.911 | 0.191 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.859 | 0.934 | 0.928 | 0.011 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.828 | 0.921 | 0.911 | 0.103 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.790 | 0.917 | 0.909 | 0.173 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.682 | 0.723 | 0.687 | 0.010 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.551 | 0.673 | 0.670 | 0.037 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.647 | 0.723 | 0.701 | 0.116 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.831 | 0.910 | 0.900 | 0.011 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.788 | 0.863 | 0.844 | 0.023 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.719 | 0.852 | 0.826 | 0.219 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.831 | 0.910 | 0.900 | 0.011 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.788 | 0.863 | 0.844 | 0.023 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.719 | 0.852 | 0.826 | 0.219 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.683 | 0.720 | 0.674 | 0.010 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.493 | 0.486 | 0.527 | 0.100 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.608 | 0.663 | 0.632 | 0.080 |

## Nested Selection Frequencies

| model | protocol | layer | config | folds selected |
| --- | --- | ---: | --- | ---: |
| llama31_8b | id_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| llama31_8b | mixed_selected | 14 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| llama31_8b | mixed_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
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
