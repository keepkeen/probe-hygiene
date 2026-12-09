# Phase 38 FEVER Nested Selection Audit

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | current_split | claim_plain | 1333 | 0.854 | 0.854 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| llama31_8b | current_split | fact_check | 1333 | 0.838 | 0.838 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| llama31_8b | current_split | verification_question | 1333 | 0.828 | 0.828 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| llama31_8b | nested | claim_plain | 6666 | 0.863 | 0.852 | -0.011 | [-0.015, -0.007] | 120/49 | <0.001 | <0.001 | <0.001 |
| llama31_8b | nested | fact_check | 6666 | 0.823 | 0.817 | -0.006 | [-0.009, -0.002] | 89/52 | 0.002 | 0.023 | 0.002 |
| llama31_8b | nested | verification_question | 6666 | 0.767 | 0.749 | -0.017 | [-0.022, -0.013] | 199/83 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | current_split | claim_plain | 1333 | 0.823 | 0.823 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | current_split | fact_check | 1333 | 0.767 | 0.767 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | current_split | verification_question | 1333 | 0.678 | 0.678 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | claim_plain | 6666 | 0.832 | 0.832 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | fact_check | 6666 | 0.793 | 0.793 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | verification_question | 6666 | 0.721 | 0.721 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | current_split | id_selected | claim_plain | 1333 | 0.854 | 0.927 | 0.925 | 0.042 |
| llama31_8b | current_split | id_selected | fact_check | 1333 | 0.838 | 0.918 | 0.909 | 0.069 |
| llama31_8b | current_split | id_selected | verification_question | 1333 | 0.828 | 0.920 | 0.917 | 0.118 |
| llama31_8b | current_split | mixed_selected | claim_plain | 1333 | 0.854 | 0.927 | 0.925 | 0.042 |
| llama31_8b | current_split | mixed_selected | fact_check | 1333 | 0.838 | 0.918 | 0.909 | 0.069 |
| llama31_8b | current_split | mixed_selected | verification_question | 1333 | 0.828 | 0.920 | 0.917 | 0.118 |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.863 | 0.934 | 0.927 | 0.013 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.823 | 0.921 | 0.908 | 0.124 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.767 | 0.919 | 0.911 | 0.203 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.852 | 0.927 | 0.918 | 0.006 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.817 | 0.916 | 0.903 | 0.121 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.749 | 0.898 | 0.893 | 0.199 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.691 | 0.725 | 0.694 | 0.009 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.563 | 0.635 | 0.634 | 0.028 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.602 | 0.665 | 0.647 | 0.155 |
| qwen25_7b | current_split | id_selected | claim_plain | 1333 | 0.823 | 0.904 | 0.894 | 0.026 |
| qwen25_7b | current_split | id_selected | fact_check | 1333 | 0.767 | 0.867 | 0.855 | 0.145 |
| qwen25_7b | current_split | id_selected | verification_question | 1333 | 0.678 | 0.838 | 0.796 | 0.286 |
| qwen25_7b | current_split | mixed_selected | claim_plain | 1333 | 0.823 | 0.904 | 0.894 | 0.026 |
| qwen25_7b | current_split | mixed_selected | fact_check | 1333 | 0.767 | 0.867 | 0.855 | 0.145 |
| qwen25_7b | current_split | mixed_selected | verification_question | 1333 | 0.678 | 0.838 | 0.796 | 0.286 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.832 | 0.912 | 0.903 | 0.011 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.793 | 0.866 | 0.848 | 0.036 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.721 | 0.855 | 0.832 | 0.217 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.832 | 0.912 | 0.903 | 0.011 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.793 | 0.866 | 0.848 | 0.036 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.721 | 0.855 | 0.832 | 0.217 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.689 | 0.726 | 0.683 | 0.011 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.518 | 0.523 | 0.545 | 0.024 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.624 | 0.670 | 0.641 | 0.031 |

## Nested Selection Frequencies

| model | protocol | layer | config | folds selected |
| --- | --- | ---: | --- | ---: |
| llama31_8b | id_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| llama31_8b | mixed_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 4 |
| llama31_8b | mixed_selected | 32 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | id_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| qwen25_7b | mixed_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |

Protocol notes:

- `current_split` reproduces train folds 0/1/2, validation fold 3, test fold 4
  without refitting on validation data.
- `nested` rotates the outer test fold, selects on one inner validation fold, and
  refits the chosen configuration on all four outer-development ID folds.
- Mixed selection changes only configuration validation; training remains
  `claim_plain` for a controlled comparison with ordinary ID development.
- Holm correction covers both models, both runs, and all three environments.
