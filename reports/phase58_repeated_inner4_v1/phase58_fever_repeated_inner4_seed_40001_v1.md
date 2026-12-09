# Phase 38 FEVER Nested Selection Audit

Nested selection protocol: `true_inner_4fold_cv` version 1.

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | nested | claim_plain | 6666 | 0.861 | 0.847 | -0.014 | [-0.019, -0.008] | 220/130 | <0.001 | <0.001 | <0.001 |
| llama31_8b | nested | fact_check | 6666 | 0.820 | 0.818 | -0.002 | [-0.009, 0.005] | 272/260 | 0.633 | 0.633 | 0.633 |
| llama31_8b | nested | verification_question | 6666 | 0.776 | 0.761 | -0.015 | [-0.023, -0.006] | 433/336 | <0.001 | 0.001 | <0.001 |
| qwen25_7b | nested | claim_plain | 6666 | 0.829 | 0.818 | -0.010 | [-0.015, -0.006] | 151/83 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | nested | fact_check | 6666 | 0.766 | 0.746 | -0.021 | [-0.027, -0.014] | 327/190 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | nested | verification_question | 6666 | 0.718 | 0.685 | -0.033 | [-0.039, -0.028] | 288/65 | <0.001 | <0.001 | <0.001 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.861 | 0.934 | 0.927 | 0.014 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.820 | 0.922 | 0.910 | 0.112 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.776 | 0.920 | 0.912 | 0.195 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.847 | 0.924 | 0.914 | 0.009 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.818 | 0.893 | 0.869 | 0.082 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.761 | 0.880 | 0.876 | 0.141 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.682 | 0.725 | 0.692 | 0.017 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.579 | 0.680 | 0.661 | 0.139 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.624 | 0.701 | 0.677 | 0.191 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.829 | 0.909 | 0.900 | 0.013 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.766 | 0.861 | 0.844 | 0.028 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.718 | 0.852 | 0.828 | 0.221 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.818 | 0.903 | 0.894 | 0.008 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.746 | 0.864 | 0.851 | 0.031 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.685 | 0.842 | 0.819 | 0.268 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.675 | 0.716 | 0.679 | 0.004 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.519 | 0.498 | 0.510 | 0.055 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.613 | 0.665 | 0.642 | 0.104 |

## Nested Selection Frequencies

| model | protocol | layer | config | folds selected |
| --- | --- | ---: | --- | ---: |
| llama31_8b | id_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| llama31_8b | mixed_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
| llama31_8b | mixed_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
| llama31_8b | mixed_selected | 32 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | id_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| qwen25_7b | mixed_selected | 14 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | mixed_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 4 |

Protocol notes:

- `current_split` reproduces train folds 0/1/2, validation fold 3, test fold 4
  without refitting on validation data.
- `nested` rotates the outer test fold and selects by true inner four-fold CV;
  it refits the chosen configuration on all four outer-development ID folds.
- Mixed selection changes only configuration validation; training remains
  `claim_plain` for a controlled comparison with ordinary ID development.
- Holm correction covers both models, both runs, and all three environments.
