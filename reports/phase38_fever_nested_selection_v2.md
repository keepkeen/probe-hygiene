# Phase 38 FEVER Nested Selection Audit

This audit compares ordinary ID-only hyperparameter selection with prompt-shift-aware
mixed validation. Outer-test metrics never participate in configuration selection.

## Paired Results

| model | run | template | n | ID acc | mixed acc | mixed-ID | paired 95% | ID-only/mixed-only | sign p | Holm p | McNemar p |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| llama31_8b | current_split | claim_plain | 1277 | 0.854 | 0.866 | 0.012 | [-0.005, 0.029] | 53/68 | 0.203 | 1.000 | 0.203 |
| llama31_8b | current_split | fact_check | 1277 | 0.781 | 0.846 | 0.065 | [0.045, 0.085] | 41/124 | <0.001 | <0.001 | <0.001 |
| llama31_8b | current_split | verification_question | 1277 | 0.741 | 0.814 | 0.074 | [0.044, 0.103] | 143/237 | <0.001 | <0.001 | <0.001 |
| llama31_8b | nested | claim_plain | 6666 | 0.857 | 0.856 | -0.000 | [-0.006, 0.005] | 179/177 | 0.958 | 1.000 | 0.958 |
| llama31_8b | nested | fact_check | 6666 | 0.817 | 0.818 | 0.001 | [-0.005, 0.008] | 241/249 | 0.752 | 1.000 | 0.752 |
| llama31_8b | nested | verification_question | 6666 | 0.782 | 0.739 | -0.044 | [-0.052, -0.035] | 609/319 | <0.001 | <0.001 | <0.001 |
| qwen25_7b | current_split | claim_plain | 1277 | 0.828 | 0.828 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | current_split | fact_check | 1277 | 0.789 | 0.789 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | current_split | verification_question | 1277 | 0.735 | 0.735 | 0.000 | [0.000, 0.000] | 0/0 | 1.000 | 1.000 | 1.000 |
| qwen25_7b | nested | claim_plain | 6666 | 0.833 | 0.836 | 0.003 | [0.001, 0.005] | 15/35 | 0.007 | 0.053 | 0.007 |
| qwen25_7b | nested | fact_check | 6666 | 0.790 | 0.793 | 0.002 | [0.000, 0.004] | 13/27 | 0.038 | 0.269 | 0.040 |
| qwen25_7b | nested | verification_question | 6666 | 0.718 | 0.725 | 0.006 | [0.003, 0.009] | 26/67 | <0.001 | <0.001 | <0.001 |

## Outer-Fold Performance

Ranking metrics are computed within each outer fold and then size-weighted; raw
decision scores from different fitted probes are never pooled.

| model | run | protocol | template | n | accuracy | AUROC | AUPRC | pred-label TV |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | current_split | id_selected | claim_plain | 1277 | 0.854 | 0.928 | 0.919 | 0.009 |
| llama31_8b | current_split | id_selected | fact_check | 1277 | 0.781 | 0.897 | 0.878 | 0.186 |
| llama31_8b | current_split | id_selected | verification_question | 1277 | 0.741 | 0.830 | 0.821 | 0.129 |
| llama31_8b | current_split | mixed_selected | claim_plain | 1277 | 0.866 | 0.939 | 0.927 | 0.010 |
| llama31_8b | current_split | mixed_selected | fact_check | 1277 | 0.846 | 0.923 | 0.905 | 0.081 |
| llama31_8b | current_split | mixed_selected | verification_question | 1277 | 0.814 | 0.911 | 0.900 | 0.150 |
| llama31_8b | nested | id_selected | claim_plain | 6666 | 0.857 | 0.933 | 0.927 | 0.020 |
| llama31_8b | nested | id_selected | fact_check | 6666 | 0.817 | 0.910 | 0.895 | 0.116 |
| llama31_8b | nested | id_selected | verification_question | 6666 | 0.782 | 0.898 | 0.890 | 0.136 |
| llama31_8b | nested | mixed_selected | claim_plain | 6666 | 0.856 | 0.934 | 0.928 | 0.015 |
| llama31_8b | nested | mixed_selected | fact_check | 6666 | 0.818 | 0.916 | 0.906 | 0.111 |
| llama31_8b | nested | mixed_selected | verification_question | 6666 | 0.739 | 0.899 | 0.892 | 0.224 |
| llama31_8b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.748 | 0.806 | 0.770 | 0.005 |
| llama31_8b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.618 | 0.735 | 0.710 | 0.020 |
| llama31_8b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.637 | 0.752 | 0.726 | 0.238 |
| qwen25_7b | current_split | id_selected | claim_plain | 1277 | 0.828 | 0.909 | 0.895 | 0.011 |
| qwen25_7b | current_split | id_selected | fact_check | 1277 | 0.789 | 0.860 | 0.843 | 0.006 |
| qwen25_7b | current_split | id_selected | verification_question | 1277 | 0.735 | 0.857 | 0.848 | 0.196 |
| qwen25_7b | current_split | mixed_selected | claim_plain | 1277 | 0.828 | 0.909 | 0.895 | 0.011 |
| qwen25_7b | current_split | mixed_selected | fact_check | 1277 | 0.789 | 0.860 | 0.843 | 0.006 |
| qwen25_7b | current_split | mixed_selected | verification_question | 1277 | 0.735 | 0.857 | 0.848 | 0.196 |
| qwen25_7b | nested | id_selected | claim_plain | 6666 | 0.833 | 0.915 | 0.904 | 0.013 |
| qwen25_7b | nested | id_selected | fact_check | 6666 | 0.790 | 0.865 | 0.844 | 0.038 |
| qwen25_7b | nested | id_selected | verification_question | 6666 | 0.718 | 0.851 | 0.829 | 0.220 |
| qwen25_7b | nested | mixed_selected | claim_plain | 6666 | 0.836 | 0.916 | 0.906 | 0.012 |
| qwen25_7b | nested | mixed_selected | fact_check | 6666 | 0.793 | 0.864 | 0.842 | 0.034 |
| qwen25_7b | nested | mixed_selected | verification_question | 6666 | 0.725 | 0.859 | 0.836 | 0.219 |
| qwen25_7b | nested_fixed | fixed_baseline | claim_plain | 6666 | 0.747 | 0.809 | 0.777 | 0.016 |
| qwen25_7b | nested_fixed | fixed_baseline | fact_check | 6666 | 0.517 | 0.504 | 0.534 | 0.080 |
| qwen25_7b | nested_fixed | fixed_baseline | verification_question | 6666 | 0.617 | 0.681 | 0.667 | 0.075 |

## Nested Selection Frequencies

| model | protocol | layer | config | folds selected |
| --- | --- | ---: | --- | ---: |
| llama31_8b | id_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| llama31_8b | id_selected | 28 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | id_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | mixed_selected | 14 | `{"C": 0.01, "classifier": "logistic"}` | 2 |
| llama31_8b | mixed_selected | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
| llama31_8b | mixed_selected | 32 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | id_selected | 28 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | id_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 4 |
| qwen25_7b | mixed_selected | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |

Protocol notes:

- `current_split` reproduces train folds 0/1/2, validation fold 3, test fold 4
  without refitting on validation data.
- `nested` rotates the outer test fold, selects on one inner validation fold, and
  refits the chosen configuration on all four outer-development ID folds.
- Mixed selection changes only configuration validation; training remains
  `claim_plain` for a controlled comparison with ordinary ID development.
- Holm correction covers both models, both runs, and all three environments.
