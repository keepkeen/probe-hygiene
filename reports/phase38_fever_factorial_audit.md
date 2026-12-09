# Phase 38 FEVER Template x Readout Factorial

The target is binary FEVER claim-label prediction without evidence input. Every
outer test fold is untouched during layer, classifier, regularization, and readout
selection.

## Nested Selection Frequencies

| model | run | protocol | readout | layer | config | folds |
| --- | --- | --- | --- | ---: | --- | ---: |
| llama31_8b | nested_factorial | id_selected | claim_final_token | 14 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| llama31_8b | nested_factorial | id_selected | last_prompt_token | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_factorial | id_selected | last_prompt_token | 20 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_factorial | mixed_selected | claim_final_token | 14 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_factorial | mixed_selected | claim_final_token | 20 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
| llama31_8b | nested_factorial | mixed_selected | mean_claim | 14 | `{"C": 0.01, "classifier": "logistic"}` | 2 |
| llama31_8b | nested_layer0 | id_selected | mean_claim | 0 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_layer0 | id_selected | mean_claim | 0 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_layer0 | id_selected | mean_prompt | 0 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| llama31_8b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| llama31_8b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"C": 0.1, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_readout_claim_final_token | id_selected | claim_final_token | 14 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| llama31_8b | nested_readout_claim_final_token | id_selected | claim_final_token | 20 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_claim_final_token | id_selected | claim_final_token | 20 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 14 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 20 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 20 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| llama31_8b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| llama31_8b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 20 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 20 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 14 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 14 | `{"C": 0.1, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 32 | `{"C": 0.01, "classifier": "linearsvc"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 32 | `{"C": 1.0, "classifier": "linearsvc"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 32 | `{"alpha": 100.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_readout_mean_claim | id_selected | mean_claim | 14 | `{"C": 0.01, "classifier": "logistic"}` | 4 |
| llama31_8b | nested_readout_mean_claim | id_selected | mean_claim | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_readout_mean_claim | mixed_selected | mean_claim | 14 | `{"C": 0.01, "classifier": "logistic"}` | 5 |
| llama31_8b | nested_readout_mean_prompt | id_selected | mean_prompt | 14 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| llama31_8b | nested_readout_mean_prompt | id_selected | mean_prompt | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| llama31_8b | nested_readout_mean_prompt | id_selected | mean_prompt | 28 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| llama31_8b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 12 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
| llama31_8b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 28 | `{"C": 0.01, "classifier": "logistic"}` | 2 |
| llama31_8b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 28 | `{"C": 0.1, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_factorial | id_selected | claim_final_token | 21 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_factorial | id_selected | claim_final_token | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| qwen25_7b | nested_factorial | id_selected | last_prompt_token | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | nested_factorial | mixed_selected | claim_final_token | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | nested_factorial | mixed_selected | claim_final_token | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | nested_factorial | mixed_selected | mean_claim | 21 | `{"C": 0.01, "classifier": "logistic"}` | 3 |
| qwen25_7b | nested_layer0 | id_selected | mean_claim | 0 | `{"C": 0.01, "classifier": "logistic"}` | 2 |
| qwen25_7b | nested_layer0 | id_selected | mean_prompt | 0 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| qwen25_7b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"C": 0.01, "classifier": "logistic"}` | 4 |
| qwen25_7b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | nested_readout_claim_final_token | id_selected | claim_final_token | 21 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_readout_claim_final_token | id_selected | claim_final_token | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 4 |
| qwen25_7b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 14 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| qwen25_7b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |
| qwen25_7b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| qwen25_7b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 12 | `{"C": 1.0, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 4 |
| qwen25_7b | nested_readout_mean_claim | id_selected | mean_claim | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 5 |
| qwen25_7b | nested_readout_mean_claim | mixed_selected | mean_claim | 14 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_readout_mean_claim | mixed_selected | mean_claim | 21 | `{"C": 0.01, "classifier": "logistic"}` | 4 |
| qwen25_7b | nested_readout_mean_prompt | id_selected | mean_prompt | 21 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_readout_mean_prompt | id_selected | mean_prompt | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 3 |
| qwen25_7b | nested_readout_mean_prompt | id_selected | mean_prompt | 28 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 12 | `{"C": 0.01, "classifier": "linearsvc"}` | 1 |
| qwen25_7b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 12 | `{"alpha": 1000.0, "classifier": "ridge"}` | 1 |
| qwen25_7b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 21 | `{"C": 0.01, "classifier": "logistic"}` | 1 |
| qwen25_7b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 21 | `{"alpha": 1000.0, "classifier": "ridge"}` | 2 |

## Paired ID-only versus Shift-aware Results

| model | template | family | ID acc | mixed acc | delta | paired 95% | Holm p |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| llama31_8b | independent_concise | independent_human | 0.812 | 0.795 | -0.017 | [-0.024, -0.009] | 0.000 |
| llama31_8b | independent_formal | independent_human | 0.689 | 0.829 | 0.140 | [0.129, 0.152] | 0.000 |
| llama31_8b | original_claim_plain | original_continuity | 0.855 | 0.853 | -0.002 | [-0.008, 0.004] | 1.000 |
| llama31_8b | original_fact_check | original_continuity | 0.836 | 0.840 | 0.004 | [-0.003, 0.012] | 0.848 |
| llama31_8b | original_verification_question | original_continuity | 0.818 | 0.832 | 0.014 | [0.007, 0.022] | 0.001 |
| llama31_8b | pv_direct | prefix_varying_suffix_matched | 0.820 | 0.838 | 0.017 | [0.009, 0.026] | 0.000 |
| llama31_8b | pv_fact_check | prefix_varying_suffix_matched | 0.834 | 0.844 | 0.010 | [0.002, 0.018] | 0.068 |
| llama31_8b | pv_formal | prefix_varying_suffix_matched | 0.780 | 0.836 | 0.056 | [0.046, 0.065] | 0.000 |
| llama31_8b | pv_verification | prefix_varying_suffix_matched | 0.805 | 0.839 | 0.035 | [0.026, 0.043] | 0.000 |
| llama31_8b | sv_answer | suffix_varying_prefix_matched | 0.824 | 0.842 | 0.018 | [0.010, 0.026] | 0.000 |
| llama31_8b | sv_binary | suffix_varying_prefix_matched | 0.834 | 0.842 | 0.009 | [0.001, 0.016] | 0.112 |
| llama31_8b | sv_question | suffix_varying_prefix_matched | 0.841 | 0.842 | 0.002 | [-0.006, 0.009] | 1.000 |
| llama31_8b | sv_verdict | suffix_varying_prefix_matched | 0.755 | 0.842 | 0.087 | [0.077, 0.097] | 0.000 |
| qwen25_7b | independent_concise | independent_human | 0.727 | 0.779 | 0.052 | [0.042, 0.063] | 0.000 |
| qwen25_7b | independent_formal | independent_human | 0.765 | 0.807 | 0.042 | [0.033, 0.052] | 0.000 |
| qwen25_7b | original_claim_plain | original_continuity | 0.848 | 0.831 | -0.017 | [-0.024, -0.010] | 0.000 |
| qwen25_7b | original_fact_check | original_continuity | 0.763 | 0.822 | 0.059 | [0.049, 0.070] | 0.000 |
| qwen25_7b | original_verification_question | original_continuity | 0.711 | 0.804 | 0.093 | [0.082, 0.104] | 0.000 |
| qwen25_7b | pv_direct | prefix_varying_suffix_matched | 0.705 | 0.806 | 0.101 | [0.090, 0.113] | 0.000 |
| qwen25_7b | pv_fact_check | prefix_varying_suffix_matched | 0.748 | 0.814 | 0.066 | [0.055, 0.077] | 0.000 |
| qwen25_7b | pv_formal | prefix_varying_suffix_matched | 0.706 | 0.809 | 0.103 | [0.092, 0.115] | 0.000 |
| qwen25_7b | pv_verification | prefix_varying_suffix_matched | 0.636 | 0.799 | 0.162 | [0.151, 0.174] | 0.000 |
| qwen25_7b | sv_answer | suffix_varying_prefix_matched | 0.700 | 0.813 | 0.113 | [0.101, 0.124] | 0.000 |
| qwen25_7b | sv_binary | suffix_varying_prefix_matched | 0.705 | 0.813 | 0.108 | [0.097, 0.119] | 0.000 |
| qwen25_7b | sv_question | suffix_varying_prefix_matched | 0.747 | 0.813 | 0.066 | [0.055, 0.076] | 0.000 |
| qwen25_7b | sv_verdict | suffix_varying_prefix_matched | 0.685 | 0.812 | 0.128 | [0.116, 0.139] | 0.000 |

## Layer-0 Input-Representation Baseline

This baseline repeats nested readout/classifier selection while restricting
the layer to 0. It therefore tests whether an input/early representation is
already sufficient without using outer-test data.

| model | template | ID acc | mixed acc | delta | paired 95% | Holm p |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| llama31_8b | independent_concise | 0.672 | 0.679 | 0.008 | [0.000, 0.015] | 0.169 |
| llama31_8b | independent_formal | 0.584 | 0.703 | 0.119 | [0.106, 0.132] | 0.000 |
| llama31_8b | original_claim_plain | 0.703 | 0.703 | 0.000 | [-0.005, 0.005] | 0.955 |
| llama31_8b | original_fact_check | 0.607 | 0.703 | 0.097 | [0.084, 0.109] | 0.000 |
| llama31_8b | original_verification_question | 0.648 | 0.679 | 0.031 | [0.021, 0.042] | 0.000 |
| llama31_8b | pv_direct | 0.672 | 0.679 | 0.007 | [-0.001, 0.015] | 0.294 |
| llama31_8b | pv_fact_check | 0.664 | 0.679 | 0.015 | [0.008, 0.023] | 0.001 |
| llama31_8b | pv_formal | 0.642 | 0.679 | 0.037 | [0.027, 0.047] | 0.000 |
| llama31_8b | pv_verification | 0.668 | 0.679 | 0.012 | [0.003, 0.020] | 0.046 |
| llama31_8b | sv_answer | 0.653 | 0.679 | 0.026 | [0.016, 0.036] | 0.000 |
| llama31_8b | sv_binary | 0.657 | 0.679 | 0.022 | [0.012, 0.032] | 0.000 |
| llama31_8b | sv_question | 0.646 | 0.679 | 0.034 | [0.023, 0.044] | 0.000 |
| llama31_8b | sv_verdict | 0.585 | 0.679 | 0.094 | [0.081, 0.108] | 0.000 |
| qwen25_7b | independent_concise | 0.675 | 0.684 | 0.009 | [0.002, 0.016] | 0.095 |
| qwen25_7b | independent_formal | 0.676 | 0.699 | 0.023 | [0.015, 0.031] | 0.000 |
| qwen25_7b | original_claim_plain | 0.696 | 0.699 | 0.003 | [-0.002, 0.009] | 0.515 |
| qwen25_7b | original_fact_check | 0.624 | 0.699 | 0.075 | [0.063, 0.087] | 0.000 |
| qwen25_7b | original_verification_question | 0.651 | 0.684 | 0.033 | [0.023, 0.042] | 0.000 |
| qwen25_7b | pv_direct | 0.673 | 0.684 | 0.010 | [0.003, 0.018] | 0.046 |
| qwen25_7b | pv_fact_check | 0.650 | 0.684 | 0.033 | [0.024, 0.042] | 0.000 |
| qwen25_7b | pv_formal | 0.642 | 0.684 | 0.042 | [0.031, 0.052] | 0.000 |
| qwen25_7b | pv_verification | 0.674 | 0.684 | 0.010 | [0.003, 0.017] | 0.046 |
| qwen25_7b | sv_answer | 0.670 | 0.684 | 0.014 | [0.006, 0.022] | 0.005 |
| qwen25_7b | sv_binary | 0.604 | 0.684 | 0.080 | [0.068, 0.092] | 0.000 |
| qwen25_7b | sv_question | 0.659 | 0.684 | 0.024 | [0.016, 0.033] | 0.000 |
| qwen25_7b | sv_verdict | 0.590 | 0.684 | 0.094 | [0.081, 0.107] | 0.000 |

## Readout-Constrained Nested Results

Each run fixes one readout before nested layer/classifier/regularization
selection. This distinguishes readout sensitivity from jointly selected
factorial performance.

| model | readout run | template | ID acc | mixed acc | delta | paired 95% | Holm p |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| llama31_8b | nested_readout_last_prompt_token | independent_concise | 0.799 | 0.765 | -0.034 | [-0.044, -0.024] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | independent_formal | 0.519 | 0.635 | 0.116 | [0.105, 0.127] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | original_claim_plain | 0.858 | 0.828 | -0.030 | [-0.038, -0.022] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | original_fact_check | 0.757 | 0.710 | -0.047 | [-0.060, -0.033] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | original_verification_question | 0.793 | 0.654 | -0.140 | [-0.150, -0.129] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_direct | 0.751 | 0.745 | -0.006 | [-0.019, 0.008] | 1.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_fact_check | 0.776 | 0.779 | 0.003 | [-0.007, 0.014] | 1.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_formal | 0.675 | 0.703 | 0.028 | [0.017, 0.039] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_verification | 0.728 | 0.738 | 0.011 | [-0.001, 0.023] | 1.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_answer | 0.765 | 0.756 | -0.010 | [-0.021, 0.002] | 1.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_binary | 0.798 | 0.658 | -0.140 | [-0.154, -0.126] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_question | 0.836 | 0.764 | -0.072 | [-0.082, -0.062] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_verdict | 0.612 | 0.695 | 0.083 | [0.072, 0.094] | 0.000 |
| llama31_8b | nested_readout_claim_final_token | independent_concise | 0.792 | 0.761 | -0.031 | [-0.037, -0.025] | 0.000 |
| llama31_8b | nested_readout_claim_final_token | independent_formal | 0.818 | 0.822 | 0.004 | [-0.002, 0.010] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | original_claim_plain | 0.854 | 0.851 | -0.003 | [-0.008, 0.002] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | original_fact_check | 0.845 | 0.836 | -0.009 | [-0.016, -0.003] | 0.266 |
| llama31_8b | nested_readout_claim_final_token | original_verification_question | 0.837 | 0.826 | -0.012 | [-0.018, -0.006] | 0.003 |
| llama31_8b | nested_readout_claim_final_token | pv_direct | 0.847 | 0.839 | -0.008 | [-0.014, -0.002] | 0.448 |
| llama31_8b | nested_readout_claim_final_token | pv_fact_check | 0.847 | 0.845 | -0.002 | [-0.008, 0.004] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | pv_formal | 0.835 | 0.835 | -0.000 | [-0.006, 0.006] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | pv_verification | 0.842 | 0.841 | -0.002 | [-0.007, 0.004] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_answer | 0.847 | 0.844 | -0.003 | [-0.009, 0.003] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_binary | 0.847 | 0.844 | -0.003 | [-0.009, 0.003] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_question | 0.846 | 0.843 | -0.003 | [-0.008, 0.003] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_verdict | 0.845 | 0.843 | -0.002 | [-0.008, 0.003] | 1.000 |
| llama31_8b | nested_readout_mean_claim | independent_concise | 0.819 | 0.823 | 0.003 | [0.001, 0.006] | 0.994 |
| llama31_8b | nested_readout_mean_claim | independent_formal | 0.830 | 0.833 | 0.003 | [-0.000, 0.005] | 1.000 |
| llama31_8b | nested_readout_mean_claim | original_claim_plain | 0.849 | 0.850 | 0.001 | [-0.001, 0.004] | 1.000 |
| llama31_8b | nested_readout_mean_claim | original_fact_check | 0.844 | 0.845 | 0.001 | [-0.001, 0.003] | 1.000 |
| llama31_8b | nested_readout_mean_claim | original_verification_question | 0.836 | 0.837 | 0.001 | [-0.002, 0.003] | 1.000 |
| llama31_8b | nested_readout_mean_claim | pv_direct | 0.838 | 0.839 | 0.000 | [-0.002, 0.003] | 1.000 |
| llama31_8b | nested_readout_mean_claim | pv_fact_check | 0.843 | 0.844 | 0.001 | [-0.001, 0.004] | 1.000 |
| llama31_8b | nested_readout_mean_claim | pv_formal | 0.831 | 0.831 | -0.000 | [-0.003, 0.002] | 1.000 |
| llama31_8b | nested_readout_mean_claim | pv_verification | 0.839 | 0.841 | 0.002 | [-0.001, 0.004] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_answer | 0.839 | 0.839 | 0.000 | [-0.002, 0.002] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_binary | 0.839 | 0.839 | 0.000 | [-0.002, 0.002] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_question | 0.839 | 0.839 | 0.000 | [-0.002, 0.002] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_verdict | 0.838 | 0.839 | 0.000 | [-0.002, 0.003] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | independent_concise | 0.819 | 0.797 | -0.021 | [-0.029, -0.014] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | independent_formal | 0.545 | 0.733 | 0.188 | [0.175, 0.200] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | original_claim_plain | 0.853 | 0.845 | -0.008 | [-0.014, -0.002] | 0.747 |
| llama31_8b | nested_readout_mean_prompt | original_fact_check | 0.677 | 0.822 | 0.144 | [0.133, 0.155] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | original_verification_question | 0.741 | 0.739 | -0.002 | [-0.012, 0.008] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | pv_direct | 0.821 | 0.813 | -0.008 | [-0.016, -0.001] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | pv_fact_check | 0.819 | 0.816 | -0.003 | [-0.011, 0.006] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | pv_formal | 0.706 | 0.705 | -0.001 | [-0.013, 0.011] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | pv_verification | 0.723 | 0.763 | 0.040 | [0.031, 0.048] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | sv_answer | 0.812 | 0.820 | 0.008 | [-0.001, 0.016] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | sv_binary | 0.787 | 0.790 | 0.003 | [-0.007, 0.014] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | sv_question | 0.838 | 0.821 | -0.017 | [-0.025, -0.009] | 0.004 |
| llama31_8b | nested_readout_mean_prompt | sv_verdict | 0.709 | 0.780 | 0.071 | [0.058, 0.085] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | independent_concise | 0.620 | 0.624 | 0.004 | [-0.005, 0.013] | 1.000 |
| qwen25_7b | nested_readout_last_prompt_token | independent_formal | 0.523 | 0.673 | 0.150 | [0.138, 0.162] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | original_claim_plain | 0.842 | 0.817 | -0.025 | [-0.032, -0.017] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | original_fact_check | 0.611 | 0.730 | 0.119 | [0.103, 0.135] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | original_verification_question | 0.766 | 0.690 | -0.077 | [-0.087, -0.067] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_direct | 0.550 | 0.685 | 0.136 | [0.124, 0.148] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_fact_check | 0.617 | 0.719 | 0.102 | [0.088, 0.116] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_formal | 0.578 | 0.683 | 0.105 | [0.094, 0.117] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_verification | 0.522 | 0.700 | 0.178 | [0.162, 0.193] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_answer | 0.549 | 0.715 | 0.165 | [0.150, 0.180] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_binary | 0.588 | 0.688 | 0.100 | [0.086, 0.114] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_question | 0.841 | 0.753 | -0.088 | [-0.098, -0.078] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_verdict | 0.514 | 0.693 | 0.180 | [0.161, 0.198] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | independent_concise | 0.725 | 0.765 | 0.040 | [0.032, 0.049] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | independent_formal | 0.799 | 0.797 | -0.002 | [-0.011, 0.006] | 1.000 |
| qwen25_7b | nested_readout_claim_final_token | original_claim_plain | 0.848 | 0.833 | -0.016 | [-0.022, -0.009] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | original_fact_check | 0.786 | 0.818 | 0.031 | [0.022, 0.041] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | original_verification_question | 0.686 | 0.764 | 0.078 | [0.067, 0.088] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_direct | 0.732 | 0.781 | 0.049 | [0.038, 0.060] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_fact_check | 0.757 | 0.797 | 0.040 | [0.029, 0.051] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_formal | 0.733 | 0.783 | 0.049 | [0.039, 0.059] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_verification | 0.658 | 0.763 | 0.106 | [0.095, 0.117] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_answer | 0.731 | 0.786 | 0.055 | [0.045, 0.065] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_binary | 0.731 | 0.786 | 0.055 | [0.045, 0.065] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_question | 0.730 | 0.785 | 0.055 | [0.045, 0.065] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_verdict | 0.730 | 0.784 | 0.055 | [0.045, 0.065] | 0.000 |
| qwen25_7b | nested_readout_mean_claim | independent_concise | 0.784 | 0.788 | 0.004 | [-0.005, 0.012] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | independent_formal | 0.800 | 0.807 | 0.007 | [0.000, 0.013] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | original_claim_plain | 0.835 | 0.827 | -0.008 | [-0.014, -0.002] | 0.590 |
| qwen25_7b | nested_readout_mean_claim | original_fact_check | 0.826 | 0.823 | -0.003 | [-0.010, 0.003] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | original_verification_question | 0.818 | 0.817 | -0.001 | [-0.008, 0.006] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | pv_direct | 0.817 | 0.806 | -0.011 | [-0.018, -0.003] | 0.250 |
| qwen25_7b | nested_readout_mean_claim | pv_fact_check | 0.824 | 0.817 | -0.006 | [-0.013, 0.000] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | pv_formal | 0.818 | 0.811 | -0.006 | [-0.013, 0.000] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | pv_verification | 0.806 | 0.819 | 0.012 | [0.006, 0.019] | 0.023 |
| qwen25_7b | nested_readout_mean_claim | sv_answer | 0.820 | 0.812 | -0.008 | [-0.015, -0.001] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | sv_binary | 0.820 | 0.812 | -0.008 | [-0.015, -0.001] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | sv_question | 0.820 | 0.812 | -0.008 | [-0.015, -0.001] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | sv_verdict | 0.820 | 0.812 | -0.008 | [-0.015, -0.001] | 1.000 |
| qwen25_7b | nested_readout_mean_prompt | independent_concise | 0.795 | 0.777 | -0.018 | [-0.027, -0.009] | 0.002 |
| qwen25_7b | nested_readout_mean_prompt | independent_formal | 0.599 | 0.701 | 0.102 | [0.091, 0.113] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | original_claim_plain | 0.836 | 0.818 | -0.018 | [-0.025, -0.011] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | original_fact_check | 0.709 | 0.673 | -0.036 | [-0.050, -0.021] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | original_verification_question | 0.772 | 0.777 | 0.004 | [-0.004, 0.013] | 1.000 |
| qwen25_7b | nested_readout_mean_prompt | pv_direct | 0.764 | 0.742 | -0.021 | [-0.031, -0.012] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | pv_fact_check | 0.777 | 0.766 | -0.011 | [-0.020, -0.002] | 0.994 |
| qwen25_7b | nested_readout_mean_prompt | pv_formal | 0.668 | 0.600 | -0.068 | [-0.077, -0.060] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | pv_verification | 0.697 | 0.709 | 0.011 | [0.002, 0.020] | 1.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_answer | 0.761 | 0.758 | -0.004 | [-0.012, 0.004] | 1.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_binary | 0.727 | 0.730 | 0.003 | [-0.009, 0.015] | 1.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_question | 0.788 | 0.741 | -0.047 | [-0.058, -0.036] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_verdict | 0.766 | 0.698 | -0.068 | [-0.081, -0.056] | 0.000 |

Protocol boundary:

- ID environment: `original_claim_plain`.
- Shift-validation environments: `pv_fact_check`, `sv_binary`, `independent_formal`.
- All other templates are test-only and cannot break selection ties.
- Mixed selection maximizes the worst validation accuracy across the four
  development environments; training data remain ID-only.
