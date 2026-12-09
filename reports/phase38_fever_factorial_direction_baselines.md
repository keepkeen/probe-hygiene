# Phase 38 FEVER Template x Readout Factorial

The target is binary FEVER claim-label prediction without evidence input. Every
outer test fold is untouched during layer, classifier, regularization, and readout
selection.

## Nested Selection Frequencies

| model | run | protocol | readout | layer | config | folds |
| --- | --- | --- | --- | ---: | --- | ---: |
| llama31_8b | nested_factorial | id_selected | claim_final_token | 14 | `{"classifier": "difference_of_means"}` | 4 |
| llama31_8b | nested_factorial | id_selected | mean_prompt | 14 | `{"classifier": "lda"}` | 1 |
| llama31_8b | nested_factorial | mixed_selected | claim_final_token | 14 | `{"classifier": "difference_of_means"}` | 5 |
| llama31_8b | nested_layer0 | id_selected | mean_claim | 0 | `{"classifier": "lda"}` | 3 |
| llama31_8b | nested_layer0 | id_selected | mean_prompt | 0 | `{"classifier": "lda"}` | 2 |
| llama31_8b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"classifier": "lda"}` | 5 |
| llama31_8b | nested_readout_claim_final_token | id_selected | claim_final_token | 14 | `{"classifier": "difference_of_means"}` | 5 |
| llama31_8b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 14 | `{"classifier": "difference_of_means"}` | 5 |
| llama31_8b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 14 | `{"classifier": "lda"}` | 2 |
| llama31_8b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 20 | `{"classifier": "lda"}` | 2 |
| llama31_8b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 28 | `{"classifier": "lda"}` | 1 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 20 | `{"classifier": "difference_of_means"}` | 4 |
| llama31_8b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 28 | `{"classifier": "difference_of_means"}` | 1 |
| llama31_8b | nested_readout_mean_claim | id_selected | mean_claim | 14 | `{"classifier": "lda"}` | 2 |
| llama31_8b | nested_readout_mean_claim | id_selected | mean_claim | 20 | `{"classifier": "lda"}` | 3 |
| llama31_8b | nested_readout_mean_claim | mixed_selected | mean_claim | 12 | `{"classifier": "difference_of_means"}` | 1 |
| llama31_8b | nested_readout_mean_claim | mixed_selected | mean_claim | 14 | `{"classifier": "difference_of_means"}` | 3 |
| llama31_8b | nested_readout_mean_claim | mixed_selected | mean_claim | 14 | `{"classifier": "lda"}` | 1 |
| llama31_8b | nested_readout_mean_prompt | id_selected | mean_prompt | 14 | `{"classifier": "difference_of_means"}` | 2 |
| llama31_8b | nested_readout_mean_prompt | id_selected | mean_prompt | 14 | `{"classifier": "lda"}` | 2 |
| llama31_8b | nested_readout_mean_prompt | id_selected | mean_prompt | 28 | `{"classifier": "lda"}` | 1 |
| llama31_8b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 14 | `{"classifier": "difference_of_means"}` | 5 |
| qwen25_7b | nested_factorial | id_selected | claim_final_token | 21 | `{"classifier": "difference_of_means"}` | 1 |
| qwen25_7b | nested_factorial | id_selected | claim_final_token | 21 | `{"classifier": "lda"}` | 2 |
| qwen25_7b | nested_factorial | id_selected | claim_final_token | 28 | `{"classifier": "lda"}` | 1 |
| qwen25_7b | nested_factorial | id_selected | last_prompt_token | 21 | `{"classifier": "lda"}` | 1 |
| qwen25_7b | nested_factorial | mixed_selected | claim_final_token | 21 | `{"classifier": "difference_of_means"}` | 5 |
| qwen25_7b | nested_layer0 | id_selected | mean_claim | 0 | `{"classifier": "lda"}` | 1 |
| qwen25_7b | nested_layer0 | id_selected | mean_prompt | 0 | `{"classifier": "lda"}` | 4 |
| qwen25_7b | nested_layer0 | mixed_selected | mean_claim | 0 | `{"classifier": "lda"}` | 5 |
| qwen25_7b | nested_readout_claim_final_token | id_selected | claim_final_token | 21 | `{"classifier": "difference_of_means"}` | 1 |
| qwen25_7b | nested_readout_claim_final_token | id_selected | claim_final_token | 21 | `{"classifier": "lda"}` | 3 |
| qwen25_7b | nested_readout_claim_final_token | id_selected | claim_final_token | 28 | `{"classifier": "lda"}` | 1 |
| qwen25_7b | nested_readout_claim_final_token | mixed_selected | claim_final_token | 21 | `{"classifier": "difference_of_means"}` | 5 |
| qwen25_7b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 21 | `{"classifier": "lda"}` | 4 |
| qwen25_7b | nested_readout_last_prompt_token | id_selected | last_prompt_token | 28 | `{"classifier": "lda"}` | 1 |
| qwen25_7b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 21 | `{"classifier": "difference_of_means"}` | 1 |
| qwen25_7b | nested_readout_last_prompt_token | mixed_selected | last_prompt_token | 28 | `{"classifier": "difference_of_means"}` | 4 |
| qwen25_7b | nested_readout_mean_claim | id_selected | mean_claim | 21 | `{"classifier": "lda"}` | 5 |
| qwen25_7b | nested_readout_mean_claim | mixed_selected | mean_claim | 14 | `{"classifier": "difference_of_means"}` | 1 |
| qwen25_7b | nested_readout_mean_claim | mixed_selected | mean_claim | 21 | `{"classifier": "lda"}` | 4 |
| qwen25_7b | nested_readout_mean_prompt | id_selected | mean_prompt | 21 | `{"classifier": "lda"}` | 3 |
| qwen25_7b | nested_readout_mean_prompt | id_selected | mean_prompt | 28 | `{"classifier": "lda"}` | 2 |
| qwen25_7b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 14 | `{"classifier": "difference_of_means"}` | 2 |
| qwen25_7b | nested_readout_mean_prompt | mixed_selected | mean_prompt | 21 | `{"classifier": "difference_of_means"}` | 3 |

## Paired ID-only versus Shift-aware Results

| model | template | family | ID acc | mixed acc | delta | paired 95% | Holm p |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| llama31_8b | independent_concise | independent_human | 0.819 | 0.821 | 0.002 | [-0.003, 0.007] | 1.000 |
| llama31_8b | independent_formal | independent_human | 0.772 | 0.835 | 0.063 | [0.056, 0.069] | 0.000 |
| llama31_8b | original_claim_plain | original_continuity | 0.845 | 0.847 | 0.002 | [-0.003, 0.006] | 1.000 |
| llama31_8b | original_fact_check | original_continuity | 0.814 | 0.839 | 0.026 | [0.021, 0.031] | 0.000 |
| llama31_8b | original_verification_question | original_continuity | 0.818 | 0.834 | 0.016 | [0.011, 0.021] | 0.000 |
| llama31_8b | pv_direct | prefix_varying_suffix_matched | 0.833 | 0.835 | 0.002 | [-0.002, 0.006] | 1.000 |
| llama31_8b | pv_fact_check | prefix_varying_suffix_matched | 0.835 | 0.839 | 0.004 | [-0.001, 0.008] | 0.712 |
| llama31_8b | pv_formal | prefix_varying_suffix_matched | 0.781 | 0.832 | 0.050 | [0.044, 0.057] | 0.000 |
| llama31_8b | pv_verification | prefix_varying_suffix_matched | 0.809 | 0.838 | 0.029 | [0.024, 0.034] | 0.000 |
| llama31_8b | sv_answer | suffix_varying_prefix_matched | 0.820 | 0.834 | 0.014 | [0.009, 0.018] | 0.000 |
| llama31_8b | sv_binary | suffix_varying_prefix_matched | 0.821 | 0.834 | 0.013 | [0.008, 0.018] | 0.000 |
| llama31_8b | sv_question | suffix_varying_prefix_matched | 0.834 | 0.834 | 0.000 | [-0.004, 0.004] | 1.000 |
| llama31_8b | sv_verdict | suffix_varying_prefix_matched | 0.780 | 0.833 | 0.053 | [0.047, 0.059] | 0.000 |
| qwen25_7b | independent_concise | independent_human | 0.650 | 0.729 | 0.079 | [0.069, 0.089] | 0.000 |
| qwen25_7b | independent_formal | independent_human | 0.689 | 0.794 | 0.105 | [0.093, 0.117] | 0.000 |
| qwen25_7b | original_claim_plain | original_continuity | 0.820 | 0.811 | -0.009 | [-0.018, -0.000] | 0.263 |
| qwen25_7b | original_fact_check | original_continuity | 0.726 | 0.796 | 0.070 | [0.058, 0.081] | 0.000 |
| qwen25_7b | original_verification_question | original_continuity | 0.705 | 0.792 | 0.087 | [0.076, 0.098] | 0.000 |
| qwen25_7b | pv_direct | prefix_varying_suffix_matched | 0.676 | 0.804 | 0.129 | [0.116, 0.141] | 0.000 |
| qwen25_7b | pv_fact_check | prefix_varying_suffix_matched | 0.705 | 0.806 | 0.101 | [0.089, 0.113] | 0.000 |
| qwen25_7b | pv_formal | prefix_varying_suffix_matched | 0.707 | 0.791 | 0.084 | [0.073, 0.096] | 0.000 |
| qwen25_7b | pv_verification | prefix_varying_suffix_matched | 0.659 | 0.808 | 0.149 | [0.137, 0.161] | 0.000 |
| qwen25_7b | sv_answer | suffix_varying_prefix_matched | 0.679 | 0.806 | 0.127 | [0.114, 0.139] | 0.000 |
| qwen25_7b | sv_binary | suffix_varying_prefix_matched | 0.685 | 0.806 | 0.121 | [0.108, 0.133] | 0.000 |
| qwen25_7b | sv_question | suffix_varying_prefix_matched | 0.732 | 0.806 | 0.074 | [0.063, 0.085] | 0.000 |
| qwen25_7b | sv_verdict | suffix_varying_prefix_matched | 0.680 | 0.805 | 0.126 | [0.114, 0.138] | 0.000 |

## Layer-0 Input-Representation Baseline

This baseline repeats nested readout/classifier selection while restricting
the layer to 0. It therefore tests whether an input/early representation is
already sufficient without using outer-test data.

| model | template | ID acc | mixed acc | delta | paired 95% | Holm p |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| llama31_8b | independent_concise | 0.681 | 0.685 | 0.004 | [-0.001, 0.008] | 0.417 |
| llama31_8b | independent_formal | 0.624 | 0.706 | 0.082 | [0.072, 0.093] | 0.000 |
| llama31_8b | original_claim_plain | 0.707 | 0.706 | -0.001 | [-0.004, 0.003] | 1.000 |
| llama31_8b | original_fact_check | 0.629 | 0.706 | 0.077 | [0.067, 0.088] | 0.000 |
| llama31_8b | original_verification_question | 0.662 | 0.685 | 0.023 | [0.015, 0.030] | 0.000 |
| llama31_8b | pv_direct | 0.669 | 0.685 | 0.016 | [0.010, 0.022] | 0.000 |
| llama31_8b | pv_fact_check | 0.665 | 0.685 | 0.019 | [0.012, 0.026] | 0.000 |
| llama31_8b | pv_formal | 0.638 | 0.685 | 0.047 | [0.038, 0.056] | 0.000 |
| llama31_8b | pv_verification | 0.660 | 0.685 | 0.024 | [0.017, 0.032] | 0.000 |
| llama31_8b | sv_answer | 0.647 | 0.685 | 0.038 | [0.029, 0.046] | 0.000 |
| llama31_8b | sv_binary | 0.653 | 0.685 | 0.031 | [0.023, 0.039] | 0.000 |
| llama31_8b | sv_question | 0.638 | 0.685 | 0.046 | [0.037, 0.055] | 0.000 |
| llama31_8b | sv_verdict | 0.655 | 0.685 | 0.030 | [0.021, 0.039] | 0.000 |
| qwen25_7b | independent_concise | 0.658 | 0.671 | 0.013 | [0.005, 0.021] | 0.014 |
| qwen25_7b | independent_formal | 0.654 | 0.694 | 0.040 | [0.029, 0.050] | 0.000 |
| qwen25_7b | original_claim_plain | 0.699 | 0.694 | -0.005 | [-0.010, 0.000] | 0.292 |
| qwen25_7b | original_fact_check | 0.633 | 0.694 | 0.061 | [0.049, 0.072] | 0.000 |
| qwen25_7b | original_verification_question | 0.614 | 0.671 | 0.056 | [0.045, 0.067] | 0.000 |
| qwen25_7b | pv_direct | 0.657 | 0.671 | 0.014 | [0.006, 0.021] | 0.006 |
| qwen25_7b | pv_fact_check | 0.554 | 0.671 | 0.116 | [0.102, 0.131] | 0.000 |
| qwen25_7b | pv_formal | 0.671 | 0.671 | 0.000 | [-0.006, 0.007] | 1.000 |
| qwen25_7b | pv_verification | 0.590 | 0.671 | 0.081 | [0.068, 0.094] | 0.000 |
| qwen25_7b | sv_answer | 0.663 | 0.671 | 0.008 | [0.001, 0.016] | 0.143 |
| qwen25_7b | sv_binary | 0.543 | 0.671 | 0.128 | [0.113, 0.143] | 0.000 |
| qwen25_7b | sv_question | 0.647 | 0.671 | 0.024 | [0.015, 0.033] | 0.000 |
| qwen25_7b | sv_verdict | 0.545 | 0.671 | 0.126 | [0.111, 0.140] | 0.000 |

## Readout-Constrained Nested Results

Each run fixes one readout before nested layer/classifier/regularization
selection. This distinguishes readout sensitivity from jointly selected
factorial performance.

| model | readout run | template | ID acc | mixed acc | delta | paired 95% | Holm p |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| llama31_8b | nested_readout_last_prompt_token | independent_concise | 0.756 | 0.800 | 0.045 | [0.033, 0.056] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | independent_formal | 0.515 | 0.801 | 0.286 | [0.271, 0.301] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | original_claim_plain | 0.840 | 0.818 | -0.023 | [-0.032, -0.013] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | original_fact_check | 0.670 | 0.811 | 0.142 | [0.128, 0.156] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | original_verification_question | 0.723 | 0.808 | 0.085 | [0.073, 0.097] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_direct | 0.701 | 0.808 | 0.107 | [0.094, 0.120] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_fact_check | 0.743 | 0.820 | 0.078 | [0.066, 0.089] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_formal | 0.753 | 0.800 | 0.048 | [0.036, 0.059] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | pv_verification | 0.729 | 0.815 | 0.086 | [0.074, 0.098] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_answer | 0.726 | 0.813 | 0.087 | [0.075, 0.099] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_binary | 0.730 | 0.786 | 0.056 | [0.043, 0.069] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_question | 0.775 | 0.805 | 0.030 | [0.018, 0.042] | 0.000 |
| llama31_8b | nested_readout_last_prompt_token | sv_verdict | 0.640 | 0.780 | 0.140 | [0.126, 0.154] | 0.000 |
| llama31_8b | nested_readout_claim_final_token | independent_concise | 0.821 | 0.821 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | independent_formal | 0.835 | 0.835 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | original_claim_plain | 0.847 | 0.847 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | original_fact_check | 0.839 | 0.839 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | original_verification_question | 0.834 | 0.834 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | pv_direct | 0.835 | 0.835 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | pv_fact_check | 0.839 | 0.839 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | pv_formal | 0.832 | 0.832 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | pv_verification | 0.838 | 0.838 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_answer | 0.834 | 0.834 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_binary | 0.834 | 0.834 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_question | 0.834 | 0.834 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_claim_final_token | sv_verdict | 0.833 | 0.833 | 0.000 | [0.000, 0.000] | 1.000 |
| llama31_8b | nested_readout_mean_claim | independent_concise | 0.758 | 0.756 | -0.002 | [-0.010, 0.007] | 1.000 |
| llama31_8b | nested_readout_mean_claim | independent_formal | 0.780 | 0.806 | 0.026 | [0.017, 0.036] | 0.000 |
| llama31_8b | nested_readout_mean_claim | original_claim_plain | 0.831 | 0.816 | -0.015 | [-0.024, -0.007] | 0.025 |
| llama31_8b | nested_readout_mean_claim | original_fact_check | 0.827 | 0.813 | -0.014 | [-0.022, -0.005] | 0.090 |
| llama31_8b | nested_readout_mean_claim | original_verification_question | 0.772 | 0.808 | 0.036 | [0.026, 0.045] | 0.000 |
| llama31_8b | nested_readout_mean_claim | pv_direct | 0.796 | 0.811 | 0.015 | [0.006, 0.023] | 0.054 |
| llama31_8b | nested_readout_mean_claim | pv_fact_check | 0.799 | 0.811 | 0.012 | [0.003, 0.022] | 0.321 |
| llama31_8b | nested_readout_mean_claim | pv_formal | 0.745 | 0.805 | 0.060 | [0.050, 0.070] | 0.000 |
| llama31_8b | nested_readout_mean_claim | pv_verification | 0.788 | 0.808 | 0.020 | [0.011, 0.030] | 0.001 |
| llama31_8b | nested_readout_mean_claim | sv_answer | 0.810 | 0.811 | 0.001 | [-0.008, 0.010] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_binary | 0.810 | 0.811 | 0.001 | [-0.008, 0.010] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_question | 0.811 | 0.811 | 0.000 | [-0.009, 0.009] | 1.000 |
| llama31_8b | nested_readout_mean_claim | sv_verdict | 0.811 | 0.811 | 0.000 | [-0.009, 0.009] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | independent_concise | 0.800 | 0.805 | 0.005 | [-0.004, 0.014] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | independent_formal | 0.617 | 0.774 | 0.157 | [0.147, 0.167] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | original_claim_plain | 0.832 | 0.835 | 0.002 | [-0.005, 0.010] | 1.000 |
| llama31_8b | nested_readout_mean_prompt | original_fact_check | 0.783 | 0.813 | 0.030 | [0.022, 0.037] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | original_verification_question | 0.771 | 0.806 | 0.035 | [0.027, 0.043] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | pv_direct | 0.800 | 0.827 | 0.027 | [0.019, 0.036] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | pv_fact_check | 0.787 | 0.825 | 0.038 | [0.029, 0.047] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | pv_formal | 0.702 | 0.813 | 0.111 | [0.101, 0.121] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | pv_verification | 0.752 | 0.806 | 0.054 | [0.046, 0.062] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | sv_answer | 0.786 | 0.830 | 0.044 | [0.036, 0.053] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | sv_binary | 0.752 | 0.829 | 0.077 | [0.068, 0.087] | 0.000 |
| llama31_8b | nested_readout_mean_prompt | sv_question | 0.825 | 0.835 | 0.011 | [0.003, 0.018] | 0.253 |
| llama31_8b | nested_readout_mean_prompt | sv_verdict | 0.717 | 0.815 | 0.097 | [0.087, 0.107] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | independent_concise | 0.509 | 0.771 | 0.262 | [0.247, 0.277] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | independent_formal | 0.507 | 0.767 | 0.260 | [0.245, 0.275] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | original_claim_plain | 0.818 | 0.779 | -0.039 | [-0.050, -0.028] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | original_fact_check | 0.579 | 0.759 | 0.180 | [0.165, 0.195] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | original_verification_question | 0.700 | 0.751 | 0.051 | [0.038, 0.064] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_direct | 0.513 | 0.768 | 0.255 | [0.240, 0.270] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_fact_check | 0.527 | 0.757 | 0.230 | [0.214, 0.247] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_formal | 0.525 | 0.759 | 0.234 | [0.218, 0.250] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | pv_verification | 0.513 | 0.767 | 0.254 | [0.239, 0.270] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_answer | 0.514 | 0.765 | 0.251 | [0.235, 0.266] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_binary | 0.527 | 0.770 | 0.243 | [0.227, 0.259] | 0.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_question | 0.751 | 0.761 | 0.010 | [-0.002, 0.023] | 1.000 |
| qwen25_7b | nested_readout_last_prompt_token | sv_verdict | 0.501 | 0.774 | 0.273 | [0.258, 0.288] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | independent_concise | 0.668 | 0.729 | 0.061 | [0.052, 0.071] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | independent_formal | 0.716 | 0.794 | 0.078 | [0.068, 0.089] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | original_claim_plain | 0.823 | 0.811 | -0.012 | [-0.021, -0.003] | 0.253 |
| qwen25_7b | nested_readout_claim_final_token | original_fact_check | 0.752 | 0.796 | 0.044 | [0.034, 0.054] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | original_verification_question | 0.688 | 0.792 | 0.103 | [0.092, 0.114] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_direct | 0.717 | 0.804 | 0.087 | [0.076, 0.099] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_fact_check | 0.734 | 0.806 | 0.072 | [0.061, 0.084] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_formal | 0.748 | 0.791 | 0.043 | [0.033, 0.054] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | pv_verification | 0.678 | 0.808 | 0.129 | [0.118, 0.141] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_answer | 0.722 | 0.806 | 0.084 | [0.073, 0.096] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_binary | 0.722 | 0.806 | 0.084 | [0.073, 0.096] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_question | 0.721 | 0.806 | 0.084 | [0.073, 0.096] | 0.000 |
| qwen25_7b | nested_readout_claim_final_token | sv_verdict | 0.721 | 0.805 | 0.085 | [0.074, 0.096] | 0.000 |
| qwen25_7b | nested_readout_mean_claim | independent_concise | 0.751 | 0.746 | -0.005 | [-0.011, -0.000] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | independent_formal | 0.782 | 0.782 | 0.000 | [-0.005, 0.006] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | original_claim_plain | 0.818 | 0.803 | -0.016 | [-0.021, -0.011] | 0.000 |
| qwen25_7b | nested_readout_mean_claim | original_fact_check | 0.808 | 0.795 | -0.013 | [-0.018, -0.007] | 0.000 |
| qwen25_7b | nested_readout_mean_claim | original_verification_question | 0.793 | 0.784 | -0.008 | [-0.014, -0.003] | 0.115 |
| qwen25_7b | nested_readout_mean_claim | pv_direct | 0.794 | 0.786 | -0.008 | [-0.013, -0.002] | 0.264 |
| qwen25_7b | nested_readout_mean_claim | pv_fact_check | 0.797 | 0.788 | -0.009 | [-0.015, -0.004] | 0.040 |
| qwen25_7b | nested_readout_mean_claim | pv_formal | 0.784 | 0.774 | -0.010 | [-0.015, -0.005] | 0.009 |
| qwen25_7b | nested_readout_mean_claim | pv_verification | 0.791 | 0.789 | -0.002 | [-0.007, 0.004] | 1.000 |
| qwen25_7b | nested_readout_mean_claim | sv_answer | 0.800 | 0.793 | -0.007 | [-0.013, -0.002] | 0.388 |
| qwen25_7b | nested_readout_mean_claim | sv_binary | 0.800 | 0.793 | -0.007 | [-0.013, -0.002] | 0.388 |
| qwen25_7b | nested_readout_mean_claim | sv_question | 0.800 | 0.793 | -0.007 | [-0.013, -0.002] | 0.388 |
| qwen25_7b | nested_readout_mean_claim | sv_verdict | 0.800 | 0.794 | -0.007 | [-0.012, -0.001] | 0.465 |
| qwen25_7b | nested_readout_mean_prompt | independent_concise | 0.715 | 0.716 | 0.001 | [-0.011, 0.014] | 1.000 |
| qwen25_7b | nested_readout_mean_prompt | independent_formal | 0.546 | 0.705 | 0.158 | [0.146, 0.171] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | original_claim_plain | 0.821 | 0.776 | -0.045 | [-0.056, -0.035] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | original_fact_check | 0.570 | 0.750 | 0.180 | [0.165, 0.195] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | original_verification_question | 0.722 | 0.762 | 0.040 | [0.027, 0.052] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | pv_direct | 0.686 | 0.715 | 0.029 | [0.015, 0.043] | 0.001 |
| qwen25_7b | nested_readout_mean_prompt | pv_fact_check | 0.684 | 0.748 | 0.064 | [0.051, 0.078] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | pv_formal | 0.571 | 0.701 | 0.131 | [0.118, 0.143] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | pv_verification | 0.629 | 0.740 | 0.111 | [0.097, 0.124] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_answer | 0.691 | 0.713 | 0.022 | [0.009, 0.036] | 0.054 |
| qwen25_7b | nested_readout_mean_prompt | sv_binary | 0.664 | 0.743 | 0.079 | [0.066, 0.093] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_question | 0.719 | 0.765 | 0.046 | [0.033, 0.059] | 0.000 |
| qwen25_7b | nested_readout_mean_prompt | sv_verdict | 0.701 | 0.741 | 0.039 | [0.026, 0.053] | 0.000 |

Protocol boundary:

- ID environment: `original_claim_plain`.
- Shift-validation environments: `pv_fact_check`, `sv_binary`, `independent_formal`.
- All other templates are test-only and cannot break selection ties.
- Mixed selection maximizes the worst validation accuracy across the four
  development environments; training data remain ID-only.
