# FEVER Joint Text, Output, and Activation Audit

Protocol: `phase39_oof_joint_text_metadata_output_activation_v1`

base scores are outer-fold OOF; each meta outer fold trains on the other four OOF folds, calibrates its threshold from leave-one-fold-out predictions inside those four folds, and evaluates the untouched fifth fold once

The output-only baseline currently includes the same-model true/false next-token margin. Entropy and sequence NLL remain explicitly pending a versioned output-feature extraction.

## Metrics

| Model | Protocol | Template | Method | BAcc | AUROC | AUPRC | Brier | ECE | FPR | FNR |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama31_8b | id_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | id_selected | claim_plain | text_output | 0.833 | 0.915 | 0.912 | 0.118 | 0.021 | 0.173 | 0.162 |
| llama31_8b | id_selected | claim_plain | text_output_activation | 0.855 | 0.934 | 0.929 | 0.102 | 0.017 | 0.169 | 0.121 |
| llama31_8b | id_selected | claim_plain | activation_residual | 0.582 | 0.638 | 0.632 | 0.234 | 0.035 | 0.513 | 0.324 |
| llama31_8b | id_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | id_selected | fact_check | text_output | 0.830 | 0.912 | 0.908 | 0.120 | 0.021 | 0.170 | 0.169 |
| llama31_8b | id_selected | fact_check | text_output_activation | 0.844 | 0.926 | 0.918 | 0.110 | 0.019 | 0.167 | 0.146 |
| llama31_8b | id_selected | fact_check | activation_residual | 0.560 | 0.605 | 0.589 | 0.242 | 0.041 | 0.586 | 0.295 |
| llama31_8b | id_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | id_selected | verification_question | text_output | 0.837 | 0.919 | 0.915 | 0.114 | 0.019 | 0.186 | 0.140 |
| llama31_8b | id_selected | verification_question | text_output_activation | 0.850 | 0.929 | 0.924 | 0.107 | 0.021 | 0.191 | 0.109 |
| llama31_8b | id_selected | verification_question | activation_residual | 0.541 | 0.594 | 0.583 | 0.245 | 0.021 | 0.415 | 0.502 |
| llama31_8b | mixed_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | mixed_selected | claim_plain | text_output | 0.833 | 0.915 | 0.912 | 0.118 | 0.021 | 0.173 | 0.162 |
| llama31_8b | mixed_selected | claim_plain | text_output_activation | 0.841 | 0.923 | 0.919 | 0.116 | 0.031 | 0.159 | 0.160 |
| llama31_8b | mixed_selected | claim_plain | activation_residual | 0.563 | 0.389 | 0.475 | 0.240 | 0.182 | 0.834 | 0.041 |
| llama31_8b | mixed_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | mixed_selected | fact_check | text_output | 0.830 | 0.912 | 0.908 | 0.120 | 0.021 | 0.170 | 0.169 |
| llama31_8b | mixed_selected | fact_check | text_output_activation | 0.841 | 0.920 | 0.913 | 0.117 | 0.024 | 0.166 | 0.153 |
| llama31_8b | mixed_selected | fact_check | activation_residual | 0.559 | 0.414 | 0.495 | 0.237 | 0.143 | 0.062 | 0.820 |
| llama31_8b | mixed_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | mixed_selected | verification_question | text_output | 0.837 | 0.919 | 0.915 | 0.114 | 0.019 | 0.186 | 0.140 |
| llama31_8b | mixed_selected | verification_question | text_output_activation | 0.829 | 0.910 | 0.907 | 0.127 | 0.043 | 0.198 | 0.144 |
| llama31_8b | mixed_selected | verification_question | activation_residual | 0.546 | 0.354 | 0.450 | 0.246 | 0.188 | 0.066 | 0.843 |
| qwen25_7b | id_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | id_selected | claim_plain | text_output | 0.826 | 0.906 | 0.902 | 0.123 | 0.019 | 0.177 | 0.171 |
| qwen25_7b | id_selected | claim_plain | text_output_activation | 0.837 | 0.919 | 0.913 | 0.115 | 0.019 | 0.177 | 0.149 |
| qwen25_7b | id_selected | claim_plain | activation_residual | 0.576 | 0.604 | 0.583 | 0.242 | 0.026 | 0.519 | 0.330 |
| qwen25_7b | id_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | id_selected | fact_check | text_output | 0.827 | 0.906 | 0.902 | 0.124 | 0.019 | 0.201 | 0.146 |
| qwen25_7b | id_selected | fact_check | text_output_activation | 0.827 | 0.911 | 0.904 | 0.121 | 0.019 | 0.198 | 0.149 |
| qwen25_7b | id_selected | fact_check | activation_residual | 0.553 | 0.580 | 0.589 | 0.247 | 0.013 | 0.322 | 0.573 |
| qwen25_7b | id_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | id_selected | verification_question | text_output | 0.825 | 0.909 | 0.904 | 0.122 | 0.018 | 0.211 | 0.140 |
| qwen25_7b | id_selected | verification_question | text_output_activation | 0.828 | 0.911 | 0.904 | 0.120 | 0.018 | 0.203 | 0.141 |
| qwen25_7b | id_selected | verification_question | activation_residual | 0.529 | 0.544 | 0.533 | 0.249 | 0.017 | 0.680 | 0.263 |
| qwen25_7b | mixed_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | mixed_selected | claim_plain | text_output | 0.826 | 0.906 | 0.902 | 0.123 | 0.019 | 0.177 | 0.171 |
| qwen25_7b | mixed_selected | claim_plain | text_output_activation | 0.837 | 0.919 | 0.913 | 0.115 | 0.019 | 0.177 | 0.149 |
| qwen25_7b | mixed_selected | claim_plain | activation_residual | 0.576 | 0.604 | 0.583 | 0.242 | 0.026 | 0.519 | 0.330 |
| qwen25_7b | mixed_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | mixed_selected | fact_check | text_output | 0.827 | 0.906 | 0.902 | 0.124 | 0.019 | 0.201 | 0.146 |
| qwen25_7b | mixed_selected | fact_check | text_output_activation | 0.827 | 0.911 | 0.904 | 0.121 | 0.019 | 0.198 | 0.149 |
| qwen25_7b | mixed_selected | fact_check | activation_residual | 0.553 | 0.580 | 0.589 | 0.247 | 0.013 | 0.322 | 0.573 |
| qwen25_7b | mixed_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | mixed_selected | verification_question | text_output | 0.825 | 0.909 | 0.904 | 0.122 | 0.018 | 0.211 | 0.140 |
| qwen25_7b | mixed_selected | verification_question | text_output_activation | 0.828 | 0.911 | 0.904 | 0.120 | 0.018 | 0.203 | 0.141 |
| qwen25_7b | mixed_selected | verification_question | activation_residual | 0.529 | 0.544 | 0.533 | 0.249 | 0.017 | 0.680 | 0.263 |

## Activation Increment over Text + Output

| Model | Protocol | Template | Delta BAcc [95%] | Delta AUROC [95%] | Delta Brier [95%] |
|---|---|---|---:|---:|---:|
| llama31_8b | id_selected | claim_plain | +0.023 [+0.015, +0.031] | +0.019 [+0.015, +0.024] | -0.017 [-0.020, -0.013] |
| llama31_8b | id_selected | fact_check | +0.013 [+0.006, +0.020] | +0.014 [+0.011, +0.017] | -0.009 [-0.012, -0.007] |
| llama31_8b | id_selected | verification_question | +0.013 [+0.006, +0.019] | +0.010 [+0.007, +0.012] | -0.007 [-0.010, -0.005] |
| llama31_8b | mixed_selected | claim_plain | +0.008 [+0.002, +0.014] | +0.008 [+0.006, +0.011] | -0.002 [-0.005, +0.001] |
| llama31_8b | mixed_selected | fact_check | +0.010 [+0.004, +0.015] | +0.008 [+0.005, +0.010] | -0.003 [-0.005, -0.001] |
| llama31_8b | mixed_selected | verification_question | -0.008 [-0.014, -0.002] | -0.010 [-0.013, -0.006] | +0.013 [+0.009, +0.017] |
| qwen25_7b | id_selected | claim_plain | +0.011 [+0.004, +0.018] | +0.012 [+0.009, +0.016] | -0.009 [-0.011, -0.006] |
| qwen25_7b | id_selected | fact_check | +0.000 [-0.005, +0.006] | +0.006 [+0.004, +0.008] | -0.003 [-0.005, -0.001] |
| qwen25_7b | id_selected | verification_question | +0.003 [-0.002, +0.009] | +0.002 [+0.001, +0.004] | -0.001 [-0.003, -0.000] |
| qwen25_7b | mixed_selected | claim_plain | +0.011 [+0.004, +0.018] | +0.012 [+0.009, +0.016] | -0.009 [-0.011, -0.006] |
| qwen25_7b | mixed_selected | fact_check | +0.000 [-0.005, +0.006] | +0.006 [+0.004, +0.008] | -0.003 [-0.005, -0.001] |
| qwen25_7b | mixed_selected | verification_question | +0.003 [-0.002, +0.009] | +0.002 [+0.001, +0.004] | -0.001 [-0.003, +0.000] |
