# FEVER Joint Text, Output, and Activation Audit

Protocol: `phase39_oof_joint_text_metadata_full_output_activation_v2`

base scores are outer-fold OOF; each meta outer fold trains on the other four OOF folds, calibrates its threshold from leave-one-fold-out predictions inside those four folds, and evaluates the untouched fifth fold once

The output baseline includes the following same-model features: `same-model true/false next-token margin`, `restricted_binary_entropy_nats`, `full_vocab_next_token_entropy_nats`, `prompt_mean_nll`, `top1_next_token_log_probability`.

## Metrics

| Model | Protocol | Template | Method | BAcc | AUROC | AUPRC | Brier | ECE | FPR | FNR |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama31_8b | id_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | id_selected | claim_plain | text_output | 0.838 | 0.918 | 0.914 | 0.115 | 0.019 | 0.191 | 0.134 |
| llama31_8b | id_selected | claim_plain | text_output_activation | 0.860 | 0.934 | 0.929 | 0.101 | 0.017 | 0.181 | 0.098 |
| llama31_8b | id_selected | claim_plain | activation_residual | 0.578 | 0.622 | 0.606 | 0.238 | 0.028 | 0.524 | 0.319 |
| llama31_8b | id_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | id_selected | fact_check | text_output | 0.837 | 0.915 | 0.911 | 0.117 | 0.018 | 0.167 | 0.159 |
| llama31_8b | id_selected | fact_check | text_output_activation | 0.846 | 0.926 | 0.918 | 0.110 | 0.016 | 0.175 | 0.133 |
| llama31_8b | id_selected | fact_check | activation_residual | 0.543 | 0.584 | 0.562 | 0.245 | 0.033 | 0.685 | 0.229 |
| llama31_8b | id_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | id_selected | verification_question | text_output | 0.840 | 0.922 | 0.917 | 0.111 | 0.021 | 0.193 | 0.127 |
| llama31_8b | id_selected | verification_question | text_output_activation | 0.850 | 0.931 | 0.926 | 0.105 | 0.019 | 0.201 | 0.099 |
| llama31_8b | id_selected | verification_question | activation_residual | 0.542 | 0.592 | 0.579 | 0.245 | 0.024 | 0.446 | 0.469 |
| llama31_8b | mixed_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | mixed_selected | claim_plain | text_output | 0.838 | 0.918 | 0.914 | 0.115 | 0.019 | 0.191 | 0.134 |
| llama31_8b | mixed_selected | claim_plain | text_output_activation | 0.846 | 0.925 | 0.920 | 0.114 | 0.027 | 0.166 | 0.141 |
| llama31_8b | mixed_selected | claim_plain | activation_residual | 0.562 | 0.367 | 0.464 | 0.238 | 0.197 | 0.834 | 0.042 |
| llama31_8b | mixed_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | mixed_selected | fact_check | text_output | 0.837 | 0.915 | 0.911 | 0.117 | 0.018 | 0.167 | 0.159 |
| llama31_8b | mixed_selected | fact_check | text_output_activation | 0.841 | 0.920 | 0.914 | 0.116 | 0.022 | 0.180 | 0.139 |
| llama31_8b | mixed_selected | fact_check | activation_residual | 0.558 | 0.384 | 0.477 | 0.236 | 0.163 | 0.066 | 0.818 |
| llama31_8b | mixed_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| llama31_8b | mixed_selected | verification_question | text_output | 0.840 | 0.922 | 0.917 | 0.111 | 0.021 | 0.193 | 0.127 |
| llama31_8b | mixed_selected | verification_question | text_output_activation | 0.828 | 0.913 | 0.910 | 0.124 | 0.041 | 0.188 | 0.156 |
| llama31_8b | mixed_selected | verification_question | activation_residual | 0.545 | 0.364 | 0.457 | 0.245 | 0.178 | 0.067 | 0.843 |
| qwen25_7b | id_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | id_selected | claim_plain | text_output | 0.825 | 0.907 | 0.903 | 0.123 | 0.017 | 0.182 | 0.168 |
| qwen25_7b | id_selected | claim_plain | text_output_activation | 0.839 | 0.919 | 0.913 | 0.115 | 0.018 | 0.173 | 0.149 |
| qwen25_7b | id_selected | claim_plain | activation_residual | 0.572 | 0.602 | 0.584 | 0.242 | 0.026 | 0.536 | 0.320 |
| qwen25_7b | id_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | id_selected | fact_check | text_output | 0.824 | 0.906 | 0.901 | 0.124 | 0.020 | 0.196 | 0.155 |
| qwen25_7b | id_selected | fact_check | text_output_activation | 0.828 | 0.912 | 0.904 | 0.121 | 0.021 | 0.194 | 0.150 |
| qwen25_7b | id_selected | fact_check | activation_residual | 0.556 | 0.577 | 0.584 | 0.247 | 0.012 | 0.348 | 0.540 |
| qwen25_7b | id_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | id_selected | verification_question | text_output | 0.824 | 0.908 | 0.903 | 0.122 | 0.019 | 0.210 | 0.143 |
| qwen25_7b | id_selected | verification_question | text_output_activation | 0.826 | 0.911 | 0.904 | 0.121 | 0.021 | 0.209 | 0.138 |
| qwen25_7b | id_selected | verification_question | activation_residual | 0.524 | 0.545 | 0.535 | 0.249 | 0.012 | 0.607 | 0.345 |
| qwen25_7b | mixed_selected | claim_plain | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | mixed_selected | claim_plain | text_output | 0.825 | 0.907 | 0.903 | 0.123 | 0.017 | 0.182 | 0.168 |
| qwen25_7b | mixed_selected | claim_plain | text_output_activation | 0.839 | 0.919 | 0.913 | 0.115 | 0.018 | 0.173 | 0.149 |
| qwen25_7b | mixed_selected | claim_plain | activation_residual | 0.572 | 0.602 | 0.584 | 0.242 | 0.026 | 0.536 | 0.320 |
| qwen25_7b | mixed_selected | fact_check | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | mixed_selected | fact_check | text_output | 0.824 | 0.906 | 0.901 | 0.124 | 0.020 | 0.196 | 0.155 |
| qwen25_7b | mixed_selected | fact_check | text_output_activation | 0.828 | 0.912 | 0.904 | 0.121 | 0.021 | 0.194 | 0.150 |
| qwen25_7b | mixed_selected | fact_check | activation_residual | 0.556 | 0.577 | 0.584 | 0.247 | 0.012 | 0.348 | 0.540 |
| qwen25_7b | mixed_selected | verification_question | text_metadata | 0.751 | 0.839 | 0.826 | 0.164 | 0.021 | 0.252 | 0.247 |
| qwen25_7b | mixed_selected | verification_question | text_output | 0.824 | 0.908 | 0.903 | 0.122 | 0.019 | 0.210 | 0.143 |
| qwen25_7b | mixed_selected | verification_question | text_output_activation | 0.826 | 0.911 | 0.904 | 0.121 | 0.021 | 0.209 | 0.138 |
| qwen25_7b | mixed_selected | verification_question | activation_residual | 0.524 | 0.545 | 0.535 | 0.249 | 0.012 | 0.607 | 0.345 |

## Activation Increment over Text + Output

| Model | Protocol | Template | Delta BAcc [95%] | Delta AUROC [95%] | Delta Brier [95%] |
|---|---|---|---:|---:|---:|
| llama31_8b | id_selected | claim_plain | +0.022 [+0.015, +0.030] | +0.016 [+0.012, +0.020] | -0.014 [-0.017, -0.011] |
| llama31_8b | id_selected | fact_check | +0.009 [+0.003, +0.015] | +0.011 [+0.008, +0.014] | -0.008 [-0.010, -0.005] |
| llama31_8b | id_selected | verification_question | +0.010 [+0.004, +0.017] | +0.008 [+0.006, +0.011] | -0.006 [-0.008, -0.004] |
| llama31_8b | mixed_selected | claim_plain | +0.008 [+0.002, +0.015] | +0.007 [+0.004, +0.009] | -0.001 [-0.004, +0.002] |
| llama31_8b | mixed_selected | fact_check | +0.004 [-0.001, +0.009] | +0.005 [+0.003, +0.007] | -0.002 [-0.003, +0.001] |
| llama31_8b | mixed_selected | verification_question | -0.012 [-0.018, -0.007] | -0.009 [-0.013, -0.006] | +0.012 [+0.009, +0.016] |
| qwen25_7b | id_selected | claim_plain | +0.014 [+0.007, +0.020] | +0.011 [+0.008, +0.015] | -0.008 [-0.011, -0.005] |
| qwen25_7b | id_selected | fact_check | +0.003 [-0.003, +0.009] | +0.006 [+0.004, +0.008] | -0.003 [-0.005, -0.001] |
| qwen25_7b | id_selected | verification_question | +0.003 [-0.002, +0.008] | +0.002 [+0.001, +0.004] | -0.001 [-0.003, -0.000] |
| qwen25_7b | mixed_selected | claim_plain | +0.014 [+0.008, +0.020] | +0.011 [+0.008, +0.015] | -0.008 [-0.011, -0.005] |
| qwen25_7b | mixed_selected | fact_check | +0.003 [-0.003, +0.009] | +0.006 [+0.004, +0.008] | -0.003 [-0.005, -0.001] |
| qwen25_7b | mixed_selected | verification_question | +0.003 [-0.002, +0.008] | +0.002 [+0.001, +0.004] | -0.001 [-0.003, -0.000] |
