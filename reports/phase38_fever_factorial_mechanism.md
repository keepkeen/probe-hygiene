# Phase 38 FEVER Paired Score Mechanism Audit

descriptive paired score decomposition, not causal latent-variable identification

| model | protocol | shifted template | n | translation [95%] | separation change [95%] | ID AUC | shift AUC | flip | diagnostic |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| llama31_8b | id_selected | independent_concise | 6666 | 0.406 [0.300, 0.543] | -0.046 [-0.287, 0.217] | 0.936 | 0.912 | 0.146 | translation_dominant |
| llama31_8b | id_selected | independent_formal | 6666 | 1.167 [0.267, 2.123] | -0.442 [-0.672, -0.278] | 0.936 | 0.889 | 0.278 | translation_dominant |
| llama31_8b | id_selected | original_fact_check | 6666 | 0.150 [-0.057, 0.359] | -0.028 [-0.136, 0.073] | 0.936 | 0.926 | 0.093 | translation_dominant |
| llama31_8b | id_selected | original_verification_question | 6666 | 0.315 [0.149, 0.520] | -0.114 [-0.164, -0.067] | 0.936 | 0.915 | 0.116 | translation_dominant |
| llama31_8b | id_selected | pv_direct | 6666 | 0.358 [0.112, 0.649] | -0.019 [-0.086, 0.095] | 0.936 | 0.922 | 0.117 | translation_dominant |
| llama31_8b | id_selected | pv_fact_check | 6666 | 0.200 [-0.014, 0.407] | 0.022 [-0.047, 0.134] | 0.936 | 0.927 | 0.095 | translation_dominant |
| llama31_8b | id_selected | pv_formal | 6666 | 0.423 [0.044, 0.854] | -0.212 [-0.287, -0.106] | 0.936 | 0.915 | 0.163 | translation_dominant |
| llama31_8b | id_selected | pv_verification | 6666 | 0.439 [0.198, 0.690] | -0.069 [-0.200, 0.080] | 0.936 | 0.921 | 0.138 | translation_dominant |
| llama31_8b | id_selected | sv_answer | 6666 | 0.301 [0.108, 0.517] | -0.041 [-0.107, 0.074] | 0.936 | 0.924 | 0.106 | translation_dominant |
| llama31_8b | id_selected | sv_binary | 6666 | 0.183 [0.102, 0.320] | -0.117 [-0.198, -0.048] | 0.936 | 0.919 | 0.091 | translation_dominant |
| llama31_8b | id_selected | sv_question | 6666 | 0.085 [0.047, 0.116] | -0.141 [-0.190, -0.101] | 0.936 | 0.922 | 0.080 | separation_change_dominant |
| llama31_8b | id_selected | sv_verdict | 6666 | 0.544 [0.109, 1.068] | -0.178 [-0.348, -0.079] | 0.936 | 0.905 | 0.186 | translation_dominant |
| llama31_8b | mixed_selected | independent_concise | 6666 | 0.476 [0.276, 0.674] | -0.170 [-0.221, -0.126] | 0.933 | 0.908 | 0.157 | translation_dominant |
| llama31_8b | mixed_selected | independent_formal | 6666 | 0.116 [0.010, 0.259] | -0.264 [-0.336, -0.198] | 0.933 | 0.911 | 0.100 | separation_change_dominant |
| llama31_8b | mixed_selected | original_fact_check | 6666 | 0.041 [-0.038, 0.147] | -0.045 [-0.081, -0.005] | 0.933 | 0.923 | 0.068 | separation_change_dominant |
| llama31_8b | mixed_selected | original_verification_question | 6666 | 0.239 [0.095, 0.380] | -0.083 [-0.143, -0.018] | 0.933 | 0.921 | 0.092 | translation_dominant |
| llama31_8b | mixed_selected | pv_direct | 6666 | 0.123 [0.078, 0.160] | -0.090 [-0.127, -0.043] | 0.933 | 0.921 | 0.075 | translation_dominant |
| llama31_8b | mixed_selected | pv_fact_check | 6666 | 0.062 [-0.027, 0.149] | -0.035 [-0.084, 0.023] | 0.933 | 0.924 | 0.067 | translation_dominant |
| llama31_8b | mixed_selected | pv_formal | 6666 | 0.030 [-0.011, 0.071] | -0.258 [-0.292, -0.223] | 0.933 | 0.911 | 0.086 | separation_change_dominant |
| llama31_8b | mixed_selected | pv_verification | 6666 | 0.136 [0.050, 0.232] | -0.082 [-0.122, -0.034] | 0.933 | 0.922 | 0.080 | translation_dominant |
| llama31_8b | mixed_selected | sv_answer | 6666 | 0.066 [0.024, 0.109] | -0.099 [-0.136, -0.048] | 0.933 | 0.922 | 0.060 | separation_change_dominant |
| llama31_8b | mixed_selected | sv_binary | 6666 | 0.066 [0.024, 0.109] | -0.099 [-0.136, -0.048] | 0.933 | 0.922 | 0.060 | separation_change_dominant |
| llama31_8b | mixed_selected | sv_question | 6666 | 0.066 [0.023, 0.109] | -0.099 [-0.136, -0.048] | 0.933 | 0.922 | 0.060 | separation_change_dominant |
| llama31_8b | mixed_selected | sv_verdict | 6666 | 0.066 [0.023, 0.109] | -0.099 [-0.137, -0.049] | 0.933 | 0.922 | 0.060 | separation_change_dominant |
| qwen25_7b | id_selected | independent_concise | 6666 | 0.734 [0.597, 0.906] | -0.218 [-0.294, -0.136] | 0.929 | 0.882 | 0.238 | translation_dominant |
| qwen25_7b | id_selected | independent_formal | 6666 | 0.370 [0.145, 0.629] | -0.401 [-0.454, -0.350] | 0.929 | 0.897 | 0.186 | separation_change_dominant |
| qwen25_7b | id_selected | original_fact_check | 6666 | 0.464 [0.217, 0.713] | -0.225 [-0.295, -0.186] | 0.929 | 0.911 | 0.180 | translation_dominant |
| qwen25_7b | id_selected | original_verification_question | 6666 | 0.802 [0.536, 1.005] | -0.213 [-0.268, -0.158] | 0.929 | 0.897 | 0.253 | translation_dominant |
| qwen25_7b | id_selected | pv_direct | 6666 | 0.782 [0.643, 0.940] | -0.257 [-0.282, -0.232] | 0.929 | 0.896 | 0.258 | translation_dominant |
| qwen25_7b | id_selected | pv_fact_check | 6666 | 0.674 [0.562, 0.748] | -0.132 [-0.181, -0.097] | 0.929 | 0.904 | 0.208 | translation_dominant |
| qwen25_7b | id_selected | pv_formal | 6666 | 0.796 [0.574, 1.040] | -0.197 [-0.258, -0.123] | 0.929 | 0.901 | 0.256 | translation_dominant |
| qwen25_7b | id_selected | pv_verification | 6666 | 1.148 [0.944, 1.348] | -0.172 [-0.190, -0.151] | 0.929 | 0.902 | 0.344 | translation_dominant |
| qwen25_7b | id_selected | sv_answer | 6666 | 0.832 [0.658, 1.029] | -0.208 [-0.233, -0.182] | 0.929 | 0.903 | 0.264 | translation_dominant |
| qwen25_7b | id_selected | sv_binary | 6666 | 0.778 [0.653, 0.894] | -0.244 [-0.296, -0.206] | 0.929 | 0.905 | 0.258 | translation_dominant |
| qwen25_7b | id_selected | sv_question | 6666 | 0.608 [0.296, 0.833] | -0.209 [-0.234, -0.190] | 0.929 | 0.911 | 0.200 | translation_dominant |
| qwen25_7b | id_selected | sv_verdict | 6666 | 0.945 [0.660, 1.362] | -0.253 [-0.316, -0.207] | 0.929 | 0.898 | 0.282 | translation_dominant |
| qwen25_7b | mixed_selected | independent_concise | 6666 | 0.167 [-0.049, 0.452] | -0.210 [-0.223, -0.198] | 0.913 | 0.875 | 0.151 | separation_change_dominant |
| qwen25_7b | mixed_selected | independent_formal | 6666 | 0.117 [-0.049, 0.243] | -0.213 [-0.277, -0.163] | 0.913 | 0.895 | 0.101 | separation_change_dominant |
| qwen25_7b | mixed_selected | original_fact_check | 6666 | -0.008 [-0.070, 0.057] | -0.114 [-0.156, -0.080] | 0.913 | 0.906 | 0.062 | separation_change_dominant |
| qwen25_7b | mixed_selected | original_verification_question | 6666 | 0.150 [-0.012, 0.398] | -0.137 [-0.180, -0.096] | 0.913 | 0.899 | 0.108 | translation_dominant |
| qwen25_7b | mixed_selected | pv_direct | 6666 | 0.088 [-0.159, 0.351] | -0.122 [-0.181, -0.067] | 0.913 | 0.899 | 0.101 | separation_change_dominant |
| qwen25_7b | mixed_selected | pv_fact_check | 6666 | 0.046 [-0.159, 0.259] | -0.096 [-0.118, -0.060] | 0.913 | 0.904 | 0.093 | separation_change_dominant |
| qwen25_7b | mixed_selected | pv_formal | 6666 | 0.120 [-0.018, 0.282] | -0.166 [-0.189, -0.144] | 0.913 | 0.899 | 0.090 | separation_change_dominant |
| qwen25_7b | mixed_selected | pv_verification | 6666 | 0.292 [0.117, 0.541] | -0.125 [-0.166, -0.081] | 0.913 | 0.904 | 0.123 | translation_dominant |
| qwen25_7b | mixed_selected | sv_answer | 6666 | 0.125 [-0.032, 0.352] | -0.115 [-0.167, -0.067] | 0.913 | 0.903 | 0.084 | translation_dominant |
| qwen25_7b | mixed_selected | sv_binary | 6666 | 0.125 [-0.032, 0.349] | -0.115 [-0.165, -0.067] | 0.913 | 0.903 | 0.084 | translation_dominant |
| qwen25_7b | mixed_selected | sv_question | 6666 | 0.125 [-0.032, 0.353] | -0.115 [-0.168, -0.067] | 0.913 | 0.903 | 0.084 | translation_dominant |
| qwen25_7b | mixed_selected | sv_verdict | 6666 | 0.125 [-0.032, 0.353] | -0.115 [-0.168, -0.067] | 0.913 | 0.903 | 0.085 | translation_dominant |
