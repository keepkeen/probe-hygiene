# Phase 38 FEVER Paired Score Mechanism Audit

descriptive paired score decomposition, not causal latent-variable identification

| model | protocol | shifted template | n | translation [95%] | separation change [95%] | ID AUC | shift AUC | flip | diagnostic |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| llama31_8b | id_selected | fact_check | 6666 | 0.362 [0.350, 0.373] | -0.056 [-0.079, -0.034] | 0.933 | 0.902 | 0.130 | translation_dominant |
| llama31_8b | id_selected | verification_question | 6666 | 0.476 [0.460, 0.493] | -0.062 [-0.095, -0.029] | 0.933 | 0.876 | 0.164 | translation_dominant |
| llama31_8b | mixed_selected | fact_check | 6666 | 0.303 [0.293, 0.313] | -0.100 [-0.120, -0.080] | 0.933 | 0.912 | 0.124 | translation_dominant |
| llama31_8b | mixed_selected | verification_question | 6666 | 0.630 [0.618, 0.643] | -0.242 [-0.266, -0.218] | 0.933 | 0.886 | 0.222 | translation_dominant |
| qwen25_7b | id_selected | fact_check | 6666 | 0.013 [-0.002, 0.028] | -0.154 [-0.185, -0.124] | 0.915 | 0.859 | 0.142 | separation_change_dominant |
| qwen25_7b | id_selected | verification_question | 6666 | 0.726 [0.712, 0.740] | -0.216 [-0.244, -0.189] | 0.915 | 0.851 | 0.232 | translation_dominant |
| qwen25_7b | mixed_selected | fact_check | 6666 | -0.010 [-0.025, 0.005] | -0.163 [-0.193, -0.134] | 0.916 | 0.860 | 0.141 | separation_change_dominant |
| qwen25_7b | mixed_selected | verification_question | 6666 | 0.754 [0.740, 0.768] | -0.169 [-0.195, -0.142] | 0.916 | 0.857 | 0.229 | translation_dominant |
