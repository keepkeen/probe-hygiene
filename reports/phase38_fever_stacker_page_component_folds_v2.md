# Phase 38 FEVER Claim-Text + Activation Score Stacker

base models fit on three inner-train folds; two-score stacker fit only on the inner-validation ID fold; untouched outer fold used once

| model | base selection / method | template | acc | AUROC | AUPRC | pred+ | entropy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | id_selected:activation_only | claim_plain | 0.860 | 0.932 | 0.924 | 0.517 | 0.999 |
| llama31_8b | id_selected:activation_only | fact_check | 0.818 | 0.919 | 0.909 | 0.620 | 0.958 |
| llama31_8b | id_selected:activation_only | verification_question | 0.776 | 0.918 | 0.911 | 0.693 | 0.889 |
| llama31_8b | id_selected:e5_activation_stacker | claim_plain | 0.859 | 0.934 | 0.926 | 0.513 | 1.000 |
| llama31_8b | id_selected:e5_activation_stacker | fact_check | 0.832 | 0.925 | 0.914 | 0.602 | 0.969 |
| llama31_8b | id_selected:e5_activation_stacker | verification_question | 0.808 | 0.925 | 0.918 | 0.656 | 0.929 |
| llama31_8b | id_selected:e5_claim | claim_plain | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| llama31_8b | id_selected:e5_claim | fact_check | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| llama31_8b | id_selected:e5_claim | verification_question | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| llama31_8b | id_selected:tfidf_activation_stacker | claim_plain | 0.861 | 0.933 | 0.925 | 0.511 | 1.000 |
| llama31_8b | id_selected:tfidf_activation_stacker | fact_check | 0.826 | 0.923 | 0.912 | 0.609 | 0.966 |
| llama31_8b | id_selected:tfidf_activation_stacker | verification_question | 0.796 | 0.922 | 0.915 | 0.670 | 0.915 |
| llama31_8b | id_selected:tfidf_claim | claim_plain | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| llama31_8b | id_selected:tfidf_claim | fact_check | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| llama31_8b | id_selected:tfidf_claim | verification_question | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| llama31_8b | mixed_selected:activation_only | claim_plain | 0.849 | 0.926 | 0.917 | 0.507 | 1.000 |
| llama31_8b | mixed_selected:activation_only | fact_check | 0.826 | 0.916 | 0.905 | 0.589 | 0.977 |
| llama31_8b | mixed_selected:activation_only | verification_question | 0.783 | 0.898 | 0.894 | 0.648 | 0.936 |
| llama31_8b | mixed_selected:e5_activation_stacker | claim_plain | 0.853 | 0.929 | 0.921 | 0.510 | 1.000 |
| llama31_8b | mixed_selected:e5_activation_stacker | fact_check | 0.834 | 0.922 | 0.912 | 0.582 | 0.981 |
| llama31_8b | mixed_selected:e5_activation_stacker | verification_question | 0.807 | 0.911 | 0.906 | 0.627 | 0.953 |
| llama31_8b | mixed_selected:e5_claim | claim_plain | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| llama31_8b | mixed_selected:e5_claim | fact_check | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| llama31_8b | mixed_selected:e5_claim | verification_question | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| llama31_8b | mixed_selected:tfidf_activation_stacker | claim_plain | 0.855 | 0.928 | 0.920 | 0.508 | 1.000 |
| llama31_8b | mixed_selected:tfidf_activation_stacker | fact_check | 0.831 | 0.920 | 0.910 | 0.588 | 0.978 |
| llama31_8b | mixed_selected:tfidf_activation_stacker | verification_question | 0.799 | 0.906 | 0.902 | 0.636 | 0.946 |
| llama31_8b | mixed_selected:tfidf_claim | claim_plain | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| llama31_8b | mixed_selected:tfidf_claim | fact_check | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| llama31_8b | mixed_selected:tfidf_claim | verification_question | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| qwen25_7b | id_selected:activation_only | claim_plain | 0.828 | 0.909 | 0.901 | 0.510 | 1.000 |
| qwen25_7b | id_selected:activation_only | fact_check | 0.788 | 0.870 | 0.854 | 0.554 | 0.992 |
| qwen25_7b | id_selected:activation_only | verification_question | 0.710 | 0.854 | 0.827 | 0.734 | 0.835 |
| qwen25_7b | id_selected:e5_activation_stacker | claim_plain | 0.833 | 0.917 | 0.910 | 0.512 | 1.000 |
| qwen25_7b | id_selected:e5_activation_stacker | fact_check | 0.825 | 0.903 | 0.889 | 0.528 | 0.998 |
| qwen25_7b | id_selected:e5_activation_stacker | verification_question | 0.763 | 0.885 | 0.866 | 0.683 | 0.901 |
| qwen25_7b | id_selected:e5_claim | claim_plain | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| qwen25_7b | id_selected:e5_claim | fact_check | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| qwen25_7b | id_selected:e5_claim | verification_question | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| qwen25_7b | id_selected:tfidf_activation_stacker | claim_plain | 0.834 | 0.915 | 0.907 | 0.509 | 1.000 |
| qwen25_7b | id_selected:tfidf_activation_stacker | fact_check | 0.806 | 0.890 | 0.875 | 0.540 | 0.995 |
| qwen25_7b | id_selected:tfidf_activation_stacker | verification_question | 0.743 | 0.871 | 0.849 | 0.702 | 0.879 |
| qwen25_7b | id_selected:tfidf_claim | claim_plain | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| qwen25_7b | id_selected:tfidf_claim | fact_check | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| qwen25_7b | id_selected:tfidf_claim | verification_question | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| qwen25_7b | mixed_selected:activation_only | claim_plain | 0.828 | 0.909 | 0.901 | 0.510 | 1.000 |
| qwen25_7b | mixed_selected:activation_only | fact_check | 0.788 | 0.870 | 0.854 | 0.554 | 0.992 |
| qwen25_7b | mixed_selected:activation_only | verification_question | 0.710 | 0.854 | 0.827 | 0.734 | 0.835 |
| qwen25_7b | mixed_selected:e5_activation_stacker | claim_plain | 0.833 | 0.917 | 0.910 | 0.512 | 1.000 |
| qwen25_7b | mixed_selected:e5_activation_stacker | fact_check | 0.825 | 0.903 | 0.889 | 0.528 | 0.998 |
| qwen25_7b | mixed_selected:e5_activation_stacker | verification_question | 0.763 | 0.885 | 0.866 | 0.683 | 0.901 |
| qwen25_7b | mixed_selected:e5_claim | claim_plain | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| qwen25_7b | mixed_selected:e5_claim | fact_check | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| qwen25_7b | mixed_selected:e5_claim | verification_question | 0.744 | 0.834 | 0.820 | 0.579 | 0.982 |
| qwen25_7b | mixed_selected:tfidf_activation_stacker | claim_plain | 0.834 | 0.915 | 0.907 | 0.509 | 1.000 |
| qwen25_7b | mixed_selected:tfidf_activation_stacker | fact_check | 0.806 | 0.890 | 0.875 | 0.540 | 0.995 |
| qwen25_7b | mixed_selected:tfidf_activation_stacker | verification_question | 0.743 | 0.871 | 0.849 | 0.702 | 0.879 |
| qwen25_7b | mixed_selected:tfidf_claim | claim_plain | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| qwen25_7b | mixed_selected:tfidf_claim | fact_check | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |
| qwen25_7b | mixed_selected:tfidf_claim | verification_question | 0.693 | 0.761 | 0.735 | 0.532 | 0.997 |

## Incremental Paired Comparisons

| model | protocol | template | base -> combined | dAcc [95%] | sign p | dAUROC [95%] |
| --- | --- | --- | --- | --- | ---: | --- |
| llama31_8b | id_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.168 [0.157, 0.180] | 0.0000 | 0.172 [0.162, 0.183] |
| llama31_8b | id_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.115 [0.105, 0.126] | 0.0000 | 0.100 [0.092, 0.108] |
| llama31_8b | id_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.133 [0.121, 0.146] | 0.0000 | 0.162 [0.151, 0.172] |
| llama31_8b | id_selected | fact_check | e5_claim -> e5_activation_stacker | 0.087 [0.076, 0.098] | 0.0000 | 0.091 [0.082, 0.099] |
| llama31_8b | id_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.104 [0.090, 0.117] | 0.0000 | 0.161 [0.150, 0.172] |
| llama31_8b | id_selected | verification_question | e5_claim -> e5_activation_stacker | 0.063 [0.052, 0.074] | 0.0000 | 0.091 [0.083, 0.099] |
| llama31_8b | mixed_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.163 [0.151, 0.174] | 0.0000 | 0.167 [0.157, 0.178] |
| llama31_8b | mixed_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.108 [0.098, 0.119] | 0.0000 | 0.095 [0.088, 0.103] |
| llama31_8b | mixed_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.139 [0.127, 0.150] | 0.0000 | 0.159 [0.148, 0.170] |
| llama31_8b | mixed_selected | fact_check | e5_claim -> e5_activation_stacker | 0.090 [0.079, 0.101] | 0.0000 | 0.088 [0.079, 0.096] |
| llama31_8b | mixed_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.106 [0.094, 0.119] | 0.0000 | 0.145 [0.134, 0.156] |
| llama31_8b | mixed_selected | verification_question | e5_claim -> e5_activation_stacker | 0.063 [0.052, 0.074] | 0.0000 | 0.077 [0.069, 0.086] |
| qwen25_7b | id_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.141 [0.129, 0.153] | 0.0000 | 0.154 [0.144, 0.164] |
| qwen25_7b | id_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.088 [0.078, 0.099] | 0.0000 | 0.083 [0.075, 0.091] |
| qwen25_7b | id_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.114 [0.101, 0.126] | 0.0000 | 0.129 [0.118, 0.141] |
| qwen25_7b | id_selected | fact_check | e5_claim -> e5_activation_stacker | 0.081 [0.070, 0.092] | 0.0000 | 0.069 [0.060, 0.078] |
| qwen25_7b | id_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.050 [0.037, 0.063] | 0.0000 | 0.111 [0.100, 0.122] |
| qwen25_7b | id_selected | verification_question | e5_claim -> e5_activation_stacker | 0.019 [0.008, 0.030] | 0.0010 | 0.050 [0.041, 0.059] |
| qwen25_7b | mixed_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.141 [0.130, 0.153] | 0.0000 | 0.154 [0.143, 0.165] |
| qwen25_7b | mixed_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.088 [0.078, 0.099] | 0.0000 | 0.083 [0.075, 0.091] |
| qwen25_7b | mixed_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.114 [0.101, 0.126] | 0.0000 | 0.129 [0.118, 0.140] |
| qwen25_7b | mixed_selected | fact_check | e5_claim -> e5_activation_stacker | 0.081 [0.070, 0.092] | 0.0000 | 0.069 [0.061, 0.077] |
| qwen25_7b | mixed_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.050 [0.037, 0.063] | 0.0000 | 0.111 [0.099, 0.122] |
| qwen25_7b | mixed_selected | verification_question | e5_claim -> e5_activation_stacker | 0.019 [0.008, 0.030] | 0.0010 | 0.050 [0.042, 0.059] |
