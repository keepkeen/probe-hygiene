# Phase 38 FEVER Claim-Text + Activation Score Stacker

base models fit on three inner-train folds; two-score stacker fit only on the inner-validation ID fold; untouched outer fold used once

| model | base selection / method | template | acc | AUROC | AUPRC | pred+ | entropy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| llama31_8b | id_selected:activation_only | claim_plain | 0.857 | 0.930 | 0.923 | 0.522 | 0.999 |
| llama31_8b | id_selected:activation_only | fact_check | 0.798 | 0.912 | 0.901 | 0.599 | 0.972 |
| llama31_8b | id_selected:activation_only | verification_question | 0.775 | 0.893 | 0.885 | 0.599 | 0.972 |
| llama31_8b | id_selected:e5_activation_stacker | claim_plain | 0.857 | 0.932 | 0.926 | 0.512 | 1.000 |
| llama31_8b | id_selected:e5_activation_stacker | fact_check | 0.809 | 0.918 | 0.907 | 0.586 | 0.978 |
| llama31_8b | id_selected:e5_activation_stacker | verification_question | 0.788 | 0.901 | 0.894 | 0.577 | 0.983 |
| llama31_8b | id_selected:e5_claim | claim_plain | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| llama31_8b | id_selected:e5_claim | fact_check | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| llama31_8b | id_selected:e5_claim | verification_question | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| llama31_8b | id_selected:tfidf_activation_stacker | claim_plain | 0.856 | 0.930 | 0.923 | 0.514 | 0.999 |
| llama31_8b | id_selected:tfidf_activation_stacker | fact_check | 0.798 | 0.912 | 0.901 | 0.592 | 0.975 |
| llama31_8b | id_selected:tfidf_activation_stacker | verification_question | 0.777 | 0.893 | 0.885 | 0.587 | 0.978 |
| llama31_8b | id_selected:tfidf_claim | claim_plain | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| llama31_8b | id_selected:tfidf_claim | fact_check | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| llama31_8b | id_selected:tfidf_claim | verification_question | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| llama31_8b | mixed_selected:activation_only | claim_plain | 0.852 | 0.931 | 0.923 | 0.518 | 0.999 |
| llama31_8b | mixed_selected:activation_only | fact_check | 0.828 | 0.916 | 0.903 | 0.600 | 0.971 |
| llama31_8b | mixed_selected:activation_only | verification_question | 0.727 | 0.898 | 0.891 | 0.714 | 0.864 |
| llama31_8b | mixed_selected:e5_activation_stacker | claim_plain | 0.856 | 0.932 | 0.926 | 0.517 | 0.999 |
| llama31_8b | mixed_selected:e5_activation_stacker | fact_check | 0.832 | 0.921 | 0.910 | 0.589 | 0.977 |
| llama31_8b | mixed_selected:e5_activation_stacker | verification_question | 0.755 | 0.909 | 0.903 | 0.691 | 0.892 |
| llama31_8b | mixed_selected:e5_claim | claim_plain | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| llama31_8b | mixed_selected:e5_claim | fact_check | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| llama31_8b | mixed_selected:e5_claim | verification_question | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| llama31_8b | mixed_selected:tfidf_activation_stacker | claim_plain | 0.855 | 0.930 | 0.923 | 0.516 | 0.999 |
| llama31_8b | mixed_selected:tfidf_activation_stacker | fact_check | 0.829 | 0.917 | 0.904 | 0.594 | 0.974 |
| llama31_8b | mixed_selected:tfidf_activation_stacker | verification_question | 0.735 | 0.899 | 0.892 | 0.707 | 0.873 |
| llama31_8b | mixed_selected:tfidf_claim | claim_plain | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| llama31_8b | mixed_selected:tfidf_claim | fact_check | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| llama31_8b | mixed_selected:tfidf_claim | verification_question | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| qwen25_7b | id_selected:activation_only | claim_plain | 0.826 | 0.912 | 0.903 | 0.515 | 0.999 |
| qwen25_7b | id_selected:activation_only | fact_check | 0.775 | 0.862 | 0.843 | 0.550 | 0.993 |
| qwen25_7b | id_selected:activation_only | verification_question | 0.706 | 0.849 | 0.830 | 0.735 | 0.835 |
| qwen25_7b | id_selected:e5_activation_stacker | claim_plain | 0.832 | 0.917 | 0.909 | 0.515 | 0.999 |
| qwen25_7b | id_selected:e5_activation_stacker | fact_check | 0.805 | 0.892 | 0.876 | 0.535 | 0.996 |
| qwen25_7b | id_selected:e5_activation_stacker | verification_question | 0.751 | 0.876 | 0.861 | 0.692 | 0.891 |
| qwen25_7b | id_selected:e5_claim | claim_plain | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| qwen25_7b | id_selected:e5_claim | fact_check | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| qwen25_7b | id_selected:e5_claim | verification_question | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| qwen25_7b | id_selected:tfidf_activation_stacker | claim_plain | 0.825 | 0.912 | 0.903 | 0.510 | 1.000 |
| qwen25_7b | id_selected:tfidf_activation_stacker | fact_check | 0.785 | 0.869 | 0.850 | 0.542 | 0.995 |
| qwen25_7b | id_selected:tfidf_activation_stacker | verification_question | 0.718 | 0.855 | 0.837 | 0.720 | 0.855 |
| qwen25_7b | id_selected:tfidf_claim | claim_plain | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| qwen25_7b | id_selected:tfidf_claim | fact_check | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| qwen25_7b | id_selected:tfidf_claim | verification_question | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| qwen25_7b | mixed_selected:activation_only | claim_plain | 0.829 | 0.913 | 0.904 | 0.515 | 0.999 |
| qwen25_7b | mixed_selected:activation_only | fact_check | 0.778 | 0.862 | 0.842 | 0.536 | 0.996 |
| qwen25_7b | mixed_selected:activation_only | verification_question | 0.711 | 0.854 | 0.836 | 0.733 | 0.837 |
| qwen25_7b | mixed_selected:e5_activation_stacker | claim_plain | 0.835 | 0.917 | 0.910 | 0.514 | 0.999 |
| qwen25_7b | mixed_selected:e5_activation_stacker | fact_check | 0.808 | 0.892 | 0.875 | 0.521 | 0.999 |
| qwen25_7b | mixed_selected:e5_activation_stacker | verification_question | 0.756 | 0.880 | 0.866 | 0.687 | 0.896 |
| qwen25_7b | mixed_selected:e5_claim | claim_plain | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| qwen25_7b | mixed_selected:e5_claim | fact_check | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| qwen25_7b | mixed_selected:e5_claim | verification_question | 0.741 | 0.831 | 0.815 | 0.572 | 0.985 |
| qwen25_7b | mixed_selected:tfidf_activation_stacker | claim_plain | 0.828 | 0.913 | 0.904 | 0.509 | 1.000 |
| qwen25_7b | mixed_selected:tfidf_activation_stacker | fact_check | 0.788 | 0.869 | 0.850 | 0.526 | 0.998 |
| qwen25_7b | mixed_selected:tfidf_activation_stacker | verification_question | 0.723 | 0.860 | 0.843 | 0.717 | 0.860 |
| qwen25_7b | mixed_selected:tfidf_claim | claim_plain | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| qwen25_7b | mixed_selected:tfidf_claim | fact_check | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |
| qwen25_7b | mixed_selected:tfidf_claim | verification_question | 0.664 | 0.735 | 0.713 | 0.544 | 0.994 |

## Incremental Paired Comparisons

| model | protocol | template | base -> combined | dAcc [95%] | sign p | dAUROC [95%] |
| --- | --- | --- | --- | --- | ---: | --- |
| llama31_8b | id_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.192 [0.180, 0.205] | 0.0000 | 0.195 [0.184, 0.207] |
| llama31_8b | id_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.117 [0.106, 0.127] | 0.0000 | 0.101 [0.093, 0.109] |
| llama31_8b | id_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.134 [0.121, 0.147] | 0.0000 | 0.177 [0.166, 0.189] |
| llama31_8b | id_selected | fact_check | e5_claim -> e5_activation_stacker | 0.069 [0.058, 0.080] | 0.0000 | 0.087 [0.078, 0.095] |
| llama31_8b | id_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.113 [0.100, 0.127] | 0.0000 | 0.158 [0.146, 0.171] |
| llama31_8b | id_selected | verification_question | e5_claim -> e5_activation_stacker | 0.048 [0.036, 0.060] | 0.0000 | 0.070 [0.061, 0.079] |
| llama31_8b | mixed_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.191 [0.179, 0.203] | 0.0000 | 0.196 [0.184, 0.207] |
| llama31_8b | mixed_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.115 [0.105, 0.126] | 0.0000 | 0.101 [0.093, 0.109] |
| llama31_8b | mixed_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.165 [0.153, 0.179] | 0.0000 | 0.182 [0.170, 0.193] |
| llama31_8b | mixed_selected | fact_check | e5_claim -> e5_activation_stacker | 0.091 [0.081, 0.102] | 0.0000 | 0.090 [0.082, 0.098] |
| llama31_8b | mixed_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.071 [0.057, 0.085] | 0.0000 | 0.164 [0.152, 0.176] |
| llama31_8b | mixed_selected | verification_question | e5_claim -> e5_activation_stacker | 0.014 [0.002, 0.026] | 0.0202 | 0.078 [0.069, 0.086] |
| qwen25_7b | id_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.161 [0.149, 0.173] | 0.0000 | 0.177 [0.166, 0.188] |
| qwen25_7b | id_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.092 [0.081, 0.102] | 0.0000 | 0.085 [0.078, 0.093] |
| qwen25_7b | id_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.121 [0.107, 0.135] | 0.0000 | 0.134 [0.121, 0.147] |
| qwen25_7b | id_selected | fact_check | e5_claim -> e5_activation_stacker | 0.064 [0.053, 0.076] | 0.0000 | 0.061 [0.052, 0.070] |
| qwen25_7b | id_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.054 [0.041, 0.068] | 0.0000 | 0.121 [0.108, 0.133] |
| qwen25_7b | id_selected | verification_question | e5_claim -> e5_activation_stacker | 0.011 [-0.000, 0.022] | 0.0644 | 0.045 [0.036, 0.054] |
| qwen25_7b | mixed_selected | claim_plain | tfidf_claim -> tfidf_activation_stacker | 0.164 [0.152, 0.176] | 0.0000 | 0.178 [0.167, 0.189] |
| qwen25_7b | mixed_selected | claim_plain | e5_claim -> e5_activation_stacker | 0.095 [0.084, 0.105] | 0.0000 | 0.086 [0.079, 0.094] |
| qwen25_7b | mixed_selected | fact_check | tfidf_claim -> tfidf_activation_stacker | 0.124 [0.110, 0.137] | 0.0000 | 0.134 [0.122, 0.146] |
| qwen25_7b | mixed_selected | fact_check | e5_claim -> e5_activation_stacker | 0.068 [0.056, 0.079] | 0.0000 | 0.061 [0.052, 0.070] |
| qwen25_7b | mixed_selected | verification_question | tfidf_claim -> tfidf_activation_stacker | 0.059 [0.046, 0.073] | 0.0000 | 0.126 [0.113, 0.138] |
| qwen25_7b | mixed_selected | verification_question | e5_claim -> e5_activation_stacker | 0.015 [0.004, 0.026] | 0.0088 | 0.049 [0.040, 0.058] |
