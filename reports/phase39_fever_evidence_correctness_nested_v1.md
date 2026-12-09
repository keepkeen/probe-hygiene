# Phase 39 Evidence-Grounded FEVER Correctness Audit

Protocol: `phase39_fever_evidence_correctness_nested_v1`

each outer page-component fold is untouched; activation configuration is selected from direct-template inner CV and/or formal-template rows in the other four folds

TF-IDF and output-confidence hyperparameters use direct-template inner CV only; meta models consume direct-template OOF base scores and evaluate each outer fold once

All rows are retained with class-balanced training weights. The main target is strict
greedy-answer correctness; invalid answer formats count as incorrect.

| model | selection | environment | method | prev | BAcc | AUROC | AUPRC | Brier | ECE |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| llama31_8b | id_selected | shift_test | tfidf_text | 0.950 | 0.501 | 0.576 | 0.963 | 0.165 | 0.333 |
| llama31_8b | id_selected | shift_test | output_confidence | 0.950 | 0.726 | 0.826 | 0.985 | 0.079 | 0.163 |
| llama31_8b | id_selected | shift_test | text_output | 0.950 | 0.723 | 0.829 | 0.986 | 0.076 | 0.145 |
| llama31_8b | id_selected | shift_test | layer0_activation | 0.950 | 0.531 | 0.500 | 0.950 | 0.264 | 0.465 |
| llama31_8b | id_selected | shift_test | selected_activation | 0.950 | 0.692 | 0.773 | 0.981 | 0.280 | 0.419 |
| llama31_8b | id_selected | shift_test | text_output_activation | 0.950 | 0.754 | 0.829 | 0.985 | 0.163 | 0.285 |
| llama31_8b | id_selected | shift_validation | tfidf_text | 0.951 | 0.500 | 0.570 | 0.962 | 0.163 | 0.329 |
| llama31_8b | id_selected | shift_validation | output_confidence | 0.951 | 0.753 | 0.836 | 0.988 | 0.120 | 0.244 |
| llama31_8b | id_selected | shift_validation | text_output | 0.951 | 0.752 | 0.837 | 0.988 | 0.127 | 0.246 |
| llama31_8b | id_selected | shift_validation | layer0_activation | 0.951 | 0.512 | 0.500 | 0.951 | 0.264 | 0.466 |
| llama31_8b | id_selected | shift_validation | selected_activation | 0.951 | 0.602 | 0.690 | 0.976 | 0.540 | 0.630 |
| llama31_8b | id_selected | shift_validation | text_output_activation | 0.951 | 0.640 | 0.781 | 0.983 | 0.416 | 0.537 |
| llama31_8b | id_selected | train_id | tfidf_text | 0.945 | 0.502 | 0.577 | 0.959 | 0.151 | 0.300 |
| llama31_8b | id_selected | train_id | output_confidence | 0.945 | 0.757 | 0.821 | 0.983 | 0.159 | 0.301 |
| llama31_8b | id_selected | train_id | text_output | 0.945 | 0.765 | 0.824 | 0.984 | 0.154 | 0.287 |
| llama31_8b | id_selected | train_id | layer0_activation | 0.945 | 0.517 | 0.500 | 0.945 | 0.264 | 0.460 |
| llama31_8b | id_selected | train_id | selected_activation | 0.945 | 0.797 | 0.868 | 0.989 | 0.145 | 0.273 |
| llama31_8b | id_selected | train_id | text_output_activation | 0.945 | 0.807 | 0.872 | 0.989 | 0.132 | 0.249 |
| llama31_8b | mixed_selected | shift_test | tfidf_text | 0.950 | 0.501 | 0.576 | 0.963 | 0.165 | 0.333 |
| llama31_8b | mixed_selected | shift_test | output_confidence | 0.950 | 0.726 | 0.826 | 0.985 | 0.079 | 0.163 |
| llama31_8b | mixed_selected | shift_test | text_output | 0.950 | 0.723 | 0.829 | 0.986 | 0.076 | 0.145 |
| llama31_8b | mixed_selected | shift_test | layer0_activation | 0.950 | 0.531 | 0.500 | 0.950 | 0.264 | 0.465 |
| llama31_8b | mixed_selected | shift_test | selected_activation | 0.950 | 0.699 | 0.775 | 0.982 | 0.247 | 0.378 |
| llama31_8b | mixed_selected | shift_test | text_output_activation | 0.950 | 0.763 | 0.835 | 0.986 | 0.139 | 0.251 |
| llama31_8b | mixed_selected | shift_validation | tfidf_text | 0.951 | 0.500 | 0.570 | 0.962 | 0.163 | 0.329 |
| llama31_8b | mixed_selected | shift_validation | output_confidence | 0.951 | 0.753 | 0.836 | 0.988 | 0.120 | 0.244 |
| llama31_8b | mixed_selected | shift_validation | text_output | 0.951 | 0.752 | 0.837 | 0.988 | 0.127 | 0.246 |
| llama31_8b | mixed_selected | shift_validation | layer0_activation | 0.951 | 0.512 | 0.500 | 0.951 | 0.264 | 0.466 |
| llama31_8b | mixed_selected | shift_validation | selected_activation | 0.951 | 0.629 | 0.692 | 0.977 | 0.472 | 0.569 |
| llama31_8b | mixed_selected | shift_validation | text_output_activation | 0.951 | 0.675 | 0.792 | 0.984 | 0.339 | 0.467 |
| llama31_8b | mixed_selected | train_id | tfidf_text | 0.945 | 0.502 | 0.577 | 0.959 | 0.151 | 0.300 |
| llama31_8b | mixed_selected | train_id | output_confidence | 0.945 | 0.757 | 0.821 | 0.983 | 0.159 | 0.301 |
| llama31_8b | mixed_selected | train_id | text_output | 0.945 | 0.765 | 0.824 | 0.984 | 0.154 | 0.287 |
| llama31_8b | mixed_selected | train_id | layer0_activation | 0.945 | 0.517 | 0.500 | 0.945 | 0.264 | 0.460 |
| llama31_8b | mixed_selected | train_id | selected_activation | 0.945 | 0.788 | 0.866 | 0.989 | 0.150 | 0.280 |
| llama31_8b | mixed_selected | train_id | text_output_activation | 0.945 | 0.805 | 0.872 | 0.989 | 0.134 | 0.252 |
| llama31_8b | shift_selected | shift_test | tfidf_text | 0.950 | 0.501 | 0.576 | 0.963 | 0.165 | 0.333 |
| llama31_8b | shift_selected | shift_test | output_confidence | 0.950 | 0.726 | 0.826 | 0.985 | 0.079 | 0.163 |
| llama31_8b | shift_selected | shift_test | text_output | 0.950 | 0.723 | 0.829 | 0.986 | 0.076 | 0.145 |
| llama31_8b | shift_selected | shift_test | layer0_activation | 0.950 | 0.531 | 0.500 | 0.950 | 0.264 | 0.465 |
| llama31_8b | shift_selected | shift_test | selected_activation | 0.950 | 0.680 | 0.762 | 0.981 | 0.263 | 0.403 |
| llama31_8b | shift_selected | shift_test | text_output_activation | 0.950 | 0.766 | 0.839 | 0.986 | 0.127 | 0.234 |
| llama31_8b | shift_selected | shift_validation | tfidf_text | 0.951 | 0.500 | 0.570 | 0.962 | 0.163 | 0.329 |
| llama31_8b | shift_selected | shift_validation | output_confidence | 0.951 | 0.753 | 0.836 | 0.988 | 0.120 | 0.244 |
| llama31_8b | shift_selected | shift_validation | text_output | 0.951 | 0.752 | 0.837 | 0.988 | 0.127 | 0.246 |
| llama31_8b | shift_selected | shift_validation | layer0_activation | 0.951 | 0.512 | 0.500 | 0.951 | 0.264 | 0.466 |
| llama31_8b | shift_selected | shift_validation | selected_activation | 0.951 | 0.620 | 0.684 | 0.975 | 0.452 | 0.565 |
| llama31_8b | shift_selected | shift_validation | text_output_activation | 0.951 | 0.702 | 0.804 | 0.985 | 0.306 | 0.442 |
| llama31_8b | shift_selected | train_id | tfidf_text | 0.945 | 0.502 | 0.577 | 0.959 | 0.151 | 0.300 |
| llama31_8b | shift_selected | train_id | output_confidence | 0.945 | 0.757 | 0.821 | 0.983 | 0.159 | 0.301 |
| llama31_8b | shift_selected | train_id | text_output | 0.945 | 0.765 | 0.824 | 0.984 | 0.154 | 0.287 |
| llama31_8b | shift_selected | train_id | layer0_activation | 0.945 | 0.517 | 0.500 | 0.945 | 0.264 | 0.460 |
| llama31_8b | shift_selected | train_id | selected_activation | 0.945 | 0.735 | 0.809 | 0.981 | 0.165 | 0.304 |
| llama31_8b | shift_selected | train_id | text_output_activation | 0.945 | 0.796 | 0.864 | 0.988 | 0.136 | 0.257 |
| qwen25_7b | id_selected | shift_test | tfidf_text | 0.944 | 0.523 | 0.558 | 0.953 | 0.245 | 0.439 |
| qwen25_7b | id_selected | shift_test | output_confidence | 0.944 | 0.787 | 0.869 | 0.989 | 0.115 | 0.224 |
| qwen25_7b | id_selected | shift_test | text_output | 0.944 | 0.786 | 0.869 | 0.989 | 0.118 | 0.226 |
| qwen25_7b | id_selected | shift_test | layer0_activation | 0.944 | 0.500 | 0.500 | 0.944 | 0.249 | 0.443 |
| qwen25_7b | id_selected | shift_test | selected_activation | 0.944 | 0.761 | 0.851 | 0.986 | 0.154 | 0.265 |
| qwen25_7b | id_selected | shift_test | text_output_activation | 0.944 | 0.806 | 0.886 | 0.989 | 0.116 | 0.220 |
| qwen25_7b | id_selected | shift_validation | tfidf_text | 0.944 | 0.537 | 0.571 | 0.955 | 0.247 | 0.440 |
| qwen25_7b | id_selected | shift_validation | output_confidence | 0.944 | 0.763 | 0.848 | 0.987 | 0.108 | 0.208 |
| qwen25_7b | id_selected | shift_validation | text_output | 0.944 | 0.777 | 0.847 | 0.987 | 0.112 | 0.214 |
| qwen25_7b | id_selected | shift_validation | layer0_activation | 0.944 | 0.512 | 0.500 | 0.944 | 0.249 | 0.443 |
| qwen25_7b | id_selected | shift_validation | selected_activation | 0.944 | 0.597 | 0.733 | 0.971 | 0.097 | 0.114 |
| qwen25_7b | id_selected | shift_validation | text_output_activation | 0.944 | 0.685 | 0.857 | 0.987 | 0.077 | 0.110 |
| qwen25_7b | id_selected | train_id | tfidf_text | 0.943 | 0.515 | 0.559 | 0.953 | 0.244 | 0.436 |
| qwen25_7b | id_selected | train_id | output_confidence | 0.943 | 0.813 | 0.875 | 0.989 | 0.132 | 0.263 |
| qwen25_7b | id_selected | train_id | text_output | 0.943 | 0.817 | 0.877 | 0.989 | 0.130 | 0.255 |
| qwen25_7b | id_selected | train_id | layer0_activation | 0.943 | 0.513 | 0.500 | 0.943 | 0.249 | 0.442 |
| qwen25_7b | id_selected | train_id | selected_activation | 0.943 | 0.828 | 0.887 | 0.990 | 0.117 | 0.241 |
| qwen25_7b | id_selected | train_id | text_output_activation | 0.943 | 0.839 | 0.897 | 0.991 | 0.110 | 0.225 |
| qwen25_7b | mixed_selected | shift_test | tfidf_text | 0.944 | 0.523 | 0.558 | 0.953 | 0.245 | 0.439 |
| qwen25_7b | mixed_selected | shift_test | output_confidence | 0.944 | 0.787 | 0.869 | 0.989 | 0.115 | 0.224 |
| qwen25_7b | mixed_selected | shift_test | text_output | 0.944 | 0.786 | 0.869 | 0.989 | 0.118 | 0.226 |
| qwen25_7b | mixed_selected | shift_test | layer0_activation | 0.944 | 0.500 | 0.500 | 0.944 | 0.249 | 0.443 |
| qwen25_7b | mixed_selected | shift_test | selected_activation | 0.944 | 0.761 | 0.851 | 0.986 | 0.152 | 0.260 |
| qwen25_7b | mixed_selected | shift_test | text_output_activation | 0.944 | 0.807 | 0.887 | 0.989 | 0.114 | 0.217 |
| qwen25_7b | mixed_selected | shift_validation | tfidf_text | 0.944 | 0.537 | 0.571 | 0.955 | 0.247 | 0.440 |
| qwen25_7b | mixed_selected | shift_validation | output_confidence | 0.944 | 0.763 | 0.848 | 0.987 | 0.108 | 0.208 |
| qwen25_7b | mixed_selected | shift_validation | text_output | 0.944 | 0.777 | 0.847 | 0.987 | 0.112 | 0.214 |
| qwen25_7b | mixed_selected | shift_validation | layer0_activation | 0.944 | 0.512 | 0.500 | 0.944 | 0.249 | 0.443 |
| qwen25_7b | mixed_selected | shift_validation | selected_activation | 0.944 | 0.596 | 0.726 | 0.970 | 0.099 | 0.122 |
| qwen25_7b | mixed_selected | shift_validation | text_output_activation | 0.944 | 0.689 | 0.854 | 0.987 | 0.078 | 0.114 |
| qwen25_7b | mixed_selected | train_id | tfidf_text | 0.943 | 0.515 | 0.559 | 0.953 | 0.244 | 0.436 |
| qwen25_7b | mixed_selected | train_id | output_confidence | 0.943 | 0.813 | 0.875 | 0.989 | 0.132 | 0.263 |
| qwen25_7b | mixed_selected | train_id | text_output | 0.943 | 0.817 | 0.877 | 0.989 | 0.130 | 0.255 |
| qwen25_7b | mixed_selected | train_id | layer0_activation | 0.943 | 0.513 | 0.500 | 0.943 | 0.249 | 0.442 |
| qwen25_7b | mixed_selected | train_id | selected_activation | 0.943 | 0.825 | 0.885 | 0.990 | 0.119 | 0.242 |
| qwen25_7b | mixed_selected | train_id | text_output_activation | 0.943 | 0.837 | 0.897 | 0.991 | 0.110 | 0.225 |
| qwen25_7b | shift_selected | shift_test | tfidf_text | 0.944 | 0.523 | 0.558 | 0.953 | 0.245 | 0.439 |
| qwen25_7b | shift_selected | shift_test | output_confidence | 0.944 | 0.787 | 0.869 | 0.989 | 0.115 | 0.224 |
| qwen25_7b | shift_selected | shift_test | text_output | 0.944 | 0.786 | 0.869 | 0.989 | 0.118 | 0.226 |
| qwen25_7b | shift_selected | shift_test | layer0_activation | 0.944 | 0.500 | 0.500 | 0.944 | 0.249 | 0.443 |
| qwen25_7b | shift_selected | shift_test | selected_activation | 0.944 | 0.658 | 0.728 | 0.972 | 0.381 | 0.455 |
| qwen25_7b | shift_selected | shift_test | text_output_activation | 0.944 | 0.754 | 0.872 | 0.988 | 0.201 | 0.311 |
| qwen25_7b | shift_selected | shift_validation | tfidf_text | 0.944 | 0.537 | 0.571 | 0.955 | 0.247 | 0.440 |
| qwen25_7b | shift_selected | shift_validation | output_confidence | 0.944 | 0.763 | 0.848 | 0.987 | 0.108 | 0.208 |
| qwen25_7b | shift_selected | shift_validation | text_output | 0.944 | 0.777 | 0.847 | 0.987 | 0.112 | 0.214 |
| qwen25_7b | shift_selected | shift_validation | layer0_activation | 0.944 | 0.512 | 0.500 | 0.944 | 0.249 | 0.443 |
| qwen25_7b | shift_selected | shift_validation | selected_activation | 0.944 | 0.590 | 0.671 | 0.962 | 0.263 | 0.355 |
| qwen25_7b | shift_selected | shift_validation | text_output_activation | 0.944 | 0.747 | 0.846 | 0.986 | 0.126 | 0.216 |
| qwen25_7b | shift_selected | train_id | tfidf_text | 0.943 | 0.515 | 0.559 | 0.953 | 0.244 | 0.436 |
| qwen25_7b | shift_selected | train_id | output_confidence | 0.943 | 0.813 | 0.875 | 0.989 | 0.132 | 0.263 |
| qwen25_7b | shift_selected | train_id | text_output | 0.943 | 0.817 | 0.877 | 0.989 | 0.130 | 0.255 |
| qwen25_7b | shift_selected | train_id | layer0_activation | 0.943 | 0.513 | 0.500 | 0.943 | 0.249 | 0.442 |
| qwen25_7b | shift_selected | train_id | selected_activation | 0.943 | 0.746 | 0.787 | 0.980 | 0.170 | 0.316 |
| qwen25_7b | shift_selected | train_id | text_output_activation | 0.943 | 0.822 | 0.886 | 0.990 | 0.120 | 0.237 |

## Shift-test activation increment

| model | selection | delta BAcc | delta AUROC | delta AUPRC | 95% AUROC CI |
|---|---|---:|---:|---:|---|
| llama31_8b | id_selected | +0.031 | +0.001 | -0.001 | [-0.019, +0.021] |
| llama31_8b | mixed_selected | +0.039 | +0.006 | +0.000 | [-0.012, +0.024] |
| llama31_8b | shift_selected | +0.042 | +0.010 | +0.000 | [-0.007, +0.028] |
| qwen25_7b | id_selected | +0.020 | +0.017 | +0.001 | [+0.004, +0.029] |
| qwen25_7b | mixed_selected | +0.020 | +0.017 | +0.001 | [+0.003, +0.029] |
| qwen25_7b | shift_selected | -0.032 | +0.003 | -0.001 | [-0.008, +0.014] |
