# Phase 58 FEVER Inner-Four-Fold Selected-Ranker Cross-Fitted Calibration Audit

Each outer fold freezes its Phase 57 selected ranker, builds calibration data with
four-fold OOF scoring inside the four development folds, and accesses the outer test
fold only after every operating point is frozen. AUROC and AUPRC always use the raw
ranker score; operating-point methods therefore do not alter reported ranking.

## Provenance

- Model: `qwen25_7b`
- Audit context: Phase 58 audit of Phase 57 selected rankers
- Selected-ranker result: `artifacts/results/phase57_fever_page_inner4cv_selection_v1.json`
- Nested result SHA-256: `4d792c360eeddd29e9a4fcb3ee35bfcb1896eb4ae7d4487146d2c8f1ecd7a6cf`
- Manifest SHA-256: `c9fbe38736ab575f29e446eaa8dd968fa804d0fffb4d3e9a7e7fe50877c1073f`
- Activation SHA-256: `a2409aa6b65c8959dbef7f30569f1f0836541f7d353259be2e1bd6ca0162f837`
- Selected-config mapping SHA-256: `67d269d953938b5eb247b84e2041bc9f33a3123a956580a2120679c56da32471`
- Audit fingerprint: `88cd17e9cfc35bc7b3e62a2f9411ac7a52eeec7ad9b1489a5fa84137a6f74705`

## Aggregate Outer-Fold Metrics

| ranker | operating point | template | n | acc | BAcc | AUROC | AUPRC | Brier | ECE | pred+ | FPR | FNR | cal slope | cal intercept |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_l28_ridge_alpha_1 | balanced_threshold_id | claim_plain | 6666 | 0.686 | 0.686 | 0.726 | 0.683 | n/a | n/a | 0.497 | 0.311 | 0.317 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_id | fact_check | 6666 | 0.519 | 0.519 | 0.523 | 0.545 | n/a | n/a | 0.515 | 0.496 | 0.466 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_id | verification_question | 6666 | 0.626 | 0.626 | 0.670 | 0.641 | n/a | n/a | 0.522 | 0.396 | 0.352 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_mixed | claim_plain | 6666 | 0.691 | 0.691 | 0.726 | 0.683 | n/a | n/a | 0.515 | 0.324 | 0.293 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_mixed | fact_check | 6666 | 0.516 | 0.516 | 0.523 | 0.545 | n/a | n/a | 0.529 | 0.512 | 0.455 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_mixed | verification_question | 6666 | 0.625 | 0.625 | 0.670 | 0.641 | n/a | n/a | 0.533 | 0.409 | 0.342 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | intercept_only_id | claim_plain | 6666 | 0.690 | 0.690 | 0.726 | 0.683 | 0.219 | 0.075 | 0.500 | 0.310 | 0.310 | 0.493 | 0.023 |
| fixed_l28_ridge_alpha_1 | intercept_only_id | fact_check | 6666 | 0.520 | 0.520 | 0.523 | 0.545 | 0.360 | 0.305 | 0.518 | 0.497 | 0.462 | 0.037 | -0.013 |
| fixed_l28_ridge_alpha_1 | intercept_only_id | verification_question | 6666 | 0.626 | 0.626 | 0.670 | 0.641 | 0.286 | 0.227 | 0.522 | 0.396 | 0.352 | 0.205 | 0.031 |
| fixed_l28_ridge_alpha_1 | intercept_only_mixed | claim_plain | 6666 | 0.666 | 0.666 | 0.726 | 0.683 | 0.230 | 0.127 | 0.398 | 0.232 | 0.436 | 0.493 | 0.205 |
| fixed_l28_ridge_alpha_1 | intercept_only_mixed | fact_check | 6666 | 0.528 | 0.528 | 0.523 | 0.545 | 0.357 | 0.302 | 0.468 | 0.440 | 0.504 | 0.037 | -0.007 |
| fixed_l28_ridge_alpha_1 | intercept_only_mixed | verification_question | 6666 | 0.619 | 0.619 | 0.670 | 0.641 | 0.290 | 0.233 | 0.476 | 0.357 | 0.404 | 0.205 | 0.122 |
| fixed_l28_ridge_alpha_1 | isotonic_id | claim_plain | 6666 | 0.688 | 0.688 | 0.726 | 0.683 | 0.212 | 0.053 | 0.508 | 0.320 | 0.304 | 1.363 | 0.003 |
| fixed_l28_ridge_alpha_1 | isotonic_id | fact_check | 6666 | 0.519 | 0.519 | 0.523 | 0.545 | 0.274 | 0.150 | 0.520 | 0.501 | 0.461 | 0.113 | 0.029 |
| fixed_l28_ridge_alpha_1 | isotonic_id | verification_question | 6666 | 0.624 | 0.624 | 0.670 | 0.641 | 0.234 | 0.070 | 0.527 | 0.403 | 0.349 | 0.703 | 0.050 |
| fixed_l28_ridge_alpha_1 | isotonic_mixed | claim_plain | 6666 | 0.691 | 0.691 | 0.726 | 0.683 | 0.223 | 0.114 | 0.515 | 0.324 | 0.293 | 2.598 | 0.059 |
| fixed_l28_ridge_alpha_1 | isotonic_mixed | fact_check | 6666 | 0.516 | 0.516 | 0.523 | 0.545 | 0.255 | 0.071 | 0.529 | 0.512 | 0.455 | 0.195 | 0.039 |
| fixed_l28_ridge_alpha_1 | isotonic_mixed | verification_question | 6666 | 0.625 | 0.625 | 0.670 | 0.641 | 0.235 | 0.057 | 0.533 | 0.409 | 0.342 | 1.545 | 0.080 |
| fixed_l28_ridge_alpha_1 | native_zero | claim_plain | 6666 | 0.689 | 0.689 | 0.726 | 0.683 | n/a | n/a | 0.511 | 0.322 | 0.300 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | native_zero | fact_check | 6666 | 0.518 | 0.518 | 0.523 | 0.545 | n/a | n/a | 0.524 | 0.505 | 0.458 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | native_zero | verification_question | 6666 | 0.624 | 0.624 | 0.670 | 0.641 | n/a | n/a | 0.531 | 0.407 | 0.346 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | platt_id | claim_plain | 6666 | 0.690 | 0.690 | 0.726 | 0.683 | 0.223 | 0.111 | 0.501 | 0.311 | 0.308 | 1.766 | 0.022 |
| fixed_l28_ridge_alpha_1 | platt_id | fact_check | 6666 | 0.520 | 0.520 | 0.523 | 0.545 | 0.274 | 0.125 | 0.518 | 0.499 | 0.462 | 0.137 | -0.013 |
| fixed_l28_ridge_alpha_1 | platt_id | verification_question | 6666 | 0.625 | 0.625 | 0.670 | 0.641 | 0.233 | 0.074 | 0.523 | 0.398 | 0.352 | 0.726 | 0.030 |
| fixed_l28_ridge_alpha_1 | platt_mixed | claim_plain | 6666 | 0.652 | 0.652 | 0.726 | 0.683 | 0.240 | 0.125 | 0.353 | 0.201 | 0.496 | 11.073 | 0.304 |
| fixed_l28_ridge_alpha_1 | platt_mixed | fact_check | 6666 | 0.526 | 0.526 | 0.523 | 0.545 | 0.249 | 0.042 | 0.443 | 0.416 | 0.531 | -0.471 | -0.006 |
| fixed_l28_ridge_alpha_1 | platt_mixed | verification_question | 6666 | 0.615 | 0.615 | 0.670 | 0.641 | 0.240 | 0.082 | 0.450 | 0.335 | 0.435 | 5.770 | 0.171 |
| id_selected | balanced_threshold_id | claim_plain | 6666 | 0.829 | 0.829 | 0.912 | 0.903 | n/a | n/a | 0.528 | 0.198 | 0.143 | n/a | n/a |
| id_selected | balanced_threshold_id | fact_check | 6666 | 0.792 | 0.792 | 0.866 | 0.848 | n/a | n/a | 0.552 | 0.260 | 0.156 | n/a | n/a |
| id_selected | balanced_threshold_id | verification_question | 6666 | 0.709 | 0.709 | 0.855 | 0.832 | n/a | n/a | 0.734 | 0.525 | 0.057 | n/a | n/a |
| id_selected | balanced_threshold_mixed | claim_plain | 6666 | 0.829 | 0.829 | 0.912 | 0.903 | n/a | n/a | 0.505 | 0.176 | 0.166 | n/a | n/a |
| id_selected | balanced_threshold_mixed | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | n/a | n/a | 0.526 | 0.233 | 0.180 | n/a | n/a |
| id_selected | balanced_threshold_mixed | verification_question | 6666 | 0.725 | 0.725 | 0.855 | 0.832 | n/a | n/a | 0.708 | 0.483 | 0.067 | n/a | n/a |
| id_selected | intercept_only_id | claim_plain | 6666 | 0.831 | 0.831 | 0.912 | 0.903 | 0.153 | 0.171 | 0.511 | 0.179 | 0.158 | 2.956 | -0.023 |
| id_selected | intercept_only_id | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.169 | 0.136 | 0.535 | 0.242 | 0.172 | 2.369 | -0.101 |
| id_selected | intercept_only_id | verification_question | 6666 | 0.722 | 0.722 | 0.855 | 0.832 | 0.188 | 0.147 | 0.715 | 0.493 | 0.064 | 2.124 | -1.256 |
| id_selected | intercept_only_mixed | claim_plain | 6666 | 0.830 | 0.830 | 0.912 | 0.903 | 0.153 | 0.170 | 0.497 | 0.167 | 0.173 | 2.956 | 0.083 |
| id_selected | intercept_only_mixed | fact_check | 6666 | 0.794 | 0.794 | 0.866 | 0.848 | 0.169 | 0.138 | 0.520 | 0.227 | 0.186 | 2.369 | -0.008 |
| id_selected | intercept_only_mixed | verification_question | 6666 | 0.730 | 0.730 | 0.855 | 0.832 | 0.186 | 0.143 | 0.700 | 0.470 | 0.071 | 2.124 | -1.184 |
| id_selected | isotonic_id | claim_plain | 6666 | 0.828 | 0.828 | 0.912 | 0.903 | 0.120 | 0.026 | 0.531 | 0.203 | 0.140 | 0.963 | 0.005 |
| id_selected | isotonic_id | fact_check | 6666 | 0.790 | 0.790 | 0.866 | 0.848 | 0.151 | 0.056 | 0.557 | 0.267 | 0.152 | 0.736 | -0.059 |
| id_selected | isotonic_id | verification_question | 6666 | 0.707 | 0.707 | 0.855 | 0.832 | 0.203 | 0.203 | 0.738 | 0.531 | 0.054 | 0.283 | -0.694 |
| id_selected | isotonic_mixed | claim_plain | 6666 | 0.829 | 0.829 | 0.912 | 0.903 | 0.120 | 0.034 | 0.506 | 0.176 | 0.165 | 1.098 | 0.118 |
| id_selected | isotonic_mixed | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.149 | 0.040 | 0.526 | 0.233 | 0.180 | 0.893 | 0.025 |
| id_selected | isotonic_mixed | verification_question | 6666 | 0.725 | 0.725 | 0.855 | 0.832 | 0.193 | 0.180 | 0.709 | 0.483 | 0.066 | 0.747 | -1.008 |
| id_selected | native_zero | claim_plain | 6666 | 0.832 | 0.832 | 0.912 | 0.903 | n/a | n/a | 0.511 | 0.179 | 0.157 | n/a | n/a |
| id_selected | native_zero | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | n/a | n/a | 0.536 | 0.243 | 0.171 | n/a | n/a |
| id_selected | native_zero | verification_question | 6666 | 0.721 | 0.721 | 0.855 | 0.832 | n/a | n/a | 0.717 | 0.496 | 0.063 | n/a | n/a |
| id_selected | platt_id | claim_plain | 6666 | 0.831 | 0.831 | 0.912 | 0.903 | 0.119 | 0.027 | 0.509 | 0.178 | 0.159 | 1.018 | -0.001 |
| id_selected | platt_id | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.150 | 0.054 | 0.532 | 0.239 | 0.174 | 0.815 | -0.084 |
| id_selected | platt_id | verification_question | 6666 | 0.724 | 0.724 | 0.855 | 0.832 | 0.202 | 0.198 | 0.711 | 0.487 | 0.066 | 0.731 | -1.240 |
| id_selected | platt_mixed | claim_plain | 6666 | 0.830 | 0.830 | 0.912 | 0.903 | 0.120 | 0.037 | 0.494 | 0.164 | 0.175 | 1.141 | 0.118 |
| id_selected | platt_mixed | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.148 | 0.039 | 0.516 | 0.223 | 0.191 | 0.911 | 0.020 |
| id_selected | platt_mixed | verification_question | 6666 | 0.732 | 0.732 | 0.855 | 0.832 | 0.193 | 0.181 | 0.694 | 0.462 | 0.074 | 0.821 | -1.158 |
| mixed_selected | balanced_threshold_id | claim_plain | 6666 | 0.829 | 0.829 | 0.912 | 0.903 | n/a | n/a | 0.528 | 0.198 | 0.143 | n/a | n/a |
| mixed_selected | balanced_threshold_id | fact_check | 6666 | 0.792 | 0.792 | 0.866 | 0.848 | n/a | n/a | 0.552 | 0.260 | 0.156 | n/a | n/a |
| mixed_selected | balanced_threshold_id | verification_question | 6666 | 0.709 | 0.709 | 0.855 | 0.832 | n/a | n/a | 0.734 | 0.525 | 0.057 | n/a | n/a |
| mixed_selected | balanced_threshold_mixed | claim_plain | 6666 | 0.829 | 0.829 | 0.912 | 0.903 | n/a | n/a | 0.505 | 0.176 | 0.166 | n/a | n/a |
| mixed_selected | balanced_threshold_mixed | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | n/a | n/a | 0.526 | 0.233 | 0.180 | n/a | n/a |
| mixed_selected | balanced_threshold_mixed | verification_question | 6666 | 0.725 | 0.725 | 0.855 | 0.832 | n/a | n/a | 0.708 | 0.483 | 0.067 | n/a | n/a |
| mixed_selected | intercept_only_id | claim_plain | 6666 | 0.831 | 0.831 | 0.912 | 0.903 | 0.153 | 0.171 | 0.511 | 0.179 | 0.158 | 2.956 | -0.023 |
| mixed_selected | intercept_only_id | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.169 | 0.136 | 0.535 | 0.242 | 0.172 | 2.369 | -0.101 |
| mixed_selected | intercept_only_id | verification_question | 6666 | 0.722 | 0.722 | 0.855 | 0.832 | 0.188 | 0.147 | 0.715 | 0.493 | 0.064 | 2.124 | -1.256 |
| mixed_selected | intercept_only_mixed | claim_plain | 6666 | 0.830 | 0.830 | 0.912 | 0.903 | 0.153 | 0.170 | 0.497 | 0.167 | 0.173 | 2.956 | 0.083 |
| mixed_selected | intercept_only_mixed | fact_check | 6666 | 0.794 | 0.794 | 0.866 | 0.848 | 0.169 | 0.138 | 0.520 | 0.227 | 0.186 | 2.369 | -0.008 |
| mixed_selected | intercept_only_mixed | verification_question | 6666 | 0.730 | 0.730 | 0.855 | 0.832 | 0.186 | 0.143 | 0.700 | 0.470 | 0.071 | 2.124 | -1.184 |
| mixed_selected | isotonic_id | claim_plain | 6666 | 0.828 | 0.828 | 0.912 | 0.903 | 0.120 | 0.026 | 0.531 | 0.203 | 0.140 | 0.963 | 0.005 |
| mixed_selected | isotonic_id | fact_check | 6666 | 0.790 | 0.790 | 0.866 | 0.848 | 0.151 | 0.056 | 0.557 | 0.267 | 0.152 | 0.736 | -0.059 |
| mixed_selected | isotonic_id | verification_question | 6666 | 0.707 | 0.707 | 0.855 | 0.832 | 0.203 | 0.203 | 0.738 | 0.531 | 0.054 | 0.283 | -0.694 |
| mixed_selected | isotonic_mixed | claim_plain | 6666 | 0.829 | 0.829 | 0.912 | 0.903 | 0.120 | 0.034 | 0.506 | 0.176 | 0.165 | 1.098 | 0.118 |
| mixed_selected | isotonic_mixed | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.149 | 0.040 | 0.526 | 0.233 | 0.180 | 0.893 | 0.025 |
| mixed_selected | isotonic_mixed | verification_question | 6666 | 0.725 | 0.725 | 0.855 | 0.832 | 0.193 | 0.180 | 0.709 | 0.483 | 0.066 | 0.747 | -1.008 |
| mixed_selected | native_zero | claim_plain | 6666 | 0.832 | 0.832 | 0.912 | 0.903 | n/a | n/a | 0.511 | 0.179 | 0.157 | n/a | n/a |
| mixed_selected | native_zero | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | n/a | n/a | 0.536 | 0.243 | 0.171 | n/a | n/a |
| mixed_selected | native_zero | verification_question | 6666 | 0.721 | 0.721 | 0.855 | 0.832 | n/a | n/a | 0.717 | 0.496 | 0.063 | n/a | n/a |
| mixed_selected | platt_id | claim_plain | 6666 | 0.831 | 0.831 | 0.912 | 0.903 | 0.119 | 0.027 | 0.509 | 0.178 | 0.159 | 1.018 | -0.001 |
| mixed_selected | platt_id | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.150 | 0.054 | 0.532 | 0.239 | 0.174 | 0.815 | -0.084 |
| mixed_selected | platt_id | verification_question | 6666 | 0.724 | 0.724 | 0.855 | 0.832 | 0.202 | 0.198 | 0.711 | 0.487 | 0.066 | 0.731 | -1.240 |
| mixed_selected | platt_mixed | claim_plain | 6666 | 0.830 | 0.830 | 0.912 | 0.903 | 0.120 | 0.037 | 0.494 | 0.164 | 0.175 | 1.141 | 0.118 |
| mixed_selected | platt_mixed | fact_check | 6666 | 0.793 | 0.793 | 0.866 | 0.848 | 0.148 | 0.039 | 0.516 | 0.223 | 0.191 | 0.911 | 0.020 |
| mixed_selected | platt_mixed | verification_question | 6666 | 0.732 | 0.732 | 0.855 | 0.832 | 0.193 | 0.181 | 0.694 | 0.462 | 0.074 | 0.821 | -1.158 |

## Probability Definitions

- `native_zero` and balanced-threshold methods are threshold-only; they do not
  define calibrated probabilities, so Brier, ECE, and calibration diagnostics
  are n/a.
- Intercept-only: `p = sigmoid(raw_score + b)`; slope is fixed at 1 and `b` is
  the development OOF Bernoulli MLE, so mean fitted probability equals prevalence.
- Platt: `p = sigmoid(a * raw_score + b)` fitted on development OOF data.
- Isotonic: monotone development OOF fit with out-of-range clipping.
- ID methods use claim_plain OOF rows. Mixed methods use paired claim_plain and
  fact_check OOF rows with equal template weight.

All raw-score thresholds are fold-specific and are not pooled across fitted probes.
