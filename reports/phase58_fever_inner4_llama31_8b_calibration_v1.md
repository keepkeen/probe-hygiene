# Phase 58 FEVER Inner-Four-Fold Selected-Ranker Cross-Fitted Calibration Audit

Each outer fold freezes its Phase 57 selected ranker, builds calibration data with
four-fold OOF scoring inside the four development folds, and accesses the outer test
fold only after every operating point is frozen. AUROC and AUPRC always use the raw
ranker score; operating-point methods therefore do not alter reported ranking.

## Provenance

- Model: `llama31_8b`
- Audit context: Phase 58 audit of Phase 57 selected rankers
- Selected-ranker result: `artifacts/results/phase57_fever_page_inner4cv_selection_v1.json`
- Nested result SHA-256: `4d792c360eeddd29e9a4fcb3ee35bfcb1896eb4ae7d4487146d2c8f1ecd7a6cf`
- Manifest SHA-256: `c9fbe38736ab575f29e446eaa8dd968fa804d0fffb4d3e9a7e7fe50877c1073f`
- Activation SHA-256: `0dba20a5713dd433c3daceb5c5432992b3a245cb5406326a4c8637c4aef4809d`
- Selected-config mapping SHA-256: `af870fc2e58d71cf621d42c42a2672a10b633a516518e774f455697f3584cd51`
- Audit fingerprint: `9fbfac938c78f93c084826325395a625507dae5c66db3459f337d8d3a343a2e2`

## Aggregate Outer-Fold Metrics

| ranker | operating point | template | n | acc | BAcc | AUROC | AUPRC | Brier | ECE | pred+ | FPR | FNR | cal slope | cal intercept |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_l28_ridge_alpha_1 | balanced_threshold_id | claim_plain | 6666 | 0.690 | 0.690 | 0.725 | 0.694 | n/a | n/a | 0.475 | 0.285 | 0.335 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_id | fact_check | 6666 | 0.565 | 0.565 | 0.635 | 0.634 | n/a | n/a | 0.468 | 0.403 | 0.467 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_id | verification_question | 6666 | 0.604 | 0.604 | 0.665 | 0.647 | n/a | n/a | 0.651 | 0.548 | 0.245 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_mixed | claim_plain | 6666 | 0.685 | 0.685 | 0.725 | 0.694 | n/a | n/a | 0.502 | 0.317 | 0.313 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_mixed | fact_check | 6666 | 0.566 | 0.566 | 0.635 | 0.634 | n/a | n/a | 0.475 | 0.410 | 0.459 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | balanced_threshold_mixed | verification_question | 6666 | 0.601 | 0.601 | 0.665 | 0.647 | n/a | n/a | 0.658 | 0.556 | 0.241 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | intercept_only_id | claim_plain | 6666 | 0.688 | 0.688 | 0.725 | 0.694 | 0.222 | 0.088 | 0.505 | 0.317 | 0.306 | 0.423 | -0.025 |
| fixed_l28_ridge_alpha_1 | intercept_only_id | fact_check | 6666 | 0.564 | 0.564 | 0.635 | 0.634 | 0.357 | 0.333 | 0.478 | 0.414 | 0.458 | 0.140 | 0.395 |
| fixed_l28_ridge_alpha_1 | intercept_only_id | verification_question | 6666 | 0.601 | 0.601 | 0.665 | 0.647 | 0.335 | 0.309 | 0.660 | 0.559 | 0.239 | 0.117 | -0.395 |
| fixed_l28_ridge_alpha_1 | intercept_only_mixed | claim_plain | 6666 | 0.655 | 0.655 | 0.725 | 0.694 | 0.238 | 0.152 | 0.491 | 0.335 | 0.354 | 0.423 | -0.009 |
| fixed_l28_ridge_alpha_1 | intercept_only_mixed | fact_check | 6666 | 0.562 | 0.562 | 0.635 | 0.634 | 0.354 | 0.332 | 0.468 | 0.407 | 0.470 | 0.140 | 0.287 |
| fixed_l28_ridge_alpha_1 | intercept_only_mixed | verification_question | 6666 | 0.591 | 0.591 | 0.665 | 0.647 | 0.344 | 0.320 | 0.641 | 0.550 | 0.268 | 0.118 | -0.436 |
| fixed_l28_ridge_alpha_1 | isotonic_id | claim_plain | 6666 | 0.689 | 0.689 | 0.725 | 0.694 | 0.211 | 0.036 | 0.477 | 0.287 | 0.334 | 1.127 | -0.016 |
| fixed_l28_ridge_alpha_1 | isotonic_id | fact_check | 6666 | 0.565 | 0.565 | 0.635 | 0.634 | 0.261 | 0.185 | 0.468 | 0.403 | 0.467 | 0.302 | 0.184 |
| fixed_l28_ridge_alpha_1 | isotonic_id | verification_question | 6666 | 0.603 | 0.603 | 0.665 | 0.647 | 0.250 | 0.139 | 0.651 | 0.548 | 0.245 | 0.407 | -0.210 |
| fixed_l28_ridge_alpha_1 | isotonic_mixed | claim_plain | 6666 | 0.685 | 0.685 | 0.725 | 0.694 | 0.218 | 0.080 | 0.502 | 0.317 | 0.313 | 1.784 | -0.037 |
| fixed_l28_ridge_alpha_1 | isotonic_mixed | fact_check | 6666 | 0.566 | 0.566 | 0.635 | 0.634 | 0.241 | 0.154 | 0.475 | 0.410 | 0.459 | 0.653 | 0.339 |
| fixed_l28_ridge_alpha_1 | isotonic_mixed | verification_question | 6666 | 0.601 | 0.601 | 0.665 | 0.647 | 0.243 | 0.122 | 0.658 | 0.556 | 0.241 | 0.814 | -0.412 |
| fixed_l28_ridge_alpha_1 | native_zero | claim_plain | 6666 | 0.691 | 0.691 | 0.725 | 0.694 | n/a | n/a | 0.491 | 0.301 | 0.318 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | native_zero | fact_check | 6666 | 0.564 | 0.564 | 0.635 | 0.634 | n/a | n/a | 0.472 | 0.408 | 0.464 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | native_zero | verification_question | 6666 | 0.602 | 0.602 | 0.665 | 0.647 | n/a | n/a | 0.655 | 0.553 | 0.243 | n/a | n/a |
| fixed_l28_ridge_alpha_1 | platt_id | claim_plain | 6666 | 0.688 | 0.688 | 0.725 | 0.694 | 0.220 | 0.097 | 0.505 | 0.317 | 0.307 | 1.477 | -0.023 |
| fixed_l28_ridge_alpha_1 | platt_id | fact_check | 6666 | 0.564 | 0.564 | 0.635 | 0.634 | 0.267 | 0.197 | 0.478 | 0.414 | 0.458 | 0.487 | 0.396 |
| fixed_l28_ridge_alpha_1 | platt_id | verification_question | 6666 | 0.601 | 0.601 | 0.665 | 0.647 | 0.261 | 0.172 | 0.660 | 0.559 | 0.239 | 0.408 | -0.391 |
| fixed_l28_ridge_alpha_1 | platt_mixed | claim_plain | 6666 | 0.640 | 0.640 | 0.725 | 0.694 | 0.236 | 0.117 | 0.496 | 0.356 | 0.364 | 5.069 | -0.031 |
| fixed_l28_ridge_alpha_1 | platt_mixed | fact_check | 6666 | 0.565 | 0.565 | 0.635 | 0.634 | 0.233 | 0.136 | 0.469 | 0.404 | 0.467 | -0.007 | 0.225 |
| fixed_l28_ridge_alpha_1 | platt_mixed | verification_question | 6666 | 0.585 | 0.585 | 0.665 | 0.647 | 0.238 | 0.100 | 0.634 | 0.549 | 0.280 | 0.905 | -0.456 |
| id_selected | balanced_threshold_id | claim_plain | 6666 | 0.864 | 0.864 | 0.934 | 0.927 | n/a | n/a | 0.532 | 0.168 | 0.104 | n/a | n/a |
| id_selected | balanced_threshold_id | fact_check | 6666 | 0.817 | 0.817 | 0.921 | 0.908 | n/a | n/a | 0.636 | 0.319 | 0.047 | n/a | n/a |
| id_selected | balanced_threshold_id | verification_question | 6666 | 0.755 | 0.755 | 0.919 | 0.911 | n/a | n/a | 0.721 | 0.466 | 0.023 | n/a | n/a |
| id_selected | balanced_threshold_mixed | claim_plain | 6666 | 0.855 | 0.855 | 0.934 | 0.927 | n/a | n/a | 0.470 | 0.115 | 0.176 | n/a | n/a |
| id_selected | balanced_threshold_mixed | fact_check | 6666 | 0.835 | 0.835 | 0.921 | 0.908 | n/a | n/a | 0.590 | 0.255 | 0.075 | n/a | n/a |
| id_selected | balanced_threshold_mixed | verification_question | 6666 | 0.796 | 0.796 | 0.919 | 0.911 | n/a | n/a | 0.655 | 0.359 | 0.050 | n/a | n/a |
| id_selected | intercept_only_id | claim_plain | 6666 | 0.862 | 0.862 | 0.934 | 0.927 | 0.143 | 0.198 | 0.512 | 0.149 | 0.126 | 3.454 | -0.057 |
| id_selected | intercept_only_id | fact_check | 6666 | 0.823 | 0.823 | 0.921 | 0.908 | 0.151 | 0.173 | 0.623 | 0.300 | 0.053 | 2.965 | -1.073 |
| id_selected | intercept_only_id | verification_question | 6666 | 0.768 | 0.768 | 0.919 | 0.911 | 0.172 | 0.202 | 0.701 | 0.433 | 0.031 | 3.528 | -1.759 |
| id_selected | intercept_only_mixed | claim_plain | 6666 | 0.853 | 0.853 | 0.934 | 0.927 | 0.145 | 0.201 | 0.462 | 0.110 | 0.185 | 3.454 | 0.456 |
| id_selected | intercept_only_mixed | fact_check | 6666 | 0.839 | 0.839 | 0.921 | 0.908 | 0.146 | 0.169 | 0.583 | 0.245 | 0.078 | 2.965 | -0.633 |
| id_selected | intercept_only_mixed | verification_question | 6666 | 0.800 | 0.800 | 0.919 | 0.911 | 0.164 | 0.200 | 0.649 | 0.349 | 0.051 | 3.528 | -1.240 |
| id_selected | isotonic_id | claim_plain | 6666 | 0.863 | 0.863 | 0.934 | 0.927 | 0.100 | 0.023 | 0.532 | 0.169 | 0.104 | 1.002 | 0.003 |
| id_selected | isotonic_id | fact_check | 6666 | 0.817 | 0.817 | 0.921 | 0.908 | 0.133 | 0.110 | 0.637 | 0.320 | 0.046 | 0.765 | -0.817 |
| id_selected | isotonic_id | verification_question | 6666 | 0.754 | 0.754 | 0.919 | 0.911 | 0.171 | 0.182 | 0.722 | 0.468 | 0.023 | 0.924 | -1.351 |
| id_selected | isotonic_mixed | claim_plain | 6666 | 0.855 | 0.855 | 0.934 | 0.927 | 0.105 | 0.057 | 0.470 | 0.115 | 0.176 | 1.113 | 0.507 |
| id_selected | isotonic_mixed | fact_check | 6666 | 0.835 | 0.835 | 0.921 | 0.908 | 0.118 | 0.061 | 0.590 | 0.255 | 0.075 | 1.037 | -0.549 |
| id_selected | isotonic_mixed | verification_question | 6666 | 0.796 | 0.796 | 0.919 | 0.911 | 0.143 | 0.123 | 0.655 | 0.359 | 0.050 | 1.301 | -1.253 |
| id_selected | native_zero | claim_plain | 6666 | 0.863 | 0.863 | 0.934 | 0.927 | n/a | n/a | 0.513 | 0.150 | 0.125 | n/a | n/a |
| id_selected | native_zero | fact_check | 6666 | 0.823 | 0.823 | 0.921 | 0.908 | n/a | n/a | 0.624 | 0.302 | 0.053 | n/a | n/a |
| id_selected | native_zero | verification_question | 6666 | 0.767 | 0.767 | 0.919 | 0.911 | n/a | n/a | 0.703 | 0.436 | 0.031 | n/a | n/a |
| id_selected | platt_id | claim_plain | 6666 | 0.862 | 0.862 | 0.934 | 0.927 | 0.100 | 0.026 | 0.506 | 0.145 | 0.132 | 1.037 | 0.003 |
| id_selected | platt_id | fact_check | 6666 | 0.826 | 0.826 | 0.921 | 0.908 | 0.131 | 0.111 | 0.618 | 0.292 | 0.056 | 0.890 | -1.021 |
| id_selected | platt_id | verification_question | 6666 | 0.772 | 0.772 | 0.919 | 0.911 | 0.168 | 0.181 | 0.695 | 0.422 | 0.033 | 1.059 | -1.698 |
| id_selected | platt_mixed | claim_plain | 6666 | 0.850 | 0.850 | 0.934 | 0.927 | 0.107 | 0.062 | 0.455 | 0.105 | 0.195 | 1.191 | 0.544 |
| id_selected | platt_mixed | fact_check | 6666 | 0.839 | 0.839 | 0.921 | 0.908 | 0.116 | 0.062 | 0.577 | 0.238 | 0.084 | 1.022 | -0.558 |
| id_selected | platt_mixed | verification_question | 6666 | 0.803 | 0.803 | 0.919 | 0.911 | 0.139 | 0.121 | 0.641 | 0.339 | 0.056 | 1.215 | -1.151 |
| mixed_selected | balanced_threshold_id | claim_plain | 6666 | 0.856 | 0.856 | 0.932 | 0.922 | n/a | n/a | 0.531 | 0.176 | 0.113 | n/a | n/a |
| mixed_selected | balanced_threshold_id | fact_check | 6666 | 0.811 | 0.811 | 0.913 | 0.898 | n/a | n/a | 0.622 | 0.311 | 0.067 | n/a | n/a |
| mixed_selected | balanced_threshold_id | verification_question | 6666 | 0.773 | 0.773 | 0.907 | 0.898 | n/a | n/a | 0.679 | 0.406 | 0.048 | n/a | n/a |
| mixed_selected | balanced_threshold_mixed | claim_plain | 6666 | 0.850 | 0.850 | 0.932 | 0.922 | n/a | n/a | 0.490 | 0.140 | 0.160 | n/a | n/a |
| mixed_selected | balanced_threshold_mixed | fact_check | 6666 | 0.823 | 0.823 | 0.913 | 0.898 | n/a | n/a | 0.589 | 0.266 | 0.088 | n/a | n/a |
| mixed_selected | balanced_threshold_mixed | verification_question | 6666 | 0.794 | 0.795 | 0.907 | 0.898 | n/a | n/a | 0.640 | 0.346 | 0.065 | n/a | n/a |
| mixed_selected | intercept_only_id | claim_plain | 6666 | 0.856 | 0.856 | 0.932 | 0.922 | 0.120 | 0.104 | 0.509 | 0.153 | 0.134 | 1.788 | 0.014 |
| mixed_selected | intercept_only_id | fact_check | 6666 | 0.818 | 0.818 | 0.913 | 0.898 | 0.146 | 0.136 | 0.607 | 0.289 | 0.075 | 1.564 | -0.802 |
| mixed_selected | intercept_only_id | verification_question | 6666 | 0.782 | 0.782 | 0.907 | 0.898 | 0.165 | 0.163 | 0.663 | 0.382 | 0.055 | 1.782 | -1.253 |
| mixed_selected | intercept_only_mixed | claim_plain | 6666 | 0.851 | 0.851 | 0.932 | 0.922 | 0.124 | 0.113 | 0.471 | 0.120 | 0.178 | 1.788 | 0.395 |
| mixed_selected | intercept_only_mixed | fact_check | 6666 | 0.830 | 0.831 | 0.913 | 0.898 | 0.137 | 0.117 | 0.572 | 0.242 | 0.098 | 1.564 | -0.455 |
| mixed_selected | intercept_only_mixed | verification_question | 6666 | 0.800 | 0.800 | 0.907 | 0.898 | 0.156 | 0.148 | 0.622 | 0.322 | 0.078 | 1.782 | -0.919 |
| mixed_selected | isotonic_id | claim_plain | 6666 | 0.855 | 0.855 | 0.932 | 0.922 | 0.103 | 0.024 | 0.532 | 0.176 | 0.113 | 1.002 | 0.006 |
| mixed_selected | isotonic_id | fact_check | 6666 | 0.812 | 0.812 | 0.913 | 0.898 | 0.135 | 0.099 | 0.623 | 0.311 | 0.066 | 0.883 | -0.703 |
| mixed_selected | isotonic_id | verification_question | 6666 | 0.773 | 0.773 | 0.907 | 0.898 | 0.160 | 0.147 | 0.679 | 0.407 | 0.048 | 0.844 | -1.056 |
| mixed_selected | isotonic_mixed | claim_plain | 6666 | 0.850 | 0.850 | 0.932 | 0.922 | 0.106 | 0.050 | 0.490 | 0.140 | 0.160 | 1.086 | 0.363 |
| mixed_selected | isotonic_mixed | fact_check | 6666 | 0.823 | 0.823 | 0.913 | 0.898 | 0.124 | 0.062 | 0.589 | 0.266 | 0.088 | 1.035 | -0.440 |
| mixed_selected | isotonic_mixed | verification_question | 6666 | 0.794 | 0.795 | 0.907 | 0.898 | 0.144 | 0.109 | 0.640 | 0.346 | 0.065 | 1.027 | -0.912 |
| mixed_selected | native_zero | claim_plain | 6666 | 0.855 | 0.855 | 0.932 | 0.922 | n/a | n/a | 0.508 | 0.153 | 0.137 | n/a | n/a |
| mixed_selected | native_zero | fact_check | 6666 | 0.819 | 0.819 | 0.913 | 0.898 | n/a | n/a | 0.605 | 0.287 | 0.076 | n/a | n/a |
| mixed_selected | native_zero | verification_question | 6666 | 0.782 | 0.782 | 0.907 | 0.898 | n/a | n/a | 0.661 | 0.379 | 0.057 | n/a | n/a |
| mixed_selected | platt_id | claim_plain | 6666 | 0.857 | 0.857 | 0.932 | 0.922 | 0.103 | 0.027 | 0.513 | 0.157 | 0.130 | 1.055 | 0.005 |
| mixed_selected | platt_id | fact_check | 6666 | 0.818 | 0.818 | 0.913 | 0.898 | 0.134 | 0.099 | 0.607 | 0.289 | 0.075 | 0.949 | -0.812 |
| mixed_selected | platt_id | verification_question | 6666 | 0.784 | 0.784 | 0.907 | 0.898 | 0.157 | 0.146 | 0.663 | 0.379 | 0.053 | 0.957 | -1.256 |
| mixed_selected | platt_mixed | claim_plain | 6666 | 0.850 | 0.850 | 0.932 | 0.922 | 0.107 | 0.052 | 0.473 | 0.123 | 0.176 | 1.159 | 0.386 |
| mixed_selected | platt_mixed | fact_check | 6666 | 0.829 | 0.829 | 0.913 | 0.898 | 0.123 | 0.066 | 0.574 | 0.246 | 0.097 | 1.043 | -0.466 |
| mixed_selected | platt_mixed | verification_question | 6666 | 0.800 | 0.800 | 0.907 | 0.898 | 0.142 | 0.107 | 0.626 | 0.326 | 0.075 | 1.055 | -0.919 |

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
