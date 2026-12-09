# Phase 58 Repeated True-Inner-Four-Fold Selection

- Protocol: `phase58_fever_repeated_true_inner4_selection_v1`
- Status: `post-audit pre-frozen true-inner-four-fold assignment sensitivity`
- Frozen assignments: `40001, 40002, 40003, 40004, 40005`
- Outer-test metrics used for selection: `false`
- Interpretation: five assignments are descriptive, not an algorithm-level uncertainty interval.

## Mixed Minus ID Accuracy

| Model | Environment | Mean (pp) | Median | Min | Max | Negative / zero / positive |
|---|---|---:|---:|---:|---:|---:|
| llama31_8b | claim_plain | -0.47 | -0.27 | -1.35 | -0.14 | 5 / 0 / 0 |
| llama31_8b | fact_check | +0.50 | +0.63 | -0.18 | +0.80 | 1 / 0 / 4 |
| llama31_8b | verification_question | +0.46 | +0.57 | -1.46 | +1.71 | 1 / 0 / 4 |
| qwen25_7b | claim_plain | -0.20 | +0.00 | -1.02 | +0.00 | 1 / 4 / 0 |
| qwen25_7b | fact_check | -0.41 | +0.00 | -2.06 | +0.00 | 1 / 4 / 0 |
| qwen25_7b | verification_question | -0.67 | +0.00 | -3.35 | +0.00 | 1 / 4 / 0 |

## Selector x Assignment Matrix: Locked Test

| Model | Assignment | Single inner (pp) | Inner four-fold (pp) | Change (pp) |
|---|---:|---:|---:|---:|
| llama31_8b | canonical | -1.74 | +1.56 | +3.30 |
| llama31_8b | 40001 | -1.05 | -1.46 | -0.41 |
| llama31_8b | 40002 | +0.60 | +1.22 | +0.62 |
| llama31_8b | 40003 | -1.89 | +0.26 | +2.15 |
| llama31_8b | 40004 | +0.30 | +0.57 | +0.27 |
| llama31_8b | 40005 | +1.71 | +1.71 | +0.00 |
| qwen25_7b | canonical | +0.00 | +0.00 | +0.00 |
| qwen25_7b | 40001 | -5.93 | -3.35 | +2.58 |
| qwen25_7b | 40002 | -3.54 | +0.00 | +3.54 |
| qwen25_7b | 40003 | -0.62 | +0.00 | +0.62 |
| qwen25_7b | 40004 | -2.66 | +0.00 | +2.66 |
| qwen25_7b | 40005 | +0.60 | +0.00 | -0.60 |

The inner-four-fold test-only effect is positive for Llama in four of five assignments, but the plain-claim effect is negative in all five. Qwen uses the same ID and mixed configuration in four assignments and differs in one. The complete pipeline conclusion therefore remains environment- and assignment-conditional.
