# FEVER Exact-Claim Duplicate Audit

- Binary examples: 6,666
- Unique exact claim strings: 6,512
- Duplicate exact-claim groups: 127
- Duplicate groups spanning folds: 0
- Contradictory-label groups/items: 2 / 5

## Canonical Page-Component Test-Only Sensitivity

- llama31_8b, all examples: -1.7402 pp
- llama31_8b, excluding contradictory-label items: -1.7415 pp
- qwen25_7b, all examples: +0.0000 pp
- qwen25_7b, excluding contradictory-label items: +0.0000 pp

## Contradictory Groups

- `Janet Leigh was a person.`: fever:146011=truthful, fever:37792=truthful, fever:129419=false
- `The Hundred Years' War includes the Civil War.`: fever:54077=false, fever:519=truthful
