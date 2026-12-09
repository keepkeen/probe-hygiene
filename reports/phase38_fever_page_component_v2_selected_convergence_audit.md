# Phase 38 Selected-Configuration Convergence Audit

- Canonical predictions reproduced: `False`.
- Canonical mismatches: `9/95988` across `9` template-fold slices.
- Robust refits warning-free: `True`.
- Robust-solver sensitivity stable: `True`.

Stability requires at least 0.99 prediction agreement and no more than 0.01
absolute accuracy change per template. This audits selected configurations;
candidate-grid warnings remain part of the reproducibility record.

| model | run | protocol | fold | layer/config | original warnings | canonical mismatches | robust warnings | stable |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| qwen25_7b | nested | id_selected | 0 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | nested | mixed_selected | 0 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | nested | id_selected | 1 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| qwen25_7b | nested | mixed_selected | 1 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| qwen25_7b | nested | id_selected | 2 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | nested | mixed_selected | 2 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | nested | id_selected | 3 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | nested | mixed_selected | 3 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | nested | id_selected | 4 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| qwen25_7b | nested | mixed_selected | 4 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| qwen25_7b | current_split | id_selected | 4 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| qwen25_7b | current_split | mixed_selected | 4 | L28 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | nested | id_selected | 0 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| llama31_8b | nested | mixed_selected | 0 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| llama31_8b | nested | id_selected | 1 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| llama31_8b | nested | mixed_selected | 1 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 1 | 0 | True |
| llama31_8b | nested | id_selected | 2 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | nested | mixed_selected | 2 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | nested | id_selected | 3 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | nested | mixed_selected | 3 | L32 `{"C": 0.01, "classifier": "logistic"}` | 0 | 1 | 0 | True |
| llama31_8b | nested | id_selected | 4 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | nested | mixed_selected | 4 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | current_split | id_selected | 4 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
| llama31_8b | current_split | mixed_selected | 4 | L14 `{"alpha": 1000.0, "classifier": "ridge"}` | 0 | 0 | 0 | True |
