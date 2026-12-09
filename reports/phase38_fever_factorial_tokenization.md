# Phase 38 FEVER Factorial Tokenization Audit

Tokenization is computed on every rendered prompt with the checkpoint's bundled
tokenizer and chat template. No rows are sampled.

| model | template | n | token median | min-max | unique rendered last token | >512 |
| --- | --- | ---: | ---: | --- | --- | ---: |
| qwen25_7b | `independent_concise` | 6666 | 44.0 | 37-75 | 198:`Ċ` | 0 |
| qwen25_7b | `independent_formal` | 6666 | 65.0 | 58-96 | 198:`Ċ` | 0 |
| qwen25_7b | `original_claim_plain` | 6666 | 49.0 | 42-80 | 198:`Ċ` | 0 |
| qwen25_7b | `original_fact_check` | 6666 | 61.0 | 54-92 | 198:`Ċ` | 0 |
| qwen25_7b | `original_verification_question` | 6666 | 52.0 | 45-83 | 198:`Ċ` | 0 |
| qwen25_7b | `pv_direct` | 6666 | 50.0 | 43-81 | 198:`Ċ` | 0 |
| qwen25_7b | `pv_fact_check` | 6666 | 52.0 | 45-83 | 198:`Ċ` | 0 |
| qwen25_7b | `pv_formal` | 6666 | 55.0 | 48-86 | 198:`Ċ` | 0 |
| qwen25_7b | `pv_verification` | 6666 | 55.0 | 48-86 | 198:`Ċ` | 0 |
| qwen25_7b | `sv_answer` | 6666 | 50.0 | 43-81 | 198:`Ċ` | 0 |
| qwen25_7b | `sv_binary` | 6666 | 53.0 | 46-84 | 198:`Ċ` | 0 |
| qwen25_7b | `sv_question` | 6666 | 51.0 | 44-82 | 198:`Ċ` | 0 |
| qwen25_7b | `sv_verdict` | 6666 | 55.0 | 48-86 | 198:`Ċ` | 0 |

- `qwen25_7b` chat-template SHA-256: `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`.
- All templates share one rendered last-token identity: `true`.

| llama31_8b | `independent_concise` | 6666 | 51.0 | 44-82 | 271:`ĊĊ` | 0 |
| llama31_8b | `independent_formal` | 6666 | 72.0 | 65-103 | 271:`ĊĊ` | 0 |
| llama31_8b | `original_claim_plain` | 6666 | 56.0 | 49-87 | 271:`ĊĊ` | 0 |
| llama31_8b | `original_fact_check` | 6666 | 68.0 | 61-99 | 271:`ĊĊ` | 0 |
| llama31_8b | `original_verification_question` | 6666 | 59.0 | 52-90 | 271:`ĊĊ` | 0 |
| llama31_8b | `pv_direct` | 6666 | 57.0 | 50-88 | 271:`ĊĊ` | 0 |
| llama31_8b | `pv_fact_check` | 6666 | 59.0 | 52-90 | 271:`ĊĊ` | 0 |
| llama31_8b | `pv_formal` | 6666 | 62.0 | 55-93 | 271:`ĊĊ` | 0 |
| llama31_8b | `pv_verification` | 6666 | 62.0 | 55-93 | 271:`ĊĊ` | 0 |
| llama31_8b | `sv_answer` | 6666 | 57.0 | 50-88 | 271:`ĊĊ` | 0 |
| llama31_8b | `sv_binary` | 6666 | 60.0 | 53-91 | 271:`ĊĊ` | 0 |
| llama31_8b | `sv_question` | 6666 | 58.0 | 51-89 | 271:`ĊĊ` | 0 |
| llama31_8b | `sv_verdict` | 6666 | 62.0 | 55-93 | 271:`ĊĊ` | 0 |

- `llama31_8b` chat-template SHA-256: `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65`.
- All templates share one rendered last-token identity: `true`.

