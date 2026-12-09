# Phase 38 Model Provenance

The local snapshots do not retain a recoverable Hugging Face commit revision.
The artifact therefore records the declared repository plus exact hashes of every
metadata file and safetensors shard; this identifies the evaluated bytes directly.

| model | repository | architecture | dtype | shards | total GiB | chat hash |
| --- | --- | --- | --- | ---: | ---: | --- |
| qwen25_7b | `Qwen/Qwen2.5-7B-Instruct` | Qwen2ForCausalLM | bfloat16 | 4 | 14.19 | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |
| llama31_8b | `meta-llama/Meta-Llama-3.1-8B-Instruct` | LlamaForCausalLM | bfloat16 | 4 | 14.96 | `e10ca381b1ccc5cf9db52e371f3b6651576caee0a630b452e2816b2d404d4b65` |

## Weight Shards

### qwen25_7b

- `model-00001-of-00004.safetensors`: 3945441440 bytes, SHA-256 `a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7`
- `model-00002-of-00004.safetensors`: 3864726352 bytes, SHA-256 `f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185`
- `model-00003-of-00004.safetensors`: 3864726424 bytes, SHA-256 `8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5`
- `model-00004-of-00004.safetensors`: 3556377672 bytes, SHA-256 `1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd`

### llama31_8b

- `model-00001-of-00004.safetensors`: 4976698672 bytes, SHA-256 `2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668`
- `model-00002-of-00004.safetensors`: 4999802720 bytes, SHA-256 `09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15`
- `model-00003-of-00004.safetensors`: 4915916176 bytes, SHA-256 `fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa`
- `model-00004-of-00004.safetensors`: 1168138808 bytes, SHA-256 `92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b`
