# NLLB Model Conversion to GGUF

## Quick Start

```bash
# 1. Download HuggingFace model
huggingface-cli download facebook/nllb-200-distilled-1.3B --local-dir models/nllb-1.3B-hf

# 2. Convert and quantize
./scripts/convert_nllb_gguf.sh models/nllb-1.3B-hf models/
```

This produces three files:
- `nllb-1.3B-f16.gguf` (3.1 GB) — full precision
- `nllb-1.3B-q8_0.gguf` (1.7 GB) — 8-bit quantized, near-lossless
- `nllb-1.3B-q4_k_m.gguf` (1.1 GB) — 4-bit quantized, good quality

## Prerequisites

```bash
pip install gguf numpy sentencepiece torch transformers protobuf
git clone https://github.com/franchb/llama.cpp.git --branch nllb-for-llama-cpp-rs
```

The stock `convert_hf_to_gguf.py` from upstream llama.cpp does **not** work for NLLB.
You must use the version from `franchb/llama.cpp` (branch `nllb-for-llama-cpp-rs`).

## Why the Standard Converter Doesn't Work

Four issues were discovered and fixed:

### 1. AutoConfig strips model-specific keys

HuggingFace's `AutoConfig.from_pretrained()` restructures the M2M100 config and removes
keys like `num_hidden_layers`. The fix overrides `__init__` to load raw `config.json`.

### 2. Fairseq tokenizer ID offset

NLLB uses a fairseq-style tokenizer where sentencepiece IDs don't match model weight IDs:
- Sentencepiece: `0=<unk>, 1=<s>, 2=</s>, 3=an, ...`
- HuggingFace/model: `0=<s>, 1=<pad>, 2=</s>, 3=<unk>, 4=an, ...`

The fix loads vocabulary from `tokenizer.json` (which has the correct HF ordering)
instead of the raw sentencepiece model.

### 3. Missing positional embeddings

NLLB uses M2M100 sinusoidal positional embeddings that are not stored in the HuggingFace
weights — they're generated at runtime. The converter generates them during conversion
with the correct M2M100 offset of +2 positions.

### 4. EOS token override

The `SpecialVocab` class reads `tokenizer.json` and incorrectly overrides `eos_token_id`
from 2 (`</s>`) to 3 (`<unk>`). The fix re-applies the correct value from `config.json`
after `SpecialVocab` runs.

## Supported Models

| Model | Encoder Layers | Decoder Layers | d_model | Vocab |
|-------|---------------|---------------|---------|-------|
| nllb-200-distilled-600M | 12 | 12 | 1024 | 256,206 |
| nllb-200-distilled-1.3B | 24 | 24 | 1024 | 256,206 |

## Quality Comparison

All quantization levels produce identical translations on tested phrases:

| Input | F16 | Q8_0 | Q4_K_M |
|-------|-----|------|--------|
| "Hello, how are you?" | Привет, как ты? | Привет, как ты? | Привет, как ты? |
| "The weather is beautiful today." | Сегодня прекрасная погода. | Сегодня прекрасная погода. | Сегодня прекрасная погода. |

## Using with ctranslate2-server

```bash
# F16 (highest quality, most RAM)
ctranslate2-server --backend llamacpp --model-path models/nllb-1.3B-f16.gguf --model-type nllb

# Q8_0 (recommended: near-lossless, 55% size)
ctranslate2-server --backend llamacpp --model-path models/nllb-1.3B-q8_0.gguf --model-type nllb

# Q4_K_M (smallest, good quality)
ctranslate2-server --backend llamacpp --model-path models/nllb-1.3B-q4_k_m.gguf --model-type nllb
```
