# NLLB Model Support & Benchmark Binary

Date: 2026-04-05

## Context

The server currently supports only OPUS-MT (Helsinki-NLP/opus-mt-en-ru) for CVE advisory translation. Benchmarking against NLLB-600M and NLLB-1.3B showed NLLB-600M delivers significantly better translation quality at acceptable resource cost (604 MB disk, 633 MB RAM, ~8s full-text warm). OPUS-MT is fastest but produces artifacts, repetition, and garbled proper nouns.

## Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Model type detection | Explicit `--model-type` flag | No magic, clear dispatch |
| Language codes | Hardcoded en→ru | KOMRAD only needs en→ru; YAGNI |
| NLLB tokenizer format | Re-convert with `tokenizer.json` | ct2rs AutoTokenizer picks up HF tokenizer; handles source-side lang tokens automatically |
| Benchmark location | `src/bin/benchmark.rs` in same crate | Shares production `TranslationPipeline` code |
| MADLAD support | None | HuggingFace checkpoint is broken |
| Code quality | Production-first | Benchmark exercises production code paths; no shortcuts |

## Design

### ModelType Enum

```rust
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelType {
    Opus,  // Helsinki-NLP/opus-mt-*, dual SentencePiece
    Nllb,  // facebook/nllb-*, HF tokenizer + target prefix
}
```

### Config Change

New field in `Args`:

```rust
#[arg(long, env = "CT2_MODEL_TYPE", default_value = "opus")]
pub model_type: String,  // "opus" or "nllb"
```

### Pipeline Dispatch

`TranslationPipeline::translate()` branches on model type:

- **Opus**: `translator.translate_batch(&[text], &options, None)`
- **Nllb**: `translator.translate_batch_with_target_prefix(&[text], &vec![vec!["rus_Cyrl"]], &options, None)`

`max_decoding_length` set to 512 in `TranslationOptions` for both model types.

### Cargo.toml

ct2rs features: `["sentencepiece", "tokenizers"]` (adds HuggingFace tokenizer support for NLLB).

### Benchmark Binary

`src/bin/benchmark.rs` — thin harness around production `TranslationPipeline`:

```
cargo run --release --bin benchmark -- \
  --input phrase.txt \
  --models opus:/path/to/opus,nllb-600m:/path/to/nllb \
  --beam-size 4 \
  --warm-runs 5 \
  --threads 4
```

Measures per model:
- Disk size, RSS delta, load time
- Full-text cold + warm (mean/stdev)
- Per-sentence warm latency
- Prints translations for quality comparison

### Model Preparation (one-time)

```bash
ct2-transformers-converter \
  --model facebook/nllb-200-distilled-600M \
  --output_dir nllb-600M-ct2 \
  --quantization int8 \
  --copy_files tokenizer.json
```

## File Changes

| File | Change |
|------|--------|
| `Cargo.toml` | Add `"tokenizers"` to ct2rs features |
| `src/config.rs` | Add `model_type` field to `Args` |
| `src/translator.rs` | Add `ModelType` enum, dispatch in `translate()`, set `max_decoding_length` |
| `src/bin/benchmark.rs` | New benchmark binary |
| `tests/integration_test.rs` | Update `Args` construction with `model_type` |
| `tests/config_test.rs` | Update `Args` tests with `model_type` |
