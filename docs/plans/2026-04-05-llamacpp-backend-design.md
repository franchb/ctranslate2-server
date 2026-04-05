# Plan: llama.cpp Backend + Text Chunking for ctranslate2-server

## Context

ctranslate2-server translates en→ru using CTranslate2 (via ct2rs) with NLLB models. Performance is 1.3-1.8x slower than Python ctranslate2. CTranslate2 is unmaintained. llama.cpp has active NLLB support in drizzt/llama.cpp fork (beam search, verified 100% accuracy vs HuggingFace, auto-syncs with upstream every 6 hours). Adding llama.cpp as an alternative backend with GGUF quantization (F16/Q8/Q4) provides a maintained path forward. Simultaneously, adding semantic-aware text chunking enables translating texts longer than the 1024-token model limit.

## Fork Chain

```
drizzt/llama.cpp (NLLB + auto-sync)
    ↓ fork
franchb/llama.cpp (stability pin)
    ↓ submodule in
franchb/llama-cpp-rs (forked from utilityai/llama-cpp-rs)
    ↓ git dep in
franchb/ctranslate2-server Cargo.toml
```

**Steps:**
1. Fork `drizzt/llama.cpp` → `franchb/llama.cpp` (pin a known-good commit)
2. Fork `utilityai/llama-cpp-rs` → `franchb/llama-cpp-rs`, branch `feat/nllb-backend`
3. Update `.gitmodules` in llama-cpp-rs to point to `franchb/llama.cpp`
4. Add to `llama-cpp-sys-2/Cargo.toml` include list: `"/llama.cpp/src/beam-search/*.h"`, `"/llama.cpp/src/beam-search/*.cpp"`

## Phase 1: Backend Trait Extraction (no new deps)

Extract the translation backend from `TranslationPipeline` into a trait. Pure refactor, no behavior change.

### 1a. New file: `src/backend/mod.rs`

```rust
pub mod ct2;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;
#[cfg(feature = "llamacpp")]
mod beam_search;

pub struct TranslateOptions {
    pub beam_size: usize,
    pub max_decoding_length: usize,
    pub repetition_penalty: f32,
    pub target_lang: String,
}

pub trait TranslationBackend: Send + Sync {
    /// Blocking translation call. Called from spawn_blocking.
    fn translate(&self, text: &str, options: &TranslateOptions) -> anyhow::Result<String>;
    fn name(&self) -> &str;
    fn max_input_tokens(&self) -> usize;
}
```

### 1b. New file: `src/backend/ct2.rs`

Extract lines 117-160 from `src/translator.rs` into:

```rust
pub struct Ct2Backend {
    translator: Arc<Translator<AutoTokenizer>>,
    model_type: ModelType,  // Opus vs Nllb
}
impl TranslationBackend for Ct2Backend { ... }
```

- `max_input_tokens()` → 512 (CT2's max_decoding_length)
- Preserves existing `translate_batch` vs `translate_batch_with_target_prefix` dispatch

### 1c. Modify `src/translator.rs`

- Replace `translator: Option<Arc<Translator<AutoTokenizer>>>` with `backend: Option<Arc<dyn TranslationBackend>>`
- Remove `model_type` field (lives in backend now)
- `translate()` calls `backend.translate()` inside `spawn_blocking`
- Remove `NLLB_TARGET_LANG` constant

### 1d. Modify `src/config.rs`

Add to `Args`:
```rust
#[arg(long, env = "CT2_BACKEND", default_value = "ct2")]
pub backend: String,               // "ct2" or "llamacpp"

#[arg(long, env = "CT2_TARGET_LANG", default_value = "rus_Cyrl")]
pub target_lang: String,           // replaces hardcoded NLLB_TARGET_LANG

#[arg(long, env = "CT2_SOURCE_LANG", default_value = "eng_Latn")]
pub source_lang: String,

#[arg(long, env = "LLAMA_MODEL_PATH")]
pub gguf_model_path: Option<PathBuf>,  // GGUF file for llamacpp backend

#[arg(long, env = "CT2_MAX_CHUNK_TOKENS", default_value = "450")]
pub max_chunk_tokens: usize,
```

### 1e. Verify

All existing tests pass. Server works identically with `--backend ct2` (default).

**Files modified:** `src/translator.rs`, `src/config.rs`, `src/lib.rs`, `src/main.rs`
**Files created:** `src/backend/mod.rs`, `src/backend/ct2.rs`

## Phase 2: Text Chunking

### 2a. Add dependency

```toml
sentencex = "1"
```

### 2b. New file: `src/chunker.rs`

```rust
pub fn chunk_text(text: &str, lang: &str, max_tokens: usize) -> Vec<String>
pub fn join_translations(chunks: &[String]) -> String
```

- Split with `sentencex::segment(text, lang)` (100% F1, 30 languages)
- Greedy pack: accumulate sentences until token estimate exceeds `max_tokens`
- Token estimate: `text.len() / 4` (conservative; ~4 bytes per BPE token for Latin, ~3 for Cyrillic)
- For short texts (single chunk), this is a zero-cost passthrough
- `join_translations`: concatenate with space, normalize whitespace

### 2c. Integrate into pipeline

In `translator.rs` `translate()`, between DNT protect and backend call:

```rust
// Step 1: DNT protect
let (masked, stash) = ...;

// Step 2: Chunk (NEW)
let chunks = chunker::chunk_text(&masked, &self.source_lang, self.max_chunk_tokens);

// Step 3: Translate each chunk
let translated_chunks = spawn_blocking(move || {
    chunks.iter().map(|chunk| backend.translate(chunk, &options)).collect()
}).await??;

// Step 4: Join
let translated = chunker::join_translations(&translated_chunks);

// Step 5: DNT restore + glossary (unchanged)
```

### 2d. Update benchmark sentence splitting

Replace `split_sentences()` regex at `src/bin/benchmark.rs:177` with `sentencex::segment()`.

**Files modified:** `Cargo.toml`, `src/translator.rs`, `src/bin/benchmark.rs`, `src/lib.rs`
**Files created:** `src/chunker.rs`

## Phase 3: llama.cpp Backend

### 3a. Dependencies

```toml
[features]
default = ["dnnl", "ct2"]
ct2 = ["dep:ct2rs"]
llamacpp = ["dep:llama-cpp-2"]

[dependencies]
llama-cpp-2 = { git = "https://github.com/franchb/llama-cpp-rs.git", branch = "feat/nllb-backend", optional = true }
```

### 3b. New file: `src/backend/llamacpp.rs`

```rust
pub struct LlamaCppBackend {
    model: Arc<LlamaModel>,
    backend: Arc<LlamaBackend>,
    n_threads: usize,
}
```

**`translate()` implementation** (following drizzt's `examples/nllb/nllb.cpp` as reference):

1. Find language tokens by scanning vocab: `model.vocab_get_text(i)` matching src_lang/tgt_lang strings
2. Tokenize: `model.str_to_token(text, AddBos::Never)`
3. Build encoder input: `[src_lang_token, ...text_tokens, eos_token]`
4. Create `LlamaContext` with `n_ctx=1024, embeddings=true`
5. `ctx.encode(&mut batch)` — processes all source tokens
6. Decoder init: `[eos_token, tgt_lang_token]`, `ctx.decode(&mut batch)`
7. For `beam_size == 1`: greedy loop (argmax logits, stop at EOG)
8. For `beam_size > 1`: call `beam_search()`
9. Detokenize: `model.token_to_str()`

**`max_input_tokens()`** → 1022 (1024 - 2 for lang token + EOS)

**Key detail:** `LlamaContext` is created per-call (not shared). Model weights (`LlamaModel`) are `Send + Sync` and shared via `Arc`. This matches the existing `spawn_blocking` pattern.

### 3c. New file: `src/backend/beam_search.rs`

Pure Rust beam search (~150 lines), following drizzt's `src/beam-search/beam-search.h` spec:

```rust
pub struct BeamSearchParams {
    pub beam_size: usize,
    pub max_length: usize,
    pub length_penalty: f32,
}

pub fn beam_search(ctx, model, initial_tokens, params) -> Vec<LlamaToken>
```

Algorithm:
1. N hypotheses, each starting with initial decoder tokens
2. Each step: decode all beams (using seq_id 0..N), get logits
3. Top-K expansion per beam, global top-N selection
4. KV cache management via `llama_kv_cache_seq_cp`/`_rm` (raw FFI if not in Rust API)
5. Length-normalized scoring: `score / length^alpha`
6. Early stopping when all beams produce EOS

### 3d. Verify

`cargo build --features llamacpp` compiles. Integration test translates "Hello, how are you?" en→ru with GGUF model.

**Files modified:** `Cargo.toml`
**Files created:** `src/backend/llamacpp.rs`, `src/backend/beam_search.rs`

## Phase 4: Model Conversion & Quantization

### 4a. New file: `scripts/convert_nllb_gguf.sh`

Uses drizzt's fork `convert_hf_to_gguf.py` with the tokenizer fixes we validated today (fairseq offset → use tokenizer.json vocab, generate sinusoidal pos embeddings, fix EOS token override).

```bash
# Convert HuggingFace → GGUF F16
python convert_hf_to_gguf.py $HF_MODEL_DIR --outfile nllb-1.3b-f16.gguf --outtype f16

# Quantize
./llama-quantize nllb-1.3b-f16.gguf nllb-1.3b-q8_0.gguf Q8_0
./llama-quantize nllb-1.3b-f16.gguf nllb-1.3b-q4_k_m.gguf Q4_K_M
```

Expected sizes:
| Model | F16 | Q8_0 | Q4_K_M |
|-------|-----|------|--------|
| NLLB-600M | ~1.2 GB | ~640 MB | ~380 MB |
| NLLB-1.3B | ~3.3 GB | ~1.7 GB | ~950 MB |

### 4b. Document conversion fixes

The critical conversion issues discovered today:
- `AutoConfig.from_pretrained()` strips M2M100 keys → override `__init__` to pass raw config.json
- Tokenizer must use `tokenizer.json` vocab (not raw sentencepiece) due to fairseq ID offset
- Must generate sinusoidal positional embeddings (not in HF weights)
- Must fix EOS/BOS after `SpecialVocab` override

## Phase 5: Benchmark Updates

### 5a. Modify `src/bin/benchmark.rs`

- Model spec format: `name:type:backend:path` (e.g., `nllb-q4:nllb:llamacpp:/path/nllb-q4.gguf`)
- Add `"inference"` span name (rename from `"ct2_inference"` for backend-agnostic profiling)
- Add `"chunk"` span for chunking stage
- Replace regex `split_sentences()` with `sentencex::segment()`

### 5b. Benchmark matrix

```
nllb-600m-ct2-int8    : nllb : ct2      : models/nllb-600M-ct2
nllb-1.3b-ct2-int8    : nllb : ct2      : models/nllb-1.3B-ct2
nllb-600m-gguf-f16    : nllb : llamacpp : models/nllb-600m-f16.gguf
nllb-1.3b-gguf-f16    : nllb : llamacpp : models/nllb-1.3b-f16.gguf
nllb-1.3b-gguf-q8     : nllb : llamacpp : models/nllb-1.3b-q8_0.gguf
nllb-1.3b-gguf-q4     : nllb : llamacpp : models/nllb-1.3b-q4_k_m.gguf
```

Metrics: disk size, RAM, load time, cold/warm latency, per-sentence avg, translation quality (visual comparison).

## Phase 6: Documentation

### 6a. New file: `docs/plans/2026-04-05-llamacpp-backend-design.md`

This plan document, moved to project docs.

### 6b. Update `README.md`

- Backend selection: `--backend ct2|llamacpp`
- GGUF model conversion instructions
- Quantization options and tradeoffs
- Chunking behavior for long texts

### 6c. New file: `docs/nllb-gguf-conversion.md`

Document the GGUF conversion process and the fixes required (tokenizer offset, pos embeddings, EOS).

## Implementation Order

| Step | Phase | Risk | Description |
|------|-------|------|-------------|
| 1 | 1 | Low | Create `src/backend/mod.rs` + trait definition |
| 2 | 1 | Low | Create `src/backend/ct2.rs` — extract from translator.rs |
| 3 | 1 | Low | Refactor `translator.rs` to use `Arc<dyn TranslationBackend>` |
| 4 | 1 | Low | Add new CLI args to `config.rs` |
| 5 | 1 | Low | Verify all tests pass |
| 6 | 2 | Low | Add `sentencex`, create `src/chunker.rs` |
| 7 | 2 | Low | Integrate chunking into pipeline |
| 8 | 2 | Low | Update benchmark sentence splitting |
| 9 | 3 | Med | Fork chain setup (GitHub forks, submodule update) |
| 10 | 3 | Med | Add `llama-cpp-2` dep, create `src/backend/llamacpp.rs` with greedy decoding |
| 11 | 3 | Med | Implement beam search in `src/backend/beam_search.rs` |
| 12 | 4 | Low | GGUF conversion script + document conversion fixes |
| 13 | 5 | Low | Update benchmark for multi-backend |
| 14 | 6 | Low | Documentation |

## Verification

1. **Phase 1**: `cargo test` — all existing tests pass unchanged
2. **Phase 2**: Translate a 2000-word English text → Russian, verify chunks reassemble correctly
3. **Phase 3**: `cargo build --features llamacpp` compiles; `nllb-translate` binary from today's work serves as reference for expected output
4. **Phase 3**: Translate "Hello, how are you?" en→ru via llamacpp backend, expect Russian output matching HuggingFace reference "Привет, как дела?" or close variant
5. **Phase 5**: Run benchmark with all 6 model variants, produce comparison table
