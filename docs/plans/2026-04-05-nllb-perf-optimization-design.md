# NLLB CPU Inference Performance Optimization

Date: 2026-04-05

## Context

Rust ct2rs NLLB inference is 2-2.5x slower than Python ctranslate2 for the same models:

| Model      | Python warm | Rust warm  | Ratio |
|------------|-------------|------------|-------|
| OPUS-MT    | 2,564 ms    | 3,994 ms   | 0.6x  |
| NLLB-600M  | 8,342 ms    | 23,061 ms  | 0.4x  |
| NLLB-1.3B  | 21,491 ms   | 40,767 ms  | 0.5x  |

Dev machine: AMD Ryzen 7 4800H (AVX2). Production: Intel Xeon (AVX-512/VNNI).

## Root Cause

The Rust build uses `default = []` features in Cargo.toml, meaning CTranslate2 falls back to its built-in Ruy backend instead of an optimized BLAS library. Python's ctranslate2 pip package ships with Intel MKL bundled. This alone accounts for an estimated 1.3-1.5x of the gap.

Secondary factors: default 4 threads (underutilizes CPU), and pipeline overhead (DNT + glossary) not present in the Python benchmark.

## Phase 1: Quick Wins (Immediate)

### 1a. Enable BLAS backend

Set `dnnl` (Intel oneDNN) as the default Cargo feature. oneDNN is open-source, works on both AMD and Intel, and provides optimized GEMM kernels with AVX2/AVX-512 auto-detection.

For production Intel Xeon deployments, use `mkl` feature for maximum performance (AVX-512 + VNNI INT8 acceleration).

```toml
# Cargo.toml
default = ["dnnl"]
```

### 1b. Auto-detect thread count

Replace hardcoded `default_value = "4"` with runtime CPU count detection. NLLB-1.3B has 48 transformer layers; 4 threads severely limits intra-op parallelism.

### 1c. Dockerfile BLAS build arg

Support both `dnnl` (default) and `mkl` (production Intel) via Docker build arg:

```dockerfile
ARG BLAS=dnnl
```

Install the appropriate library and pass `--features $BLAS` to cargo build.

### 1d. Benchmark profiling

Add tracing spans to the translation pipeline to break down time spent in tokenization, raw inference, DNT protection/restoration, and glossary checking. The benchmark binary collects these spans; production has zero overhead.

### Expected improvement

1.5-2.0x on AMD dev machine with dnnl. Potentially more on Intel Xeon with MKL.

## Phase 2: ONNX Runtime Migration (Roadmap)

CTranslate2 is unmaintained (no new features or bug fixes since 4.x). Long-term migration to ONNX Runtime via the `ort` crate (v2.0).

### Why ONNX Runtime

- Actively maintained by Microsoft, regular releases
- `ort` crate is production-grade (used by SurrealDB, Wasmtime, TEI)
- AVX-512, VNNI, AMX support out of the box
- INT8 quantization via ONNX quantization tools
- Trivial GPU offload in future (swap execution provider)

### Cost

- Export NLLB to ONNX (encoder + decoder-with-past, via `optimum-cli`)
- Implement greedy/beam search decoding loop in Rust (~500 lines)
- Manage KV cache (encoder output cached, decoder iterates)

### Migration strategy

1. Add `ModelType::Onnx` variant behind a feature flag
2. Implement for NLLB only (OPUS-MT stays on CTranslate2)
3. Benchmark side-by-side using existing benchmark binary
4. If ONNX matches or beats CTranslate2, make it the default
5. Eventually drop CTranslate2 dependency

### Gate

Do not start until Phase 1 results are benchmarked. If dnnl/MKL closes gap to within 1.2x of Python, this becomes lower priority.

## Fallback: llama.cpp

Open PR ggml-org/llama.cpp#18359 adds NLLB support with GGUF quantization. If merged, attractive for NLLB-1.3B specifically (Q4 quantization: ~350MB vs 1340MB). Watch but don't depend on it.

## Phase 1 File Changes

| File | Change |
|------|--------|
| `Cargo.toml` | `default = ["dnnl"]` |
| `src/config.rs` | Auto-detect thread count |
| `Dockerfile` | `ARG BLAS=dnnl`, install libdnnl-dev/intel-mkl, `--features $BLAS` |
| `src/translator.rs` | Add tracing spans for profiling |
| `src/bin/benchmark.rs` | Collect and display per-stage timing |

## Not in Scope

- Request batching (single-advisory use case, not high-QPS)
- Multiple model replicas (latency matters, not throughput)
- ONNX Runtime implementation (Phase 2 roadmap item)
- llama.cpp integration (watching brief only)
