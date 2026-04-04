# CTranslate2 Server

A high-performance, OpenAI-compatible HTTP server for [CTranslate2](https://github.com/OpenNMT/CTranslate2) models, built with Rust and Axum.

## Features

- **OpenAI Compatible:** Implements `/v1/chat/completions` for text generation.
- **High Performance:** Powered by CTranslate2 (C++) with efficient Rust bindings (`ct2rs`).
- **Multi-Model Support:** Native support for **NLLB** and **T5** models.
- **Flexible Configuration:**
    - **Aliases:** Map friendly names (e.g., `nllb`) to specific model folders.
    - **Lazy Loading:** Models are loaded into memory only when first requested.
    - **Hardware Acceleration:** Support for **CPU** (MKL/DNNL/OpenBLAS) and **GPU** (CUDA/cuDNN).
- **Advanced Generation Control:**
    - Beam Size
    - Repetition Penalty
    - Target Language (for multilingual models like NLLB)

## Installation

```bash
cargo install ctranslate2-server
```

### Feature Flags

By default the server builds for **CPU-only** with no extra system dependencies. Enable hardware acceleration by combining feature flags for your setup.

#### Math Libraries (pick one)

These speed up CPU inference by using optimized matrix math. Pick **one** — they conflict with each other.

| Flag | What it does | When to use | Requires installed |
|---|---|---|---|
| *(none)* | Built-in Ruy backend | Quick start, no extra deps | Nothing |
| `mkl` | Intel Math Kernel Library | Intel CPUs in production | Auto-downloaded at build time |
| `system-mkl` | Same as `mkl`, but links to a system install | CI/Docker where MKL is pre-installed | `libmkl` on the system |
| `dnnl` | Intel oneDNN (formerly DNNL) | Intel CPUs, lighter alternative to MKL | Auto-downloaded at build time |
| `openblas` | OpenBLAS | AMD CPUs or Linux servers without Intel tooling | `libopenblas-dev` |

#### GPU Acceleration

| Flag | What it does | When to use | Requires installed |
|---|---|---|---|
| `cuda` | NVIDIA GPU inference | Any NVIDIA GPU | CUDA Toolkit 11+ |
| `cudnn` | cuDNN on top of CUDA | Faster GPU inference (enables `cuda` automatically) | CUDA Toolkit + cuDNN |
| `flash-attention` | Flash Attention kernels | Large batch / long-sequence GPU workloads | CUDA Toolkit |
| `tensor-parallel` | Split model across multiple GPUs | Model doesn't fit on one GPU | CUDA Toolkit + NCCL |

#### Recommended Combinations

```bash
# Laptop / CI — no extra deps needed
cargo build --release

# Intel server, CPU-only
cargo build --release --features mkl

# Single NVIDIA GPU
cargo build --release --features cuda

# Single NVIDIA GPU + Intel CPU math fallback
cargo build --release --features cuda,mkl

# Maximum GPU performance
cargo build --release --features cudnn,flash-attention

# Multi-GPU with cuDNN
cargo build --release --features cudnn,flash-attention,tensor-parallel

# AMD / generic Linux server
cargo build --release --features openblas
```

## Quick Start

### 1. Prepare Models
Download your CTranslate2-converted models into a `models/` directory.
Structure example:
```
models/
├── nllb-200-distilled-600M/
│   ├── model.bin
│   ├── sentencepiece.model
│   └── shared_vocabulary.txt
└── t5-small/
    ├── model.bin
    └── ...
```

### 2. Generate Configuration
Run the built-in config generator to scan your `models/` directory and create a `config.toml`.

```bash
cargo run --bin config_generator
```

### 3. Run the Server

```bash
cargo run
```

Or with Docker Compose (see [Docker](#docker) section):

```bash
docker-compose up -d
```

### 4. Test API

**Generate Text (NLLB Translation):**
```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nllb",
    "messages": [
      {"role": "user", "content": "Hello world"}
    ],
    "target_lang": "zho_Hans"
  }'
```

## Configuration (`config.toml`)

```toml
# Global Defaults
default_model = "nllb"
target_lang = "eng_Latn"
device = "cpu"          # "cpu" or "cuda"
device_indices = [0]    # GPU IDs
beam_size = 5
repetition_penalty = 1.2

[server]
host = "0.0.0.0"
port = 8080

[aliases]
"nllb" = "nllb-200-distilled-600M"

[models]
[models."nllb-200-distilled-600M"]
path = "./models/nllb-200-distilled-600M"
model_type = "nllb"
target_lang = "fra_Latn" # Per-model default
```

Configuration is also controllable via environment variables (e.g., `SERVER_HOST`, `SERVER_PORT`) and CLI arguments (`--host`, `--port`, `--config`).

## API Reference

### `GET /health`

Returns `OK` when the server is running.

### `POST /v1/chat/completions`

**Parameters:**
- `model`: (string) Model alias or directory name.
- `messages`: (array) List of messages. Last user message is used as prompt.
- `target_lang`: (string, optional) Target language code (e.g., `fra_Latn`, `zho_Hans`). Overrides config.
- `beam_size`: (int, optional) Beam size for search (default: 5).
- `repetition_penalty`: (float, optional) Penalty for repeated tokens (default: 1.2).
- `no_repeat_ngram_size`: (int, optional) Prevent repeating n-grams of this size.

## Docker

### Build Locally
```bash
./scripts/build_docker.sh
```

### Run (CPU)
```bash
docker run -p 8080:8080 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/config.toml:/app/config.toml \
  any35/ctranslate2-server:cpu
```

### Run (GPU)
Requires NVIDIA Container Toolkit.
```bash
docker run --gpus all -p 8080:8080 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/config.toml:/app/config.toml \
  any35/ctranslate2-server:gpu
```

## Converting Models

```bash
# NLLB 3.3B with int8_float16 quantization
ct2-transformers-converter --model ./ --output_dir ./quant_16 --quantization int8_float16

# NLLB 1.3B with int8 quantization
ct2-transformers-converter --model ./ --output_dir ./quant_8 --quantization int8
```

## Building from Source

```bash
git clone https://github.com/franchb/ctranslate2-server.git
cd ctranslate2-server
cargo build --release
```

**Note:** On GCC 15+, building `sentencepiece-sys` requires a workaround:
```bash
CXXFLAGS="-include cstdint" cargo build --release
```

## License

MIT
