#!/usr/bin/env bash
# Convert NLLB HuggingFace models to GGUF format for use with the llamacpp backend.
#
# Prerequisites:
#   pip install gguf numpy sentencepiece torch transformers protobuf
#   git clone https://github.com/franchb/llama.cpp.git --branch nllb-for-llama-cpp-rs
#
# Usage:
#   ./scripts/convert_nllb_gguf.sh <hf_model_dir> <output_dir> [llama_cpp_dir]
#
# Example:
#   # Download model first:
#   huggingface-cli download facebook/nllb-200-distilled-1.3B --local-dir models/nllb-1.3B-hf
#   # Convert:
#   ./scripts/convert_nllb_gguf.sh models/nllb-1.3B-hf models/
#
# IMPORTANT: The stock convert_hf_to_gguf.py does NOT work for NLLB out of the box.
# The franchb/llama.cpp fork (nllb-for-llama-cpp-rs branch) includes the necessary
# patches. See docs/nllb-gguf-conversion.md for details on what was fixed.

set -euo pipefail

HF_MODEL_DIR="${1:?Usage: $0 <hf_model_dir> <output_dir> [llama_cpp_dir]}"
OUTPUT_DIR="${2:?Usage: $0 <hf_model_dir> <output_dir> [llama_cpp_dir]}"
LLAMA_CPP_DIR="${3:-$(dirname "$0")/../vendor/llama.cpp}"

# Derive model name from directory
MODEL_NAME=$(basename "$HF_MODEL_DIR" | sed 's/-hf$//')

echo "=== NLLB GGUF Conversion ==="
echo "HF model:    $HF_MODEL_DIR"
echo "Output dir:  $OUTPUT_DIR"
echo "llama.cpp:   $LLAMA_CPP_DIR"
echo "Model name:  $MODEL_NAME"
echo ""

# Check prerequisites
if [ ! -f "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" ]; then
    echo "ERROR: convert_hf_to_gguf.py not found at $LLAMA_CPP_DIR"
    echo "Clone the fork: git clone https://github.com/franchb/llama.cpp.git --branch nllb-for-llama-cpp-rs $LLAMA_CPP_DIR"
    exit 1
fi

if [ ! -f "$HF_MODEL_DIR/config.json" ]; then
    echo "ERROR: config.json not found in $HF_MODEL_DIR"
    echo "Download the model: huggingface-cli download facebook/nllb-200-distilled-1.3B --local-dir $HF_MODEL_DIR"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

# Step 1: Convert to F16 GGUF
F16_FILE="$OUTPUT_DIR/${MODEL_NAME}-f16.gguf"
if [ -f "$F16_FILE" ]; then
    echo "F16 GGUF already exists: $F16_FILE"
else
    echo "Converting to F16 GGUF..."
    python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
        "$HF_MODEL_DIR" \
        --outfile "$F16_FILE" \
        --outtype f16
    echo "Created: $F16_FILE ($(du -h "$F16_FILE" | cut -f1))"
fi

# Step 2: Build llama-quantize if needed
QUANTIZE_BIN="$LLAMA_CPP_DIR/build/bin/llama-quantize"
if [ ! -f "$QUANTIZE_BIN" ]; then
    echo "Building llama-quantize..."
    cmake -B "$LLAMA_CPP_DIR/build" -S "$LLAMA_CPP_DIR" \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
    cmake --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j"$(nproc)"
fi

# Step 3: Quantize to Q8_0
Q8_FILE="$OUTPUT_DIR/${MODEL_NAME}-q8_0.gguf"
if [ -f "$Q8_FILE" ]; then
    echo "Q8_0 GGUF already exists: $Q8_FILE"
else
    echo "Quantizing to Q8_0..."
    "$QUANTIZE_BIN" "$F16_FILE" "$Q8_FILE" Q8_0
    echo "Created: $Q8_FILE ($(du -h "$Q8_FILE" | cut -f1))"
fi

# Step 4: Quantize to Q4_K_M
Q4_FILE="$OUTPUT_DIR/${MODEL_NAME}-q4_k_m.gguf"
if [ -f "$Q4_FILE" ]; then
    echo "Q4_K_M GGUF already exists: $Q4_FILE"
else
    echo "Quantizing to Q4_K_M..."
    "$QUANTIZE_BIN" "$F16_FILE" "$Q4_FILE" Q4_K_M
    echo "Created: $Q4_FILE ($(du -h "$Q4_FILE" | cut -f1))"
fi

echo ""
echo "=== Done ==="
echo "Models created:"
ls -lh "$OUTPUT_DIR/${MODEL_NAME}"*.gguf 2>/dev/null || true
echo ""
echo "Test with:"
echo "  ctranslate2-server --backend llamacpp --model-path $F16_FILE --model-type nllb"
