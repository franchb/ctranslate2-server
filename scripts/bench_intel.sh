#!/usr/bin/env bash
# Benchmark script for Intel Xeon server.
# Tests NLLB translation with various thread counts and OpenMP settings.
#
# Usage:
#   ./bench_intel.sh /path/to/model.gguf [threads]
#   docker run --rm -v /path/to/models:/models ct2s-llamacpp-bench /models/nllb-1.3b-q8_0.gguf
set -euo pipefail

MODEL="${1:?Usage: $0 <model.gguf> [max_threads]}"
MAX_THREADS="${2:-$(nproc)}"
PHYS_CORES=$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l)

echo "================================================================"
echo "NLLB llama.cpp Benchmark"
echo "================================================================"
echo "Model:          $(basename "$MODEL")"
echo "Model size:     $(du -h "$MODEL" | cut -f1)"
echo "CPU:            $(lscpu | grep 'Model name' | sed 's/.*:\s*//')"
echo "Physical cores: $PHYS_CORES"
echo "Logical CPUs:   $(nproc)"
echo "Max threads:    $MAX_THREADS"
echo "RAM:            $(free -h | awk '/Mem:/{print $2}')"
echo ""

# Check CPU features
echo "CPU features:"
lscpu | grep -oP 'avx512\w*|avx2|avx|fma|vnni|amx\w*|sse4' | sort -u | tr '\n' ' '
echo ""
echo ""

INPUT='{"text":"A use-after-free vulnerability in OpenSSL 3.1.4 allows a remote attacker to execute arbitrary code via a specially crafted TLS handshake. The vulnerability was discovered during a routine security audit of the cryptographic library. Affected versions include all releases from 3.0.0 through 3.1.4. Users are strongly advised to upgrade to version 3.1.5 or later. The Common Vulnerability Scoring System rates this issue as critical with a base score of 9.8. Organizations running affected versions should apply patches immediately, as proof-of-concept exploit code has been observed in the wild. The vulnerability affects both server and client implementations. Network-based exploitation requires no authentication or user interaction.","from":"en","to":"ru"}'

SHORT='{"text":"Hello, how are you?","from":"en","to":"ru"}'

LONG='{"text":"A use-after-free vulnerability in OpenSSL 3.1.4 allows a remote attacker to execute arbitrary code via a specially crafted TLS handshake. The vulnerability was discovered during a routine security audit of the cryptographic library. Affected versions include all releases from 3.0.0 through 3.1.4. Users are strongly advised to upgrade to version 3.1.5 or later. The Common Vulnerability Scoring System rates this issue as critical with a base score of 9.8. Organizations running affected versions should apply patches immediately, as proof-of-concept exploit code has been observed in the wild. The vulnerability affects both server and client implementations. Network-based exploitation requires no authentication or user interaction. Multiple vendors have confirmed the vulnerability exists in their products. The original reporter has been credited with responsible disclosure. A temporary mitigation involves disabling TLS session resumption, though this may impact performance. Security researchers have identified at least three distinct attack vectors. The CERT Coordination Center has issued an advisory recommending immediate action.","from":"en","to":"ru"}'

bench_run() {
    local THREADS="$1" LABEL="$2" PAYLOAD="$3" WARMUP="${4:-1}" RUNS="${5:-5}"
    local PORT=$((19000 + RANDOM % 1000))

    OMP_NUM_THREADS=$THREADS ctranslate2-server \
        --backend llamacpp \
        --model-path "$MODEL" \
        --model-type nllb \
        --beam-size 1 \
        --num-threads "$THREADS" \
        --port $PORT >/dev/null 2>&1 &
    local PID=$!

    # Wait for server to be ready
    for i in $(seq 1 30); do
        if curl -s "localhost:$PORT/health" >/dev/null 2>&1; then break; fi
        sleep 1
    done

    # Warmup
    for i in $(seq 1 $WARMUP); do
        curl -s "localhost:$PORT/translate" -H "Content-Type: application/json" -d "$PAYLOAD" > /dev/null
    done

    # Timed runs
    local TIMES="" SUM=0
    for i in $(seq 1 $RUNS); do
        local START=$(date +%s%N)
        curl -s "localhost:$PORT/translate" -H "Content-Type: application/json" -d "$PAYLOAD" > /dev/null
        local END=$(date +%s%N)
        local MS=$(( (END-START)/1000000 ))
        TIMES="$TIMES $MS"
        SUM=$((SUM + MS))
    done
    local AVG=$((SUM / RUNS))

    kill $PID 2>/dev/null; wait $PID 2>/dev/null

    printf "  %-25s threads=%-4d avg=%5d ms  [%s]\n" "$LABEL" "$THREADS" "$AVG" "$TIMES"
}

# --- Test 1: Thread scaling ---
echo "=== Thread Scaling (103-word input) ==="
echo ""
for T in 1 2 4 8 16 32 $PHYS_CORES $MAX_THREADS; do
    if [ "$T" -le "$MAX_THREADS" ]; then
        bench_run "$T" "threads=$T" "$INPUT" 1 3
    fi
done | sort -t= -k2 -n -u

# --- Test 2: Input length comparison at optimal thread count ---
echo ""
echo "=== Input Length Comparison (threads=$PHYS_CORES) ==="
echo ""
bench_run "$PHYS_CORES" "short (5 words)" "$SHORT" 2 5
bench_run "$PHYS_CORES" "medium (103 words)" "$INPUT" 1 3
bench_run "$PHYS_CORES" "long (200 words)" "$LONG" 1 3

# --- Test 3: Translation quality check ---
echo ""
echo "=== Translation Quality Check ==="
PORT=$((19900 + RANDOM % 100))
OMP_NUM_THREADS=$PHYS_CORES ctranslate2-server \
    --backend llamacpp --model-path "$MODEL" --model-type nllb \
    --beam-size 1 --num-threads "$PHYS_CORES" --port $PORT >/dev/null 2>&1 &
PID=$!
sleep 10
echo "EN: Hello, how are you?"
RESULT=$(curl -s "localhost:$PORT/translate" -H "Content-Type: application/json" -d "$SHORT")
echo "RU: $(echo "$RESULT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("result","ERROR"))' 2>/dev/null || echo "$RESULT")"
echo ""
echo "EN: The weather is beautiful today."
RESULT=$(curl -s "localhost:$PORT/translate" -H "Content-Type: application/json" -d '{"text":"The weather is beautiful today.","from":"en","to":"ru"}')
echo "RU: $(echo "$RESULT" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("result","ERROR"))' 2>/dev/null || echo "$RESULT")"
kill $PID 2>/dev/null; wait $PID 2>/dev/null

echo ""
echo "================================================================"
echo "Done. Please paste these results back for comparison."
echo "================================================================"
