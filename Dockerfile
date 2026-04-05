# Stage 1: Build
FROM rust:1.82-bookworm AS builder

ARG BLAS=dnnl

RUN apt-get update && apt-get install -y \
    cmake \
    g++ \
    make \
    libssl-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cache dependencies
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && echo 'fn main() {}' > src/main.rs && \
    mkdir -p src/bin && echo 'fn main() {}' > src/bin/config_generator.rs && \
    echo 'fn main() {}' > src/bin/benchmark.rs
RUN cargo build --release --features ${BLAS} --bin ctranslate2-server 2>/dev/null || true
RUN rm -rf src

# Build real binary
COPY src/ src/
RUN cargo build --release --features ${BLAS} --bin ctranslate2-server

# Stage 2: Runtime (CPU)
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    ca-certificates \
    libssl3 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/target/release/ctranslate2-server /app/server

ENV RUST_LOG=info
ENV CT2_PORT=8080
ENV CT2_MODEL_PATH=/models
ENV CT2_COMPUTE_TYPE=int8
ENV CT2_BEAM_SIZE=4

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["/app/server"]
