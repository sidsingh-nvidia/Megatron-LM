#!/bin/bash
# Build vllm-router (vllm-project/router) from a release tag into tools/vllm-router/<tag>/vllm-router
# (Rust binary; aarch64 has no PyPI wheel or release image newer than v0.1.17). Run in the vLLM
# container on a compute node, from the Megatron-LM repo root: bash tools/vllm-router/build.sh [tag]
set -euxo pipefail
TAG=${1:-v0.1.18}
OUT=$(cd "$(dirname "$0")" && pwd)/${TAG}
W=${INFERENCE_BENCH_SCRATCH:-/raid/scratch}/${SLURM_JOB_USER:-$USER}/router_build_${SLURM_JOB_ID:-local}
mkdir -p "$W" "$OUT"
export CARGO_HOME=$W/cargo RUSTUP_HOME=$W/rustup PATH=$W/cargo/bin:$PATH
export DEBIAN_FRONTEND=noninteractive
command -v pkg-config >/dev/null && dpkg -s libssl-dev >/dev/null 2>&1 || \
    { apt-get update -qq && apt-get install -y -qq build-essential pkg-config libssl-dev protobuf-compiler; }
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain nightly --no-modify-path
cd "$W"
curl -sSL "https://github.com/vllm-project/router/archive/refs/tags/${TAG}.tar.gz" | tar xz
cd router-*
cargo build --release
cp target/release/vllm-router "$OUT/vllm-router"
"$OUT/vllm-router" --help | head -5
echo "built $OUT/vllm-router"
