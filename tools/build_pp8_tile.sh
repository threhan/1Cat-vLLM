#!/bin/bash
# Run in the 1Cat source tree with the same CUDA toolkit as the GGUF extension.
set -euo pipefail
cd "$(dirname "$0")/.."
d=csrc/quantization/gguf_upstream/llama.cpp/ggml
src=csrc/quantization/gguf_upstream/pp8_tile.cu
case "${1:-prefill}" in
    prefill) dest=vllm/models/deepseek_v41/_pp8_attention.so; flags=() ;;
    decode8) dest=vllm/models/deepseek_v41/_pp8_decode8.so; flags=(-DPP8_DECODE8) ;;
    down) dest=vllm/models/deepseek_v41/_pp8_down.so; flags=(); src=csrc/quantization/gguf_upstream/pp8_down.cu ;;
    xxs) dest=vllm/models/deepseek_v41/_pp8_xxs_down.so; flags=(-DPP8_IQ3_XXS); src=csrc/quantization/gguf_upstream/pp8_down.cu ;;
    *) echo "Usage: bash tools/build_pp8_tile.sh [prefill|decode8|down|xxs]" >&2; exit 2 ;;
esac
"${NVCC:-/usr/local/cuda-12.8/bin/nvcc}" -std=c++17 -shared -Xcompiler -fPIC -O3 --use_fast_math --extended-lambda -arch=sm_70 -DUSE_CUDA "${flags[@]}" -I$d/include -I$d/src -I$d/src/ggml-cuda "$src" -o "$dest.new"
mv -T "$dest.new" "$dest"
sha256sum "$dest"
