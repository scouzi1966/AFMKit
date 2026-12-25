#!/usr/bin/env bash
# Build the exact llama.h ABI used by AFMKitXe. Never install into a system prefix.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
revision=35bee031e17ed2b2e8e7278b284a6c8cd120d9f8
build="${AFMKIT_XE_BUILD:-$root/.build-xe}"
mkdir -p "$build"
build=$(cd "$build" && pwd)
source_dir="${LLAMA_CPP_DIR:-$build/llama.cpp}"
if [[ ! -d "$source_dir" && -z "${LLAMA_CPP_DIR:-}" ]]; then
    git init -q "$source_dir"
    git -C "$source_dir" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$revision"
    git -C "$source_dir" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]] ||
   ! git -C "$source_dir" diff --quiet HEAD --; then
    echo "Expected a clean llama.cpp checkout at $revision in $source_dir" >&2
    exit 1
fi
prefix="$build/native"
cmake -S "$source_dir" -B "$build/llama" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_INSTALL_LIBDIR=lib \
    -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$build/llama" --target llama --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
cmake --install "$build/llama"
printf 'export PKG_CONFIG_PATH=%q${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}\n' "$prefix/lib/pkgconfig"
printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$prefix/lib"
