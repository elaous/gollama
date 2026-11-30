#!/usr/bin/env bash
# Usage: scripts/build-llama.sh host|android-arm64|android-amd64
set -euo pipefail

LLAMA_CPP_COMMIT=81a22ceb7bf3026860664cc08d8918849c7ad65d

target=${1:?usage: build-llama.sh host|android-arm64|android-amd64}
root=$(cd "$(dirname "$0")/.." && pwd)
src=${LLAMA_CPP_SRC:-$root/third_party/src/llama.cpp}
out=$root/internal/llamacpp/lib/$target
build=$root/third_party/build/$target

if [ ! -d "$src/.git" ]; then
  mkdir -p "$src"
  git -C "$src" init -q
  git -C "$src" remote add origin https://github.com/ggml-org/llama.cpp
fi
git -C "$src" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
git -C "$src" checkout -q FETCH_HEAD

args=(
  -DBUILD_SHARED_LIBS=OFF
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
  -DGGML_OPENMP=OFF
  -DGGML_NATIVE=OFF
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_SERVER=OFF
  -DLLAMA_BUILD_TOOLS=OFF
)

case "$target" in
  host) ;;
  android-arm64|android-amd64)
    : "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"
    abi=arm64-v8a
    [ "$target" = android-amd64 ] && abi=x86_64
    args+=(
      -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake"
      -DANDROID_ABI=$abi
      -DANDROID_PLATFORM=android-26
      -DANDROID_STL=c++_static
    )
    [ "$target" = android-arm64 ] && args+=(-DCMAKE_C_FLAGS=-march=armv8.2-a+dotprod -DCMAKE_CXX_FLAGS=-march=armv8.2-a+dotprod)
    ;;
  *) echo "unknown target $target" >&2; exit 2 ;;
esac

cmake -S "$src" -B "$build" "${args[@]}"
cmake --build "$build" -j"$(nproc)" --target llama

mkdir -p "$out"
find "$build" -name '*.a' -exec cp {} "$out"/ \;
mkdir -p "$root/internal/llamacpp/include"
cp "$src"/include/llama.h "$root"/internal/llamacpp/include/
cp "$src"/ggml/include/*.h "$root"/internal/llamacpp/include/
