#!/usr/bin/env bash
# Builds gollama.aar for the Kotlin app. Requires ANDROID_HOME and ANDROID_NDK_HOME.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

for target in android-arm64 android-amd64; do
  [ -f "internal/llamacpp/lib/$target/libllama.a" ] || scripts/build-llama.sh "$target"
done

go run golang.org/x/mobile/cmd/gomobile init
go run golang.org/x/mobile/cmd/gomobile bind -tags llamacpp -target=android/arm64,android/amd64 -androidapi 26 \
  -javapkg=br.gollama -o gollama.aar ./assistant
