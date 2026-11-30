#!/usr/bin/env bash
# Needs the Android SDK (platforms;android-34) for gomobile. Builds gollama.aar for the Kotlin app. Requires ANDROID_HOME and ANDROID_NDK_HOME.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

for target in android-arm64 android-amd64; do
  [ -f "internal/llamacpp/lib/$target/libllama.a" ] || scripts/build-llama.sh "$target"
done

export GOBIN=$root/third_party/bin
go install golang.org/x/mobile/cmd/gomobile golang.org/x/mobile/cmd/gobind
export PATH=$GOBIN:$PATH
gomobile init
gomobile bind -tags llamacpp -target=android/arm64,android/amd64 -androidapi 26 \
  -javapkg=br.gollama -o gollama.aar ./assistant
