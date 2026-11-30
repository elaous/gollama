# gollama

On-device assistant that answers questions about a person's medical records, so they can prepare better questions for their doctor. Inference runs locally through llama.cpp; no record leaves the phone.

## Layout

| Path | Purpose |
| --- | --- |
| `assistant/` | gomobile-bindable API used by the Kotlin app (`Assistant`, `Config`, `Listener`) |
| `mobile/` | Gio user interface |
| `cmd/app/` | Gio entry point (`gogio` / desktop) |
| `internal/llamacpp/` | cgo engine over llama.cpp (build tag `llamacpp`) |
| `internal/records/` | chunked, embedded record store with source citations |
| `internal/{agent,llm,memory,vector,compact,eval}` | agent core |
| `cmd/agent`, `cmd/eval`, `cmd/inspect` | Ollama-backed development tools |

## Kotlin usage

```kotlin
val cfg = Config().apply {
    modelPath = "$filesDir/model.gguf"
    dataDir = filesDir.absolutePath
}
val assistant = Assistant.new_(cfg)
assistant.addRecord("lab-2026-03", "Hemograma", "2026-03-01", text)
val answer = assistant.ask("O que significa minha ferritina baixa?", object : Listener {
    override fun onToken(token: String) { /* stream to UI */ }
})
```

`ask` blocks; call it off the main thread. `cancel()` stops generation.

## Build

```bash
scripts/build-llama.sh host
go test -tags llamacpp ./internal/llamacpp/
```

Set `GOLLAMA_TEST_MODEL` to a GGUF path to run the engine tests against a real model.

```bash
scripts/bind-android.sh
```

produces `gollama.aar`. It needs `ANDROID_NDK_HOME` and the Android SDK (`platforms;android-34`) for gomobile. The Gio packages need the platform GUI libraries (Wayland, xkbcommon, X11) when built on Linux.

## Models

The model MUST be a GGUF file shipped or downloaded by the app. A 1–3B instruct model at Q4 (for example Qwen2.5 or Gemma) SHOULD be the starting point; larger models are too slow on most phones. An embedding GGUF (`EmbedModelPath`) SHOULD be configured for Portuguese retrieval; without it a lexical hash embedder is used.

This tool explains records and suggests questions. It MUST NOT be presented as a diagnostic tool.
