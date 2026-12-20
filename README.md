# gollama

On-device assistant that answers questions about a person's medical records, so they can prepare better questions for their doctor. Inference runs locally through llama.cpp; no record leaves the phone.

## Layout

| Path | Purpose |
| --- | --- |
| `assistant/` | the only gomobile-bound package: chat backend (`Assistant`, `Config`, `Listener`) and Kotlin add-ons (model catalog and recommendation, device memory checks) |
| `internal/llamacpp/` | cgo engine over llama.cpp (build tag `llamacpp`) |
| `internal/records/` | chunked, embedded record store with source citations |
| `internal/{agent,llm,memory,vector,compact,eval}` | agent core |
| `cmd/agent`, `cmd/eval`, `cmd/inspect` | Ollama-backed development tools |

## Kotlin usage

The Java package is `br.gollama.assistant`. Package-level functions are static members of `Assistant`; the instance type is `Assistant_`.

```kotlin
import br.gollama.assistant.*

val cfg = Config().apply {
    modelPath = "$filesDir/model.gguf"
    dataDir = filesDir.absolutePath
}
val assistant = Assistant.new_(cfg)          // loads the model: seconds
assistant.addRecord("lab-2026-03", "Hemograma", "2026-03-01", text)
val answer = assistant.ask("O que significa minha ferritina baixa?", object : Listener {
    override fun onToken(token: String) { /* runs on the calling thread: post to the UI thread */ }
})
```

`Assistant_` MUST be created with `Assistant.new_`; calls on an instance made any other way return an error.

### Threading

`new_`, `addRecord`, `ask`, `suggestQuestions` and `readMemory` block and MUST run off the main thread. `cancel()` and `memoryStatus()` are safe from any thread. `onToken` runs on the thread that called `ask`.

### Errors

Every error reaches Kotlin as a plain `Exception` with a Portuguese message; there are no typed errors. Before `ask` or `suggestQuestions`, check `memoryStatus().level` against `Assistant.MemoryOK`, `MemoryLow` and `MemoryCritical`: at critical level both calls throw unless `setMemoryGuard(false)` was called. A cancelled `ask` throws with the message `context canceled`.

### Add-ons

```kotlin
val mem = Assistant.readMemory()                              // reads /proc/meminfo; throws if unreadable
val model = Assistant.recommend(mem.totalMB, mem.availMB)     // throws if no model fits
val check = Assistant.checkBeforeLoad(mem.availMB, model)     // level + message
val embedder = Assistant.recommendEmbedder(mem.totalMB)       // Model?, null below 6 GB
// Assistant.catalogSize() and Assistant.catalogAt(i) list every chat model
// download model.url to model.filename, then pass the file path in Config

assistant.memoryStatus()          // poll while loaded; show message when level != OK
assistant.setMemoryGuard(false)   // continue past a critical reading
assistant.suggestQuestions()      // newline-separated questions for the doctor
assistant.recordIDs()             // newline-separated; empty string when there are none
assistant.reset()                 // new conversation
assistant.close()
```

`recommend` and `checkBeforeLoad` take plain numbers, so the app MAY feed them `ActivityManager` values. `memoryStatus()` and the guard in `ask` always read `/proc/meminfo`; if that file is unreadable the guard does nothing.

Downloading, storage, rendering and permissions belong to the Kotlin app.

## Build

```bash
scripts/build-llama.sh host
go test -tags llamacpp ./internal/llamacpp/
```

Set `GOLLAMA_TEST_MODEL` to a GGUF path to run the engine tests against a real model.

```bash
scripts/bind-android.sh
```

produces `gollama.aar`. It needs `ANDROID_HOME` (Android SDK with `platforms;android-34`) and `ANDROID_NDK_HOME`; the script builds the llama.cpp libraries itself.

## Models

The model MUST be a GGUF file shipped or downloaded by the app. A 1–3B instruct model at Q4 (for example Qwen2.5 or Gemma) SHOULD be the starting point; larger models are too slow on most phones. An embedding GGUF (`EmbedModelPath`) SHOULD be configured for Portuguese retrieval; without it a lexical hash embedder is used.

This tool explains records and suggests questions. It MUST NOT be presented as a diagnostic tool.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately as [SECURITY.md](SECURITY.md) describes. The `about/` folder holds the project's one-page site.
