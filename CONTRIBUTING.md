# Contributing to gollama

Thanks for helping. Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md). Contributions are
accepted under the [MIT licence](LICENSE).

## Before you start

- Open an issue before a large change so the direction can be agreed first.
- Vulnerabilities MUST be reported privately, see [SECURITY.md](SECURITY.md).
- Real medical records MUST NOT appear in issues, pull requests, tests or eval cases. Use made-up data.

## Development setup

gollama needs the Go version named in `go.mod`. The default build uses a stub engine, so the tests run without
llama.cpp or a model:

```bash
go vet ./...
go test -race ./...
golangci-lint run          # CI pins v2.15.0
```

The llama.cpp engine and the Android library need extra tools; the README's Build section lists them
(`scripts/build-llama.sh`, `go test -tags llamacpp ./internal/llamacpp/`, `scripts/bind-android.sh`).

## Pull requests

- A pull request MUST pass `go vet ./...`, `go test -race ./...` and `golangci-lint run` locally.
- A pull request SHOULD be small and focused on one change, and MUST describe what changed and how it was tested.
- Tests SHOULD accompany behaviour changes. Tests in the default build MUST NOT need a real model: use the fake
  LLM in `internal/llm` as the existing tests do. Tagged engine tests read `GOLLAMA_TEST_MODEL` and skip without it.
- A change to the `assistant` package changes the Kotlin API and MUST update the README's Kotlin usage section.
- Commit subjects MUST be imperative ("Add X", not "Added X"). A body SHOULD be added only for a fact the diff
  cannot show.
- Code MUST explain itself through names and structure. A comment MAY be added only for behaviour a careful reader
  would not expect or for a constraint a refactor must keep, in about ten words or fewer. Comments MUST NOT narrate
  the change, the bug or an issue number; that belongs in the pull request description.
- Documentation and pull request descriptions SHOULD state obligations with the RFC 2119 keywords (MUST, SHOULD,
  MAY).

## Continuous integration

Every pull request runs vet and tests, golangci-lint, govulncheck, and a build of the llama.cpp engine with the
`llamacpp` tag. None of them needs a repository secret, so
they also run on pull requests from forks and from Dependabot.
