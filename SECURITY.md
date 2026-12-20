# Security policy

## Supported versions

gollama has no tagged releases yet. Security fixes MUST target the `main` branch only.

## Reporting a vulnerability

Reporters MUST NOT open a public issue or pull request for a vulnerability.

Use GitHub private vulnerability reporting: open the repository's **Security** tab, choose
**Report a vulnerability**, and describe the problem. This creates a private security advisory visible only to
the maintainers and you.

A report SHOULD include:

- the affected version or commit;
- steps to reproduce, or a proof of concept, using made-up records only;
- the impact you expect (for example: record text leaving the device, record text written outside the app's data
  directory, a crafted record or model file that crashes the engine or runs code).

The maintainers will try to acknowledge a report within 7 days and to agree on a fix and disclosure date with you.
Reporters SHOULD allow time for a fix before disclosing publicly.

## Scope

In scope: the Go packages, the llama.cpp shim in `internal/llamacpp`, the build scripts and the Android binding.

Out of scope: vulnerabilities in llama.cpp itself, in Ollama (used only by the development tools under `cmd/`) or
in the model files, which SHOULD be reported to their own maintainers. The Kotlin app that embeds gollama is
responsible for downloading, storing and displaying records.
