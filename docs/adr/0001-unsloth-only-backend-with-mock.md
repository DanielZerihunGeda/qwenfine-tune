# 1. Unsloth is the only real Backend; a mock Backend serves tests

Status: accepted

## Context
The pipeline is based on the Unsloth Qwen3-14B reasoning-conversational notebook. No model weights may be present on the dev machine or in CI, and there is no GPU in CI.

## Decision
The only production Backend is Unsloth (`FastLanguageModel` + TRL `SFTTrainer`). All Backend code sits behind a small interface, and a CPU-only mock Backend implements it for tests, including fault injection (NaN loss, loss spike, CUDA OOM). Heavy libraries (unsloth, torch, trl, datasets, mlflow, vllm) are optional extras imported lazily and are never imported by tests.

## Consequences
- Tests are fast and hermetic; CI installs only core + dev dependencies.
- Real behaviour of the Unsloth Backend is only exercised on a GPU runtime (e.g. Colab).
- Adding another backend means implementing the same interface; none is planned.
