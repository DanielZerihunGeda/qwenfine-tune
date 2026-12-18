# qwenft

A production-grade, model-agnostic fine-tuning and inference pipeline built on
[Unsloth](https://github.com/unslothai/unsloth), starting from the Qwen3-14B
reasoning-conversational recipe.

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.11.

```bash
uv sync                      # core + dev dependencies (no GPU libraries)
uv run ruff check && uv run ruff format --check
uv run mypy src
uv run pytest
uv run qwenft version
```

GPU-only dependencies are optional extras: `uv sync --extra gpu` (unsloth, torch, trl,
datasets), `--extra tracking` (mlflow), `--extra serve` (vllm). Tests never need them.

See `GLOSSARY.md` for domain terms and `docs/adr/` for architecture decisions.
