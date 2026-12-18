# qwenft

A production-grade, model-agnostic fine-tuning and inference pipeline built on
[Unsloth](https://github.com/unslothai/unsloth), starting from the Qwen3-14B
reasoning-conversational recipe.

## Development

Requires [uv](https://docs.astral.sh/uv/) 0.10.8 and Python 3.11.15.

```bash
uv sync --locked --group dev # core + dev dependencies (no GPU libraries)
uv run ruff check && uv run ruff format --check
uv run mypy src
uv run pytest
uv run qwenft version
```

Optional extras include `uv sync --extra gpu` (unsloth, torch, transformers, trl,
datasets), `--extra tracking` (mlflow), `--extra serve` (vllm). Tests never need them.

See `GLOSSARY.md` for domain terms and `docs/adr/` for architecture decisions.

## Version pins

Pin Python, uv, all dependencies (including extras and build tools), CI runners
and container images to exact versions. Pin GitHub Actions to full commit SHAs
with the release tag in a comment. To upgrade, change the pin wherever it appears,
run `uv lock`, and submit the change and lockfile in one commit. Merge once CI passes.
