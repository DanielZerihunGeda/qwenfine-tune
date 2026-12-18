"""Single-request and batch inference, and the optional OpenAI-compatible server."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

from pydantic import ValidationError

from qwenft.backends import Backend, Messages
from qwenft.config import ConfigError, RunConfig, SamplingConfig
from qwenft.observability import traced
from qwenft.security import redact


class BatchInputError(ValueError):
    """A batch input row is not a prompt or a chat."""


class ServeUnavailableError(RuntimeError):
    """The optional vLLM server is not installed."""


def sampling_for(
    cfg: RunConfig, *, thinking: bool, overrides: Mapping[str, object] | None = None
) -> SamplingConfig:
    """The mode's notebook defaults from the Inference config, with validated overrides."""
    defaults = cfg.inference.thinking if thinking else cfg.inference.non_thinking
    if not overrides:
        return defaults
    try:
        return type(defaults).model_validate(defaults.model_dump() | dict(overrides))
    except ValidationError as exc:
        raise ConfigError(str(exc)) from None


def generate(
    backend: Backend,
    prompt: str | Messages,
    *,
    thinking: bool = True,
    cfg: RunConfig,
    sampling: Mapping[str, object] | None = None,
) -> str:
    """Generate one reply. Thinking off strips any reasoning block from the reply."""
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    params = sampling_for(cfg, thinking=thinking, overrides=sampling)
    with traced("inference.generate") as span:
        span.set_attribute("thinking", thinking)
        span.set_attributes(params.model_dump())
        if cfg.observability.trace_prompts:
            span.set_attribute("prompt", redact(json.dumps(messages, ensure_ascii=False)))
        start = time.perf_counter()
        completion = backend.generate(messages, thinking=thinking, sampling=params)
        span.set_attribute("latency_ms", (time.perf_counter() - start) * 1000)
        prompt_tokens, completion_tokens = backend.token_counts(
            messages, completion, thinking=thinking
        )
        span.set_attribute("prompt_tokens", prompt_tokens)
        span.set_attribute("completion_tokens", completion_tokens)
        if not thinking and "</think>" in completion:
            return completion.rsplit("</think>", 1)[1].lstrip()
        return completion


def _parse_row(line: str, number: int) -> tuple[dict[str, object], str | Messages]:
    def invalid(reason: str) -> BatchInputError:
        return BatchInputError(f"Batch input line {number}: {reason}")

    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        raise invalid("not valid JSON") from None
    if not isinstance(row, dict):
        raise invalid("expected a JSON object")
    prompt, messages = row.get("prompt"), row.get("messages")
    if (prompt is None) == (messages is None):
        raise invalid('expected exactly one of "prompt" or "messages"')
    if prompt is not None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise invalid('"prompt" must be a non-empty string')
        return row, prompt
    if not isinstance(messages, list) or not messages:
        raise invalid('"messages" must be a non-empty list')
    for turn in messages:
        if not (
            isinstance(turn, dict)
            and isinstance(turn.get("role"), str)
            and isinstance(turn.get("content"), str)
        ):
            raise invalid('each message needs string "role" and "content"')
    return row, messages


def generate_batch(
    backend: Backend,
    source: Path,
    dest: Path,
    *,
    thinking: bool = True,
    cfg: RunConfig,
    sampling: Mapping[str, object] | None = None,
) -> int:
    """Answer each JSONL row with a "prompt" or "messages" field, adding "completion".

    Every row is validated before any generation, and the output appears only when
    the whole batch has succeeded. Returns the number of rows written.
    """
    with source.open(encoding="utf-8") as lines:
        rows = [
            _parse_row(line, number) for number, line in enumerate(lines, start=1) if line.strip()
        ]
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(f".{dest.name}.partial")
    try:
        with partial.open("w", encoding="utf-8") as out:
            for row, prompt in rows:
                completion = generate(
                    backend, prompt, thinking=thinking, cfg=cfg, sampling=sampling
                )
                out.write(json.dumps({**row, "completion": completion}, ensure_ascii=False))
                out.write("\n")
        os.replace(partial, dest)
    finally:
        partial.unlink(missing_ok=True)
    return len(rows)


def serve_command(
    cfg: RunConfig,
    *,
    model: str | None = None,
    adapter: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> list[str]:
    """Build the `vllm serve` command for an OpenAI-compatible server.

    Serves the configured base model, or `model` such as a merged export. A LoRA
    adapter is exposed under the model name "adapter". Requests default to the
    thinking-mode sampling settings.
    """
    defaults = cfg.inference.thinking.model_dump()
    command = [
        "vllm",
        "serve",
        model or cfg.model.hf_id,
        "--host",
        host,
        "--port",
        str(port),
        "--max-model-len",
        str(cfg.model.max_seq_len),
        "--override-generation-config",
        json.dumps(defaults),
    ]
    if adapter is not None:
        command += [
            "--enable-lora",
            "--lora-modules",
            f"adapter={adapter}",
            "--max-lora-rank",
            str(cfg.model.lora.r),
        ]
    return command


def serve(
    cfg: RunConfig,
    *,
    model: str | None = None,
    adapter: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> int:
    """Run the vLLM server in the foreground and return its exit code."""
    executable = shutil.which("vllm") or shutil.which("vllm", path=os.path.dirname(sys.executable))
    if importlib.util.find_spec("vllm") is None or executable is None:
        raise ServeUnavailableError(
            "vLLM is not installed. Install the serve extra: "
            "uv sync --extra serve (or pip install 'qwenft[serve]')"
        )
    command = serve_command(cfg, model=model, adapter=adapter, host=host, port=port)
    return subprocess.run([executable, *command[1:]], check=False).returncode
