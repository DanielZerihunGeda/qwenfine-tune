"""Single-request and batch inference, and the optional OpenAI-compatible server."""

from qwenft.backends import Backend, Messages
from qwenft.config import RunConfig
from qwenft.observability import traced


def generate(backend: Backend, prompt: str | Messages, *, thinking: bool = True, cfg: RunConfig) -> str:
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    sampling = cfg.inference.thinking if thinking else cfg.inference.non_thinking
    with traced("inference.generate") as span:
        span.set_attribute("thinking", thinking)
        span.set_attributes(sampling.model_dump())
        completion = backend.generate(messages, thinking=thinking, sampling=sampling)
        if not thinking and "</think>" in completion:
            return completion.rsplit("</think>", 1)[1].lstrip()
        return completion
