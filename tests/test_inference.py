import pytest

from qwenft import inference
from qwenft import observability as obs
from qwenft.backends import MockBackend
from qwenft.config import load_config


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    config = load_config("qwen3-14b", {"observability.exporter": "memory"})
    obs.setup_telemetry(config)
    yield config
    obs.shutdown()


def test_thinking_keeps_reasoning_and_uses_notebook_defaults(cfg):
    answer = inference.generate(MockBackend(), "Solve this", thinking=True, cfg=cfg)
    assert answer == "<think>Echo the message.</think>\nSolve this"
    (span,) = obs.memory_exporter().spans.get_finished_spans()
    assert span.name == "inference.generate"
    assert span.attributes["thinking"] is True
    assert span.attributes["temperature"] == 0.6
    assert span.attributes["top_p"] == 0.95
    assert span.attributes["top_k"] == 20
    assert span.attributes["max_new_tokens"] == 1024


def test_non_thinking_strips_reasoning_from_chat_and_uses_notebook_defaults(cfg):
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "<think>internal\nnotes</think>\nAnswer."},
    ]
    assert inference.generate(MockBackend(), messages, thinking=False, cfg=cfg) == "Answer."
    (span,) = obs.memory_exporter().spans.get_finished_spans()
    assert span.attributes["thinking"] is False
    assert span.attributes["temperature"] == 0.7
    assert span.attributes["top_p"] == 0.8
    assert span.attributes["top_k"] == 20
    assert span.attributes["max_new_tokens"] == 256
