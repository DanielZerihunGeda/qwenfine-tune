import json
import os
import subprocess
import sys

import pytest

from qwenft import inference
from qwenft import observability as obs
from qwenft.backends import MockBackend
from qwenft.config import ConfigError, load_config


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


def test_request_span_records_token_counts_and_latency_without_prompt_text(cfg):
    inference.generate(MockBackend(), "What is two plus two", thinking=True, cfg=cfg)
    (span,) = obs.memory_exporter().spans.get_finished_spans()
    assert span.attributes["prompt_tokens"] == 5
    assert span.attributes["completion_tokens"] == 8
    assert span.attributes["latency_ms"] >= 0
    assert not any("two plus two" in str(value) for value in span.attributes.values())


def test_prompt_text_is_traced_only_when_opted_in_and_redacted(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_secretvalue123")
    config = load_config(
        "qwen3-14b",
        {"observability.exporter": "memory", "observability.trace_prompts": True},
    )
    obs.setup_telemetry(config)
    try:
        inference.generate(
            MockBackend(), "Use token hf_secretvalue123 please", thinking=False, cfg=config
        )
        (span,) = obs.memory_exporter().spans.get_finished_spans()
    finally:
        obs.shutdown()
    assert "Use token [REDACTED] please" in span.attributes["prompt"]
    assert "hf_secretvalue123" not in str(dict(span.attributes))


def test_sampling_override_replaces_only_the_given_mode_defaults(cfg):
    inference.generate(MockBackend(), "Hi", thinking=False, cfg=cfg, sampling={"temperature": 0.2})
    (span,) = obs.memory_exporter().spans.get_finished_spans()
    assert span.attributes["temperature"] == 0.2
    assert span.attributes["top_p"] == 0.8
    assert span.attributes["max_new_tokens"] == 256


def test_invalid_sampling_override_is_a_config_error(cfg):
    with pytest.raises(ConfigError):
        inference.generate(MockBackend(), "Hi", cfg=cfg, sampling={"top_p": 1.5})
    with pytest.raises(ConfigError):
        inference.generate(MockBackend(), "Hi", cfg=cfg, sampling={"beam_width": 4})


def test_batch_reads_prompts_and_chats_from_jsonl_and_writes_completions(cfg, tmp_path):
    source = tmp_path / "in.jsonl"
    rows = [
        {"id": "a", "prompt": "First question"},
        {"id": "b", "messages": [{"role": "user", "content": "Second question"}]},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows) + "\n", encoding="utf-8")
    dest = tmp_path / "out" / "results.jsonl"

    count = inference.generate_batch(MockBackend(), source, dest, thinking=False, cfg=cfg)

    written = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    assert count == 2
    assert written == [
        {"id": "a", "prompt": "First question", "completion": "First question"},
        {**rows[1], "completion": "Second question"},
    ]
    assert len(obs.memory_exporter().spans.get_finished_spans()) == 2


def test_batch_in_thinking_mode_keeps_reasoning(cfg, tmp_path):
    source = tmp_path / "in.jsonl"
    source.write_text('{"prompt": "Q"}\n', encoding="utf-8")
    dest = tmp_path / "out.jsonl"
    inference.generate_batch(MockBackend(), source, dest, thinking=True, cfg=cfg)
    (row,) = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()]
    assert row["completion"] == "<think>Echo the message.</think>\nQ"


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        '["prompt"]',
        '{"id": 1}',
        '{"prompt": ""}',
        '{"prompt": "x", "messages": [{"role": "user", "content": "y"}]}',
        '{"messages": []}',
        '{"messages": [{"role": "user"}]}',
    ],
)
def test_batch_rejects_malformed_rows_with_their_line_number(cfg, tmp_path, line):
    source = tmp_path / "in.jsonl"
    source.write_text('{"prompt": "ok"}\n' + line + "\n", encoding="utf-8")
    dest = tmp_path / "out.jsonl"
    with pytest.raises(inference.BatchInputError, match="line 2"):
        inference.generate_batch(MockBackend(), source, dest, cfg=cfg)
    assert not dest.exists()


def test_serve_command_serves_the_base_model_with_thinking_defaults():
    config = load_config("qwen3-14b", {"model.max_seq_len": 4096})
    command = inference.serve_command(config, port=9000)
    assert command[:3] == ["vllm", "serve", "unsloth/Qwen3-14B"]
    assert _option(command, "--host") == "127.0.0.1"
    assert _option(command, "--port") == "9000"
    assert _option(command, "--max-model-len") == "4096"
    assert json.loads(_option(command, "--override-generation-config")) == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_new_tokens": 1024,
    }
    assert "--enable-lora" not in command


def test_serve_command_attaches_a_lora_adapter_or_serves_a_merged_model(tmp_path):
    config = load_config("qwen3-14b", {"model.lora.r": 64})
    command = inference.serve_command(config, adapter=tmp_path / "adapter", host="0.0.0.0")
    assert "--enable-lora" in command
    assert _option(command, "--lora-modules") == f"adapter={tmp_path / 'adapter'}"
    assert _option(command, "--max-lora-rank") == "64"
    assert _option(command, "--host") == "0.0.0.0"
    merged = inference.serve_command(config, model=str(tmp_path / "merged"))
    assert merged[2] == str(tmp_path / "merged")


def test_serve_without_the_serve_extra_explains_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    with pytest.raises(inference.ServeUnavailableError, match=r"serve.*extra"):
        inference.serve(load_config("qwen3-14b"))


def test_serve_launches_vllm_and_returns_its_exit_code(monkeypatch, tmp_path):
    package = tmp_path / "site" / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    args_file = tmp_path / "args.json"
    script = bin_dir / "vllm"
    script.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(args_file)!r}, 'w').write(json.dumps(sys.argv[1:]))\nsys.exit(7)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    config = load_config("qwen3-14b")

    assert inference.serve(config, port=8123) == 7
    assert json.loads(args_file.read_text()) == inference.serve_command(config, port=8123)[1:]


def _option(command, flag):
    return command[command.index(flag) + 1]


def test_import_inference_without_vllm_or_ml_libraries():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nimport qwenft.inference\n"
            "assert not {'vllm', 'torch', 'unsloth', 'transformers'} & sys.modules.keys()",
        ],
        check=True,
    )
