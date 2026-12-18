import json
import os
from importlib.metadata import version

import pytest
from typer.testing import CliRunner

from qwenft import observability as obs
from qwenft.cli import app

runner = CliRunner()


def test_version_command_prints_installed_package_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == version("qwenft")


def test_models_lists_registered_model_names() -> None:
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert {"qwen3-14b", "llama-3.1-8b", "gemma-3-12b"} <= set(result.stdout.splitlines())


FAKE_GH = """#!/bin/sh
echo "$@" >> "$FAKE_GH_LOG"
if [ "$1 $2" = "label list" ]; then echo needs-triage; fi
"""


@pytest.fixture(autouse=True)
def local_only(monkeypatch, tmp_path):
    """Keep every Run offline, in a temp directory, with a fake `gh` on PATH."""
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.chdir(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(FAKE_GH)
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_LOG", str(tmp_path / "gh.log"))
    yield
    obs.shutdown()


def gh_calls(tmp_path):
    log = tmp_path / "gh.log"
    return log.read_text().splitlines() if log.exists() else []


def train_args(tmp_path, *args):
    return [
        "train",
        "--model",
        "qwen3-14b",
        "--backend",
        "mock",
        "--runs-dir",
        str(tmp_path / "runs"),
        "--set",
        "observability.github_issues=false",
        "--set",
        f"checkpoint.uri={tmp_path / 'checkpoints'}",
        "--set",
        "train.max_steps=20",
        *args,
    ]


def train(tmp_path, *args):
    return runner.invoke(app, train_args(tmp_path, *args))


def run_json(tmp_path, run_id):
    return json.loads((tmp_path / "runs" / run_id / "run.json").read_text())


def test_clean_mock_run_succeeds(tmp_path):
    result = train(tmp_path, "--resume", "clean")

    assert result.exit_code == 0, result.output
    data = run_json(tmp_path, "clean")
    assert data["status"] == "SUCCEEDED"
    assert data["gate"]["passed"] is True
    assert "clean" in result.stdout and "SUCCEEDED" in result.stdout
    assert list((tmp_path / "checkpoints").rglob("_SUCCESS"))


def incidents(tmp_path, run_id):
    folder = tmp_path / "runs" / run_id / "incidents"
    reports = [json.loads(path.read_text()) for path in folder.glob("*.json")]
    assert len(reports) == len(list(folder.glob("*.md")))
    return sorted(reports, key=lambda report: report["occurred_at"])


def test_nan_loss_rolls_back_once_halves_the_lr_and_completes(tmp_path):
    result = train(tmp_path, "--resume", "nan", "--set", "faults.nan_step=7")

    assert result.exit_code == 0, result.output
    data = run_json(tmp_path, "nan")
    assert data["status"] == "SUCCEEDED"
    assert data["rollbacks"] == 1
    assert data["rollback_history"][0]["lr"] == pytest.approx(1e-4)
    (incident,) = incidents(tmp_path, "nan")
    assert incident["severity"] == "warn"
    assert incident["triggers"][0]["kind"] == "NonFiniteLoss"


def test_persistent_spike_fails_the_run_with_a_critical_incident_and_exit_3(tmp_path):
    result = train(
        tmp_path,
        "--resume",
        "spike",
        "--set",
        "faults.spike_start=12",
        "--set",
        "train.max_steps=80",
        "--set",
        "observability.github_issues=true",
    )

    assert result.exit_code == 3, result.output
    assert "FAILED" in result.stdout
    data = run_json(tmp_path, "spike")
    assert data["status"] == "FAILED"
    assert data["rollbacks"] == 3
    reports = incidents(tmp_path, "spike")
    assert [report["severity"] for report in reports] == ["warn", "warn", "warn", "critical"]
    issues = [call for call in gh_calls(tmp_path) if call.startswith("issue create")]
    assert len(issues) == 4
    assert all("--label needs-triage" in call for call in issues)


def test_out_of_memory_halves_the_batch_once(tmp_path):
    result = train(tmp_path, "--resume", "oom", "--set", "faults.oom_step=3")

    assert result.exit_code == 0, result.output
    assert run_json(tmp_path, "oom")["oom_fallbacks"] == [{"step": 3, "batch": 1, "grad_accum": 8}]


def test_fatal_error_fails_the_run_and_exits_3(tmp_path):
    # Out of memory again at half the batch is fatal.
    result = train(
        tmp_path,
        "--resume",
        "fatal",
        "--set",
        "faults.oom_step=3",
        "--set",
        "faults.oom_threshold=0",
    )

    assert result.exit_code == 3, result.output
    assert "FAILED" in result.stderr and "out of memory" in result.stderr
    assert run_json(tmp_path, "fatal")["status"] == "FAILED"
    (incident,) = incidents(tmp_path, "fatal")
    assert incident["severity"] == "critical"


def test_error_before_a_run_exists_exits_1(tmp_path):
    # Without the cloud extra, an S3 Checkpoint store cannot be opened.
    result = train(tmp_path, "--resume", "early", "--set", "checkpoint.uri=s3://bucket/ckpt")

    assert result.exit_code == 1, result.output
    assert "s3fs" in result.stderr
    assert not (tmp_path / "runs" / "early" / "run.json").exists()


def test_corrupt_latest_checkpoint_falls_back_to_the_previous_one(tmp_path):
    result = train(
        tmp_path,
        "--resume",
        "corrupt",
        "--set",
        "faults.corrupt_step=10",
        "--set",
        "faults.nan_step=7",
    )

    assert result.exit_code == 0, result.output
    (incident,) = incidents(tmp_path, "corrupt")
    assert incident["rollback_history"][0]["restored_step"] == 5


@pytest.mark.parametrize(
    "args",
    [
        ["--set", "train.lr=-1"],
        ["--set", "train.unknown_field=1"],
        ["--set", "not-an-override"],
        ["--model", "no-such-model"],
        ["--resume", "../escape"],
    ],
)
def test_invalid_config_exits_with_code_2_before_any_work(tmp_path, args):
    result = train(tmp_path, *args)

    assert result.exit_code == 2, result.output
    assert "Config error" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_interrupted_run_resumes_from_its_latest_checkpoint(tmp_path):
    # The fault plan interrupts the Run like Ctrl-C or a lost Colab runtime after 13 steps.
    args = ["--resume", "interrupted", "--set", "faults.interrupt_after_steps=13"]
    first = train(tmp_path, *args)

    assert first.exit_code == 1, first.output
    assert "--resume interrupted" in first.stderr
    assert run_json(tmp_path, "interrupted")["status"] == "INTERRUPTED"

    result = train(tmp_path, *args)

    assert result.exit_code == 0, result.output
    data = run_json(tmp_path, "interrupted")
    assert data["status"] == "SUCCEEDED"
    assert data["resumed_from_step"] == 10


def test_secrets_never_appear_in_any_output(tmp_path, monkeypatch):
    secret = "s3cr3t-value-0123456789"
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setenv("GH_TOKEN", "ghp_abcdefghijklmnopqrstuvwxyz0123")

    trained = train(
        tmp_path,
        "--resume",
        "secrets",
        "--set",
        "faults.nan_step=7",
        "--set",
        "observability.exporter=memory",
        "--set",
        "observability.github_issues=true",
    )
    rejected = train(tmp_path, "--model", secret)

    assert trained.exit_code == 0, trained.output
    assert rejected.exit_code == 2
    outputs = [trained.output, rejected.output, *gh_calls(tmp_path)]
    outputs += [path.read_text() for path in (tmp_path / "runs").rglob("*") if path.is_file()]
    spans = obs.memory_exporter().spans.get_finished_spans()
    outputs += [span.to_json() for span in spans]
    assert incidents(tmp_path, "secrets")
    for text in outputs:
        assert secret not in text
        assert "ghp_" not in text


def run_command(tmp_path, command, run_id, *args):
    return runner.invoke(
        app,
        [
            command,
            "--run",
            run_id,
            "--backend",
            "mock",
            "--runs-dir",
            str(tmp_path / "runs"),
            *args,
        ],
    )


def test_export_writes_the_adapter_and_a_manifest_after_a_passing_gate(tmp_path):
    assert train(tmp_path, "--resume", "ok").exit_code == 0

    result = run_command(tmp_path, "export", "ok")

    assert result.exit_code == 0, result.output
    export = run_json(tmp_path, "ok")["export"]
    assert export["status"] == "EXPORTED"
    assert export["kind"] == "lora"
    manifest = json.loads((tmp_path / "runs/ok/exports/lora/export-manifest.json").read_text())
    assert manifest["run_id"] == "ok"
    assert set(manifest["files"]) == {"adapter.json"}


def test_failing_evaluation_gate_marks_the_run_degraded_and_blocks_export(tmp_path):
    trained = train(tmp_path, "--resume", "weak", "--set", "gate.min_exact_match=0.9")
    assert trained.exit_code == 3, trained.output
    assert run_json(tmp_path, "weak")["status"] == "DEGRADED"

    result = run_command(tmp_path, "export", "weak")

    assert result.exit_code == 3, result.output
    assert "exact_match" in result.stderr
    assert run_json(tmp_path, "weak")["export"]["status"] == "REFUSED"
    assert not (tmp_path / "runs/weak/exports/lora").exists()


def test_export_cannot_loosen_the_evaluation_gate(tmp_path):
    train(tmp_path, "--resume", "weak", "--set", "gate.min_exact_match=0.9")

    result = run_command(tmp_path, "export", "weak", "--set", "gate.min_exact_match=0")

    assert result.exit_code == 2, result.output
    assert not (tmp_path / "runs/weak/exports/lora").exists()


def test_export_of_a_failed_run_is_refused(tmp_path):
    train(
        tmp_path,
        "--resume",
        "failed",
        "--set",
        "faults.spike_start=12",
        "--set",
        "train.max_steps=80",
    )

    result = run_command(tmp_path, "export", "failed")

    assert result.exit_code == 3, result.output
    assert "FAILED" in result.stderr


def test_export_kind_and_quantization_can_be_chosen_per_export(tmp_path):
    train(tmp_path, "--resume", "ok")

    result = run_command(
        tmp_path, "export", "ok", "--set", "export.kind=gguf", "--set", "export.quantization=q8_0"
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "runs/ok/exports/gguf/model-q8_0.gguf").is_file()


@pytest.mark.parametrize("command", ["export", "eval", "generate", "serve"])
def test_commands_on_an_unknown_run_exit_with_code_2(tmp_path, command):
    result = runner.invoke(app, [command, "--run", "missing", "--runs-dir", str(tmp_path)])

    assert result.exit_code == 2, result.output
    assert "No Run 'missing'" in result.stderr


def test_eval_reports_the_run_metrics_and_gate(tmp_path):
    train(tmp_path, "--resume", "ok")

    result = run_command(tmp_path, "eval", "ok")

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["metrics"] == pytest.approx(run_json(tmp_path, "ok")["final_eval"])
    assert report["gate"] == {"passed": True, "reasons": []}
    assert report["tasks"] == run_json(tmp_path, "ok")["eval_tasks"]
    assert report["tasks"][0]["ids"]


def test_eval_exits_3_when_the_gate_fails(tmp_path):
    train(tmp_path, "--resume", "weak", "--set", "gate.min_exact_match=0.9")

    result = run_command(tmp_path, "eval", "weak")

    assert result.exit_code == 3, result.output
    assert json.loads(result.stdout)["gate"]["passed"] is False


def generate_span():
    (span,) = [
        span
        for span in obs.memory_exporter().spans.get_finished_spans()
        if span.name == "inference.generate"
    ]
    return dict(span.attributes)


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        ("--thinking", {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_new_tokens": 1024}),
        ("--no-thinking", {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 256}),
    ],
)
def test_generate_uses_the_sampling_settings_of_the_thinking_mode(tmp_path, flag, expected):
    train(tmp_path, "--resume", "ok")

    result = run_command(
        tmp_path,
        "generate",
        "ok",
        flag,
        "--prompt",
        "What is 2 + 2?",
        "--set",
        "observability.exporter=memory",
    )

    assert result.exit_code == 0, result.output
    attributes = generate_span()
    assert {key: attributes[key] for key in expected} == pytest.approx(expected)
    assert attributes["thinking"] is (flag == "--thinking")
    assert ("<think>" in result.stdout) is (flag == "--thinking")
    assert result.stdout.rstrip().endswith("What is 2 + 2?")


def test_generate_batch_writes_one_completion_per_prompt(tmp_path):
    source = tmp_path / "prompts.jsonl"
    rows = [{"prompt": "Say hi"}, {"messages": [{"role": "user", "content": "Say bye"}]}]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dest = tmp_path / "out" / "completions.jsonl"

    result = runner.invoke(
        app,
        [
            *("generate", "--model", "qwen3-14b", "--backend", "mock", "--no-thinking"),
            *("--input", str(source), "--output", str(dest)),
        ],
    )

    assert result.exit_code == 0, result.output
    written = [json.loads(line) for line in dest.read_text().splitlines()]
    assert [row["completion"] for row in written] == ["Say hi", "Say bye"]


def test_generate_batch_with_a_malformed_row_exits_2_and_writes_nothing(tmp_path):
    source = tmp_path / "prompts.jsonl"
    source.write_text('{"prompt": "fine"}\n{"neither": true}\n')
    dest = tmp_path / "completions.jsonl"

    result = runner.invoke(
        app,
        [
            *("generate", "--model", "qwen3-14b", "--backend", "mock"),
            *("--input", str(source), "--output", str(dest)),
        ],
    )

    assert result.exit_code == 2, result.output
    assert "line 2" in result.stderr
    assert not dest.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--prompt", "hi"],
        ["--model", "qwen3-14b"],
        ["--model", "qwen3-14b", "--prompt", "hi", "--input", "in.jsonl"],
    ],
)
def test_generate_needs_one_model_source_and_one_prompt_source(tmp_path, args):
    result = runner.invoke(app, ["generate", "--backend", "mock", *args])

    assert result.exit_code == 2, result.output


def test_serve_a_run_serves_its_exported_adapter(tmp_path):
    train(tmp_path, "--resume", "ok")
    run_command(tmp_path, "export", "ok")

    result = runner.invoke(
        app, ["serve", "--run", "ok", "--runs-dir", str(tmp_path / "runs"), "--dry-run"]
    )

    assert result.exit_code == 0, result.output
    command = result.stdout.split()
    assert command[:3] == ["vllm", "serve", "unsloth/Qwen3-14B"]
    assert f"adapter={tmp_path / 'runs/ok/exports/lora'}" in command


def test_serve_a_run_needs_an_export_first(tmp_path):
    train(tmp_path, "--resume", "ok")

    result = runner.invoke(app, ["serve", "--run", "ok", "--runs-dir", str(tmp_path / "runs")])

    assert result.exit_code == 2, result.output
    assert "qwenft export --run ok" in result.stderr


def test_serve_without_the_serve_extra_explains_how_to_install_it():
    result = runner.invoke(app, ["serve", "--model", "qwen3-14b"])

    assert result.exit_code == 1, result.output
    assert "serve extra" in result.stderr
