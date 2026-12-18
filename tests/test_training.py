"""Runs through the library entry point, observed through run.json, Incident reports, the
in-memory telemetry exporter and a fake `gh` on PATH."""

import json
from pathlib import Path
from uuid import uuid4

import pytest

from qwenft import observability as obs
from qwenft.backends import BackendName
from qwenft.config import ConfigError, load_config
from qwenft.training import RunStatus, train


@pytest.fixture(autouse=True)
def local_only(monkeypatch, fake_gh):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    yield
    obs.shutdown()


def config(**overrides):
    return load_config(
        "qwen3-14b",
        {
            "observability.github_issues": False,
            "observability.exporter": "memory",
            "checkpoint.uri": f"memory://ckpt-{uuid4().hex}",
            "train.max_steps": 20,
            "retry.cap_seconds": 0,
            **overrides,
        },
    )


@pytest.fixture
def run(tmp_path):
    """Train with the mock Backend in a temp runs directory."""

    def _run(cfg, *, run_id=None):
        return train(cfg, BackendName.mock, run_id=run_id, runs_dir=tmp_path)

    return _run


def manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "run.json").read_text())


def incidents(run_dir: Path) -> list[dict]:
    folder = run_dir / "incidents"
    if not folder.exists():
        return []
    reports = [json.loads(path.read_text()) for path in folder.glob("*.json")]
    return sorted(reports, key=lambda report: report["occurred_at"])


def spans(name: str) -> list:
    finished = obs.memory_exporter().spans.get_finished_spans()
    return sorted((s for s in finished if s.name == name), key=lambda s: s.start_time)


def completed_steps() -> list:
    return [span for span in spans("train.step") if "step" in span.attributes]


def trained_steps() -> list[int]:
    return [span.attributes["step"] for span in completed_steps()]


def learning_rates() -> list[float]:
    return [span.attributes["train.lr"] for span in completed_steps()]


def counters() -> dict[str, float]:
    data = obs.memory_exporter().metrics.get_metrics_data()
    totals: dict[str, float] = {}
    for resource in data.resource_metrics if data else []:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                if metric.name in {"rollbacks", "incidents"}:
                    totals[metric.name] = sum(p.value for p in metric.data.data_points)
    return totals


def test_clean_run_succeeds(run, tmp_path):
    result = run(config())

    assert result.status is RunStatus.SUCCEEDED
    assert result.run_dir == Path(tmp_path, result.run_id)
    data = manifest(result.run_dir)
    assert data["status"] == "SUCCEEDED"
    assert data["ended_at"] is not None
    assert data["rollbacks"] == 0
    assert data["gate"] == {"passed": True, "reasons": []}
    assert set(data["final_eval"]) >= {"heldout_loss", "perplexity", "exact_match"}
    assert data["best_eval"] == data["final_eval"]["heldout_loss"]
    assert trained_steps() == list(range(1, 21))
    assert incidents(result.run_dir) == []
    assert data["eval_tasks"] == [
        {"dataset": "qwenft/mock", "revision": "builtin", "split": "test", "ids": ["1", "2"]}
    ]


def test_run_traces_steps_evals_and_checkpoints_under_one_root_span(run):
    result = run(config(**{"train.max_steps": 10}))

    finished = obs.memory_exporter().spans.get_finished_spans()
    (root,) = spans("train.run")
    children = [
        span for span in finished if span.parent and span.parent.span_id == root.context.span_id
    ]
    names = [span.name for span in children]
    assert names.count("train.step") == 10
    assert names.count("eval") == 2
    assert names.count("checkpoint") >= 2
    assert {span.context.trace_id for span in finished} == {root.context.trace_id}
    assert manifest(result.run_dir)["trace_id"] == format(root.context.trace_id, "032x")
    first = spans("train.step")[0].attributes
    assert first["step"] == 1
    assert {"train.loss", "train.grad_norm", "train.lr"} <= set(first)


def test_nan_loss_rolls_back_once_halves_lr_and_completes(run, fake_gh):
    cfg = config(**{"faults.nan_step": 7, "train.lr": 2e-4, "observability.github_issues": True})
    result = run(cfg)

    assert result.status is RunStatus.SUCCEEDED
    data = manifest(result.run_dir)
    assert data["status"] == "SUCCEEDED"
    assert data["rollbacks"] == 1
    (incident,) = incidents(result.run_dir)
    assert incident["severity"] == "warn"
    assert incident["step"] == 7
    assert incident["triggers"][0]["kind"] == "NonFiniteLoss"
    assert incident["config_hash"] == cfg.config_hash()
    assert incident["trace_id"] == data["trace_id"]
    assert incident["rollback_history"][0]["restored_step"] == 5
    assert "step 5" in incident["action_taken"]
    assert len(fake_gh.calls("issue create")) == 1
    # Training resumes after the restored step at half the learning rate.
    assert trained_steps() == [*range(1, 8), *range(6, 21)]
    assert learning_rates()[:7] == [2e-4] * 7
    assert set(learning_rates()[7:]) == {1e-4}
    assert len(spans("rollback")) == 1
    assert counters() == {"rollbacks": 1, "incidents": 1}


def test_persistent_spike_fails_the_run_after_three_rollbacks(run, fake_gh):
    cfg = config(
        **{
            "faults.spike_start": 12,
            "train.max_steps": 80,
            "observability.github_issues": True,
        }
    )
    result = run(cfg)

    assert result.status is RunStatus.FAILED
    data = manifest(result.run_dir)
    assert data["status"] == "FAILED"
    assert data["rollbacks"] == 3
    reports = incidents(result.run_dir)
    assert [report["severity"] for report in reports] == ["warn", "warn", "warn", "critical"]
    assert all(report["triggers"][0]["kind"] == "LossSpike" for report in reports)
    assert len(reports[-1]["rollback_history"]) == 3
    assert "failed after 3 Rollbacks" in reports[-1]["action_taken"]
    assert len(fake_gh.calls("issue create")) == 4
    assert max(trained_steps()) < 80


def test_out_of_memory_halves_the_batch_once_and_keeps_the_effective_batch(run):
    cfg = config(**{"faults.oom_step": 3, "train.batch": 2, "train.grad_accum": 4})
    result = run(cfg)

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result.run_dir)["oom_fallbacks"] == [{"step": 3, "batch": 1, "grad_accum": 8}]
    assert trained_steps() == list(range(1, 21))
    assert incidents(result.run_dir) == []


def test_out_of_memory_again_after_the_fallback_fails_the_run(run, tmp_path):
    cfg = config(**{"faults.oom_step": [3, 8], "train.batch": 2, "train.grad_accum": 4})
    with pytest.raises(Exception, match="out of memory"):
        run(cfg, run_id="oom-twice")

    data = manifest(tmp_path / "oom-twice")
    assert data["status"] == "FAILED"
    assert data["oom_fallbacks"] == [{"step": 3, "batch": 1, "grad_accum": 8}]
    (incident,) = incidents(tmp_path / "oom-twice")
    assert incident["severity"] == "critical"
    assert incident["step"] == 7
    assert max(trained_steps()) == 7


def test_interrupted_run_resumes_from_its_latest_checkpoint(run, tmp_path):
    cfg = config(**{"faults.interrupt_after_steps": 13})
    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_id="resumable")
    assert manifest(tmp_path / "resumable")["status"] == "INTERRUPTED"

    result = run(cfg, run_id="resumable")

    assert result.status is RunStatus.SUCCEEDED
    assert trained_steps() == list(range(11, 21))
    data = manifest(result.run_dir)
    assert data["status"] == "SUCCEEDED"
    assert data["resumed_from_step"] == 10


def test_rerunning_a_finished_run_is_a_no_op(run):
    cfg = config()
    first = run(cfg, run_id="finished")
    before = manifest(first.run_dir)

    again = run(cfg, run_id="finished")

    assert again.status is RunStatus.SUCCEEDED
    assert trained_steps() == []
    assert manifest(again.run_dir) == before


def test_resuming_a_run_with_a_different_config_is_refused(run):
    run(config(), run_id="changed")

    with pytest.raises(ConfigError, match="different config"):
        run(config(**{"train.lr": 1e-4}), run_id="changed")


def test_rollback_skips_a_corrupt_latest_checkpoint(run):
    result = run(config(**{"faults.corrupt_step": 10, "faults.nan_step": 12}))

    assert result.status is RunStatus.SUCCEEDED
    (incident,) = incidents(result.run_dir)
    assert incident["rollback_history"][0]["restored_step"] == 5
    assert trained_steps() == [*range(1, 13), *range(6, 21)]


def test_resume_skips_a_corrupt_latest_checkpoint(run):
    cfg = config(**{"faults.corrupt_step": 15, "faults.interrupt_after_steps": 17})
    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_id="corrupt")

    result = run(cfg, run_id="corrupt")

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result.run_dir)["resumed_from_step"] == 10
    assert trained_steps() == list(range(11, 21))


def test_fatal_error_files_a_critical_incident_and_flushes_telemetry(run, tmp_path):
    # A second out-of-memory error at half the batch is fatal.
    cfg = config(**{"faults.oom_step": 4, "faults.oom_threshold": 0})
    with pytest.raises(Exception, match="out of memory"):
        run(cfg, run_id="fatal")

    run_dir = tmp_path / "fatal"
    assert manifest(run_dir)["status"] == "FAILED"
    (incident,) = incidents(run_dir)
    assert incident["severity"] == "critical"
    assert incident["triggers"] == []
    assert "out of memory" in incident["action_taken"]
    (root,) = spans("train.run")
    assert root.status.status_code.name == "ERROR"


def test_incident_report_write_failure_does_not_crash_the_run(run, tmp_path, caplog):
    (tmp_path / "blocked").mkdir()
    (tmp_path / "blocked" / "incidents").write_text("not a directory")

    result = run(config(**{"faults.nan_step": 7}), run_id="blocked")

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result.run_dir)["rollbacks"] == 1
    assert "could not be reported" in caplog.text


def test_slow_incident_delivery_does_not_stall_training(run, tmp_path, fake_gh):
    # A synchronous delivery would make the fake gh wait until it times out.
    fake_gh.install(wait_for=(tmp_path / "slow" / "run.json", '"status": "SUCCEEDED"'))
    cfg = config(**{"faults.nan_step": 7, "observability.github_issues": True})

    result = run(cfg, run_id="slow")

    assert result.status is RunStatus.SUCCEEDED
    assert fake_gh.waited() == "seen"
    assert len(fake_gh.calls("issue create")) == 1


def test_failing_final_evaluation_gate_marks_the_run_degraded(run):
    result = run(config(**{"gate.min_exact_match": 0.9}))

    assert result.status is RunStatus.DEGRADED
    data = manifest(result.run_dir)
    assert data["status"] == "DEGRADED"
    assert data["gate"]["passed"] is False
    assert "exact_match" in data["gate"]["reasons"][0]
    (incident,) = incidents(result.run_dir)
    assert incident["severity"] == "warn"
    assert incident["step"] == 20
    assert "Evaluation Gate failed" in incident["action_taken"]
    assert data["gate"]["reasons"][0] in incident["action_taken"]


@pytest.mark.parametrize("run_id", ["../escape", "a/b", ".hidden", ""])
def test_unsafe_run_ids_are_rejected(run, run_id):
    with pytest.raises(ConfigError, match="run id"):
        run(config(), run_id=run_id)


def test_resume_keeps_rollbacks_and_the_halved_learning_rate(run):
    cfg = config(**{"faults.nan_step": 7, "train.lr": 2e-4, "faults.interrupt_after_steps": 13})
    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_id="rolled-back")

    result = run(cfg, run_id="rolled-back")

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result.run_dir)["rollbacks"] == 1
    assert manifest(result.run_dir)["resumed_from_step"] == 10
    assert set(learning_rates()) == {1e-4}
