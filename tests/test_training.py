import json
import threading
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from qwenft import observability as obs
from qwenft.backends import BackendName
from qwenft.config import ConfigError, load_config
from qwenft.incidents import IncidentReporter
from qwenft.training import RunStatus, train


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    yield
    obs.shutdown()


class FakeSink:
    name = "fake"

    def __init__(self):
        self.titles: list[str] = []

    def send(self, title, markdown, report):
        self.titles.append(title)


class FakeTracker:
    def __init__(self):
        self.metrics: list[tuple[int, dict[str, float]]] = []
        self.ended: str | None = None

    def log_params(self, params):
        pass

    def log_metrics(self, metrics, step):
        self.metrics.append((step, dict(metrics)))

    def log_artifact(self, path):
        pass

    def end(self, status):
        self.ended = status

    def train_steps(self):
        return [step for step, values in self.metrics if "train.loss" in values]

    def lrs(self):
        return [values["train.lr"] for _, values in self.metrics if "train.lr" in values]


def config(**overrides):
    return load_config(
        "qwen3-14b",
        {
            "observability.github_issues": False,
            "observability.exporter": "memory",
            "checkpoint.uri": f"memory://ckpt-{uuid4().hex}",
            "train.max_steps": 20,
            **overrides,
        },
    )


@pytest.fixture
def sink():
    return FakeSink()


@pytest.fixture
def run(tmp_path, sink):
    """Train with the mock Backend, fake sinks and tracker, in a temp runs directory."""

    def _run(cfg, *, run_id=None, tracker=None):
        tracker = tracker or FakeTracker()
        reporter = IncidentReporter(tmp_path, sinks=[sink])
        result = train(
            cfg,
            BackendName.mock,
            run_id=run_id,
            runs_dir=tmp_path,
            reporter=reporter,
            tracker=tracker,
        )
        return result, tracker

    _run.runs_dir = tmp_path
    return _run


def manifest(result) -> dict:
    return json.loads((result.run_dir / "run.json").read_text())


def incidents(result) -> list[dict]:
    folder = result.run_dir / "incidents"
    if not folder.exists():
        return []
    reports = [json.loads(path.read_text()) for path in folder.glob("*.json")]
    return sorted(reports, key=lambda report: report["occurred_at"])


def test_clean_run_succeeds(run, tmp_path):
    result, tracker = run(config())

    assert result.status is RunStatus.SUCCEEDED
    assert result.run_dir == Path(tmp_path, result.run_id)
    data = manifest(result)
    assert data["status"] == "SUCCEEDED"
    assert data["ended_at"] is not None
    assert data["rollbacks"] == 0
    assert data["gate"] == {"passed": True, "reasons": []}
    assert set(data["final_eval"]) >= {"heldout_loss", "perplexity", "exact_match"}
    assert tracker.train_steps() == list(range(1, 21))
    assert tracker.ended == "SUCCEEDED"
    assert incidents(result) == []


def test_run_traces_steps_evals_and_checkpoints_under_one_root_span(run):
    result, _ = run(config(**{"train.max_steps": 10}))

    spans = obs.memory_exporter().spans.get_finished_spans()
    (root,) = [span for span in spans if span.name == "train.run"]
    children = [
        span for span in spans if span.parent and span.parent.span_id == root.context.span_id
    ]
    names = [span.name for span in children]
    assert names.count("train.step") == 10
    assert names.count("eval") == 2
    assert names.count("checkpoint") >= 2
    assert {span.context.trace_id for span in spans} == {root.context.trace_id}
    assert manifest(result)["trace_id"] == format(root.context.trace_id, "032x")


def test_nan_loss_rolls_back_once_halves_lr_and_completes(run, sink):
    cfg = config(**{"faults.nan_step": 7, "train.lr": 2e-4})
    result, tracker = run(cfg)

    assert result.status is RunStatus.SUCCEEDED
    data = manifest(result)
    assert data["status"] == "SUCCEEDED"
    assert data["rollbacks"] == 1
    (incident,) = incidents(result)
    assert incident["severity"] == "warn"
    assert incident["step"] == 7
    assert incident["triggers"][0]["kind"] == "NonFiniteLoss"
    assert incident["config_hash"] == cfg.config_hash()
    assert incident["trace_id"] == data["trace_id"]
    assert incident["rollback_history"][0]["restored_step"] == 5
    assert "step 5" in incident["action_taken"]
    assert len(sink.titles) == 1
    # Training resumes after the restored step at half the learning rate.
    assert tracker.train_steps() == [*range(1, 8), *range(6, 21)]
    assert tracker.lrs()[:6] == [2e-4] * 6
    assert set(tracker.lrs()[7:]) == {1e-4}
    names = [span.name for span in obs.memory_exporter().spans.get_finished_spans()]
    assert names.count("rollback") == 1


def test_persistent_spike_fails_the_run_after_three_rollbacks(run, sink):
    result, tracker = run(config(**{"faults.spike_start": 12, "train.max_steps": 80}))

    assert result.status is RunStatus.FAILED
    data = manifest(result)
    assert data["status"] == "FAILED"
    assert data["rollbacks"] == 3
    reports = incidents(result)
    assert [report["severity"] for report in reports] == ["warn", "warn", "warn", "critical"]
    assert all(report["triggers"][0]["kind"] == "LossSpike" for report in reports)
    assert len(reports[-1]["rollback_history"]) == 3
    assert "failed after 3 Rollbacks" in reports[-1]["action_taken"]
    assert len(sink.titles) == 4
    assert tracker.ended == "FAILED"
    assert max(tracker.train_steps()) < 80


def test_out_of_memory_halves_the_batch_once_and_keeps_the_effective_batch(run):
    cfg = config(**{"faults.oom_step": 3, "train.batch": 2, "train.grad_accum": 4})
    result, tracker = run(cfg)

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result)["oom_fallbacks"] == [{"step": 3, "batch": 1, "grad_accum": 8}]
    assert tracker.train_steps() == list(range(1, 21))
    assert incidents(result) == []


class InterruptingTracker(FakeTracker):
    """Simulate Ctrl-C or a lost runtime once training reaches a step."""

    def __init__(self, at_step):
        super().__init__()
        self.at_step = at_step

    def log_metrics(self, metrics, step):
        super().log_metrics(metrics, step)
        if step == self.at_step:
            raise KeyboardInterrupt


def test_interrupted_run_resumes_from_its_latest_checkpoint(run, tmp_path):
    cfg = config()
    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_id="resumable", tracker=InterruptingTracker(at_step=13))
    interrupted = json.loads((tmp_path / "resumable" / "run.json").read_text())
    assert interrupted["status"] == "INTERRUPTED"

    result, tracker = run(cfg, run_id="resumable")

    assert result.status is RunStatus.SUCCEEDED
    assert tracker.train_steps() == list(range(11, 21))
    data = manifest(result)
    assert data["status"] == "SUCCEEDED"
    assert data["resumed_from_step"] == 10


def test_rerunning_a_finished_run_is_a_no_op(run):
    cfg = config()
    first, _ = run(cfg, run_id="finished")
    before = manifest(first)

    again, tracker = run(cfg, run_id="finished")

    assert again.status is RunStatus.SUCCEEDED
    assert tracker.train_steps() == []
    assert manifest(again) == before


def test_resuming_a_run_with_a_different_config_is_refused(run):
    run(config(), run_id="changed")

    with pytest.raises(ConfigError, match="different config"):
        run(config(**{"train.lr": 1e-4}), run_id="changed")


def test_rollback_skips_a_corrupt_latest_checkpoint(run):
    result, tracker = run(config(**{"faults.corrupt_step": 10, "faults.nan_step": 12}))

    assert result.status is RunStatus.SUCCEEDED
    (incident,) = incidents(result)
    assert incident["rollback_history"][0]["restored_step"] == 5
    assert tracker.train_steps() == [*range(1, 13), *range(6, 21)]


def test_resume_skips_a_corrupt_latest_checkpoint(run):
    cfg = config(**{"faults.corrupt_step": 10})
    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_id="corrupt", tracker=InterruptingTracker(at_step=13))

    result, tracker = run(cfg, run_id="corrupt")

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result)["resumed_from_step"] == 5
    assert tracker.train_steps() == list(range(6, 21))


class BrokenTracker(FakeTracker):
    def log_metrics(self, metrics, step):
        super().log_metrics(metrics, step)
        if step == 4:
            raise ValueError("tracker exploded")


def test_fatal_error_files_a_critical_incident_and_flushes_telemetry(run):
    with pytest.raises(ValueError, match="tracker exploded"):
        run(config(), run_id="fatal", tracker=BrokenTracker())

    result = SimpleNamespace(run_dir=Path(run.runs_dir, "fatal"))
    assert manifest(result)["status"] == "FAILED"
    (incident,) = incidents(result)
    assert incident["severity"] == "critical"
    assert incident["triggers"] == []
    assert "ValueError: tracker exploded" in incident["action_taken"]
    (root,) = [s for s in obs.memory_exporter().spans.get_finished_spans() if s.name == "train.run"]
    assert root.status.status_code.name == "ERROR"


def test_incident_report_write_failure_does_not_crash_the_run(tmp_path, caplog):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("")
    result = train(
        config(**{"faults.nan_step": 7}),
        BackendName.mock,
        runs_dir=tmp_path,
        reporter=IncidentReporter(blocked),
        tracker=FakeTracker(),
    )

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result)["rollbacks"] == 1
    assert "could not be reported" in caplog.text


def test_slow_incident_delivery_does_not_stall_training(tmp_path):
    finished = threading.Event()

    class SlowSink(FakeSink):
        def send(self, title, markdown, report):
            # A synchronous delivery would wait here until the timeout.
            self.saw_training_finish = finished.wait(timeout=5)
            super().send(title, markdown, report)

    class FinishTracker(FakeTracker):
        def log_metrics(self, metrics, step):
            super().log_metrics(metrics, step)
            if step == 20:
                finished.set()

    sink = SlowSink()
    result = train(
        config(**{"faults.nan_step": 7}),
        BackendName.mock,
        runs_dir=tmp_path,
        reporter=IncidentReporter(tmp_path, sinks=[sink]),
        tracker=FinishTracker(),
    )

    assert result.status is RunStatus.SUCCEEDED
    assert sink.saw_training_finish
    assert len(sink.titles) == 1


def test_failing_final_evaluation_gate_marks_the_run_degraded(run):
    result, tracker = run(config(**{"gate.min_exact_match": 0.9}))

    assert result.status is RunStatus.DEGRADED
    data = manifest(result)
    assert data["status"] == "DEGRADED"
    assert data["gate"]["passed"] is False
    assert "exact_match" in data["gate"]["reasons"][0]
    assert tracker.ended == "DEGRADED"


@pytest.mark.parametrize("run_id", ["../escape", "a/b", ".hidden", ""])
def test_unsafe_run_ids_are_rejected(run, run_id):
    with pytest.raises(ConfigError, match="run id"):
        run(config(), run_id=run_id)


def test_rollbacks_and_incidents_are_tracked(run):
    _, tracker = run(config(**{"faults.nan_step": 7}))

    assert (7, {"rollbacks": 1.0, "incidents": 1.0}) in tracker.metrics


def test_resume_keeps_rollbacks_and_the_halved_learning_rate(run):
    cfg = config(**{"faults.nan_step": 7, "train.lr": 2e-4})
    with pytest.raises(KeyboardInterrupt):
        run(cfg, run_id="rolled-back", tracker=InterruptingTracker(at_step=13))

    result, tracker = run(cfg, run_id="rolled-back")

    assert result.status is RunStatus.SUCCEEDED
    assert manifest(result)["rollbacks"] == 1
    assert manifest(result)["resumed_from_step"] == 10
    assert set(tracker.lrs()) == {1e-4}
