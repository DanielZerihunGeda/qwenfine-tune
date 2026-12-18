import sys

import pytest

from qwenft import observability as obs
from qwenft.config import load_config


def test_default_null_tracker_requires_no_mlflow(tmp_path):
    tracker = obs.make_tracker(load_config("qwen3-14b"), "sample")
    assert isinstance(tracker, obs.NullTracker)
    tracker.log_params({"seed": 1})
    tracker.log_metrics({"train.loss": 1.0}, step=1)
    tracker.log_artifact(tmp_path / "run.json")
    tracker.end("FAILED")
    assert "mlflow" not in sys.modules


def test_mlflow_tracks_redacted_params_metrics_and_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    events = []
    monkeypatch.setitem(
        sys.modules,
        "mlflow",
        SimpleNamespace(
            start_run=lambda run_name: events.append(run_name),
            log_params=lambda params: events.append(params),
            log_metrics=lambda metrics, step: events.append((metrics, step)),
            log_artifact=lambda path: events.append(path),
            end_run=lambda status: events.append(status),
        ),
    )
    cfg = load_config("qwen3-14b", {"observability.tracker": "mlflow"})
    tracker = obs.make_tracker(cfg, "sample")
    tracker.log_params({"seed": 17, "HF_TOKEN": "do-not-upload"})
    tracker.log_metrics({"train.loss": 0.5}, step=8)
    path = tmp_path / "run.json"
    path.write_text("{}")
    tracker.log_artifact(path)
    tracker.end("COMPLETED")
    assert events == [
        "sample",
        {"seed": 17, "HF_TOKEN": "[REDACTED]"},
        ({"train.loss": 0.5}, 8),
        str(path),
        "FINISHED",
    ]


def test_tracker_retries_a_transient_timeout(monkeypatch):
    from types import SimpleNamespace

    attempts = []

    def start_run(run_name):
        attempts.append(run_name)
        if len(attempts) == 1:
            raise TimeoutError("unreachable")

    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(start_run=start_run))
    obs.MLflowTracker("sample")
    assert attempts == ["sample", "sample"]


def test_mlflow_missing_extra_is_actionable(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    cfg = load_config("qwen3-14b", {"observability.tracker": "mlflow"})
    with pytest.raises(RuntimeError, match="tracking"):
        obs.make_tracker(cfg, "sample")
