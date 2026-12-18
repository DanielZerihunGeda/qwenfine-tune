import json
import subprocess
from pathlib import Path

import pytest

from qwenft.config import load_config
from qwenft.incidents import Incident, IncidentReporter


@pytest.fixture
def incident():
    return Incident(
        id="inc-1",
        run_id="run-1",
        severity="warn",
        step=12,
        occurred_at="2026-05-01T12:00:00Z",
        triggers=[{
            "kind": "NonFiniteLoss", "step": 12, "observed": "nan",
            "threshold": "finite", "window_stats": {},
        }],
        rollback_history=[{"step": 12, "lr": 0.0001}],
        metrics_window=[{"loss": 0.8}, {"loss": float("nan")}],
        checkpoint_used="step-10",
        config_hash="abcd",
        git_sha="1234",
        trace_id="ff00",
        action_taken="Rollback",
    )


def test_local_reports_preserve_rollback_and_lineage(tmp_path, incident):
    IncidentReporter(tmp_path).report(incident)
    folder = tmp_path / "run-1" / "incidents"
    data = json.loads((folder / "inc-1.json").read_text())
    assert data["triggers"] == incident.triggers
    assert data["metrics_window"] == [{"loss": 0.8}, {"loss": "NaN"}]
    assert data["rollback_history"] == [{"step": 12, "lr": 0.0001}]
    assert data["reported_at"]
    assert data["sink_failures"] == {}
    assert (folder / "inc-1.md").read_text() == """\
# Incident inc-1 (warn)

Run [run-1](../run.json) at step 12

Occurred at 2026-05-01T12:00:00Z

Action taken — Rollback

Checkpoint used — step-10

- Config hash `abcd`
- Git SHA `1234`
- Trace ID `ff00`

## Degradation Triggers

```json
[
  {
    "kind": "NonFiniteLoss",
    "step": 12,
    "observed": "nan",
    "threshold": "finite",
    "window_stats": {}
  }
]
```

## Rollback history

```json
[
  {
    "step": 12,
    "lr": 0.0001
  }
]
```

## Metrics window

```json
[
  {
    "loss": 0.8
  },
  {
    "loss": "NaN"
  }
]
```
"""


def test_redacts_both_reports_before_serialization(tmp_path, incident, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", 'plain"secret')
    incident.action_taken = 'failed with plain"secret'
    incident.triggers.append({"detail": "ghp_example", "GH_TOKEN": "private"})
    IncidentReporter(tmp_path).report(incident)
    for ext in ["json", "md"]:
        report = (tmp_path / "run-1" / "incidents" / f"inc-1.{ext}").read_text()
        assert "failed with [REDACTED]" in report
        assert "secret" not in report and "ghp_example" not in report and "private" not in report


@pytest.mark.parametrize("field", ["id", "run_id"])
def test_ids_cannot_escape_the_run_directory(field, incident):
    with pytest.raises(ValueError, match=field):
        Incident.model_validate({**incident.model_dump(), field: "../outside"})


@pytest.mark.parametrize("label_exists", [True, False])
def test_github_files_saved_report_and_creates_missing_label(
    tmp_path, incident, monkeypatch, label_exists
):
    calls = []
    folder = tmp_path / "run-1" / "incidents"

    def run(args, **kwargs):
        calls.append(args)
        output = "needs-triage\n" if args[1:3] == ["label", "list"] and label_exists else ""
        return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")

    incident.action_taken = "failed with hf_secret"
    monkeypatch.setattr(subprocess, "run", run)
    IncidentReporter.from_config(load_config("qwen3-14b"), tmp_path).report(incident)
    labels = [args[3] for args in calls if args[:3] == ["gh", "label", "create"]]
    assert labels == ([] if label_exists else ["needs-triage"])
    [create] = [args for args in calls if args[:3] == ["gh", "issue", "create"]]
    assert create[create.index("--label") + 1] == "needs-triage"
    title = create[create.index("--title") + 1]
    assert "run-1" in title and "warn" in title and "12" in title
    assert "hf_secret" not in title
    body = Path(create[create.index("--body-file") + 1])
    assert body == folder / "inc-1.md"
    assert "hf_secret" not in body.read_text()
    assert json.loads((folder / "inc-1.json").read_text())["sink_failures"] == {}


@pytest.mark.parametrize("reason", ["gh missing", "gh not authenticated"])
def test_unavailable_github_warns_and_disables_delivery_for_run(
    tmp_path, incident, monkeypatch, caplog, reason
):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if reason == "gh missing":
            raise FileNotFoundError("gh")
        raise subprocess.CalledProcessError(1, args, stderr="invalid token ghp_secret")

    monkeypatch.setattr(subprocess, "run", run)
    reporter = IncidentReporter.from_config(load_config("qwen3-14b"), tmp_path)
    reporter.report(incident)
    incident.id = "inc-2"
    reporter.report(incident)
    assert calls == [["gh", "auth", "status"]]
    for filename in ["inc-1.json", "inc-2.json"]:
        failures = json.loads((tmp_path / "run-1" / "incidents" / filename).read_text())["sink_failures"]
        assert failures == {"github": reason}
    assert reason in caplog.text
    assert "ghp_secret" not in caplog.text
