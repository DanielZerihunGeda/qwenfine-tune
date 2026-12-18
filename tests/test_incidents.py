import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from qwenft.config import load_config
from qwenft.degradation import Trigger
from qwenft.incidents import Incident, IncidentReporter

LEAKED = "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"


@pytest.fixture
def webhook():
    """A local HTTP listener that records POSTs and answers with a chosen status."""
    received: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        status = 204

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append({"type": self.headers["Content-Type"], "body": json.loads(body)})
            self.send_response(Handler.status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    server.url = f"http://127.0.0.1:{server.server_port}/hook?token=hooksecret"
    server.received = received
    server.handler = Handler
    yield server
    server.shutdown()
    server.server_close()


def _no_github(name="qwen3-14b", **overrides):
    return load_config(name, {"observability.github_issues": False, **overrides})


@pytest.fixture
def incident():
    return Incident(
        id="inc-1",
        run_id="run-1",
        severity="warn",
        step=12,
        occurred_at="2026-05-01T12:00:00Z",
        triggers=[
            {
                "kind": "NonFiniteLoss",
                "step": 12,
                "observed": "nan",
                "threshold": "finite",
                "window_stats": {},
            }
        ],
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
    assert data["triggers"] == [
        {
            "kind": "NonFiniteLoss",
            "step": 12,
            "observed": "nan",
            "threshold": "finite",
            "window_stats": {},
        }
    ]
    assert data["metrics_window"] == [{"loss": 0.8}, {"loss": "NaN"}]
    assert data["rollback_history"] == [{"step": 12, "lr": 0.0001}]
    assert data["reported_at"]
    assert data["sink_failures"] == {}
    assert (
        (folder / "inc-1.md").read_text()
        == """\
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
    )


def test_redacts_both_reports_before_serialization(tmp_path, incident, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", 'plain"secret')
    incident.action_taken = 'failed with plain"secret'
    incident.triggers.append(
        Trigger("Probe", 12, "ghp_example0123456789abcdefghij", "finite", {"GH_TOKEN": "private"})
    )
    IncidentReporter(tmp_path).report(incident)
    for ext in ["json", "md"]:
        report = (tmp_path / "run-1" / "incidents" / f"inc-1.{ext}").read_text()
        assert "failed with [REDACTED]" in report
        assert (
            "secret" not in report
            and "ghp_example0123456789abcdefghij" not in report
            and "private" not in report
        )


@pytest.mark.parametrize("field", ["id", "run_id"])
def test_ids_cannot_escape_the_run_directory(field, incident):
    with pytest.raises(ValueError, match=field):
        Incident.model_validate({**incident.model_dump(), field: "../outside"})


def _github(**overrides):
    """Deliver to GitHub without waiting between retries."""
    return load_config("qwen3-14b", {"retry.cap_seconds": 0, **overrides})


@pytest.mark.parametrize("label_exists", [True, False])
def test_github_files_saved_report_and_creates_missing_label(
    tmp_path, incident, fake_gh, label_exists
):
    fake_gh.install(labels="needs-triage" if label_exists else "")
    folder = tmp_path / "run-1" / "incidents"
    incident.action_taken = f"failed with {LEAKED}"
    IncidentReporter.from_config(_github(), tmp_path).report(incident)
    labels = [args[2] for args in fake_gh.calls("label create")]
    assert labels == ([] if label_exists else ["needs-triage"])
    [create] = fake_gh.calls("issue create")
    assert create[create.index("--label") + 1] == "needs-triage"
    title = create[create.index("--title") + 1]
    assert "run-1" in title and "warn" in title and "12" in title
    assert LEAKED not in title
    body = Path(create[create.index("--body-file") + 1])
    assert body == folder / "inc-1.md"
    assert LEAKED not in body.read_text()
    assert json.loads((folder / "inc-1.json").read_text())["sink_failures"] == {}


@pytest.mark.parametrize("reason", ["gh missing", "gh not authenticated"])
def test_unavailable_github_warns_and_disables_delivery_for_run(
    tmp_path, incident, fake_gh, caplog, reason
):
    if reason == "gh missing":
        fake_gh.uninstall()
    else:
        fake_gh.install(failures={"auth status": (f"invalid token {LEAKED}", None)})
    reporter = IncidentReporter.from_config(_github(), tmp_path)
    reporter.report(incident)
    incident.id = "inc-2"
    reporter.report(incident)
    assert fake_gh.calls() == ([] if reason == "gh missing" else [["auth", "status"]])
    for filename in ["inc-1.json", "inc-2.json"]:
        failures = json.loads((tmp_path / "run-1" / "incidents" / filename).read_text())[
            "sink_failures"
        ]
        assert failures == {"github": reason}
    assert reason in caplog.text
    assert LEAKED not in caplog.text


def test_github_delivery_failure_is_recorded_and_never_raised(tmp_path, incident, fake_gh, caplog):
    stderr = f"could not create issue: token {LEAKED} lacks scope"
    fake_gh.install(failures={"issue create": (stderr, None)})
    IncidentReporter.from_config(_github(), tmp_path).report(incident)
    report = (tmp_path / "run-1" / "incidents" / "inc-1.json").read_text()
    failure = json.loads(report)["sink_failures"]["github"]
    assert "lacks scope" in failure
    assert LEAKED not in report
    assert "lacks scope" in caplog.text and LEAKED not in caplog.text
    assert len(fake_gh.calls("issue create")) == 1


@pytest.mark.parametrize(
    "transient",
    ["HTTP 502: Bad Gateway", "error connecting to api.github.com"],
    ids=["server error", "network down"],
)
def test_github_retries_transient_failures_with_backoff(tmp_path, incident, fake_gh, transient):
    fake_gh.install(failures={"issue create": (transient, 2)})
    IncidentReporter.from_config(_github(), tmp_path).report(incident)
    assert len(fake_gh.calls("issue create")) == 3
    report = json.loads((tmp_path / "run-1" / "incidents" / "inc-1.json").read_text())
    assert report["sink_failures"] == {}


def test_github_gives_up_after_the_configured_attempts(tmp_path, incident, fake_gh):
    fake_gh.install(failures={"issue create": ("HTTP 503: unavailable", None)})
    cfg = _github(**{"retry.attempts": 4})
    IncidentReporter.from_config(cfg, tmp_path).report(incident)
    assert len(fake_gh.calls("issue create")) == 4
    failures = json.loads((tmp_path / "run-1" / "incidents" / "inc-1.json").read_text())[
        "sink_failures"
    ]
    assert "HTTP 503" in failures["github"]


def test_webhook_is_off_by_default(tmp_path, incident, webhook, monkeypatch):
    monkeypatch.setenv("INCIDENT_WEBHOOK_URL", webhook.url)
    IncidentReporter.from_config(_no_github(), tmp_path).report(incident)
    assert webhook.received == []


def test_webhook_posts_the_redacted_report(tmp_path, incident, webhook, monkeypatch):
    monkeypatch.setenv("INCIDENT_WEBHOOK_URL", webhook.url)
    incident.action_taken = "failed with hf_secret0123456789abcdefghij"
    cfg = _no_github(**{"observability.webhook_env": "INCIDENT_WEBHOOK_URL"})
    IncidentReporter.from_config(cfg, tmp_path).report(incident)
    [post] = webhook.received
    assert post["type"] == "application/json"
    assert post["body"]["id"] == "inc-1" and post["body"]["run_id"] == "run-1"
    assert post["body"]["action_taken"] == "failed with [REDACTED]"
    saved = json.loads((tmp_path / "run-1" / "incidents" / "inc-1.json").read_text())
    assert saved["sink_failures"] == {}


@pytest.mark.parametrize("problem", ["server error", "url unset", "not http"])
def test_webhook_failure_is_recorded_without_leaking_the_url(
    tmp_path, incident, webhook, monkeypatch, problem
):
    if problem == "server error":
        monkeypatch.setenv("INCIDENT_WEBHOOK_URL", webhook.url)
        webhook.handler.status = 400
    elif problem == "not http":
        monkeypatch.setenv("INCIDENT_WEBHOOK_URL", "file:///etc/hooksecret")
    else:
        monkeypatch.delenv("INCIDENT_WEBHOOK_URL", raising=False)
    cfg = _no_github(**{"observability.webhook_env": "INCIDENT_WEBHOOK_URL"})
    IncidentReporter.from_config(cfg, tmp_path).report(incident)
    report = (tmp_path / "run-1" / "incidents" / "inc-1.json").read_text()
    assert json.loads(report)["sink_failures"]["webhook"]
    assert "hooksecret" not in report


def test_reports_triggers_from_the_degradation_monitor(tmp_path, incident):
    spike = Trigger("LossSpike", 40, 9.5, 3.0, {"mean": 1.2, "stddev": "inf"})
    incident = Incident.model_validate({**incident.model_dump(), "triggers": [spike]})
    IncidentReporter(tmp_path).report(incident)
    data = json.loads((tmp_path / "run-1" / "incidents" / "inc-1.json").read_text())
    assert data["triggers"] == [
        {
            "kind": "LossSpike",
            "step": 40,
            "observed": 9.5,
            "threshold": 3.0,
            "window_stats": {"mean": 1.2, "stddev": "inf"},
        }
    ]
