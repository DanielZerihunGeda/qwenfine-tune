"""Local and remote Incident reports for degraded or failed Runs."""

import json
import logging
import re
import subprocess
import urllib.request
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from qwenft.config import RetryConfig, RunConfig
from qwenft.degradation import Trigger
from qwenft.resilience import RetryableError, with_retry_policy
from qwenft.security import get_secret, redact, redact_mapping

_log = logging.getLogger(__name__)


_Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")]


class Incident(BaseModel):
    """Capture Run details at the point of a Rollback or failure."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, ser_json_inf_nan="strings")
    id: _Id = Field(default_factory=lambda: uuid4().hex)
    run_id: _Id
    severity: Literal["warn", "critical"]
    step: int
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    triggers: list[Trigger]
    rollback_history: list[dict[str, object]]
    metrics_window: list[dict[str, object]]
    checkpoint_used: str | None
    config_hash: str
    git_sha: str | None
    trace_id: str | None
    action_taken: str


def _markdown(data: dict[str, object]) -> str:
    return f"""\
# Incident {data["id"]} ({data["severity"]})

Run [{data["run_id"]}](../run.json) at step {data["step"]}

Occurred at {data["occurred_at"]}

Action taken — {data["action_taken"]}

Checkpoint used — {data["checkpoint_used"] or "none"}

- Config hash `{data["config_hash"]}`
- Git SHA `{data["git_sha"] or "unknown"}`
- Trace ID `{data["trace_id"] or "unknown"}`

## Degradation Triggers

```json
{json.dumps(data["triggers"], indent=2)}
```

## Rollback history

```json
{json.dumps(data["rollback_history"], indent=2)}
```

## Metrics window

```json
{json.dumps(data["metrics_window"], indent=2)}
```
"""


class IncidentSink(Protocol):
    name: str

    def send(self, title: str, markdown: Path, report: Path) -> None: ...


class SinkUnavailableError(Exception):
    """A sink that cannot deliver for the rest of the Run."""


class GitHubCommandError(Exception):
    """A `gh` command that exited with an error."""


class GitHubTransientError(GitHubCommandError, RetryableError):
    """A `gh` command that timed out or hit a network or server error."""


# gh prints the HTTP status or the network error on stderr.
_TRANSIENT_GH = re.compile(
    r"HTTP (?:429|5\d\d)|timed? ?out|connection (?:reset|refused)|error connecting|"
    r"could not resolve|"
    r"rate limit|temporar",
    re.IGNORECASE,
)


class GitHubIssueSink:
    """Open a `needs-triage` GitHub issue per Incident with the `gh` CLI.

    Disabled for the rest of the Run, with a warning, when `gh` is missing or not
    authenticated. Transient failures are retried with the Resilience backoff policy.
    """

    name = "github"

    def __init__(self, retry: RetryConfig | None = None) -> None:
        self._unavailable: str | None = None
        self._run = with_retry_policy(retry or RetryConfig())(self._gh)

    def _gh(self, *args: str) -> str:
        try:
            result = subprocess.run(
                ["gh", *args],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitHubTransientError(f"gh {' '.join(args[:2])} timed out") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            error = GitHubTransientError if _TRANSIENT_GH.search(detail) else GitHubCommandError
            raise error(f"gh {' '.join(args[:2])} exited {exc.returncode}: {detail}") from exc
        return result.stdout

    def _check_available(self) -> None:
        if self._unavailable is None:
            try:
                self._run("auth", "status")
            except FileNotFoundError:
                self._unavailable = "gh missing"
            except GitHubTransientError:
                raise  # Try again at the next Incident.
            except GitHubCommandError:
                self._unavailable = "gh not authenticated"
            else:
                self._unavailable = ""
            if self._unavailable:
                _log.warning("GitHub Incident issues disabled for this Run: %s", self._unavailable)
        if self._unavailable:
            raise SinkUnavailableError(self._unavailable)

    def send(self, title: str, markdown: Path, report: Path) -> None:
        self._check_available()
        label = "needs-triage"
        names = self._run("label", "list", "--search", label, "--json", "name", "--jq", ".[].name")
        if label not in names.splitlines():
            self._run("label", "create", label)
        self._run(
            "issue", "create", "--label", label, "--title", title, "--body-file", str(markdown)
        )


class WebhookSink:
    """POST the JSON report to the URL held in a secret, such as a chat or paging hook."""

    name = "webhook"

    def __init__(self, url_env: str, *, timeout: float = 10) -> None:
        self._url_env = url_env
        self._timeout = timeout

    def send(self, title: str, markdown: Path, report: Path) -> None:
        # Looking the URL up as a secret makes redaction hide it from any failure text.
        url = get_secret(self._url_env)
        if not url:
            raise SinkUnavailableError(f"{self._url_env} is not set")
        if not url.startswith(("https://", "http://")):
            raise SinkUnavailableError(f"{self._url_env} is not an http(s) URL")
        request = urllib.request.Request(
            url,
            data=report.read_bytes(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self._timeout):
            pass


class IncidentReporter:
    """File Incidents for one Run directory tree: local reports first, then sinks."""

    def __init__(self, runs_dir: Path = Path("runs"), sinks: Sequence[IncidentSink] = ()) -> None:
        self.runs_dir = runs_dir
        self.sinks = sinks

    @classmethod
    def from_config(cls, cfg: RunConfig, runs_dir: Path = Path("runs")) -> Self:
        sinks: list[IncidentSink] = []
        if cfg.observability.github_issues:
            sinks.append(GitHubIssueSink(cfg.retry))
        if cfg.observability.webhook_env:
            sinks.append(WebhookSink(cfg.observability.webhook_env))
        return cls(runs_dir, sinks)

    def report(self, incident: Incident) -> None:
        """Write the redacted Markdown and JSON reports, then deliver to every sink.

        Sink failures are logged and recorded in the JSON report, never raised.
        """
        folder = self.runs_dir / incident.run_id / "incidents"
        folder.mkdir(parents=True, exist_ok=True)
        failures: dict[str, str] = {}
        data = redact_mapping(json.loads(incident.model_dump_json()))
        data["reported_at"] = datetime.now(UTC).isoformat()
        data["sink_failures"] = failures
        markdown = folder / f"{incident.id}.md"
        report = folder / f"{incident.id}.json"
        markdown.write_text(_markdown(data), encoding="utf-8")
        _write_json(report, data)
        title = f"[{data['severity']}] Run {data['run_id']} at step {data['step']} ({data['id']})"
        for sink in self.sinks:
            try:
                sink.send(title, markdown, report)
            except Exception as exc:
                failures[sink.name] = redact(str(exc))
                _log.warning(
                    "Incident %s not delivered to %s: %s",
                    incident.id,
                    sink.name,
                    failures[sink.name],
                )
        if failures:
            _write_json(report, data)


def _write_json(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
