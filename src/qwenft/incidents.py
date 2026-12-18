"""Local and remote Incident reports for degraded or failed Runs."""

import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Protocol, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from qwenft.config import RunConfig
from qwenft.security import redact_mapping


_Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")]


class Incident(BaseModel):
    """Capture Run details at the point of a Rollback or failure."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, ser_json_inf_nan="strings")
    id: _Id = Field(default_factory=lambda: uuid4().hex)
    run_id: _Id
    severity: Literal["warn", "critical"]
    step: int
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    triggers: list[dict[str, object]]
    rollback_history: list[dict[str, object]]
    metrics_window: list[dict[str, object]]
    checkpoint_used: str | None
    config_hash: str
    git_sha: str | None
    trace_id: str | None
    action_taken: str


def _markdown(data: dict[str, object]) -> str:
    return f"""\
# Incident {data['id']} ({data['severity']})

Run [{data['run_id']}](../run.json) at step {data['step']}

Occurred at {data['occurred_at']}

Action taken — {data['action_taken']}

Checkpoint used — {data['checkpoint_used'] or 'none'}

- Config hash `{data['config_hash']}`
- Git SHA `{data['git_sha'] or 'unknown'}`
- Trace ID `{data['trace_id'] or 'unknown'}`

## Degradation Triggers

```json
{json.dumps(data['triggers'], indent=2)}
```

## Rollback history

```json
{json.dumps(data['rollback_history'], indent=2)}
```

## Metrics window

```json
{json.dumps(data['metrics_window'], indent=2)}
```
"""


class IncidentSink(Protocol):
    name: str

    def send(self, title: str, markdown: Path, report: Path) -> None: ...


class GitHubIssueSink:
    name = "github"

    def _gh(self, *args: str) -> str:
        result = subprocess.run(
            ["gh", *args], capture_output=True, text=True, timeout=30, check=True,
            stdin=subprocess.DEVNULL,
        )
        return result.stdout

    def send(self, title: str, markdown: Path, report: Path) -> None:
        label = "needs-triage"
        names = self._gh("label", "list", "--search", label, "--json", "name", "--jq", ".[].name")
        if label not in names.splitlines():
            self._gh("label", "create", label)
        self._gh("issue", "create", "--label", label, "--title", title, "--body-file", str(markdown))


class IncidentReporter:
    def __init__(self, runs_dir: Path = Path("runs"), sinks: Sequence[IncidentSink] = ()) -> None:
        self.runs_dir = runs_dir
        self.sinks = sinks

    @classmethod
    def from_config(cls, cfg: RunConfig, runs_dir: Path = Path("runs")) -> Self:
        sinks: list[IncidentSink] = []
        if cfg.observability.github_issues:
            sinks.append(GitHubIssueSink())
        return cls(runs_dir, sinks)

    def report(self, incident: Incident) -> None:
        folder = self.runs_dir / incident.run_id / "incidents"
        folder.mkdir(parents=True, exist_ok=True)
        data = redact_mapping(json.loads(incident.model_dump_json()))
        data["reported_at"] = datetime.now(UTC).isoformat()
        data["sink_failures"] = {}
        markdown = folder / f"{incident.id}.md"
        report = folder / f"{incident.id}.json"
        markdown.write_text(_markdown(data), encoding="utf-8")
        report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        title = f"[{data['severity']}] Run {data['run_id']} at step {data['step']} ({data['id']})"
        for sink in self.sinks:
            sink.send(title, markdown, report)
