"""Run lineage persisted alongside Checkpoints."""

import json
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field

from qwenft.config import RunConfig
from qwenft.security import redact_mapping

from .telemetry import current_trace_id


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _gpu() -> str | None:
    # Respect Unsloth's import ordering. Only query torch after the Backend loaded it.
    torch = sys.modules.get("torch")
    try:
        if torch and torch.cuda.is_available():
            return str(torch.cuda.get_device_name())
    except Exception:
        pass
    return None


def _versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in (
        "qwenft",
        "pydantic",
        "opentelemetry-sdk",
        "torch",
        "unsloth",
        "transformers",
        "trl",
        "peft",
        "datasets",
        "mlflow",
        "vllm",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


class RunManifest(BaseModel):
    """Create inside the Run's root span. Retain extension fields across updates."""

    model_config = ConfigDict(extra="allow")
    run_id: str
    model: str
    git_sha: str | None
    git_dirty: bool | None
    config_hash: str
    dataset_fingerprints: dict[str, str]
    versions: dict[str, str | None]
    seed: int
    gpu: str | None
    trace_id: str | None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None
    status: str = "RUNNING"

    @classmethod
    def create(cls, cfg: RunConfig, run_id: str, dataset_fingerprints: Mapping[str, str]) -> Self:
        changes = _git("status", "--porcelain")
        return cls(
            run_id=run_id,
            model=cfg.model.hf_id,
            git_sha=_git("rev-parse", "HEAD"),
            git_dirty=bool(changes) if changes is not None else None,
            config_hash=cfg.config_hash(),
            dataset_fingerprints=dict(dataset_fingerprints),
            versions=_versions(),
            seed=cfg.train.seed,
            gpu=_gpu(),
            trace_id=current_trace_id(),
        )

    def finish(self, status: str) -> None:
        self.status = status
        self.ended_at = datetime.now(UTC)
        self.gpu = self.gpu or _gpu()

    def write(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        pending = run_dir / "run.json.tmp"
        data = redact_mapping(self.model_dump(mode="json"))
        pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        pending.replace(run_dir / "run.json")

    @classmethod
    def read(cls, run_dir: Path) -> Self:
        return cls.model_validate_json((run_dir / "run.json").read_bytes())
