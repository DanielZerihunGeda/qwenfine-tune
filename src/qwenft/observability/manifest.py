"""Run lineage persisted alongside Checkpoints."""

import json
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from importlib import metadata
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, computed_field

from qwenft.config import RunConfig
from qwenft.files import write_text_atomic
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


class RunStatus(StrEnum):
    """DEGRADED: training finished but the final Evaluation Gate failed."""

    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"

    @property
    def finished(self) -> bool:
        """Re-running a Run in a finished state is a no-op."""
        return self in {RunStatus.SUCCEEDED, RunStatus.DEGRADED, RunStatus.FAILED}


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RollbackRecord(_Record):
    trigger: str
    step: int
    restored_step: int
    lr: float
    skipped_window: tuple[int, int]


class OOMFallback(_Record):
    step: int
    batch: int
    grad_accum: int


class GateDecision(_Record):
    passed: bool
    reasons: list[str]


class EvalTaskSet(_Record):
    """The pinned evaluation tasks drawn from one dataset split, by row id."""

    dataset: str
    revision: str
    split: str
    ids: list[str]


class RunManifest(BaseModel):
    """Create inside the Run's root span."""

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
    status: RunStatus = RunStatus.RUNNING
    # Run-level Rollback policy state, kept here so that it survives an interruption.
    rollback_history: list[RollbackRecord] = []
    oom_fallbacks: list[OOMFallback] = []
    skipped_windows: list[tuple[int, int]] = []
    resumed_from_step: int | None = None
    eval_tasks: list[EvalTaskSet] = []
    final_eval: dict[str, float] | None = None
    # The best Checkpoint's degradation.primary_metric, which the final gate compares against.
    best_eval: float | None = None
    gate: GateDecision | None = None
    export: dict[str, JsonValue] | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rollbacks(self) -> int:
        return len(self.rollback_history)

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

    def finish(self, status: RunStatus) -> None:
        self.status = status
        self.ended_at = datetime.now(UTC)
        self.gpu = self.gpu or _gpu()

    def write(self, run_dir: Path) -> None:
        data = redact_mapping(self.model_dump(mode="json"))
        write_text_atomic(run_dir / "run.json", json.dumps(data, indent=2) + "\n")

    @classmethod
    def read(cls, run_dir: Path) -> Self:
        return cls.model_validate_json((run_dir / "run.json").read_bytes())
