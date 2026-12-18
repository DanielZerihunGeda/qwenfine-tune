"""Export a Run's model once its final Evaluation Gate passes."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Protocol

from pydantic import JsonValue

from qwenft.backends import Backend
from qwenft.config import RunConfig
from qwenft.evaluation import EvalResult, EvaluationGate
from qwenft.files import atomic_dir
from qwenft.observability import NullTracker, RunManifest, Tracker, traced
from qwenft.resilience import FatalError, with_retry_policy
from qwenft.security import get_secret

MANIFEST = "export-manifest.json"


class ExportStatus(StrEnum):
    EXPORTED = "EXPORTED"
    REFUSED = "REFUSED"
    FAILED = "FAILED"


class ExportRefusedError(Exception):
    """The final Evaluation Gate did not pass, so nothing was exported."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("Export refused: " + "; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class ExportResult:
    kind: str
    path: Path
    files: dict[str, str]
    pushed_to: str | None = None


class HubClient(Protocol):
    """The subset of huggingface_hub.HfApi used to publish an export."""

    def create_repo(self, repo_id: str, *, token: str, private: bool, exist_ok: bool) -> object: ...
    def upload_folder(
        self, *, repo_id: str, folder_path: str, token: str, commit_message: str
    ) -> object: ...


def _hf_api() -> HubClient:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise FatalError("Pushing to the HF Hub requires the qwenft [gpu] extra") from exc
    api: HubClient = HfApi()
    return api


def _record(run_dir: Path, outcome: dict[str, JsonValue]) -> None:
    manifest = RunManifest.read(run_dir)
    manifest.export = outcome
    manifest.write(run_dir)


def _digest(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@traced("export")
def export_run(
    run_dir: Path,
    backend: Backend,
    cfg: RunConfig,
    eval_result: EvalResult,
    *,
    tracker: Tracker | None = None,
    hub: HubClient | None = None,
) -> ExportResult:
    """Export with the Backend into run_dir/exports/<kind>, or raise ExportRefusedError.

    The gate is cfg.gate, so pass the config the Run was trained with. The outcome is
    recorded under "export" in run.json and sent to the tracker. When export.push_to_hub
    is set, the export, manifest included, is then uploaded to a private HF Hub repository
    with the HF_TOKEN secret, retried as cfg.retry says.
    """
    tracker = tracker or NullTracker()
    export_cfg = cfg.export
    kind = export_cfg.kind
    run = RunManifest.read(run_dir)
    gate = EvaluationGate(cfg.gate, cfg.degradation)
    decision = gate.check(eval_result, best_eval=run.best_eval)
    if not decision.passed:
        refused: list[JsonValue] = list(decision.reasons)
        _record(run_dir, {"status": ExportStatus.REFUSED, "kind": kind, "reasons": refused})
        tracker.log_params({"export.status": ExportStatus.REFUSED, "export.kind": kind})
        raise ExportRefusedError(decision.reasons)
    repo_id = export_cfg.repo_id if export_cfg.push_to_hub else None
    token = get_secret("HF_TOKEN") if repo_id else None
    if repo_id and not token:
        raise FatalError("Set HF_TOKEN to push the export to the HF Hub")
    client = (hub or _hf_api()) if repo_id else None

    dest = run_dir / "exports" / kind
    methods = export_cfg.quantization
    methods = list(dict.fromkeys([methods] if isinstance(methods, str) else methods))
    with atomic_dir(dest, overwrite=True) as pending:
        if kind == "gguf":
            for method in methods:
                backend.export(kind, pending, quantization=method)
        else:
            backend.export(kind, pending)
        files = {
            path.relative_to(pending).as_posix(): _digest(path)
            for path in sorted(pending.rglob("*"))
            if path.is_file()
        }
        manifest = {
            "kind": kind,
            "quantization": methods if kind == "gguf" else None,
            "run_id": run.run_id,
            "config_hash": run.config_hash,
            "metrics": eval_result.metrics(),
            "created_at": datetime.now(UTC).isoformat(),
            "files": files,
        }
        (pending / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    outcome: dict[str, JsonValue] = {
        "status": ExportStatus.EXPORTED,
        "kind": kind,
        "path": str(dest),
        "files": {name: digest for name, digest in files.items()},
        "pushed_to": None,
    }
    # Record the local export first, so a failed push still leaves it in run.json.
    _record(run_dir, outcome)
    tracker.log_params({"export.status": ExportStatus.EXPORTED, "export.kind": kind})
    tracker.log_artifact(dest / MANIFEST)
    if client and repo_id and token:
        retry = with_retry_policy(cfg.retry)
        # Repositories start private, so nothing is published by accident.
        retry(client.create_repo)(repo_id, token=token, private=True, exist_ok=True)
        retry(client.upload_folder)(
            repo_id=repo_id,
            folder_path=str(dest),
            token=token,
            commit_message=f"Export {kind} from Run {run.run_id}",
        )
        _record(run_dir, {**outcome, "pushed_to": repo_id})
    return ExportResult(kind, dest, files, repo_id)
