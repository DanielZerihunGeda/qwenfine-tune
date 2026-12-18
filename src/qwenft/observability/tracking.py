"""Run tracking is optional and disabled by default."""

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from qwenft.config import RunConfig
from qwenft.resilience import with_backoff
from qwenft.security import redact, redact_mapping


class Tracker(Protocol):
    def log_params(self, params: Mapping[str, object]) -> None: ...
    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None: ...
    def log_artifact(self, path: Path) -> None: ...
    def end(self, status: str) -> None: ...


class NullTracker:
    def log_params(self, params: Mapping[str, object]) -> None:
        pass

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        pass

    def log_artifact(self, path: Path) -> None:
        pass

    def end(self, status: str) -> None:
        pass


class MLflowTracker:
    """One active MLflow Run. Pass already sanitized files to log_artifact."""

    @with_backoff()
    def __init__(self, run_id: str) -> None:
        try:
            import mlflow
        except ImportError as exc:
            raise RuntimeError("MLflow requires the qwenft [tracking] extra") from exc

        self.mlflow = mlflow
        self.mlflow.start_run(run_name=redact(run_id))

    @with_backoff()
    def log_params(self, params: Mapping[str, object]) -> None:
        self.mlflow.log_params(redact_mapping(params))

    @with_backoff()
    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        self.mlflow.log_metrics(redact_mapping(metrics), step=step)

    @with_backoff()
    def log_artifact(self, path: Path) -> None:
        self.mlflow.log_artifact(str(path))

    @with_backoff()
    def end(self, status: str) -> None:
        self.mlflow.end_run(status="FAILED" if status == "FAILED" else "FINISHED")


def make_tracker(cfg: RunConfig, run_id: str) -> Tracker:
    if cfg.observability.tracker == "mlflow":
        return MLflowTracker(run_id)
    return NullTracker()
