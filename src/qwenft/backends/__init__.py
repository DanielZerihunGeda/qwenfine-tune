"""Single-GPU and CPU-only Backends."""

from qwenft.checkpoints import CheckpointStore, StoreSettings
from qwenft.config import RunConfig

from .base import Backend, BackendName, Batch, ExportKind, Messages, StepResult
from .mock import CorruptingCheckpointStore, MockBackend
from .unsloth import UnslothBackend

__all__ = [
    "Backend",
    "BackendName",
    "Batch",
    "ExportKind",
    "Messages",
    "MockBackend",
    "StepResult",
    "UnslothBackend",
    "checkpoint_store",
    "get_backend",
]


def get_backend(name: BackendName, cfg: RunConfig | None = None) -> Backend:
    if name is BackendName.mock:
        return MockBackend(cfg.train, cfg.faults) if cfg else MockBackend()
    return UnslothBackend(cfg.train if cfg else None)


def checkpoint_store(name: BackendName, cfg: RunConfig, run_id: str) -> CheckpointStore:
    """Open the Run's Checkpoint store. The mock Backend also corrupts as its fault plan says."""
    settings = StoreSettings.for_run(cfg, run_id)
    if name is BackendName.mock and cfg.faults.corrupt_step:
        return CorruptingCheckpointStore(settings, corrupt_step=cfg.faults.corrupt_step)
    return CheckpointStore(settings)
