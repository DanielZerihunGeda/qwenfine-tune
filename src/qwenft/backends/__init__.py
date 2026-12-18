"""Single-GPU and CPU-only Backends."""

from qwenft.config import RunConfig

from .base import Backend, Batch, ExportKind, Messages, StepResult
from .mock import CorruptingCheckpointStore, MockBackend
from .unsloth import UnslothBackend

__all__ = [
    "Backend",
    "Batch",
    "CorruptingCheckpointStore",
    "ExportKind",
    "Messages",
    "MockBackend",
    "StepResult",
    "UnslothBackend",
    "get_backend",
]


def get_backend(name: str, cfg: RunConfig | None = None) -> Backend:
    if name == "mock":
        return MockBackend(cfg.train, cfg.faults) if cfg else MockBackend()
    if name == "unsloth":
        return UnslothBackend(cfg.train if cfg else None)
    raise ValueError(f"Unknown Backend {name!r}")
