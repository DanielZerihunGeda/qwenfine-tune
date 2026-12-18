"""Training, evaluation and inference on a single Backend."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol

from qwenft.config import LoraConfig, ModelConfig, SamplingConfig

Messages = list[dict[str, str]]
Batch = Sequence[dict[str, Messages]]
ExportKind = Literal["lora", "merged_16bit", "gguf"]


class BackendName(StrEnum):
    """mock runs on CPU with synthetic data and the fault plan; unsloth needs a GPU."""

    mock = "mock"
    unsloth = "unsloth"

    @property
    def synthetic_data(self) -> bool:
        return self is BackendName.mock


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float
    lr: float


class Backend(Protocol):
    def load(self, model_cfg: ModelConfig) -> None: ...
    def prepare_lora(self, lora_cfg: LoraConfig) -> None: ...
    def train_step(
        self, batch: Batch, *, microbatch_size: int | None = None, grad_accum: int | None = None
    ) -> StepResult:
        """Perform one optimizer update over all rows, split into microbatches."""
        ...

    def set_lr(self, lr: float) -> None: ...
    def save_adapter(self, path: Path) -> None: ...
    def load_adapter(self, path: Path) -> None: ...
    def generate(self, messages: Messages, *, thinking: bool, sampling: SamplingConfig) -> str: ...
    def token_counts(
        self, messages: Messages, completion: str, *, thinking: bool
    ) -> tuple[int, int]: ...
    def loss_on(self, batch: Batch) -> float: ...
    def export(self, kind: ExportKind, path: Path, *, quantization: str = "q4_k_m") -> None: ...


def microbatches(batch: Batch, size: int, grad_accum: int | None) -> list[Batch]:
    if not batch or size <= 0:
        raise ValueError("Expected a non-empty batch and positive microbatch size")
    if grad_accum is not None:
        if grad_accum < 1:
            raise ValueError("Expected positive gradient accumulation")
        # A retry with an odd or single-row microbatch cannot halve it exactly.
        # Keep every row and use the actual number of slices for loss scaling.
        size = min(size, (len(batch) + grad_accum - 1) // grad_accum)
    return [batch[i : i + size] for i in range(0, len(batch), size)]
