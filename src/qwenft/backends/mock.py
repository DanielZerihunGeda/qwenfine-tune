"""CPU-only Backend with reproducible training and injectable faults."""

import json
import random
from pathlib import Path

import fsspec  # type: ignore[import-untyped]
from pydantic import JsonValue

from qwenft.checkpoints import Checkpoint, CheckpointStore, StoreSettings
from qwenft.config import FaultPlan, LoraConfig, ModelConfig, SamplingConfig, TrainConfig
from qwenft.resilience import OOMError

from .base import Batch, ExportKind, Messages, StepResult, microbatches


class MockBackend:
    def __init__(self, train: TrainConfig | None = None, faults: FaultPlan | None = None) -> None:
        self._train = train or TrainConfig()
        self._lr = self._train.lr
        self._step = 0
        self._fault_step = 0
        self._steps_trained = 0
        self._faults = faults or FaultPlan()
        oom = self._faults.oom_step
        self._oom_steps = set(oom if isinstance(oom, list) else [] if oom is None else [oom])
        self._oom_attempted: int | None = None

    def train_step(
        self, batch: Batch, *, microbatch_size: int | None = None, grad_accum: int | None = None
    ) -> StepResult:
        if self._steps_trained == self._faults.interrupt_after_steps:
            raise KeyboardInterrupt
        size = self._train.batch if microbatch_size is None else microbatch_size
        parts = microbatches(batch, size, grad_accum)
        step = self._fault_step + 1
        if step in self._oom_steps and (
            self._oom_attempted != step or len(parts[0]) > self._faults.oom_threshold
        ):
            self._oom_attempted = step
            raise OOMError("CUDA out of memory")
        self._step += 1
        self._fault_step += 1
        self._steps_trained += 1
        noise = random.Random(f"{self._train.seed}:{self._step}")
        loss = self.loss_on(batch) + noise.uniform(-0.01, 0.01)
        start, end = self._faults.spike_start, self._faults.spike_end
        if start is not None and start <= self._step and (end is None or self._step < end):
            # A flat plateau would become the new baseline after a Rollback.
            # Bound the synthetic divergence so prolonged faults stay finite.
            loss += 20 * 3.0 ** ((self._step - start) % 256)
        if self._fault_step == self._faults.nan_step:
            loss = float("nan")
        grad = (
            1000.0 if self._fault_step == self._faults.grad_norm_step else noise.uniform(0.5, 1.5)
        )
        return StepResult(loss, grad, self._lr)

    def loss_on(self, batch: Batch) -> float:
        return 0.5 + 2 / (1 + self._step / 20)

    def set_lr(self, lr: float) -> None:
        self._lr = lr

    def save_adapter(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "adapter.json").write_text(
            json.dumps({"step": self._step, "fault_step": self._fault_step, "lr": self._lr}),
            encoding="utf-8",
        )

    def load_adapter(self, path: Path) -> None:
        state = json.loads((path / "adapter.json").read_text(encoding="utf-8"))
        self._step = state["step"]
        # Rollback restores the adapter, but one-shot faults remain consumed.
        self._fault_step = max(self._fault_step, state["fault_step"])
        self._lr = state["lr"]

    def load(self, model_cfg: ModelConfig) -> None:
        """The CPU mock needs no weights."""

    def prepare_lora(self, lora_cfg: LoraConfig) -> None:
        """The CPU mock needs no LoRA layers."""

    def generate(self, messages: Messages, *, thinking: bool, sampling: SamplingConfig) -> str:
        prefix = "<think>Echo the message.</think>\n" if thinking else ""
        return prefix + messages[-1]["content"]

    def token_counts(
        self, messages: Messages, completion: str, *, thinking: bool
    ) -> tuple[int, int]:
        return sum(len(m["content"].split()) for m in messages), len(completion.split())

    def export(self, kind: ExportKind, path: Path, *, quantization: str = "q4_k_m") -> None:
        if kind == "lora":
            self.save_adapter(path)
            return
        path.mkdir(parents=True, exist_ok=True)
        filename = f"model-{quantization}.gguf" if kind == "gguf" else "model.safetensors"
        (path / filename).write_text(f"Mock {kind}, step {self._step}", encoding="utf-8")


class CorruptingCheckpointStore(CheckpointStore):
    """Corrupt the first Checkpoint saved at corrupt_step once it is published."""

    def __init__(self, settings: StoreSettings, *, corrupt_step: int | None) -> None:
        super().__init__(settings)
        self._corrupt_step = corrupt_step

    def save(
        self,
        step: int,
        src_dir: Path,
        metrics: dict[str, float],
        is_best_candidate: bool = False,
        *,
        state: dict[str, JsonValue] | None = None,
    ) -> Checkpoint:
        ckpt = super().save(step, src_dir, metrics, is_best_candidate, state=state)
        if step == self._corrupt_step:
            self._corrupt_step = None
            with fsspec.open(f"{ckpt.uri}/{min(ckpt.files)}", "wb") as stream:
                stream.write(b"corrupt")
        return ckpt
