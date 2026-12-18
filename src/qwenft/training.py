"""The training orchestrator: owns a Run's lifecycle from start or resume to its final status."""

import logging
import re
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from pydantic import JsonValue

from qwenft.backends import (
    Backend,
    Batch,
    CorruptingCheckpointStore,
    StepResult,
    get_backend,
)
from qwenft.checkpoints import Checkpoint, CheckpointStore
from qwenft.config import ConfigError, RunConfig
from qwenft.data import BatchIterator, Record, fingerprint, load_data
from qwenft.degradation import DegradationMonitor, Trigger
from qwenft.evaluation import EvalResult, EvaluationGate, Task, evaluate, load_task_set
from qwenft.incidents import Incident, IncidentReporter
from qwenft.observability import (
    RunManifest,
    Tracker,
    current_trace_id,
    make_tracker,
    record_metrics,
    setup_telemetry,
    shutdown,
    traced,
)
from qwenft.resilience import FatalError, oom_fallback

_log = logging.getLogger(__name__)

CONFIG_FILE = "config.json"

Evaluator = Callable[[Backend, RunConfig, Batch, Sequence[Task]], EvalResult]


class RunStatus(StrEnum):
    """DEGRADED: training finished but the final Evaluation Gate failed."""

    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    DEGRADED = "DEGRADED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


# Re-running a Run in one of these states is a no-op.
_FINISHED = {RunStatus.SUCCEEDED, RunStatus.DEGRADED, RunStatus.FAILED}


@dataclass(frozen=True)
class RunData:
    train: Sequence[Record]
    heldout: Sequence[Record]
    tasks: Sequence[Task]

    @classmethod
    def load(cls, cfg: RunConfig, *, mock: bool = False) -> "RunData":
        train, heldout = load_data(cfg.data, mock=mock)
        return cls(train, heldout, load_task_set(mock=mock))

    def fingerprints(self) -> dict[str, str]:
        return {"train": fingerprint(self.train), "heldout": fingerprint(self.heldout)}


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    status: RunStatus
    run_dir: Path


class Trainer:
    """Run one Run to its final status on an already constructed Backend.

    run.json holds the Run-level policy state (Rollbacks, skipped data windows) so that
    it survives an interruption. Each Checkpoint holds the data position and best eval.
    """

    def __init__(
        self,
        cfg: RunConfig,
        backend: Backend,
        data: RunData,
        store: CheckpointStore,
        *,
        run_id: str,
        runs_dir: Path = Path("runs"),
        reporter: IncidentReporter | None = None,
        tracker: Tracker | None = None,
        evaluator: Evaluator = evaluate,
    ) -> None:
        self.cfg = cfg
        self.backend = backend
        self.data = data
        self.store = store
        self.run_id = run_id
        self.run_dir = runs_dir / run_id
        self.reporter = reporter or IncidentReporter.from_config(cfg, runs_dir)
        self.tracker = tracker or make_tracker(cfg, run_id)
        self.evaluator = evaluator
        self.monitor = DegradationMonitor(cfg.degradation)
        train = cfg.train
        self._step = 0
        self._batch = train.batch
        self._grad_accum = train.grad_accum
        self._history: list[dict[str, object]] = []
        self._oom_fallbacks: list[dict[str, int]] = []
        self._skipped: list[tuple[int, int]] = []
        self._incidents = 0
        self._window: deque[dict[str, object]] = deque(
            maxlen=cfg.degradation.spike_window + cfg.degradation.spike_patience
        )
        self._batches = BatchIterator(data.train, train.batch * train.grad_accum)
        self._deliveries: ThreadPoolExecutor | None = None

    @property
    def _lr(self) -> float:
        return self.cfg.train.lr * 0.5 ** len(self._history)

    def run(self) -> RunStatus:
        setup_telemetry(self.cfg, self.run_id)
        status = RunStatus.FAILED
        # Deliver Incidents in the background so a failing sink's backoff never stalls training.
        self._deliveries = ThreadPoolExecutor(max_workers=1, thread_name_prefix="incidents")
        try:
            with traced("train.run"):
                status = self._run()
        finally:
            try:
                self._deliveries.shutdown(wait=True)
                self.tracker.end(status)
            finally:
                shutdown()
        return status

    def _run(self) -> RunStatus:
        previous = self._previous_manifest()
        if previous is not None and previous.status in _FINISHED:
            _log.info("Run %s already finished with status %s", self.run_id, previous.status)
            return RunStatus(previous.status)
        if previous is None:
            self.manifest = RunManifest.create(self.cfg, self.run_id, self.data.fingerprints())
            self._write_config()
        else:
            self._continue(previous)
        self._write_manifest()
        try:
            return self._train(resume=previous is not None)
        except Exception as exc:
            try:
                action = f"Run failed: {type(exc).__name__}: {exc}"
                self._file_incident("critical", None, None, action)
                self._finish(RunStatus.FAILED)
            except Exception:
                _log.exception("Could not record the failure of Run %s", self.run_id)
            raise
        except BaseException:
            self._finish(RunStatus.INTERRUPTED)
            raise

    def _write_config(self) -> None:
        """Record the Run config so that later commands can rebuild the Run.

        Kept apart from run.json, whose token redaction would rewrite field names such as
        hf_id. Secrets never live in the config, and run.json's config_hash verifies it.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        pending = self.run_dir / "config.json.tmp"
        pending.write_text(self.cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")
        pending.replace(self.run_dir / CONFIG_FILE)

    def _previous_manifest(self) -> RunManifest | None:
        if not (self.run_dir / "run.json").exists():
            return None
        manifest = RunManifest.read(self.run_dir)
        if manifest.config_hash != self.cfg.config_hash():
            raise ConfigError(f"Run {self.run_id} was started with a different config")
        if manifest.dataset_fingerprints != self.data.fingerprints():
            raise ConfigError(f"Run {self.run_id} was started with different data")
        return manifest

    def _train(self, *, resume: bool) -> RunStatus:
        self.backend.load(self.cfg.model)
        self.backend.prepare_lora(self.cfg.model.lora)
        ckpt = self.store.latest_good() if resume else None
        if ckpt is None:
            self.backend.set_lr(self._lr)
            self._checkpoint({})
        else:
            self._resume(ckpt)
            for start, end in self._skipped:
                self._batches.skip_window(start, end)
        result: EvalResult | None = None
        max_steps = self.cfg.train.max_steps
        while self._step < max_steps:
            trigger = self._train_step()
            last = self._step == max_steps
            best = self.monitor.best_eval
            if trigger is None and (last or self._step % self.cfg.train.eval_every == 0):
                result = self._evaluate()
                trigger = self.monitor.observe_eval(self._step, result.metrics())
            if trigger is not None:
                if not self._rollback(trigger):
                    return self._finish(RunStatus.FAILED)
                result = None
                continue
            if last or self._step % self.cfg.train.checkpoint_every == 0:
                self._checkpoint(
                    result.metrics() if result else {}, best=self.monitor.best_eval != best
                )
        if result is None:  # Resumed from the final Checkpoint.
            result = self._evaluate()
        gate = EvaluationGate(self.cfg.gate).check(result)
        setattr(self.manifest, "final_eval", result.metrics())  # noqa: B010
        setattr(self.manifest, "gate", {"passed": gate.passed, "reasons": gate.reasons})  # noqa: B010
        return self._finish(RunStatus.SUCCEEDED if gate.passed else RunStatus.DEGRADED)

    def _continue(self, previous: RunManifest) -> None:
        """Take over an unfinished Run's manifest and its recorded policy state."""
        self.manifest = previous
        extra = previous.model_extra or {}
        self._history = list(extra.get("rollback_history", []))
        self._oom_fallbacks = list(extra.get("oom_fallbacks", []))
        if self._oom_fallbacks:
            last = self._oom_fallbacks[-1]
            self._batch, self._grad_accum = last["batch"], last["grad_accum"]
        self._skipped = [(int(start), int(end)) for start, end in extra.get("skipped_windows", [])]
        previous.status = RunStatus.RUNNING
        previous.ended_at = None
        previous.trace_id = current_trace_id()

    def _resume(self, ckpt: Checkpoint) -> None:
        self._restore(ckpt)
        self.backend.set_lr(self._lr)
        best = ckpt.state.get("best_eval")
        self.monitor = DegradationMonitor(
            self.cfg.degradation, best_eval=best if isinstance(best, float) else None
        )
        setattr(self.manifest, "resumed_from_step", ckpt.step)  # noqa: B010
        self._write_manifest()
        _log.info("Run %s resumed from the Checkpoint at step %d", self.run_id, ckpt.step)

    def _finish(self, status: RunStatus) -> RunStatus:
        self.manifest.finish(status)
        self._write_manifest()
        return status

    def _write_manifest(self) -> None:
        setattr(self.manifest, "rollbacks", len(self._history))  # noqa: B010
        setattr(self.manifest, "rollback_history", self._history)  # noqa: B010
        setattr(self.manifest, "oom_fallbacks", self._oom_fallbacks)  # noqa: B010
        setattr(self.manifest, "skipped_windows", self._skipped)  # noqa: B010
        self.manifest.write(self.run_dir)

    def _train_step(self) -> Trigger | None:
        rows = next(self._batches)
        used: list[tuple[int, int]] = []

        def step(batch: int, grad_accum: int) -> StepResult:
            outcome = self.backend.train_step(rows, microbatch_size=batch, grad_accum=grad_accum)
            used.append((batch, grad_accum))
            return outcome

        with traced("train.step"):
            result = oom_fallback(step, self._batch, self._grad_accum)
        self._step += 1
        if used[-1] != (self._batch, self._grad_accum):
            self._batch, self._grad_accum = used[-1]
            self._oom_fallbacks.append(
                {"step": self._step, "batch": self._batch, "grad_accum": self._grad_accum}
            )
            _log.warning(
                "CUDA out of memory at step %d: continuing with batch %d and grad_accum %d",
                self._step,
                self._batch,
                self._grad_accum,
            )
            self._write_manifest()
        metrics = {
            "train.loss": result.loss,
            "train.grad_norm": result.grad_norm,
            "train.lr": result.lr,
        }
        record_metrics({k: v for k, v in metrics.items() if isfinite(v)})
        self.tracker.log_metrics(metrics, self._step)
        self._window.append(
            {"step": self._step} | {k: v if isfinite(v) else str(v) for k, v in metrics.items()}
        )
        return self.monitor.observe_step(self._step, result.loss, result.grad_norm)

    def _evaluate(self) -> EvalResult:
        result = self.evaluator(self.backend, self.cfg, self.data.heldout, self.data.tasks)
        self.tracker.log_metrics(
            {f"eval.{key}": value for key, value in result.metrics().items()}, self._step
        )
        return result

    def _checkpoint(self, metrics: dict[str, float], *, best: bool = False) -> None:
        state: dict[str, JsonValue] = {
            "position": self._batches.position,
            "best_eval": self.monitor.best_eval,
        }
        with traced("checkpoint"), TemporaryDirectory() as tmp:
            self.backend.save_adapter(Path(tmp))
            self.store.save(self._step, Path(tmp), metrics, best, state=state)

    def _restore(self, ckpt: Checkpoint) -> None:
        with TemporaryDirectory() as tmp:
            adapter = Path(tmp, "adapter")
            self.store.restore(ckpt, adapter)
            self.backend.load_adapter(adapter)
        position = ckpt.state["position"]
        assert isinstance(position, int)
        self._step = ckpt.step
        self._batches.position = position

    def _rollback(self, trigger: Trigger) -> bool:
        """Restore the latest good Checkpoint, or report False once Rollbacks run out."""
        limit = self.cfg.degradation.max_rollbacks
        if len(self._history) >= limit:
            self._file_incident("critical", trigger, None, f"Run failed after {limit} Rollbacks")
            return False
        with traced("rollback") as span:
            ckpt = self.store.latest_good()
            if ckpt is None:
                raise FatalError("No good Checkpoint to roll back to")
            end = self._batches.position
            self._restore(ckpt)
            window = (self._batches.position, end)
            self._history.append(
                {
                    "trigger": trigger.kind,
                    "step": trigger.step,
                    "restored_step": ckpt.step,
                    "lr": self.cfg.train.lr * 0.5 ** (len(self._history) + 1),
                    "skipped_window": list(window),
                }
            )
            self.backend.set_lr(self._lr)
            self._skipped.append(window)
            self._batches.skip_window(*window)
            self.monitor.reset_after_rollback()
            span.set_attribute("restored_step", ckpt.step)
        record_metrics({"rollbacks": 1})
        self._write_manifest()
        self._file_incident(
            "warn",
            trigger,
            ckpt.uri,
            f"Rollback {len(self._history)} of {limit}: restored the Checkpoint at step "
            f"{ckpt.step}, halved the learning rate to {self._lr:g} and skipped data "
            f"batches {window[0]}-{window[1]}",
        )
        return True

    def _file_incident(
        self,
        severity: Literal["warn", "critical"],
        trigger: Trigger | None,
        checkpoint_used: str | None,
        action: str,
    ) -> None:
        incident = Incident(
            run_id=self.run_id,
            severity=severity,
            step=trigger.step if trigger else self._step,
            triggers=[trigger] if trigger else [],
            rollback_history=list(self._history),
            metrics_window=list(self._window),
            checkpoint_used=checkpoint_used,
            config_hash=self.manifest.config_hash,
            git_sha=self.manifest.git_sha,
            trace_id=current_trace_id(),
            action_taken=action,
        )
        record_metrics({"incidents": 1})
        assert self._deliveries is not None
        self._deliveries.submit(self._deliver, incident)
        self._incidents += 1
        try:
            counts = {"rollbacks": float(len(self._history)), "incidents": float(self._incidents)}
            self.tracker.log_metrics(counts, incident.step)
        except Exception:
            _log.exception("Incident %s could not be tracked", incident.id)

    def _deliver(self, incident: Incident) -> None:
        # The reporter records sink failures itself but lets local write errors through.
        try:
            self.reporter.report(incident)
        except Exception:
            _log.exception("Incident %s could not be reported", incident.id)


_RUN_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def check_run_id(run_id: str) -> str:
    """Return a run id that is safe to use as a directory name, or raise ConfigError."""
    if not _RUN_ID.fullmatch(run_id):
        raise ConfigError(f"Invalid run id {run_id!r}: use letters, digits, '.', '_' or '-'")
    return run_id


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"


def train(
    cfg: RunConfig,
    backend: str = "mock",
    *,
    run_id: str | None = None,
    runs_dir: Path = Path("runs"),
    reporter: IncidentReporter | None = None,
    tracker: Tracker | None = None,
) -> TrainResult:
    """Start a Run, or resume the Run named by run_id, with the named Backend."""
    run_id = new_run_id() if run_id is None else check_run_id(run_id)
    store_type: Callable[..., CheckpointStore] = CheckpointStore
    if backend == "mock" and cfg.faults.corrupt_step:
        store_type = partial(CorruptingCheckpointStore, faults=cfg.faults)
    store = store_type(
        cfg.checkpoint.uri,
        run_id=run_id,
        config_hash=cfg.config_hash(),
        keep_last=cfg.checkpoint.keep_last,
        keep_best=cfg.checkpoint.keep_best,
    )
    data = RunData.load(cfg, mock=backend == "mock")
    trainer = Trainer(
        cfg,
        get_backend(backend, cfg),
        data,
        store,
        run_id=run_id,
        runs_dir=runs_dir,
        reporter=reporter,
        tracker=tracker,
    )
    return TrainResult(run_id, trainer.run(), trainer.run_dir)
