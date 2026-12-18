"""Degradation Triggers for a single Run."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite
from statistics import mean, pstdev
from typing import Protocol

from qwenft.config import DegradationConfig


@dataclass(frozen=True)
class Trigger:
    """Incident details. Non-finite observations use their string form for JSON."""

    kind: str
    step: int
    observed: float | str
    threshold: float | str
    window_stats: dict[str, int | float | str] = field(default_factory=dict)


class Detector(Protocol):
    def observe_step(self, step: int, loss: float, grad_norm: float) -> Trigger | None:
        return None

    def observe_eval(self, step: int, metrics: Mapping[str, float]) -> Trigger | None:
        return None


class NonFiniteLoss(Detector):
    def observe_step(self, step: int, loss: float, grad_norm: float) -> Trigger | None:
        if not isfinite(loss):
            return Trigger("NonFiniteLoss", step, str(loss), "finite")
        return None


class GradNormExplosion(Detector):
    def __init__(self, config: DegradationConfig) -> None:
        self._limit = config.grad_norm_max

    def observe_step(self, step: int, loss: float, grad_norm: float) -> Trigger | None:
        if not isfinite(grad_norm) or grad_norm > self._limit:
            observed = grad_norm if isfinite(grad_norm) else str(grad_norm)
            return Trigger("GradNormExplosion", step, observed, self._limit)
        return None


class LossSpike(Detector):
    """Compare a streak against the population statistics just before it started."""

    def __init__(self, config: DegradationConfig) -> None:
        self._config = config
        self._window: deque[float] = deque(maxlen=config.spike_window)
        self._streak = 0
        self._mean = self._stddev = 0.0

    def observe_step(self, step: int, loss: float, grad_norm: float) -> Trigger | None:
        if len(self._window) < self._config.spike_window:
            self._window.append(loss)
            return None

        # Keep rolling but freeze the reference during a possible spike. Otherwise
        # the first outlier can inflate the deviation and mask the rest of a plateau.
        if not self._streak:
            self._mean = mean(self._window)
            self._stddev = pstdev(self._window)
        self._window.append(loss)
        threshold = self._mean + self._config.spike_sigma * self._stddev
        self._streak = self._streak + 1 if loss > threshold else 0
        if self._streak < self._config.spike_patience:
            return None
        return Trigger(
            "LossSpike",
            step,
            loss,
            threshold,
            {
                "mean": self._mean,
                "stddev": self._stddev,
                "count": len(self._window),
                "streak": self._streak,
            },
        )


class EvalRegression(Detector):
    def __init__(self, config: DegradationConfig, *, best_eval: float | None = None) -> None:
        self._metric = config.primary_metric
        self._lower_better = self._metric in {"heldout_loss", "perplexity"}
        self._drop_rel = Decimal(str(config.eval_drop_rel))
        if best_eval is not None and not isfinite(best_eval):
            raise ValueError("best_eval must be finite")
        self.best = best_eval

    def observe_eval(self, step: int, metrics: Mapping[str, float]) -> Trigger | None:
        value = metrics[self._metric]
        if not isfinite(value):
            return Trigger("EvalRegression", step, str(value), "finite", {"metric": self._metric})
        best = self.best
        if best is None or (value < best if self._lower_better else value > best):
            self.best = value
            return None

        # Round once at the end so an exact decimal boundary (e.g. 0.57 + 5%)
        # does not become a regression due to floating point arithmetic.
        baseline = Decimal(str(best))
        margin = abs(baseline) * self._drop_rel
        limit = float(baseline + margin if self._lower_better else baseline - margin)
        regressed = value > limit if self._lower_better else value < limit
        if regressed:
            return Trigger(
                "EvalRegression", step, value, limit, {"metric": self._metric, "best": best}
            )
        return None


class DegradationMonitor(Detector):
    def __init__(self, config: DegradationConfig, *, best_eval: float | None = None) -> None:
        self._config = config
        self._eval = EvalRegression(config, best_eval=best_eval)
        self.reset_after_rollback()

    def observe_eval(self, step: int, metrics: Mapping[str, float]) -> Trigger | None:
        return self._eval.observe_eval(step, metrics)

    @property
    def best_eval(self) -> float | None:
        """Best primary metric seen since the Run began, including before resume."""
        return self._eval.best

    def reset_after_rollback(self) -> None:
        """Clear step history while preserving the best evaluation for the Run."""
        self._detectors: tuple[Detector, ...] = (
            NonFiniteLoss(),
            GradNormExplosion(self._config),
            LossSpike(self._config),
        )

    def observe_step(self, step: int, loss: float, grad_norm: float) -> Trigger | None:
        for detector in self._detectors:
            if trigger := detector.observe_step(step, loss, grad_norm):
                return trigger
        return None
