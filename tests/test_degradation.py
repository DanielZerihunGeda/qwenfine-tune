import json
from dataclasses import asdict
from math import inf, nan

import pytest

from qwenft.config import DegradationConfig
from qwenft.degradation import DegradationMonitor


@pytest.mark.parametrize(("loss", "observed"), [(nan, "nan"), (inf, "inf"), (-inf, "-inf")])
def test_nonfinite_loss_immediately_reports_a_json_safe_trigger(loss, observed):
    monitor = DegradationMonitor(DegradationConfig())
    trigger = monitor.observe_step(1, loss, 0.8)

    assert trigger is not None
    incident = json.loads(json.dumps(asdict(trigger), allow_nan=False))
    assert incident["kind"] == "NonFiniteLoss"
    assert incident["step"] == 1
    assert incident["observed"] == observed
    assert incident["threshold"] == "finite"


@pytest.mark.parametrize(
    ("grad", "observed"), [(2.01, 2.01), (nan, "nan"), (inf, "inf"), (-inf, "-inf")]
)
def test_gradient_norm_triggers_only_above_limit_or_when_nonfinite(grad, observed):
    monitor = DegradationMonitor(DegradationConfig(grad_norm_max=2))
    assert monitor.observe_step(1, 1.0, 2.0) is None
    trigger = monitor.observe_step(2, 1.0, grad)

    assert trigger is not None
    assert trigger.kind == "GradNormExplosion"
    assert trigger.step == 2
    assert trigger.threshold == 2
    assert trigger.observed == observed
    json.dumps(asdict(trigger), allow_nan=False)


@pytest.mark.parametrize(
    ("losses", "threshold", "mean", "stddev"),
    [
        ([100, 1, 3, 1, 3, 6, 6, 6], 5, 2, 1),
        ([2, 2, 2, 2, 3, 3, 3], 2, 2, 0),
    ],
)
def test_spike_patience_uses_the_full_window_preceding_the_spike(losses, threshold, mean, stddev):
    monitor = DegradationMonitor(DegradationConfig(spike_window=4, spike_patience=3))
    for step, loss in enumerate(losses[:-1], start=1):
        assert monitor.observe_step(step, loss, 1) is None
    trigger = monitor.observe_step(len(losses), losses[-1], 1)

    assert trigger is not None
    assert trigger.kind == "LossSpike"
    assert trigger.step == len(losses)
    assert trigger.observed == losses[-1]
    assert trigger.threshold == threshold
    assert trigger.window_stats["mean"] == mean
    assert trigger.window_stats["stddev"] == stddev
    assert trigger.window_stats["count"] == 4
    assert trigger.window_stats["streak"] == 3


@pytest.mark.parametrize(
    "losses",
    [
        [2, 4, 5],  # exactly two standard deviations
        [3, 3, 3, 3, 3],  # flat baseline
        [2, 2, 8, 2, 40],  # isolated outliers
        [4 - step * 0.01 + (0.02 if step % 3 else -0.03) for step in range(100)],
    ],
)
def test_ordinary_variations_do_not_trigger(losses):
    monitor = DegradationMonitor(DegradationConfig(spike_window=2, spike_sigma=2, spike_patience=2))
    for step, loss in enumerate(losses, start=1):
        assert monitor.observe_step(step, loss, 1) is None


def test_rollback_forgets_the_spike_window_and_pending_streak():
    monitor = DegradationMonitor(DegradationConfig(spike_window=2, spike_sigma=2, spike_patience=2))
    for step, loss in enumerate([2, 4, 6], start=1):
        assert monitor.observe_step(step, loss, 1) is None

    monitor.reset_after_rollback()
    for step, loss in enumerate([8, 10, 11, 11], start=1):
        assert monitor.observe_step(step, loss, 1) is None


@pytest.mark.parametrize(
    ("metric", "start", "best", "limit", "worse"),
    [
        ("heldout_loss", 3.0, 2.0, 2.1, 2.11),
        ("heldout_loss", 0.8, 0.57, 0.5985, 0.5986),
        ("exact_match", 0.5, 0.55, 0.5225, 0.5224),
        ("perplexity", 40.0, 20.0, 21.0, 21.1),
        ("exact_match", 0.5, 0.8, 0.76, 0.759),
        ("judge_score", -4.0, -2.0, -2.1, -2.11),
        ("heldout_loss", 1.0, 0.0, 0.0, 0.001),
    ],
)
def test_eval_regression_compares_primary_metric_with_best_so_far(
    metric, start, best, limit, worse
):
    monitor = DegradationMonitor(DegradationConfig(primary_metric=metric))
    for step, value in enumerate([start, best, limit], start=1):
        assert monitor.observe_eval(step, {metric: value}) is None

    trigger = monitor.observe_eval(4, {metric: worse})
    assert trigger is not None
    assert trigger.kind == "EvalRegression"
    assert trigger.step == 4
    assert trigger.observed == worse
    assert trigger.threshold == limit
    assert trigger.window_stats == {"metric": metric, "best": best}


def test_resumed_run_keeps_its_best_eval_across_rollback():
    config = DegradationConfig(primary_metric="exact_match", eval_drop_rel=0.10)
    monitor = DegradationMonitor(config, best_eval=0.8)
    assert monitor.observe_eval(15, {"exact_match": 0.73}) is None
    assert monitor.best_eval == 0.8
    assert monitor.observe_eval(20, {"exact_match": 0.9}) is None
    assert monitor.best_eval == 0.9

    monitor.reset_after_rollback()
    trigger = monitor.observe_eval(25, {"exact_match": 0.8})
    assert trigger is not None
    assert trigger.window_stats["best"] == 0.9


@pytest.mark.parametrize("invalid", [nan, inf, -inf])
def test_nonfinite_primary_metric_never_becomes_a_baseline(invalid):
    monitor = DegradationMonitor(DegradationConfig())
    trigger = monitor.observe_eval(5, {"heldout_loss": invalid})

    assert trigger is not None
    assert trigger.kind == "EvalRegression"
    assert trigger.window_stats["metric"] == "heldout_loss"
    assert monitor.best_eval is None
    json.dumps(asdict(trigger), allow_nan=False)


@pytest.mark.parametrize("invalid", [nan, inf, -inf])
def test_resume_rejects_a_nonfinite_best_eval(invalid):
    with pytest.raises(ValueError, match="best_eval"):
        DegradationMonitor(DegradationConfig(), best_eval=invalid)


def test_custom_sigma_with_single_step_patience_requires_strictly_exceeding_threshold():
    config = DegradationConfig(spike_window=2, spike_sigma=2, spike_patience=1)
    monitor = DegradationMonitor(config)
    for step, loss in enumerate([2, 4, 5], start=1):
        assert monitor.observe_step(step, loss, 1) is None

    trigger = monitor.observe_step(4, 5.6, 1)
    assert trigger is not None
    assert trigger.threshold == 5.5
