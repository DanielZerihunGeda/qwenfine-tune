import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

import pytest

from qwenft.backends import BackendName, MockBackend, StepResult, get_backend
from qwenft.config import FaultPlan, TrainConfig, load_config
from qwenft.resilience import FatalError, OOMError, oom_fallback


def test_import_backends_without_ml_libraries() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\nfrom qwenft.backends import UnslothBackend\n"
            "assert not {'torch', 'unsloth', 'trl', 'datasets', 'peft'} & sys.modules.keys()",
        ],
        check=True,
    )


MESSAGES = [{"role": "user", "content": "what is two plus two?"}]
BATCH = [{"messages": MESSAGES}] * 8


def test_seeded_training_improves_loss_reproducibly() -> None:
    def curve(seed: int) -> list[StepResult]:
        backend = MockBackend(TrainConfig(seed=seed))
        return [backend.train_step(BATCH) for _ in range(30)]

    steps = curve(3407)
    assert steps == curve(3407)
    assert steps != curve(2407)
    assert 0 < steps[-1].loss < steps[0].loss
    assert all(0 < step.grad_norm < 10 and step.lr == 2e-4 for step in steps)


def test_nan_at_one_step_only() -> None:
    backend = MockBackend(faults=FaultPlan(nan_step=2))
    assert math.isfinite(backend.train_step(BATCH).loss)
    assert math.isnan(backend.train_step(BATCH).loss)
    assert math.isfinite(backend.train_step(BATCH).loss)


def test_gradient_explosion_at_one_step_only() -> None:
    backend = MockBackend(faults=FaultPlan(grad_norm_step=2))
    assert backend.train_step(BATCH).grad_norm < 10
    assert backend.train_step(BATCH).grad_norm > 10
    assert backend.train_step(BATCH).grad_norm < 10


def test_spike_uses_half_open_step_interval() -> None:
    backend = MockBackend(faults=FaultPlan(spike_start=2, spike_end=5))
    first, *spike, last = [backend.train_step(BATCH).loss for _ in range(5)]
    assert max(first, last) < 3
    assert all(loss > 10 for loss in spike)


def test_oom_at_step_above_microbatch_threshold_retries_same_update() -> None:
    backend = MockBackend(faults=FaultPlan(oom_step=2))
    clean = MockBackend()
    assert backend.train_step(BATCH) == clean.train_step(BATCH)
    with pytest.raises(OOMError):
        backend.train_step(BATCH)
    retried = oom_fallback(
        lambda size, count: backend.train_step(BATCH, microbatch_size=size, grad_accum=count), 2, 4
    )
    assert retried == clean.train_step(BATCH)
    assert backend.train_step(BATCH) == clean.train_step(BATCH)


def test_restored_adapter_resumes_training_with_saved_learning_rate(tmp_path: Path) -> None:
    backend = MockBackend()
    backend.train_step(BATCH)
    backend.set_lr(1e-4)
    heldout = backend.loss_on(BATCH)
    backend.save_adapter(tmp_path)
    expected = backend.train_step(BATCH)
    assert expected.lr == 1e-4
    assert backend.loss_on(BATCH) < heldout
    resumed = MockBackend()
    resumed.load_adapter(tmp_path)
    assert resumed.loss_on(BATCH) == heldout
    assert resumed.train_step(BATCH) == expected


def test_rollback_does_not_repeat_transient_faults(tmp_path: Path) -> None:
    backend = MockBackend(faults=FaultPlan(nan_step=1, grad_norm_step=2, oom_step=3))
    backend.save_adapter(tmp_path)
    assert math.isnan(backend.train_step(BATCH).loss)
    assert backend.train_step(BATCH).grad_norm > 10
    with pytest.raises(OOMError):
        backend.train_step(BATCH, microbatch_size=1, grad_accum=8)
    backend.train_step(BATCH, microbatch_size=1, grad_accum=8)
    backend.load_adapter(tmp_path)
    clean = MockBackend()
    for _ in range(3):
        assert backend.train_step(BATCH) == clean.train_step(BATCH)


def test_persistent_spike_still_exceeds_three_sigma_after_rollback(tmp_path: Path) -> None:
    backend = MockBackend(faults=FaultPlan(spike_start=1))
    backend.train_step(BATCH)
    backend.save_adapter(tmp_path)
    backend.train_step(BATCH)
    backend.load_adapter(tmp_path)
    baseline = [backend.train_step(BATCH).loss for _ in range(10)]
    for _ in range(3):
        assert backend.train_step(BATCH).loss > mean(baseline) + 3 * stdev(baseline)


def test_mock_generation_and_token_counts_with_and_without_thinking() -> None:
    cfg = load_config("qwen3-14b", ["train.lr=0.001"])
    backend = get_backend(BackendName.mock, cfg)
    backend.load(cfg.model)
    backend.prepare_lora(cfg.model.lora)
    assert backend.train_step(BATCH).lr == 0.001
    answer = backend.generate(MESSAGES, thinking=False, sampling=cfg.inference.non_thinking)
    assert answer == "what is two plus two?"
    assert backend.token_counts(MESSAGES, answer, thinking=False) == (5, 5)
    thought = backend.generate(MESSAGES, thinking=True, sampling=cfg.inference.thinking)
    assert thought.startswith("<think>") and thought.endswith("</think>\n" + answer)


@pytest.mark.parametrize("kind", ["lora", "merged_16bit", "gguf"])
def test_mock_exports_artifacts(kind: str, tmp_path: Path) -> None:
    backend = MockBackend()
    path = tmp_path / kind
    backend.export(kind, path)
    assert any(file.is_file() and file.stat().st_size for file in path.iterdir())
    if kind == "lora":
        resumed = MockBackend()
        resumed.load_adapter(path)
        assert resumed.train_step(BATCH) == backend.train_step(BATCH)


def test_oom_at_listed_steps_on_their_first_attempt() -> None:
    backend = MockBackend(faults=FaultPlan(oom_step=[1, 3]))
    for step in (1, 2, 3):
        if step in (1, 3):
            with pytest.raises(OOMError):
                backend.train_step(BATCH, microbatch_size=1)
        backend.train_step(BATCH, microbatch_size=1)


def test_oom_with_single_row_exhausts_retry() -> None:
    backend = MockBackend(faults=FaultPlan(oom_step=1, oom_threshold=0))
    with pytest.raises(FatalError):
        oom_fallback(
            lambda size, count: backend.train_step(
                BATCH[:1], microbatch_size=size, grad_accum=count
            ),
            1,
            1,
        )
