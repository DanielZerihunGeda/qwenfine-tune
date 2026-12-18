"""Held-out evaluation, reasoning tasks and the Evaluation Gate."""

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from random import Random
from typing import Protocol

from qwenft.backends import Backend, Batch
from qwenft.config import DataConfig, DegradationConfig, GateConfig, RunConfig
from qwenft.degradation import EvalRegression
from qwenft.observability import EvalTaskSet, record_metrics, traced
from qwenft.resilience import with_backoff


def normalize_answer(answer: str) -> str:
    answer = "".join(answer.split())
    if re.fullmatch(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?", answer):
        return re.sub(r"\.0+$", "", answer.replace(",", ""))
    return answer


def extract_answer(response: str) -> str:
    """Extract a normalized final answer, ignoring thinking tokens."""
    final = response.rsplit("</think>", 1)[-1]
    if "<think>" in final:
        return ""
    _, marker, final = final.rpartition("####")
    _, box, contents = final.rpartition(r"\boxed{")
    if box:
        depth = 1
        for i, char in enumerate(contents):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return normalize_answer(contents[:i])
        return ""
    numbers = re.findall(r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)", final)
    return normalize_answer(numbers[0 if marker else -1]) if numbers else ""


@dataclass(frozen=True)
class Task:
    """id is "<dataset>@<revision>/<split>/<row id>"."""

    id: str
    question: str
    answer: str


def task_lineage(tasks: Sequence[Task]) -> list[EvalTaskSet]:
    """Group task ids by dataset, revision and split, in task order."""
    subsets: dict[tuple[str, str, str], list[str]] = {}
    for task in tasks:
        dataset, _, rest = task.id.partition("@")
        revision, split, row = rest.split("/", 2)
        subsets.setdefault((dataset, revision, split), []).append(row)
    return [
        EvalTaskSet(dataset=dataset, revision=revision, split=split, ids=ids)
        for (dataset, revision, split), ids in subsets.items()
    ]


@dataclass(frozen=True)
class EvalResult:
    heldout_loss: float
    perplexity: float
    exact_match: float
    judge_score: float | None = None

    def metrics(self) -> dict[str, float]:
        values = {
            "heldout_loss": self.heldout_loss,
            "perplexity": self.perplexity,
            "exact_match": self.exact_match,
        }
        if self.judge_score is not None:
            values["judge_score"] = self.judge_score
        return values


class Judge(Protocol):
    def score(self, backend: Backend, cfg: RunConfig, heldout: Batch) -> float | None: ...


class NoJudge:
    def score(self, backend: Backend, cfg: RunConfig, heldout: Batch) -> None:
        return None


_NO_JUDGE = NoJudge()


@traced("eval")
def evaluate(
    backend: Backend,
    cfg: RunConfig,
    heldout: Batch,
    task_set: Sequence[Task],
    *,
    judge: Judge = _NO_JUDGE,
) -> EvalResult:
    if not heldout or not task_set:
        raise ValueError("Evaluation requires non-empty held-out data and task set")
    # The Backend streams individual rows and weights the loss by predicted token count.
    loss = backend.loss_on(heldout)
    correct = 0
    for task in task_set:
        response = backend.generate(
            [{"role": "user", "content": task.question}],
            thinking=True,
            sampling=cfg.inference.thinking,
        )
        answer = extract_answer(response)
        if answer and answer == normalize_answer(task.answer):
            correct += 1
    result = EvalResult(
        loss, math.exp(loss), correct / len(task_set), judge.score(backend, cfg, heldout)
    )
    record_metrics({f"eval.{key}": value for key, value in result.metrics().items()})
    return result


_GSM = "openai/gsm8k"
_GSM_REVISION = "740312add88f781978c0658806c59bc2815b9866"
_MATH = "HuggingFaceH4/MATH-500"
_MATH_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
_MOCK = "qwenft/mock@builtin/test"
_Rows = Sequence[Mapping[str, str]]


@with_backoff()
def _test_rows(name: str, revision: str, *config: str) -> _Rows:
    from datasets import load_dataset

    rows: _Rows = load_dataset(name, *config, split="test", revision=revision)
    return rows


def _local_rows(path: Path) -> _Rows:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def load_task_set(config: DataConfig, *, synthetic: bool = False) -> list[Task]:
    """Sample the two pinned test splits, from the Hub or from config.eval_tasks_dir.

    Local copies must hold the pinned revisions' test rows in their original order.
    """
    if synthetic:
        return [
            Task(f"{_MOCK}/1", "Repeat 125.", "125"),
            Task(f"{_MOCK}/2", "What is 3 + 4?", "7"),
        ]
    if config.eval_tasks_dir is not None:
        local = Path(config.eval_tasks_dir)
        gsm, maths = _local_rows(local / "gsm8k.jsonl"), _local_rows(local / "math500.jsonl")
    else:
        gsm = _test_rows(_GSM, _GSM_REVISION, "main")
        maths = _test_rows(_MATH, _MATH_REVISION)
    rng = Random(3407)
    tasks = []
    for i in rng.sample(range(len(gsm)), 100):
        row = gsm[i]
        tasks.append(
            Task(f"{_GSM}@{_GSM_REVISION}/test/{i}", row["question"], extract_answer(row["answer"]))
        )
    for i in rng.sample(range(len(maths)), 100):
        row = maths[i]
        task_id = f"{_MATH}@{_MATH_REVISION}/test/{row['unique_id']}"
        tasks.append(Task(task_id, row["problem"], normalize_answer(row["answer"])))
    return tasks


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: list[str]


@dataclass(frozen=True)
class EvaluationGate:
    thresholds: GateConfig
    degradation: DegradationConfig = field(default_factory=DegradationConfig)

    def check(
        self, result: EvalResult | Mapping[str, object], *, best_eval: float | None = None
    ) -> GateResult:
        """best_eval is the best Checkpoint's primary metric, if any Checkpoint was evaluated."""
        values = result.metrics() if isinstance(result, EvalResult) else result
        reasons = self._limits(values)
        if self.thresholds.fail_on_regression and best_eval is not None:
            reasons += self._regression(values, best_eval)
        return GateResult(not reasons, reasons)

    def _regression(self, values: Mapping[str, object], best_eval: float) -> list[str]:
        """Reuse the eval-regression Degradation Trigger and its eval_drop_rel threshold."""
        metric = self.degradation.primary_metric
        value = values.get(metric)
        if (
            not isinstance(value, float | int)
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            return []  # Missing or invalid metrics are reported by _limits.
        detector = EvalRegression(self.degradation, best_eval=best_eval)
        trigger = detector.observe_eval(0, {metric: float(value)})
        if trigger is None:
            return []
        drop = self.degradation.eval_drop_rel
        return [
            f"{metric}={value} regressed more than {drop:g} from the best Checkpoint's {best_eval}"
        ]

    def _limits(self, values: Mapping[str, object]) -> list[str]:
        reasons = []
        for name, limit, direction in (
            ("heldout_loss", self.thresholds.max_heldout_loss, "max"),
            ("perplexity", self.thresholds.max_perplexity, "max"),
            ("exact_match", self.thresholds.min_exact_match, "min"),
            ("judge_score", self.thresholds.min_judge_score, "min"),
        ):
            value = values.get(name)
            if value is None:
                if name != "judge_score" or limit is not None:
                    reasons.append(f"Missing {name}")
                continue
            if (
                not isinstance(value, int | float)
                or isinstance(value, bool)
                or not math.isfinite(value)
                or (name == "heldout_loss" and value < 0)
                or (name == "perplexity" and value < 1)
                or (name == "exact_match" and not 0 <= value <= 1)
            ):
                reasons.append(f"Invalid {name}")
                continue
            if limit is None:
                continue
            if (direction == "max" and value > limit) or (direction == "min" and value < limit):
                reasons.append(f"{name}={value} violates {direction}_{name}={limit}")
        return reasons
