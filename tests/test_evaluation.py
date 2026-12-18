import json

import pytest

from qwenft import observability as obs
from qwenft.backends import MockBackend
from qwenft.config import GateConfig, load_config
from qwenft.data import load_data
from qwenft.evaluation import (
    EvalResult,
    EvaluationGate,
    Task,
    evaluate,
    extract_answer,
    load_task_set,
    task_lineage,
)


@pytest.mark.parametrize(
    ("response", "answer"),
    [
        ("First 12, then -1,250.0 dollars.", "-1250"),
        ("We get 1.\n#### 2,341.00", "2341"),
        ("The probability is .75.", ".75"),
        ("<think>7</think> No answer.", ""),
        ("<think>42", ""),
        ("No result", ""),
    ],
)
def test_final_number_without_intermediate_reasoning(response, answer):
    assert extract_answer(response) == answer


@pytest.mark.parametrize(
    ("response", "answer"),
    [
        (r"\boxed{3} then \boxed{ \frac{1}{2} } after 2 steps", r"\frac{1}{2}"),
        (r"#### \boxed{-1,003.0}", "-1003"),
        (r"\boxed{(1, 2)}", "(1,2)"),
        (r"\boxed{12} then \boxed{9", ""),
        (r"Answer 1 \boxed{}", ""),
        (r"\boxed{42} then #### 4", "4"),
        (r"Final answer #### 42 after 7 steps", "42"),
    ],
)
def test_explicit_final_answer_beats_incidental_numbers(response, answer):
    assert extract_answer(response) == answer


def test_evaluate_combines_heldout_perplexity_and_exact_match():
    config = load_config("qwen3-14b")
    _, heldout = load_data(config.data, synthetic=True)
    # MockBackend echoes each question after a thinking block.
    tasks = [
        Task("a", r"\boxed{\frac{1}{3}}", r"\frac{1}{3}"),
        Task("b", "#### 1234", "1,234.0"),
        Task("c", "3 + 4?", "7"),
        Task("d", "No answer", ""),
    ]
    result = evaluate(MockBackend(), config, heldout, tasks)
    assert result.judge_score is None
    assert result.metrics() == pytest.approx(
        {"heldout_loss": 2.5, "perplexity": 12.18249396, "exact_match": 0.5}
    )


@pytest.mark.parametrize("empty", ["heldout", "tasks"])
def test_eval_needs_both_datasets(empty):
    cfg = load_config("qwen3-14b")
    _, heldout = load_data(cfg.data, synthetic=True)
    with pytest.raises(ValueError, match="non-empty"):
        evaluate(
            MockBackend(),
            cfg,
            [] if empty == "heldout" else heldout,
            [] if empty == "tasks" else [Task("id", "Echo 1", "1")],
        )


def test_judge_can_score_chat_on_the_same_heldout_data():
    class ChatJudge:
        def score(self, backend, cfg, heldout):
            response = backend.generate(
                heldout[0]["messages"][:1],
                thinking=False,
                sampling=cfg.inference.non_thinking,
            )
            return float(response == "hello")

    cfg = load_config("qwen3-14b")
    data = [{"messages": [{"role": "user", "content": "hello"}]}]
    result = evaluate(MockBackend(), cfg, data, [Task("id", "1", "1")], judge=ChatJudge())
    assert result.metrics()["judge_score"] == 1.0


def test_eval_emits_span_and_metrics_without_prompts(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    cfg = load_config("qwen3-14b", ["observability.exporter=memory"])
    _, heldout = load_data(cfg.data, synthetic=True)
    obs.setup_telemetry(cfg)
    try:
        with obs.traced("train.run"):
            evaluate(MockBackend(), cfg, heldout, [Task("id", "private question 1", "1")])
    finally:
        obs.shutdown()
    exporter = obs.memory_exporter()
    child, parent = exporter.spans.get_finished_spans()
    assert child.name == "eval"
    assert child.parent == parent.context
    assert "private question" not in child.to_json()
    (resource,) = exporter.metrics.get_metrics_data().resource_metrics
    (scope,) = resource.scope_metrics
    assert {m.name: m.data.data_points[0].value for m in scope.metrics} == pytest.approx(
        {"eval.heldout_loss": 2.5, "eval.perplexity": 12.18249396, "eval.exact_match": 1.0}
    )


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_pinned_test_subset_has_reproducible_ids_and_intact_math_answers(tmp_path):
    gsm = [{"question": f"Q{i}", "answer": "13 apples #### 1,003"} for i in range(1319)]
    maths = [
        {"unique_id": f"geometry/{i}.json", "problem": f"P{i}", "answer": r"\frac{2}{3}"}
        for i in range(500)
    ]
    write_jsonl(tmp_path / "gsm8k.jsonl", gsm)
    write_jsonl(tmp_path / "math500.jsonl", maths)
    cfg = load_config("qwen3-14b", {"data.eval_tasks_dir": str(tmp_path)})

    tasks = load_task_set(cfg.data)

    assert len(tasks) == len({task.id for task in tasks}) == 200
    assert sum(t.id.startswith("openai/gsm8k@") for t in tasks) == 100
    assert tasks[0] == Task(
        "openai/gsm8k@740312add88f781978c0658806c59bc2815b9866/test/116", "Q116", "1003"
    )
    assert tasks[100] == Task(
        "HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test/geometry/202.json",
        "P202",
        r"\frac{2}{3}",
    )
    assert load_task_set(cfg.data) == tasks
    gsm_set, math_set = [subset.model_dump() for subset in task_lineage(tasks)]
    assert {k: gsm_set[k] for k in ("dataset", "revision", "split")} == {
        "dataset": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "split": "test",
    }
    assert gsm_set["ids"][0] == "116" and len(gsm_set["ids"]) == 100
    assert math_set["dataset"] == "HuggingFaceH4/MATH-500"
    assert math_set["ids"][0] == "geometry/202.json" and len(math_set["ids"]) == 100


def test_offline_mock_tasks_have_distinct_lineage_and_mixed_results():
    tasks = load_task_set(load_config("qwen3-14b").data, synthetic=True)
    assert all(task.id.startswith("qwenft/mock@builtin/test/") for task in tasks)
    cfg = load_config("qwen3-14b")
    _, heldout = load_data(cfg.data, synthetic=True)
    assert evaluate(MockBackend(), cfg, heldout, tasks).exact_match == 0.5


def test_gate_allows_equality_and_reports_all_violations():
    gate = EvaluationGate(
        GateConfig(max_heldout_loss=2.0, max_perplexity=8, min_exact_match=0.5, min_judge_score=3)
    )
    passed = gate.check(EvalResult(2, 8, 0.5, 3))
    assert passed.passed and not passed.reasons

    failed = gate.check(EvalResult(2.5, 12.18, 0.25, 2))
    assert not failed.passed
    for metric in ("heldout_loss", "perplexity", "exact_match", "judge_score"):
        assert any(metric in reason for reason in failed.reasons)


@pytest.mark.parametrize("metric", ["heldout_loss", "perplexity", "exact_match", "judge_score"])
def test_gate_fails_closed_on_missing_required_metrics(metric):
    metrics = EvalResult(1, 2.72, 0.7, 0.9).metrics()
    assert EvaluationGate(GateConfig()).check(metrics).passed
    del metrics[metric]
    gate = EvaluationGate(GateConfig(min_judge_score=0.5))
    decision = gate.check(metrics)
    assert not decision.passed
    assert metric in decision.reasons[0]
    assert EvaluationGate(GateConfig()).check(metrics).passed == (metric == "judge_score")


@pytest.mark.parametrize(
    ("metric", "bad_value"),
    [
        ("heldout_loss", float("nan")),
        ("perplexity", float("inf")),
        ("exact_match", -float("inf")),
        ("judge_score", float("nan")),
        ("exact_match", True),
        ("heldout_loss", "2"),
        ("perplexity", 0),
        ("heldout_loss", -0.1),
        ("exact_match", 1.1),
        ("exact_match", -0.1),
    ],
)
def test_gate_blocks_invalid_metrics_even_with_default_thresholds(metric, bad_value):
    metrics = EvalResult(1, 2.72, 0.7).metrics()
    metrics[metric] = bad_value
    decision = EvaluationGate(GateConfig()).check(metrics)
    assert not decision.passed
    assert metric in decision.reasons[0]


@pytest.mark.parametrize(
    ("primary", "best", "final", "passed"),
    [
        ("heldout_loss", 1.0, 1.05, True),  # Exactly the 5% eval_drop_rel limit.
        ("heldout_loss", 1.0, 1.06, False),
        ("heldout_loss", 1.0, 0.9, True),
        ("heldout_loss", None, 9.0, True),  # No Checkpoint was evaluated before.
        ("exact_match", 0.8, 0.76, True),
        ("exact_match", 0.8, 0.75, False),
    ],
)
def test_default_gate_fails_when_the_final_eval_regresses_from_the_best_checkpoint(
    primary, best, final, passed
):
    cfg = load_config("qwen3-14b", {"degradation.primary_metric": primary})
    metrics = EvalResult(1.0, 2.72, 0.8).metrics() | {primary: final}
    decision = EvaluationGate(cfg.gate, cfg.degradation).check(metrics, best_eval=best)
    assert decision.passed is passed
    if not passed:
        assert primary in decision.reasons[0] and "best Checkpoint" in decision.reasons[0]


def test_gate_regression_check_can_be_turned_off():
    cfg = load_config("qwen3-14b", {"gate.fail_on_regression": False})
    decision = EvaluationGate(cfg.gate, cfg.degradation).check(
        EvalResult(2.0, 7.39, 0.5), best_eval=1.0
    )
    assert decision.passed
