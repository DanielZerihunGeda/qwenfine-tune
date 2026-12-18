import json
import sys
from types import SimpleNamespace

import pytest

from qwenft import data
from qwenft.config import DataConfig


def test_reasoning_adapter_keeps_problem_and_solution():
    rows = [{"problem": "2 + 2?", "generated_solution": "<think>double 2</think>4"}]
    adapter: data.DatasetAdapter = data.OpenMathReasoningAdapter(rows)
    assert list(adapter) == [
        {
            "messages": [
                {"role": "user", "content": "2 + 2?"},
                {"role": "assistant", "content": "<think>double 2</think>4"},
            ]
        }
    ]


def test_sharegpt_marks_each_user_turn_only():
    rows = [
        {
            "conversations": [
                {"from": "system", "value": "Be concise."},
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi!"},
                {"from": "human", "value": "How are you?"},
                {"from": "gpt", "value": "Fine."},
            ]
        }
    ]
    assert list(data.ShareGPTAdapter(rows)) == [
        {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello /no_think"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "How are you? /no_think"},
                {"role": "assistant", "content": "Fine."},
            ]
        }
    ]


def records(*labels):
    return [
        {
            "messages": [
                {"role": "user", "content": label},
                {"role": "assistant", "content": "Hello!"},
            ]
        }
        for label in labels
    ]


def test_jsonl_preserves_messages_without_adding_no_think(tmp_path):
    path = tmp_path / "examples.jsonl"
    examples = records("Olá", "ሰላም")
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in examples))
    assert list(data.JsonlAdapter(path)) == examples
    assert list(data.JsonlAdapter(examples)) == examples


@pytest.mark.parametrize(
    "line",
    [
        "{",
        "[]",
        "{}",
        '{"messages":[]}',
        '{"messages":[{"role":"user","content":42}]}',
    ],
)
def test_jsonl_reports_invalid_line(tmp_path, line):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(records("valid")[0]) + "\n" + line)
    with pytest.raises(ValueError, match="line 2"):
        list(data.JsonlAdapter(path))


def test_hub_adapters_can_load_the_pinned_notebook_splits(monkeypatch):
    splits = {
        ("unsloth/OpenMathReasoning-mini", "cot", "5ea611a9fde449e7df8e72aefe698996a9882390"): [
            {"problem": "Why?", "generated_solution": "Because."}
        ],
        ("mlabonne/FineTome-100k", "train", "c2343c1372ff31f51aa21248db18bffa3193efdb"): [
            {"conversations": [{"from": "human", "value": "Hi"}]}
        ],
    }

    def load_dataset(name, *, split, revision):
        return splits[name, split, revision]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    assert next(iter(data.OpenMathReasoningAdapter()))["messages"][1]["content"] == "Because."
    assert next(iter(data.ShareGPTAdapter()))["messages"][0]["content"] == "Hi /no_think"


@pytest.mark.parametrize(("ratio", "expected_chat"), [(0, 0), (0.25, 2), (0.5, 6), (0.7, 14)])
def test_mixture_keeps_all_reasoning_and_samples_chat_without_replacement(ratio, expected_chat):
    reasoning = records(*(f"math {n}" for n in range(6)))
    chat = records(*(f"chat {n}" for n in range(20)))
    mixed = data.build_mixture(iter(reasoning), iter(chat), ratio, seed=3407)
    assert len(mixed) == 6 + expected_chat
    assert all(mixed.count(row) == 1 for row in reasoning)
    assert sum(row in mixed for row in chat) == expected_chat


def test_sampling_and_shuffle_are_independently_reproducible():
    reasoning = records("1", "2", "3", "4", "5", "6")
    chat = records("a", "b", "c", "d", "e", "f")
    original = data.build_mixture(reasoning, chat)
    assert original == data.build_mixture(reasoning, chat, seed=3407, sample_seed=2407)
    shuffled = data.build_mixture(reasoning, chat, seed=1)
    assert shuffled != original
    assert all(row in original for row in shuffled)
    sampled = data.build_mixture(reasoning, chat, sample_seed=1)
    assert any(row not in original for row in sampled)


@pytest.mark.parametrize("ratio", [-0.1, 1, 0.75])
def test_mixture_rejects_unattainable_chat_ratio(ratio):
    with pytest.raises(ValueError, match="chat"):
        data.build_mixture(records("1", "2"), records("a"), ratio)


def test_holdout_is_disjoint_reproducible_and_preserves_training_order():
    rows = records(*(str(i) for i in range(20)))
    training, heldout = data.split_holdout(rows, frac=0.25, seed=17)
    assert len(heldout) == 5
    assert len(training) == 15
    assert training == [row for row in rows if row not in heldout]
    assert (training, heldout) == data.split_holdout(rows, frac=0.25, seed=17)
    assert heldout != data.split_holdout(rows, frac=0.25, seed=19)[1]


def test_tiny_dataset_still_provides_heldout_data():
    training, heldout = data.split_holdout(records("a", "b"), 0.05, 42)
    assert len(training) == len(heldout) == 1


@pytest.mark.parametrize(
    ("rows", "frac"), [(records("a"), 0.05), (records("a", "b"), 0), (records("a", "b"), 1)]
)
def test_reject_split_that_would_leave_either_set_empty(rows, frac):
    with pytest.raises(ValueError):
        data.split_holdout(rows, frac, 42)


def test_fingerprint_is_sha256_of_canonical_json_in_record_order():
    expected = "68943d891759c4a15970e4853af8c82d617157efb19bd76d20720a089e041533"
    assert data.fingerprint(iter(records("a"))) == expected
    assert (
        data.fingerprint(
            [
                {
                    "messages": [
                        {"content": "a", "role": "user"},
                        {"content": "Hello!", "role": "assistant"},
                    ]
                }
            ]
        )
        == expected
    )
    assert data.fingerprint(records("a", "b")) != data.fingerprint(records("b", "a"))


def test_full_batches_resume_even_when_one_batch_spans_multiple_epochs():
    rows = records("a", "b", "c")
    batches = data.BatchIterator(rows, batch_size=8)
    assert next(batches) == records(*"abcabcab")
    assert batches.position == 1
    resumed = data.BatchIterator(rows, batch_size=8, position=batches.position)
    assert next(resumed) == next(batches) == records(*"cabcabca")
    assert resumed.position == 2


def test_rollback_skips_only_offending_batch_window_after_resuming():
    batches = data.BatchIterator(records(*"abcdefghij"), batch_size=2, position=1)
    batches.skip_window(2, 4)
    assert next(batches) == records("c", "d")
    assert next(batches) == records("i", "j")
    assert batches.position == 5
    batches.skip_window(4, 7)
    assert batches.position == 7
    assert next(batches) == records("e", "f")


@pytest.mark.parametrize(
    ("rows", "batch", "position"),
    [
        ([], 2, 0),
        (records("a"), 0, 0),
        (records("a"), 1, -1),
    ],
)
def test_batch_iterator_rejects_invalid_initial_state(rows, batch, position):
    with pytest.raises(ValueError):
        data.BatchIterator(rows, batch, position)


def test_local_jsonl_replaces_the_mix_for_both_backends(tmp_path):
    path = tmp_path / "local.jsonl"
    rows = records(*"abcdefghij")
    path.write_text("\n".join(json.dumps(row) for row in rows))
    cfg = DataConfig(jsonl_path=str(path), heldout_fraction=0.2)
    training, heldout = data.load_data(cfg)
    assert (training, heldout) == data.load_data(cfg, synthetic=True)
    assert len(heldout) == 2
    assert len(training) == 8
    assert all(row in rows for row in training + heldout)
    assert training != [row for row in rows if row not in heldout]


def test_mock_backend_can_use_the_notebook_mix_offline():
    cfg = DataConfig(chat_ratio=0.5)
    training, heldout = data.load_data(cfg, synthetic=True)
    assert training and heldout
    mixed = training + heldout
    assert (
        sum(row["messages"][0]["content"].endswith(" /no_think") for row in mixed)
        == len(mixed) // 2
    )
    assert (training, heldout) == data.load_data(cfg, synthetic=True)


@pytest.mark.parametrize(("start", "end"), [(-1, 0), (3, 1)])
def test_skip_window_rejects_invalid_batch_positions(start, end):
    batches = data.BatchIterator(records("a", "b"), batch_size=1)
    with pytest.raises(ValueError):
        batches.skip_window(start, end)


def test_duplicate_conversations_cannot_leak_into_evaluation():
    rows = records("a", "a", "b", "b")
    training, heldout = data.split_holdout(rows, 0.5, seed=42)
    assert len(training) == len(heldout) == 2
    assert all(row not in training for row in heldout)
