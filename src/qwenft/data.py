"""Chat-format datasets for training and evaluation."""

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from random import Random
from typing import Protocol

from qwenft.config import DataConfig
from qwenft.resilience import with_backoff

Record = dict[str, list[dict[str, str]]]
Rows = Iterable[Mapping[str, object]]


_REVISIONS = {
    "unsloth/OpenMathReasoning-mini": "5ea611a9fde449e7df8e72aefe698996a9882390",
    "mlabonne/FineTome-100k": "c2343c1372ff31f51aa21248db18bffa3193efdb",
}


@with_backoff()
def _load(source: str, split: str) -> Rows:
    from datasets import load_dataset

    rows: Rows = load_dataset(source, split=split, revision=_REVISIONS.get(source))
    return rows


class DatasetAdapter(Protocol):
    def __iter__(self) -> Iterator[Record]: ...


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected text in dataset")
    return value


@dataclass
class OpenMathReasoningAdapter:
    rows: Rows | None = None
    source: str = "unsloth/OpenMathReasoning-mini"

    def __iter__(self) -> Iterator[Record]:
        rows = self.rows if self.rows is not None else _load(self.source, "cot")
        for row in rows:
            yield {
                "messages": [
                    {"role": "user", "content": _text(row["problem"])},
                    {"role": "assistant", "content": _text(row["generated_solution"])},
                ]
            }


@dataclass
class ShareGPTAdapter:
    rows: Rows | None = None
    source: str = "mlabonne/FineTome-100k"

    def __iter__(self) -> Iterator[Record]:
        roles = {"human": "user", "gpt": "assistant"}
        rows = self.rows if self.rows is not None else _load(self.source, "train")
        for row in rows:
            turns = row["conversations"]
            if not isinstance(turns, list) or not turns:
                raise ValueError("Expected a non-empty list of conversations")
            messages = []
            for turn in turns:
                speaker = _text(turn["from"])
                role = roles.get(speaker, speaker)
                content = _text(turn["value"])
                if role == "user":
                    content += " /no_think"
                messages.append({"role": role, "content": content})
            yield {"messages": messages}


@dataclass
class JsonlAdapter:
    source: str | Path | Rows

    def __iter__(self) -> Iterator[Record]:
        if isinstance(self.source, str | Path):
            with Path(self.source).open(encoding="utf-8") as lines:
                yield from self._records(lines)
        else:
            yield from self._records(self.source)

    def _records(self, rows: Iterable[str | Mapping[str, object]]) -> Iterator[Record]:
        for number, line in enumerate(rows, 1):
            try:
                row = json.loads(line) if isinstance(line, str) else line
                messages = row["messages"]
                if not isinstance(messages, list) or not messages:
                    raise ValueError
                turns = [
                    {"role": _text(turn["role"]), "content": _text(turn["content"])}
                    for turn in messages
                ]
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid chat record on line {number}") from None
            yield {"messages": turns}


def build_mixture(
    reasoning: Iterable[Record],
    chat: Iterable[Record],
    ratio: float = 0.25,
    seed: int = 3407,
    *,
    sample_seed: int = 2407,
) -> list[Record]:
    """Keep all reasoning rows, rounding the requested chat count down."""
    if not 0 <= ratio < 1:
        raise ValueError("Expected a chat ratio in [0, 1)")
    mixed = list(reasoning)
    share = Fraction(str(ratio))
    count = int(len(mixed) * share / (1 - share))
    if count:
        pool = list(chat)
        if count > len(pool):
            raise ValueError(f"Need {count} chat records, found {len(pool)}")
        mixed.extend(Random(sample_seed).sample(pool, count))
    Random(seed).shuffle(mixed)
    return mixed


def split_holdout(
    records: Sequence[Record], frac: float, seed: int
) -> tuple[list[Record], list[Record]]:
    """Sample a fraction of distinct conversations so copies stay on the same side."""
    if not 0 < frac < 1:
        raise ValueError("Expected a held-out fraction in (0, 1)")
    keys = [tuple((m["role"], m["content"]) for m in row["messages"]) for row in records]
    unique = list(dict.fromkeys(keys))
    if len(unique) < 2:
        raise ValueError("Need at least two distinct records for training and evaluation")
    size = max(1, int(len(unique) * frac))
    selected = set(Random(seed).sample(unique, size))
    train: list[Record] = []
    heldout: list[Record] = []
    for key, row in zip(keys, records, strict=True):
        (heldout if key in selected else train).append(row)
    return train, heldout


def fingerprint(records: Iterable[Record]) -> str:
    """Hash a canonical JSON array without buffering a second copy of the dataset."""
    digest = hashlib.sha256(b"[")
    for i, row in enumerate(records):
        if i:
            digest.update(b",")
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
    digest.update(b"]")
    return digest.hexdigest()


@dataclass
class BatchIterator(Iterator[list[Record]]):
    """Cycle through full effective batches. Position counts batches across epochs."""

    records: Sequence[Record]
    batch_size: int
    position: int = 0
    _windows: list[tuple[int, int]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if not self.records or self.batch_size <= 0 or self.position < 0:
            raise ValueError("Expected records, positive batch size and nonnegative position")

    def __next__(self) -> list[Record]:
        start = self.position * self.batch_size
        self.position += 1
        self._advance()
        return [self.records[i % len(self.records)] for i in range(start, start + self.batch_size)]

    def skip_window(self, start: int, end: int) -> None:
        """Skip absolute batch positions in [start, end) after a Rollback."""
        if start < 0 or end < start:
            raise ValueError("Expected 0 <= start <= end")
        self._windows.append((start, end))
        self._windows.sort()
        self._advance()

    def _advance(self) -> None:
        for start, end in self._windows:
            if start <= self.position < end:
                self.position = end


def load_data(config: DataConfig, *, synthetic: bool = False) -> tuple[list[Record], list[Record]]:
    """Return training and held-out records for a Run.

    synthetic replaces the two Hub datasets with small offline ones for the mock Backend.
    """
    if config.jsonl_path is not None:
        records = list(JsonlAdapter(config.jsonl_path))
        Random(config.seed).shuffle(records)
    else:
        math_rows: Rows | None = None
        chat_rows: Rows | None = None
        if synthetic:
            math_rows = (
                {"problem": f"{i}+1?", "generated_solution": str(i + 1)} for i in range(96)
            )
            chat_rows = (
                {
                    "conversations": [
                        {"from": "human", "value": f"Say {i}"},
                        {"from": "gpt", "value": str(i)},
                    ]
                }
                for i in range(480)
            )
        records = build_mixture(
            OpenMathReasoningAdapter(math_rows, config.reasoning_source),
            ShareGPTAdapter(chat_rows, config.chat_source),
            config.chat_ratio,
            config.seed,
            sample_seed=config.sample_seed,
        )
    return split_holdout(records, config.heldout_fraction, config.seed)
