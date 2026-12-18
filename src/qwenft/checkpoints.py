"""LoRA Checkpoints on fsspec storage."""

import json
import re
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import time_ns
from typing import BinaryIO, Self
from uuid import uuid4

import fsspec  # type: ignore[import-untyped]
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeInt,
    ValidationError,
    field_validator,
)

from qwenft.config import RunConfig
from qwenft.files import atomic_dir
from qwenft.resilience import with_backoff


class CheckpointCorruptError(Exception):
    """A stored Checkpoint failed integrity verification."""


_GENERATION = r"[0-9]{20}-[0-9]{20}-[0-9a-f]{32}"


class _Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    generation: str = Field(pattern=f"^{_GENERATION}$")
    step: NonNegativeInt
    run_id: str
    config_hash: str
    created_at: datetime
    files: dict[str, str] = Field(min_length=1)
    metrics: dict[str, float]
    is_best_candidate: bool
    state: dict[str, JsonValue]

    @field_validator("files")
    @classmethod
    def _safe_files(cls, files: dict[str, str]) -> dict[str, str]:
        for name in files:
            _validate_path(name)
        return files


def _validate_path(name: str) -> None:
    parts = name.split("/")
    if (
        set(parts) & {"", ".", ".."}
        or parts[0] in {"manifest.json", "_SUCCESS"}
        or any(c in name for c in "\\:\x00")
    ):
        raise ValueError(f"unsafe or reserved Checkpoint path: {name}")


def _transfer(source: BinaryIO, dest: BinaryIO | None = None) -> str:
    digest = sha256()
    while chunk := source.read(1024 * 1024):
        digest.update(chunk)
        if dest is not None:
            dest.write(chunk)
    return digest.hexdigest()


class Checkpoint(_Manifest):
    uri: str = Field(exclude=True)


@dataclass(frozen=True)
class StoreSettings:
    """Where a store keeps Checkpoints, for which Run and config, and how many it retains."""

    uri: str
    run_id: str = ""
    config_hash: str = ""
    keep_last: int = 3
    keep_best: bool = True

    @classmethod
    def for_run(cls, cfg: RunConfig, run_id: str) -> Self:
        return cls(
            cfg.checkpoint.uri,
            run_id=run_id,
            config_hash=cfg.config_hash(),
            keep_last=cfg.checkpoint.keep_last,
            keep_best=cfg.checkpoint.keep_best,
        )


class CheckpointStore:
    """Store one Run and config per namespace, with a single writer per Run.

    Every save uses a fresh prefix, even after Rollback to the same step.
    The final _SUCCESS object publishes the manifest digest. Readers skip
    incomplete generations and the next successful save reclaims them.
    """

    @with_backoff()
    def __init__(self, settings: StoreSettings) -> None:
        if settings.keep_last < 1:
            raise ValueError("keep_last must be positive")
        self._keep_last = settings.keep_last
        self._keep_best = settings.keep_best
        self._fs, base = fsspec.core.url_to_fs(settings.uri)
        scope = sha256(json.dumps([settings.run_id, settings.config_hash]).encode()).hexdigest()
        self._root = f"{base.rstrip('/')}/{scope}"
        self._run_id = settings.run_id
        self._config_hash = settings.config_hash

    @with_backoff()
    def save(
        self,
        step: int,
        src_dir: Path,
        metrics: dict[str, float],
        is_best_candidate: bool = False,
        *,
        state: dict[str, JsonValue] | None = None,
    ) -> Checkpoint:
        """The Trainer marks a new eval best according to its primary metric."""
        generation = f"{step:020d}-{time_ns():020d}-{uuid4().hex}"
        prefix = f"{self._root}/{generation}"
        files = {}
        for path in sorted(src_dir.rglob("*")):
            if path.is_symlink():
                raise ValueError("Checkpoint cannot contain symlinks")
            if path.is_file():
                name = path.relative_to(src_dir).as_posix()
                _validate_path(name)
                target = f"{prefix}/{name}"
                self._fs.makedirs(target.rsplit("/", 1)[0], exist_ok=True)
                with path.open("rb") as source, self._fs.open(target, "wb") as remote:
                    files[name] = _transfer(source, remote)
        ckpt = Checkpoint(
            generation=generation,
            uri=self._fs.unstrip_protocol(prefix),
            step=step,
            run_id=self._run_id,
            config_hash=self._config_hash,
            created_at=datetime.now(UTC),
            files=files,
            metrics=metrics,
            state=state or {},
            is_best_candidate=is_best_candidate,
        )
        data = ckpt.model_dump_json().encode()
        self._fs.pipe_file(f"{prefix}/manifest.json", data)
        self._fs.pipe_file(f"{prefix}/_SUCCESS", sha256(data).hexdigest().encode())
        self._check_manifest(ckpt)
        self._read(ckpt)
        self._prune(ckpt)
        return ckpt

    def _prune(self, saved: Checkpoint) -> None:
        remaining = self._keep_last
        need_best = self._keep_best
        for prefix in self._prefixes():
            try:
                ckpt = self._load(prefix)
            except CheckpointCorruptError:
                self._fs.rm(prefix, recursive=True)
                continue
            if ckpt.step == saved.step and ckpt != saved:
                self._fs.rm(prefix, recursive=True)
                continue
            best = need_best and ckpt.is_best_candidate
            if remaining <= 0 and not best:
                self._fs.rm(prefix, recursive=True)
            remaining -= 1
            if best:
                need_best = False

    def _prefixes(self) -> list[str]:
        try:
            entries = self._fs.ls(self._root, detail=False)
        except FileNotFoundError:
            return []
        return sorted(
            (
                path
                for path in entries
                if re.fullmatch(_GENERATION, path.removeprefix(self._root + "/"))
            ),
            reverse=True,
        )

    def _load(self, prefix: str) -> Checkpoint:
        try:
            marker = self._fs.cat_file(f"{prefix}/_SUCCESS")
            data = self._fs.cat_file(f"{prefix}/manifest.json")
            if marker != sha256(data).hexdigest().encode():
                raise CheckpointCorruptError("manifest hash mismatch")
            manifest = _Manifest.model_validate_json(data)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValidationError) as exc:
            raise CheckpointCorruptError("missing or invalid manifest") from exc
        if manifest.run_id != self._run_id or manifest.config_hash != self._config_hash:
            raise CheckpointCorruptError("Run or config mismatch")
        if f"{self._root}/{manifest.generation}" != prefix or not manifest.generation.startswith(
            f"{manifest.step:020d}-"
        ):
            raise CheckpointCorruptError("Checkpoint generation mismatch")
        return Checkpoint(uri=self._fs.unstrip_protocol(prefix), **manifest.model_dump())

    def latest_good(self) -> Checkpoint | None:
        return self._latest(best_only=False)

    def best(self) -> Checkpoint | None:
        return self._latest(best_only=True)

    @with_backoff()
    def _latest(self, *, best_only: bool) -> Checkpoint | None:
        for prefix in self._prefixes():
            try:
                ckpt = self._load(prefix)
                if best_only and not ckpt.is_best_candidate:
                    continue
                self._read(ckpt)
            except CheckpointCorruptError:
                continue
            return ckpt
        return None

    def _read(self, ckpt: Checkpoint, dest: Path | None = None) -> None:
        prefix = f"{self._root}/{ckpt.generation}"
        entries = self._fs.find(prefix, detail=True)
        if any(info.get("islink") or info["type"] != "file" for info in entries.values()):
            raise CheckpointCorruptError("expected regular files")
        actual = {path.removeprefix(prefix + "/") for path in entries}
        if actual != {*ckpt.files, "_SUCCESS", "manifest.json"}:
            raise CheckpointCorruptError("unexpected or missing files")
        for name, digest in ckpt.files.items():
            if dest is not None:
                (dest / name).parent.mkdir(exist_ok=True, parents=True)
            output = (dest / name).open("xb") if dest is not None else nullcontext()
            with output as stream, self._fs.open(f"{prefix}/{name}", "rb") as source:
                if _transfer(source, stream) != digest:
                    raise CheckpointCorruptError(f"hash mismatch for {name}")

    @with_backoff()
    def verify(self, ckpt: Checkpoint) -> None:
        self._check_manifest(ckpt)
        self._read(ckpt)

    def _check_manifest(self, ckpt: Checkpoint) -> None:
        if self._load(f"{self._root}/{ckpt.generation}") != ckpt:
            raise CheckpointCorruptError("Checkpoint changed")

    @with_backoff()
    def restore(self, ckpt: Checkpoint, dest_dir: Path) -> None:
        """Verify and publish the adapter into an empty or absent local directory."""
        self._check_manifest(ckpt)
        with atomic_dir(dest_dir) as tmp:
            self._read(ckpt, tmp)
