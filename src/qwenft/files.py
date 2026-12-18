"""Atomic local writes, so a reader never sees a half-written file or directory."""

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def write_text_atomic(path: Path, text: str) -> None:
    """Write text to a sibling temporary file, then rename it over path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f"{path.name}.tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


@contextmanager
def atomic_dir(dest: Path, *, overwrite: bool = False) -> Iterator[Path]:
    """Yield an empty sibling directory to fill, then publish it at dest with one rename.

    Without overwrite, dest must be absent or empty. Nothing is published if the body raises.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}.") as tmp:
        yield Path(tmp)
        if overwrite:
            shutil.rmtree(dest, ignore_errors=True)
        Path(tmp).replace(dest)
