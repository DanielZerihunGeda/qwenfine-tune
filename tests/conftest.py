import json
import os
import sys
from pathlib import Path

import pytest

FAKE_GH = """#!{python}
# A stand-in for the GitHub CLI that logs its arguments and answers as configured.
import json, pathlib, sys, time

log = pathlib.Path({log!r})
failures = {failures!r}
labels = {labels!r}
wait_for = {wait_for!r}

args = sys.argv[1:]
command = " ".join(args[:2])
earlier = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
with log.open("a") as stream:
    stream.write(json.dumps(args) + "\\n")
if command in failures:
    stderr, times = failures[command]
    if times is None or sum(" ".join(e[:2]) == command for e in earlier) < times:
        sys.stderr.write(stderr)
        sys.exit(1)
if command == "issue create" and wait_for:
    path, text = pathlib.Path(wait_for[0]), wait_for[1]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (path.exists() and text in path.read_text()):
        time.sleep(0.01)
    seen = path.exists() and text in path.read_text()
    pathlib.Path(str(log) + ".waited").write_text("seen" if seen else "timed out")
if command == "label list":
    print(labels)
"""


class FakeGh:
    """A fake `gh` executable on PATH, as the spec's config-level substitute for GitHub."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.bin = root / "fake-gh-bin"
        self.bin.mkdir()
        self.log = root / "fake-gh.log"
        self._monkeypatch = monkeypatch
        self.install()

    def install(
        self,
        *,
        labels: str = "needs-triage",
        failures: dict[str, tuple[str, int | None]] | None = None,
        wait_for: tuple[Path, str] | None = None,
    ) -> None:
        """failures maps "issue create" style commands to (stderr, failing calls or None)."""
        script = FAKE_GH.format(
            python=sys.executable,
            log=str(self.log),
            failures=failures or {},
            labels=labels,
            wait_for=(str(wait_for[0]), wait_for[1]) if wait_for else None,
        )
        gh = self.bin / "gh"
        gh.write_text(script)
        gh.chmod(0o755)
        self._monkeypatch.setenv("PATH", f"{self.bin}{os.pathsep}{os.environ['PATH']}")

    def uninstall(self) -> None:
        """Leave no `gh` on PATH at all."""
        (self.bin / "gh").unlink()
        self._monkeypatch.setenv("PATH", str(self.bin))

    def calls(self, command: str | None = None) -> list[list[str]]:
        if not self.log.exists():
            return []
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        if command is None:
            return calls
        return [call for call in calls if " ".join(call[:2]) == command]

    def waited(self) -> str:
        return Path(f"{self.log}.waited").read_text()


@pytest.fixture
def fake_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeGh:
    return FakeGh(tmp_path, monkeypatch)
