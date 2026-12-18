"""The README and the Colab launcher only use commands and options the CLI accepts."""

import json
import re
import shlex
import tomllib
from pathlib import Path

import pytest
import typer

from qwenft.cli import app

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "colab_launcher.ipynb"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text())


def code_cells() -> list[str]:
    return ["".join(cell["source"]) for cell in notebook()["cells"] if cell["cell_type"] == "code"]


def qwenft_commands(text: str) -> list[list[str]]:
    """Every `qwenft ...` invocation, with shell line continuations joined."""
    text = text.replace("\\\n", " ")
    return [
        shlex.split(match)
        for match in re.findall(
            r"^\s*(?:!|uv run )?(qwenft(?: [^\n#]*)?)", text, flags=re.MULTILINE
        )
    ]


def test_notebook_is_a_valid_nbformat_4_document():
    document = notebook()

    assert document["nbformat"] == 4
    assert isinstance(document["metadata"], dict)
    for cell in document["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        assert all(isinstance(line, str) for line in cell["source"])
        assert isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_notebook_installs_qwenft_with_its_extras_at_the_pinned_version():
    installs = [
        line for cell in code_cells() for line in cell.splitlines() if "pip install" in line
    ]

    assert installs
    for line in installs:
        args = shlex.split(line.split("pip install", 1)[1])
        assert not {"-U", "--upgrade", "--pre"} & set(args), line
        for requirement in (arg for arg in args if not arg.startswith("-")):
            pinned = r"qwenft\[[a-z,]+\] @ git\+https://\S+@v\{QWENFT_VERSION\}"
            assert re.fullmatch(pinned, requirement), requirement
            extras = set(re.search(r"\[(.*)\]", requirement)[1].split(","))
            assert extras == {"gpu", "tracking"}
            assert extras <= set(PROJECT["optional-dependencies"])
    (pin,) = re.findall(r'^QWENFT_VERSION = "([^"]*)"', "\n".join(code_cells()), re.MULTILINE)
    assert pin == PROJECT["version"]
    assert not re.search(r"[@:=]\s*latest\b", NOTEBOOK.read_text())


def test_notebook_reads_secrets_from_colab_and_keeps_checkpoints_on_drive():
    source = "\n".join(code_cells())

    assert "userdata.get(" in source
    assert 'drive.mount("/content/drive")' in source
    assert "checkpoint.uri=" in source
    commands = [command[1] for command in qwenft_commands(source)]
    assert commands == ["train", "eval", "generate", "generate", "export"]


def documented_commands() -> list[list[str]]:
    readme = (ROOT / "README.md").read_text()
    blocks = re.findall(r"^```bash\n(.*?)^```", readme, flags=re.MULTILINE | re.DOTALL)
    return qwenft_commands("\n".join(blocks)) + qwenft_commands("\n".join(code_cells()))


@pytest.mark.parametrize("command", documented_commands(), ids=shlex.join)
def test_documented_commands_match_the_cli(command):
    group = typer.main.get_command(app)
    assert command[0] == "qwenft"
    name, *args = command[1:]
    assert name in group.commands, name
    options = {opt for param in group.commands[name].params for opt in param.opts}
    options |= {opt for param in group.commands[name].params for opt in param.secondary_opts}
    for arg in args:
        if arg.startswith("-"):
            assert arg.split("=", 1)[0] in options, (name, arg)


def test_readme_documents_every_command():
    documented = {command[1] for command in documented_commands()}

    assert documented >= {"train", "eval", "generate", "serve", "export", "models"}
