from importlib.metadata import version

from typer.testing import CliRunner

from qwenft.cli import app

runner = CliRunner()


def test_version_command_prints_installed_package_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == version("qwenft")


def test_models_lists_registered_model_names() -> None:
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert {"qwen3-14b", "llama-3.1-8b", "gemma-3-12b"} <= set(result.stdout.splitlines())
