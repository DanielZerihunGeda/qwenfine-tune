from importlib.metadata import version

from typer.testing import CliRunner

from qwenft.cli import app

runner = CliRunner()


def test_version_command_prints_installed_package_version() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == version("qwenft")
