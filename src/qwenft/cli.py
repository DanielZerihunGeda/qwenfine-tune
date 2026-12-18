"""Command-line entry point (`qwenft`)."""

from importlib.metadata import version as _package_version

import typer

app = typer.Typer(no_args_is_help=True, help="Unsloth fine-tuning and inference pipeline.")


@app.callback()
def main() -> None:
    """Unsloth fine-tuning and inference pipeline."""


@app.command()
def version() -> None:
    """Print the installed qwenft version."""
    typer.echo(_package_version("qwenft"))


@app.command()
def models() -> None:
    """List the registered Model Config names."""
    from qwenft.config import list_models

    for name in list_models():
        typer.echo(name)
