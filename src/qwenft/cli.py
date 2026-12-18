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
