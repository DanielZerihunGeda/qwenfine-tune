"""Command-line entry point (`qwenft`).

Exit codes: 0 ok, 2 config or input error, 3 degraded or failed Run (or refused export),
1 anything else.
"""

import json
import shlex
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version as _package_version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated

import typer
from pydantic import ValidationError

from qwenft.config import ConfigError, RunConfig
from qwenft.export import ExportRefusedError
from qwenft.inference import BatchInputError
from qwenft.security import redact

if TYPE_CHECKING:
    from qwenft.backends import Backend
    from qwenft.observability import RunManifest

app = typer.Typer(no_args_is_help=True, help="Unsloth fine-tuning and inference pipeline.")

OK, ERROR, CONFIG_ERROR, DEGRADED = 0, 1, 2, 3


class BackendName(StrEnum):
    mock = "mock"
    unsloth = "unsloth"


RunId = Annotated[str, typer.Option("--run", metavar="RUN_ID", help="A Run in --runs-dir.")]
RunsDir = Annotated[Path, typer.Option("--runs-dir", help="Directory holding one folder per Run.")]
Overrides = Annotated[
    list[str] | None,
    typer.Option("--set", metavar="KEY=VALUE", help="Override a config field (repeatable)."),
]
BackendOption = Annotated[
    BackendName, typer.Option("--backend", help="mock runs on CPU without model weights.")
]


@contextmanager
def _exit_codes() -> Iterator[None]:
    """Map the pipeline's errors to the documented exit codes, with redacted messages."""
    try:
        yield
    except (typer.Exit, typer.BadParameter):
        raise
    except ConfigError as exc:
        typer.echo(redact(f"Config error: {exc}"), err=True)
        raise typer.Exit(CONFIG_ERROR) from None
    except BatchInputError as exc:
        # A malformed batch input is like a config error: fix the input, do not retry.
        typer.echo(redact(f"Input error: {exc}"), err=True)
        raise typer.Exit(CONFIG_ERROR) from None
    except ExportRefusedError as exc:
        typer.echo(redact(str(exc)), err=True)
        raise typer.Exit(DEGRADED) from None
    except Exception as exc:
        typer.echo(redact(f"Error: {type(exc).__name__}: {exc}"), err=True)
        raise typer.Exit(ERROR) from None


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


@app.command()
def train(
    model: Annotated[str, typer.Option("--model", "-m", help="Registered Model Config name.")],
    backend: BackendOption = BackendName.unsloth,
    overrides: Overrides = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            metavar="RUN_ID",
            help="Resume the Run with this id, or start it under this id if it does not exist.",
        ),
    ] = None,
    runs_dir: RunsDir = Path("runs"),
) -> None:
    """Start or resume a fine-tuning Run. Exits 3 if the Run ends degraded or failed."""
    from qwenft.config import load_config
    from qwenft.training import RunStatus, check_run_id, new_run_id
    from qwenft.training import train as run_training

    with _exit_codes():
        cfg = load_config(model, overrides or [])
        run_id = new_run_id() if resume is None else check_run_id(resume)
        try:
            result = run_training(cfg, backend.value, run_id=run_id, runs_dir=runs_dir)
        except KeyboardInterrupt:
            typer.echo(f"Run {run_id} interrupted. Resume it with --resume {run_id}", err=True)
            raise typer.Exit(ERROR) from None
    typer.echo(f"Run {result.run_id} {result.status}: {result.run_dir}")
    if result.status is not RunStatus.SUCCEEDED:
        raise typer.Exit(DEGRADED)


# Commands on a finished Run may change only how it is used, never how it was trained or gated.
_RUN_OVERRIDE_SECTIONS = ("inference", "export", "observability")


@dataclass(frozen=True)
class _Run:
    run_id: str
    run_dir: Path
    manifest: "RunManifest"
    trained: RunConfig  # As recorded in run.json: locates the Checkpoints and holds the gate.
    cfg: RunConfig  # With this command's overrides.


def _read_run(runs_dir: Path, run_id: str, overrides: list[str] | None) -> _Run:
    from qwenft.config import with_overrides
    from qwenft.observability import RunManifest
    from qwenft.training import CONFIG_FILE, check_run_id

    run_dir = runs_dir / check_run_id(run_id)
    if not (run_dir / "run.json").is_file() or not (run_dir / CONFIG_FILE).is_file():
        raise ConfigError(f"No Run {run_id!r} in {runs_dir}")
    manifest = RunManifest.read(run_dir)
    try:
        trained = RunConfig.model_validate_json((run_dir / CONFIG_FILE).read_bytes())
    except ValidationError as exc:
        raise ConfigError(f"Invalid {CONFIG_FILE} for Run {run_id!r}: {exc}") from None
    if trained.config_hash() != manifest.config_hash:
        raise ConfigError(f"The config recorded for Run {run_id!r} does not match its hash")
    for item in overrides or []:
        if not item.startswith(tuple(f"{section}." for section in _RUN_OVERRIDE_SECTIONS)):
            raise ConfigError(
                f"Only {', '.join(_RUN_OVERRIDE_SECTIONS)} settings can be overridden on a Run"
            )
    return _Run(run_id, run_dir, manifest, trained, with_overrides(trained, overrides))


def _load_backend(name: BackendName, cfg: RunConfig, run: _Run | None = None) -> "Backend":
    """Load the base model and, for a Run, the adapter from its latest good Checkpoint."""
    from qwenft.backends import get_backend
    from qwenft.checkpoints import CheckpointStore

    backend = get_backend(name.value, cfg)
    backend.load(cfg.model)
    backend.prepare_lora(cfg.model.lora)
    if run is not None:
        store = CheckpointStore(
            run.trained.checkpoint.uri,
            run_id=run.run_id,
            config_hash=run.trained.config_hash(),
            keep_last=run.trained.checkpoint.keep_last,
            keep_best=run.trained.checkpoint.keep_best,
        )
        ckpt = store.latest_good()
        if ckpt is None:
            raise RuntimeError(f"Run {run.run_id!r} has no good Checkpoint")
        with TemporaryDirectory() as tmp:
            adapter = Path(tmp, "adapter")
            store.restore(ckpt, adapter)
            backend.load_adapter(adapter)
    return backend


@app.command()
def export(
    run_id: RunId,
    backend: BackendOption = BackendName.unsloth,
    overrides: Overrides = None,
    runs_dir: RunsDir = Path("runs"),
) -> None:
    """Export a Run (export.kind: lora, merged_16bit or gguf) once its final Evaluation Gate
    passes. Exits 3 if the export is refused."""
    from qwenft.evaluation import EvalResult
    from qwenft.export import export_run
    from qwenft.observability import make_tracker, setup_telemetry, shutdown

    with _exit_codes():
        run = _read_run(runs_dir, run_id, overrides)
        final = (run.manifest.model_extra or {}).get("final_eval")
        if final is None:
            raise ExportRefusedError(
                [f"Run {run_id} has no final evaluation (status {run.manifest.status})"]
            )
        loaded = _load_backend(backend, run.cfg, run)
        setup_telemetry(run.cfg, run_id)
        tracker = make_tracker(run.cfg, run_id)
        status = "FAILED"
        try:
            result = export_run(
                run.run_dir,
                loaded,
                run.cfg.export,
                EvalResult(**final),
                gate=run.trained.gate,
                tracker=tracker,
            )
            status = "EXPORTED"
        finally:
            try:
                tracker.end(status)
            finally:
                shutdown()
    typer.echo(f"Exported {result.kind} to {result.path}")


@app.command("eval")
def evaluate(
    run_id: RunId,
    backend: BackendOption = BackendName.unsloth,
    runs_dir: RunsDir = Path("runs"),
) -> None:
    """Evaluate a Run's latest good Checkpoint and check its Evaluation Gate.

    Prints the metrics and the gate decision as JSON. Exits 3 if the gate fails.
    """
    from qwenft.evaluation import EvaluationGate
    from qwenft.evaluation import evaluate as run_evaluation
    from qwenft.observability import setup_telemetry, shutdown
    from qwenft.training import RunData

    with _exit_codes():
        run = _read_run(runs_dir, run_id, None)
        loaded = _load_backend(backend, run.cfg, run)
        data = RunData.load(run.cfg, mock=backend is BackendName.mock)
        setup_telemetry(run.cfg, run_id)
        try:
            result = run_evaluation(loaded, run.cfg, data.heldout, data.tasks)
        finally:
            shutdown()
        gate = EvaluationGate(run.trained.gate).check(result)
    report = {"metrics": result.metrics(), "gate": {"passed": gate.passed, "reasons": gate.reasons}}
    typer.echo(json.dumps(report, indent=2))
    if not gate.passed:
        raise typer.Exit(DEGRADED)


@app.command()
def generate(
    run_id: Annotated[
        str | None,
        typer.Option("--run", metavar="RUN_ID", help="Generate with this Run's adapter."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Generate with this registered base model instead."),
    ] = None,
    prompt: Annotated[str | None, typer.Option("--prompt", help="A single user message.")] = None,
    source: Annotated[
        Path | None,
        typer.Option("--input", help='JSONL rows with a "prompt" or "messages" field.'),
    ] = None,
    dest: Annotated[
        Path | None, typer.Option("--output", help="JSONL file for the batch completions.")
    ] = None,
    thinking: Annotated[
        bool, typer.Option("--thinking/--no-thinking", help="Reasoning mode and its sampling.")
    ] = True,
    backend: BackendOption = BackendName.unsloth,
    overrides: Overrides = None,
    runs_dir: RunsDir = Path("runs"),
) -> None:
    """Generate a reply to --prompt, or a batch from --input to --output."""
    from qwenft.config import load_config
    from qwenft.inference import generate as run_generate
    from qwenft.inference import generate_batch
    from qwenft.observability import setup_telemetry, shutdown

    with _exit_codes():
        run = _read_run(runs_dir, run_id, overrides) if run_id is not None else None
        if (run is None) == (model is None):
            raise typer.BadParameter("Give exactly one of --run or --model")
        if (prompt is None) == (source is None) or (source is None) != (dest is None):
            raise typer.BadParameter("Give either --prompt, or both --input and --output")
        cfg = run.cfg if run is not None else load_config(str(model), overrides or [])
        loaded = _load_backend(backend, cfg, run)
        setup_telemetry(cfg, run_id or "")
        try:
            if source is not None and dest is not None:
                count = generate_batch(loaded, source, dest, thinking=thinking, cfg=cfg)
                message = f"Wrote {count} completions to {dest}"
            else:
                message = run_generate(loaded, str(prompt), thinking=thinking, cfg=cfg)
        finally:
            shutdown()
    typer.echo(message)


@app.command()
def serve(
    run_id: Annotated[
        str | None,
        typer.Option("--run", metavar="RUN_ID", help="Serve this Run's export."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Serve this registered base model instead."),
    ] = None,
    host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the vLLM command instead of running it.")
    ] = False,
    overrides: Overrides = None,
    runs_dir: RunsDir = Path("runs"),
) -> None:
    """Serve an OpenAI-compatible vLLM endpoint (needs the serve extra).

    For a Run, serves its merged_16bit export, or else the base model with its LoRA export.
    """
    from qwenft.config import load_config
    from qwenft.inference import serve as run_server
    from qwenft.inference import serve_command

    with _exit_codes():
        run = _read_run(runs_dir, run_id, overrides) if run_id is not None else None
        if (run is None) == (model is None):
            raise typer.BadParameter("Give exactly one of --run or --model")
        served: str | None = None
        adapter: Path | None = None
        if run is not None:
            cfg = run.cfg
            exports = run.run_dir / "exports"
            if (exports / "merged_16bit").is_dir():
                served = str(exports / "merged_16bit")
            elif (exports / "lora").is_dir():
                adapter = exports / "lora"
            else:
                raise ConfigError(
                    f"Run {run_id} has no lora or merged_16bit export. "
                    f"Run `qwenft export --run {run_id}` first"
                )
        else:
            cfg = load_config(str(model), overrides or [])
        if dry_run:
            command = serve_command(cfg, model=served, adapter=adapter, host=host, port=port)
            typer.echo(shlex.join(command))
            return
        code = run_server(cfg, model=served, adapter=adapter, host=host, port=port)
    raise typer.Exit(code)
