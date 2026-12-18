# qwenft

A production-grade, model-agnostic fine-tuning and inference pipeline built on
[Unsloth](https://github.com/unslothai/unsloth), starting from the Qwen3-14B
reasoning-conversational recipe.

A **Run** trains a LoRA adapter for one registered model on one GPU. It saves verified
**Checkpoints**, evaluates them, rolls back automatically when training degrades, files an
**Incident** when it degrades or fails, and records its lineage in `runs/<run id>/run.json`.
Once the final **Evaluation Gate** passes, you can generate, serve or export the model.
See `GLOSSARY.md` for these terms and `docs/adr/` for the architecture decisions.

## Quickstart: local, mock Backend (CPU, no weights)

The mock Backend runs the whole pipeline on CPU with a synthetic model and data, so you
can try every command without a GPU or the heavy extras.

```bash
uv sync --locked --group dev
uv run qwenft models
uv run qwenft train --model qwen3-14b --backend mock --resume demo --set observability.github_issues=false
uv run qwenft eval --run demo --backend mock
uv run qwenft generate --run demo --backend mock --prompt "What is 2 + 2?"
uv run qwenft generate --run demo --backend mock --no-thinking --prompt "Say hi"
uv run qwenft export --run demo --backend mock
```

Turn off `observability.github_issues` for trial Runs like this one, otherwise each
Incident opens a real GitHub issue through your authenticated `gh`.

## Quickstart: Colab GPU

Open `notebooks/colab_launcher.ipynb` in Colab on a GPU runtime and run all cells. It
installs `qwenft[gpu,tracking]` from the release tag `v0.1.0` (so every dependency is at its
pinned version), copies optional secrets from Colab `userdata` into the environment, mounts Google
Drive for Runs and Checkpoints, and calls `qwenft train`, then `eval`, `generate` and
`export`. Re-running the notebook after a disconnect resumes the same Run.

On any other GPU host, install the `gpu` extra and use the default Unsloth Backend:

```bash
uv sync --locked --extra gpu --extra cloud
uv run qwenft train --model qwen3-14b --resume qwen3-run-1 --set checkpoint.uri=s3://bucket/checkpoints
```

`checkpoint.uri` takes a local path, a mounted Google Drive folder or any fsspec URI. `s3://`
and `gs://` URIs need the `cloud` extra (`s3fs` and `gcsfs`); without it they fail with an
error naming the missing package.

## Commands

| Command | What it does |
| --- | --- |
| `qwenft models` | List the registered Model Configs. |
| `qwenft train --model NAME [--backend mock\|unsloth] [--set KEY=VALUE ...] [--resume RUN_ID] [--runs-dir DIR]` | Start a Run, or resume the Run `RUN_ID` from its latest good Checkpoint (it is started under that id if it does not exist yet). Re-running a finished Run is a no-op. |
| `qwenft eval --run RUN_ID [--backend ...]` | Evaluate the Run's latest good Checkpoint and print the metrics and Evaluation Gate decision as JSON. |
| `qwenft generate --run RUN_ID \| --model NAME (--prompt TEXT \| --input IN.jsonl --output OUT.jsonl) [--thinking\|--no-thinking]` | Generate with the Run's adapter (or a base model), with the notebook's sampling settings for each mode. Batch rows hold a `prompt` string or a `messages` chat. |
| `qwenft serve --run RUN_ID \| --model NAME [--host H] [--port P] [--dry-run]` | Serve an OpenAI-compatible vLLM endpoint (needs the `serve` extra) for the Run's `merged_16bit` export, or the base model with its `lora` export. |
| `qwenft export --run RUN_ID [--set export.kind=lora\|merged_16bit\|gguf]` | Export into `runs/<run id>/exports/<kind>` with a SHA-256 manifest. Refused unless the final Evaluation Gate passed. `--set export.push_to_hub=true --set export.repo_id=org/name` also pushes to a private Hub repository with `HF_TOKEN`. |

For example, serve the `demo` Run's adapter once it is exported (`--dry-run` prints the
vLLM command without starting it):

```bash
uv run qwenft serve --run demo --dry-run
uv run qwenft serve --run demo --host 0.0.0.0 --port 8000
```

`--set` overrides any Model Config field by its dotted path, for example
`--set train.max_steps=60 --set train.lr=1e-4 --set data.chat_ratio=0.5`. Values are YAML,
and unknown or invalid fields are rejected before any work starts. On an existing Run
(`eval`, `generate`, `serve`, `export`), only the `inference`, `export`, `observability` and
`retry` sections can be overridden: the training config and the Evaluation Gate stay as trained.

Hub pushes and GitHub Incident issues are retried with exponential backoff and jitter when
they fail transiently: `retry.attempts` (6), `retry.base_seconds` (2) and `retry.cap_seconds`
(300).

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Success. |
| 1 | Any other error, for example a missing extra or a network failure before a Run starts, or an interrupted Run (resume it with the `--resume` id it prints). |
| 2 | Config or input error: invalid `--set`, unknown model or Run, malformed batch input. Fix it, do not retry. |
| 3 | The Run ended degraded (final Evaluation Gate failed) or failed, including on an error after it started (it is marked `FAILED` with a `critical` Incident), `eval` found the gate failing, or `export` was refused. |

Secrets are read only from environment variables or Colab `userdata` (`HF_TOKEN`,
`GH_TOKEN`, OTLP headers, MLflow credentials) and are redacted from all output, logs,
spans, `run.json` and Incidents.

## Observability stack

Start a local OpenTelemetry Collector, Jaeger, Prometheus, Grafana and MLflow, then point
the pipeline at them:

```bash
docker compose -f deploy/docker-compose.yml up
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
uv sync --locked --extra gpu --extra tracking
uv run qwenft train --model qwen3-14b --set observability.tracker=mlflow
```

Traces: Jaeger at http://127.0.0.1:16686. Metrics: Prometheus at http://127.0.0.1:9090
and Grafana at http://127.0.0.1:3000. Runs: MLflow at http://127.0.0.1:5000. Without
`OTEL_EXPORTER_OTLP_ENDPOINT`, `observability.exporter` chooses `none` (default),
`console` or `memory`.

## Adding a model

Add one YAML Model Config to `configs/models/`. The file name is the model name. Only
`model.hf_id` and `model.chat_template` are required; everything else defaults to the
Qwen3-14B notebook recipe and can be set per model:

```yaml
# configs/models/mistral-7b.yaml
model:
  hf_id: unsloth/mistral-7b-instruct-v0.3-bnb-4bit
  chat_template: mistral
  lora:
    r: 16
train:
  lr: 1.0e-4
degradation:
  grad_norm_max: 5.0
gate:
  max_heldout_loss: 1.5
```

`qwenft models` lists it, and `qwenft train --model mistral-7b` trains it. Unknown fields
are rejected, so a typo fails at load time instead of silently changing a Run.

## Rollbacks and Incidents

A Degradation Trigger fires on a NaN or infinite loss, a loss spike above
`degradation.spike_sigma` standard deviations over a rolling window for
`degradation.spike_patience` steps, a gradient norm above `degradation.grad_norm_max`, or
an eval metric worse than the best Checkpoint by more than `degradation.eval_drop_rel`.

Each trigger causes a Rollback: restore the latest good Checkpoint (its SHA-256 manifest is
verified, and a corrupt one is skipped), halve the learning rate, skip the offending data
window and continue. Each Rollback files a `warn` Incident. After
`degradation.max_rollbacks` (3) Rollbacks the Run stops, is marked `FAILED`, files a
`critical` Incident and `qwenft train` exits 3. A Run that finishes training but fails its
final Evaluation Gate is marked `DEGRADED`, files a `warn` Incident with the gate's reasons
and also exits 3. A CUDA out-of-memory error is retried once
with half the batch and double the gradient accumulation, and the Run continues with them.
This fallback applies once per Run: another out-of-memory error later, or one at a
single-row batch, fails the Run.

Every Incident is written to `runs/<run id>/incidents/<id>.md` and `.json` (trigger details,
metrics window, Rollback history, Checkpoint used, config hash, git SHA and trace ID), and
opens a GitHub issue labelled `needs-triage` through `gh` when it is installed and
authenticated (`observability.github_issues`). Set `observability.webhook_env` to the name
of an environment variable holding a webhook URL to also POST the JSON report. A failed
delivery is recorded in the report and never stops the Run.

You can rehearse all of this on the mock Backend with fault injection, for example:

```bash
uv run qwenft train --model qwen3-14b --backend mock --set observability.github_issues=false --set faults.nan_step=7
uv run qwenft train --model qwen3-14b --backend mock --set observability.github_issues=false --set faults.spike_start=12 --set train.max_steps=80
```

The fault plan also has `faults.oom_step` (a step or a list of steps), `faults.grad_norm_step`, `faults.corrupt_step`
(corrupt the Checkpoint saved at that step) and `faults.interrupt_after_steps` (stop like
Ctrl-C after that many steps, to rehearse a resume).

## Development

Requires [uv](https://docs.astral.sh/uv/) 0.10.8 and Python 3.11.15.

```bash
uv sync --locked --group dev # core + dev dependencies (no GPU libraries)
uv run ruff check && uv run ruff format --check
uv run mypy src
uv run pytest
uv run qwenft version
```

Optional extras include `uv sync --extra gpu` (unsloth, torch, transformers, trl,
datasets), `--extra tracking` (mlflow), `--extra serve` (vllm) and `--extra cloud` (s3fs and
gcsfs for `s3://` and `gs://` Checkpoints). Tests never need them.

## Version pins

Pin Python, uv, all dependencies (including extras and build tools), CI runners
and container images to exact versions. Pin GitHub Actions to full commit SHAs
with the release tag in a comment. To upgrade, change the pin wherever it appears,
run `uv lock`, and submit the change and lockfile in one commit. Merge once CI passes.

Releases are tagged `v<version>` from `pyproject.toml`. The Colab launcher installs the tag
named by its `QWENFT_VERSION`, so bump both together and push the tag.
