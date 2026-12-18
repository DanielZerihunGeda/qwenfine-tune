# qwenft

Unsloth LoRA fine-tuning + inference. One **Run** = one model, one GPU. Terms: `GLOSSARY.md`. Decisions: `docs/adr/`.

## Install

```bash
uv sync --locked --group dev                # core + dev, no GPU libs
uv sync --locked --extra gpu                # unsloth, torch, transformers, trl, datasets
uv sync --locked --extra gpu --extra cloud  # + s3fs, gcsfs for s3:// and gs:// Checkpoints
```

Other extras: `tracking` (mlflow), `serve` (vllm).

## Quickstart: local mock (CPU, no weights)

```bash
uv run qwenft models
uv run qwenft train --model qwen3-14b --backend mock --resume demo --set observability.github_issues=false
uv run qwenft eval --run demo --backend mock
uv run qwenft generate --run demo --backend mock --prompt "What is 2 + 2?"
uv run qwenft generate --run demo --backend mock --no-thinking --prompt "Say hi"
uv run qwenft export --run demo --backend mock
uv run qwenft serve --run demo --dry-run
```

- `observability.github_issues=false`: no real GitHub issues from trial Runs.

## Quickstart: Colab GPU

- Open `notebooks/colab_launcher.ipynb` on a GPU runtime. Run all.
- Installs `qwenft[gpu,tracking]` from release tag `v0.1.0`.
- Secrets from Colab `userdata`. Runs and Checkpoints on Google Drive.
- Re-run after disconnect: resumes same Run.

Other GPU host:

```bash
uv run qwenft train --model qwen3-14b --resume run-1 --set checkpoint.uri=s3://bucket/checkpoints
```

- `s3://` / `gs://` need the `cloud` extra.

## Commands

| Command | Does |
| --- | --- |
| `qwenft models` | List Model Configs. |
| `qwenft train --model NAME [--backend mock\|unsloth] [--set K=V ...] [--resume RUN_ID] [--runs-dir DIR]` | Start or resume a Run. Finished Run: no-op. |
| `qwenft eval --run RUN_ID` | Eval latest good Checkpoint. JSON: metrics, gate, task ids. |
| `qwenft generate --run RUN_ID \| --model NAME (--prompt TEXT \| --input IN.jsonl --output OUT.jsonl) [--thinking\|--no-thinking]` | Generate. Rows: `prompt` or `messages`. |
| `qwenft serve --run RUN_ID \| --model NAME [--host H] [--port P] [--dry-run]` | vLLM OpenAI server. Needs `serve` extra and an export. |
| `qwenft export --run RUN_ID [--set export.kind=lora\|merged_16bit\|gguf]` | Export + SHA-256 manifest. Only if final gate passed. |

- `--set`: dotted config path, YAML value. Unknown or invalid: exit 2.
- Existing Run: only `inference`, `export`, `observability`, `retry` overridable.
- Hub push: `--set export.push_to_hub=true --set export.repo_id=org/name`. Needs `HF_TOKEN`. Private repo.
- Secrets: env or Colab `userdata` only. Redacted everywhere.

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | OK. |
| 1 | Other error before a Run starts. Interrupted Run (resume with `--resume`). |
| 2 | Bad config or input. |
| 3 | Run DEGRADED or FAILED. `eval` gate failed. Export refused. |

## Observability stack

```bash
docker compose -f deploy/docker-compose.yml up
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
uv run qwenft train --model qwen3-14b --set observability.tracker=mlflow
```

- Jaeger :16686, Prometheus :9090, Grafana :3000, MLflow :5000.
- No OTLP endpoint: `observability.exporter=none|console|memory`.

## Add a model

`configs/models/<name>.yaml`. Required: `model.hf_id`, `model.chat_template`. Rest defaults to the Qwen3-14B recipe.

```yaml
model:
  hf_id: unsloth/mistral-7b-instruct-v0.3-bnb-4bit
  chat_template: mistral
train:
  lr: 1.0e-4
degradation:
  grad_norm_max: 5.0
```

```bash
uv run qwenft train --model mistral-7b
```

## Rollbacks and Incidents

- Triggers: NaN/Inf loss; loss spike (`degradation.spike_sigma`, `spike_window`, `spike_patience`); grad norm > `grad_norm_max`; eval worse than best by > `eval_drop_rel`.
- Trigger: restore latest good Checkpoint, halve LR, skip data window, continue. `warn` Incident.
- `degradation.max_rollbacks` (3) used up: FAILED, `critical` Incident, exit 3.
- Error mid-Run: FAILED, `critical` Incident, exit 3.
- Final gate fails: DEGRADED, `warn` Incident, exit 3. Default gate: fail on regression vs best Checkpoint. `gate.*` limits optional.
- Out of memory: once per Run, half batch, double grad accumulation. Again: FAILED.
- Incident: `runs/<run id>/incidents/<id>.md` + `.json`; GitHub issue `needs-triage` via `gh`; optional webhook (`observability.webhook_env`). Delivery failure never stops the Run.
- Retries: `retry.attempts` (6), `retry.base_seconds` (2), `retry.cap_seconds` (300).
- Mock faults: `faults.nan_step`, `spike_start`, `grad_norm_step`, `oom_step`, `corrupt_step`, `interrupt_after_steps`.

```bash
uv run qwenft train --model qwen3-14b --backend mock --set observability.github_issues=false --set faults.nan_step=7
```

## Development

```bash
uv lock --check && uv run ruff check && uv run ruff format --check && uv run mypy src && uv run pytest -q
```

- uv 0.10.8, Python 3.11.15. All pins `==`. Upgrade: change pin, `uv lock`, one commit.
- Release tag `v<version>` from `pyproject.toml`. Bump launcher `QWENFT_VERSION` with it.
