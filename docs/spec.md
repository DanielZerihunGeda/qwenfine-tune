# Spec: end-to-end Unsloth fine-tuning + inference pipeline

> Source of truth: GitHub issue [#1](https://github.com/DanielZerihunGeda/qwenfine-tune/issues/1). This file mirrors it, so update both together. Tickets are #1's sub-issues (#2 done; #3–#15 and #17 open).

## Problem Statement

The Unsloth notebook *Qwen3 (14B) Reasoning-Conversational* shows how to fine-tune a model, but it is a one-off, interactive, Colab-only script. It has no error handling or retries and records nothing about what a run used or produced. Nothing watches a run degrade (NaN loss, loss spikes, eval regressions), and there is no way to recover or report it. Training on a different base model means copying and editing cells. Hard-coded values, hidden state and silent failures make the outcome hard to trust, reproduce or audit.

## Solution

A model-agnostic fine-tuning and inference pipeline, packaged as a Python library with a `qwenft` command-line tool. It reproduces the notebook's recipe by default. A user picks a base model from a validated per-model registry and starts a **Run** on one GPU (Colab via a thin launcher notebook, or any GPU host). The pipeline then:

- trains a LoRA adapter on the notebook's reasoning/chat data mix (or the user's own data)
- saves verified **Checkpoints**
- evaluates them
- detects degradation and performs automatic **Rollbacks**
- files an **Incident** when a Run degrades or fails
- traces everything with OpenTelemetry and records full lineage in `run.json`

Once the final **Evaluation Gate** passes, the user can generate text (thinking on or off), serve the model, or export it. Development and CI never download model weights: everything is exercised through a mock **Backend** on CPU.

**Current state:** the scaffold ticket (#2) is merged into `feat/finetune-pipeline`. It provides the package, a command-line app with only a `version` command, CI (ruff, mypy strict, pytest), ADRs 0001–0005 and `GLOSSARY.md`. Everything below that is not part of the scaffold remains to be built.

## User Stories

1. As an ML engineer, I want to start a fine-tuning Run with one command naming a registered model, so that I don't have to edit notebook cells.
2. As an ML engineer, I want the default Run to reproduce the Unsloth Qwen3-14B notebook recipe (4-bit load, LoRA r=32, the notebook's hyperparameters and seeds), so that I start from a known-good baseline.
3. As an ML engineer, I want to override any config value from the command line, so that I can try variations without editing files.
4. As an ML engineer, I want invalid or unknown config fields rejected before any work starts, with a clear message, so that typos don't silently change a Run.
5. As an ML engineer, I want to add a new base model by adding one YAML Model Config, so that the pipeline works across Qwen, Llama, Gemma and others without code changes.
6. As an ML engineer, I want to list the registered models, so that I know what I can train.
7. As an ML engineer, I want the default training data to be the notebook mix (OpenMathReasoning-mini for reasoning plus FineTome-100k for chat, about 75/25), so that I get both reasoning and conversational ability.
8. As an ML engineer, I want to set the reasoning/chat ratio, so that I can tune the balance.
9. As an ML engineer, I want to bring my own chat-format JSONL data, so that I can fine-tune on domain data.
10. As an ML engineer, I want chat examples marked as "no thinking" the way the notebook does it, so that the model keeps its thinking/non-thinking behaviour.
11. As an ML engineer, I want a held-out split carved from the training mix deterministically, so that eval loss is comparable across Runs.
12. As an ML engineer, I want data shuffling and sampling seeded, so that the same config always yields the same data order.
13. As an ML engineer, I want Checkpoints saved every N steps as LoRA adapters, so that I never lose much progress.
14. As an ML engineer, I want Checkpoints written to a configurable location (local disk, Google Drive, S3 or GCS), so that they outlive a Colab session.
15. As an ML engineer, I want each Checkpoint verified against a SHA-256 manifest before it is used, so that a corrupt file never gets loaded.
16. As an ML engineer, I want only the last 3 Checkpoints plus the best by eval kept, so that storage doesn't grow without bound.
17. As an ML engineer, I want an interrupted Run to resume from its latest good Checkpoint when I re-run it, so that Colab disconnects cost little.
18. As an ML engineer, I want re-running a finished Run to be a no-op, so that job retries and queues are safe.
19. As an ML engineer, I want held-out loss and perplexity computed at each evaluation, so that I can track generalisation.
20. As an ML engineer, I want exact-match accuracy on a fixed 200-sample GSM8K/MATH subset (thinking on), so that I can measure reasoning ability consistently.
21. As an ML engineer, I want answer extraction to handle boxed answers, final numbers and "####" forms, so that the score reflects correctness rather than formatting.
22. As an ML engineer, I want a pluggable judge hook for chat-regression checks, so that I can add an LLM judge later without changing the pipeline.
23. As an ML engineer, I want NaN/Inf loss detected immediately, so that a broken Run doesn't keep burning GPU time.
24. As an ML engineer, I want sustained loss spikes (more than 3σ over a rolling window for N steps) detected, so that instability is caught early without false alarms from normal noise.
25. As an ML engineer, I want gradient-norm explosions detected, so that divergence is caught before the loss shows it.
26. As an ML engineer, I want an eval drop of more than 5% relative to the best Checkpoint detected, so that the model's quality never regresses unnoticed.
27. As an ML engineer, I want every Degradation Trigger threshold set per Model Config, so that each model gets thresholds that suit it.
28. As an ML engineer, I want a Degradation Trigger to roll back automatically (restore the last good Checkpoint, halve the LR, skip the offending data window, resume), so that Runs recover without me.
29. As an ML engineer, I want a Run to stop and be marked failed after 3 Rollbacks, so that a hopeless Run doesn't loop forever.
30. As an ML engineer, I want a CUDA out-of-memory error retried once with half the batch size and double the gradient accumulation, so that the effective batch size stays the same and the Run survives.
31. As an ML engineer, I want network and IO failures (HF Hub, datasets, checkpoint storage, MLflow, OTLP, GitHub) retried with exponential backoff and jitter, so that transient outages don't kill Runs.
32. As an ML engineer, I want logic and config errors to fail fast without retries, so that bugs surface immediately.
33. As an on-call engineer, I want every Rollback and every failed Run to produce an Incident report (Markdown and JSON) in the run directory, so that I can see what happened.
34. As an on-call engineer, I want each Incident to also open a GitHub issue labelled `needs-triage`, so that degradations enter our normal triage flow.
35. As an on-call engineer, I want an optional webhook for Incidents, so that I can route them to chat or paging later.
36. As an on-call engineer, I want a failure to deliver an Incident never to crash the Run, with the failure recorded in the report, so that reporting problems don't cause training problems.
37. As an on-call engineer, I want each Incident to include the trigger details, the metrics window, the Rollback history, the Checkpoint used, the config hash, the git SHA and the trace ID, so that I can diagnose without reproducing.
38. As an ML engineer, I want every Run to write a `run.json` with the git SHA (and a dirty flag), config hash, dataset fingerprints, library versions, seed, GPU, OpenTelemetry trace ID, timestamps and status, so that every result can be traced back to its inputs.
39. As a platform engineer, I want traces, metrics and logs exported over OTLP to an endpoint set by environment variable, so that I can point them at any backend.
40. As a platform engineer, I want a local docker-compose stack (OpenTelemetry Collector, Jaeger, Prometheus, Grafana, MLflow), so that I can see Runs with no SaaS account.
41. As an ML engineer, I want loss, gradient norm, learning rate, eval metrics, Rollbacks and Incidents sent as metrics and logged to MLflow, so that I can compare Runs.
42. As a security-conscious user, I want secrets read only from environment variables or Colab `userdata`, and redacted from logs, spans, `run.json` and Incidents, so that tokens never leak.
43. As an ML engineer, I want to generate from a fine-tuned adapter with thinking on or off, using the notebook's sampling settings for each mode, so that inference behaves as the model was trained.
44. As an ML engineer, I want batch generation from a JSONL file of prompts to a JSONL file of outputs, so that I can run offline evals and demos.
45. As an ML engineer, I want an optional OpenAI-compatible vLLM server for the merged model or adapter, so that applications can call it over HTTP.
46. As a platform engineer, I want each inference request traced (latency, token counts) with prompt text excluded by default, so that I can monitor serving without leaking data.
47. As an ML engineer, I want to export the LoRA adapter (default), merged 16-bit weights or GGUF (default q4_k_m), so that I can deploy to different runtimes.
48. As an ML engineer, I want export refused unless the final Evaluation Gate passes, so that degraded models never ship.
49. As an ML engineer, I want an export manifest with SHA-256 hashes, so that deployed artifacts can be checked against what was produced.
50. As an ML engineer, I want pushing to the HF Hub to be optional and off by default, so that nothing is published by accident.
51. As a Colab user, I want a thin launcher notebook that installs the package, reads secrets from Colab, mounts Drive for Checkpoints and calls the command-line tool, so that I get the full pipeline without duplicated logic.
52. As a developer, I want every behaviour testable on CPU with a mock Backend that injects NaN, spike, out-of-memory and corruption faults, so that Rollback and Incident paths are proven without a GPU or model weights.
53. As a developer, I want CI to run lint, strict type checks and tests on every push without heavy ML dependencies, so that feedback is fast and cheap.
54. As a developer, I want heavy libraries (unsloth, torch, trl, datasets, mlflow, vllm) imported only when actually used, so that the core installs and imports quickly.
55. As a team member, I want distinct exit codes (0 ok, 2 config error, 3 degraded/failed Run, 1 other), so that schedulers and scripts can react correctly.
56. As a maintainer, I want every dependency, container image, CI runner and CI action pinned to an exact version, so that an upstream release can never silently break a build or a Run.
57. As a team member, I want the architectural decisions recorded as ADRs and the terms defined in the glossary, so that future contributors share the same language.

## Implementation Decisions

- **Scope of a Run:** one GPU per Run. The pipeline scales out by running many independent, resumable, idempotent Runs, not through multi-GPU training (ADR 0002).
- **Backend:** a single Backend interface with two implementations: the Unsloth Backend for production (lazy imports, mirrors the notebook's load, LoRA and chat-template calls) and a mock Backend for tests (deterministic loss curve, fault plan, adapter state that can be saved and restored). No other Backend (ADR 0001). Interface: load the model, prepare LoRA, train a step (returns loss, grad norm, LR), set the LR, save and load the adapter, compute loss on a batch, generate (thinking flag plus sampling params), export (lora, merged_16bit, gguf).
- **Config:** a pydantic-validated Run config made of Model, Data, Train, Degradation, Checkpoint, Inference, Export and Observability sections. Extra fields are forbidden. Model Configs come from a YAML registry: Qwen3-14B as the reference, Llama 3.1 8B and Gemma 3 12B as samples. Command-line overrides use `key=value`. A deterministic config hash (SHA-256 of canonical JSON) identifies the Run's config for resume and lineage. Defaults reproduce the notebook (see Further Notes).
- **Data:** dataset adapters (OpenMathReasoning, ShareGPT/FineTome, local JSONL) all produce chat-format records. The mixture builder keeps all reasoning rows and subsamples chat to the target ratio with a seed, then shuffles with a seed. Also: a held-out split, a batch iterator that can skip a step window and resume from a position, and dataset fingerprints. HF downloads are retried with backoff.
- **Checkpoint store:** fsspec-based. Saves are atomic (written to a temporary prefix, then published). Each Checkpoint carries a manifest of per-file SHA-256 hashes, metrics, config hash and Run id. Retention keeps the last N plus the best. The store offers latest-good, best and restore. A corrupt Checkpoint is skipped (ADR 0005).
- **Degradation monitor:** pure logic, made of per-trigger detectors (non-finite loss, loss spike, grad-norm explosion, eval regression with the direction known per metric). Each trigger is a serializable record (kind, step, observed value, threshold, window stats). The monitor resets after a Rollback (ADR 0003).
- **Training orchestrator:** owns the Run lifecycle: resume detection; the step loop with the out-of-memory fallback; Checkpoint and eval cadence; best tracking; the Rollback policy (restore the last good Checkpoint, halve the LR, skip the window, at most 3 Rollbacks); Incident filing; status transitions in `run.json`; and telemetry flush on every exit path.
- **Evaluation:** held-out loss and perplexity, exact match on a pinned 200-sample subset (ids recorded), a judge hook (no judge by default) and the Evaluation Gate (pass or fail with reasons), which export and final Run status both use.
- **Resilience:** an error taxonomy (retryable, fatal, out-of-memory) and a classifier that works without importing torch. A backoff policy: exponential with jitter, base 2s, cap 5 min, 6 attempts, retries only errors classified as retryable, records a span event per attempt. Out-of-memory fallback: retry once at half batch and double gradient accumulation, then fatal.
- **Security:** secrets are looked up from the environment, then Colab `userdata`. A redaction filter covers known secret env-var values and token patterns, and applies to logging, span and log exporters, `run.json` and Incidents.
- **Observability:** OpenTelemetry tracer, meter and logger providers, using OTLP when the endpoint env var is set, otherwise console, none, or an in-memory exporter chosen by config. Spans: a root span per Run, child spans for steps, evals, Checkpoints, Rollbacks and inference requests. A tracker interface with an MLflow implementation (optional extra) and a null implementation as the default. The `run.json` manifest is described in user story 38. A docker-compose stack for local viewing (ADR 0004).
- **Incidents:** an Incident record, a reporter that always writes Markdown and JSON, and sinks. The GitHub sink runs `gh` as a subprocess with backoff, creates the label if missing, and is disabled with a warning when `gh` is unavailable. The webhook sink is off by default. Sink failures are recorded, never raised.
- **Inference:** generate with a thinking toggle and per-mode default sampling (thinking: temp 0.6, top_p 0.95, top_k 20, 1024 tokens; non-thinking: temp 0.7, top_p 0.8, top_k 20, 256 tokens), JSONL batch in and out, and a vLLM server launcher (optional extra, arguments built from config, LoRA path supported).
- **Export:** gated on the Evaluation Gate. Supports lora, merged_16bit and gguf (configurable quant methods), writes an export manifest, and can optionally push to the Hub (off by default).
- **Command-line tool:** `train`, `eval`, `generate`, `serve`, `export`, `models` and `version`. `--backend mock|unsloth`, repeatable `--set key=value`, `--resume <run id>`. Exit codes as in user story 55.
- **Packaging:** Python 3.11 with `uv`. The core dependencies stay light. Optional extras: `gpu`, `tracking` and `serve`. `gpu` and `serve` are declared as conflicting so the resolver keeps their torch builds separate.
- **Version pinning (no `latest`, no floating versions anywhere):**
  - `pyproject.toml`: every runtime dependency, optional extra and dev dependency is pinned exactly (`==`). Floors (`>=`) and unbounded ranges are not allowed. `requires-python` and `.python-version` name an exact patch release (e.g. 3.11.x). `uv.lock` is committed, and CI installs with `--locked`.
  - The docker-compose stack (OpenTelemetry Collector, Jaeger, Prometheus, Grafana, MLflow) and any other container image use explicit version tags, preferably with an `@sha256:` digest. Never `latest` or a tag without a version.
  - GitHub Actions: the runner image is pinned (e.g. `ubuntu-24.04`, not `ubuntu-latest`). Every `uses:` action is pinned to a full release tag or commit SHA, not a floating major tag. The uv version is pinned in the setup step.
  - The Colab launcher installs the package and its extras at pinned versions.
  - Upgrades are deliberate: change the pin, run `uv lock`, CI green, in one commit.
- **Delivery workflow:** integration branch `feat/finetune-pipeline`; one branch per ticket, `ticket/<#>-<slug>`, cut from the integration tip. A ticket must pass ruff, mypy and pytest, then merge the integration tip into itself and push. It is then merged `--no-ff` into the integration branch, re-tested and pushed, and the ticket is closed with the merge SHA. At the end, a code review, then PR #16 into `main`. Merging to `main` is left to the maintainer.

## Testing Decisions

- **What makes a good test:** it checks only behaviour a user or operator can see, never internal calls or private state. Tests stay valid if the internals are refactored.
- **Main seam: a Run started from the command line with the mock Backend.** Most tests run `qwenft train / eval / generate / export` with `--backend mock` (plus a fault plan where needed) and check the outcomes listed above: exit code, `run.json`, stored Checkpoints, Incident files, spans and metrics, `gh` calls. They use only config-level substitutes, not new code seams: a temp-dir or `memory://` Checkpoint store, the in-memory telemetry exporter, a fake `gh` executable on `PATH`, and a local HTTP listener for the webhook.
- **Scenarios required at the main seam:**
  - a clean Run succeeds
  - NaN at step k leads to one Rollback, a halved LR, and the Run completing
  - a persistent spike leads to 3 Rollbacks, a failed Run, a critical Incident and exit code 3
  - out-of-memory leads to the batch being halved once
  - an interrupted Run resumes from the latest Checkpoint
  - a corrupt latest Checkpoint makes the Run fall back to the previous one
  - a failing Evaluation Gate blocks export
  - an invalid config exits with code 2
  - secrets never appear in any output
  - thinking on and off produce the right sampling settings and output shape
- **Pure logic tested directly, as the exception:** table-driven tests for Degradation Trigger maths (including no false positives on normal noisy, decreasing curves) and for exact-match answer extraction and normalisation, where whole Runs would be slow and obscure the cases.
- **Not tested here:** the real Unsloth Backend, vLLM serving and real Hub pushes. They need a GPU, weights or credentials and are checked manually on a GPU runtime. Tests only confirm that importing the package never pulls in heavy libraries.
- **Prior art:** the scaffold's command-line smoke test (typer's CliRunner calling `version`) is the pattern for main-seam tests.
- **CI:** ruff, ruff format check, mypy strict and pytest, installing only the core and dev dependencies. Everything runs on CPU, with no network and no model downloads.

## Out of Scope

- Multi-GPU or distributed training (DDP, FSDP, DeepSpeed).
- Backends other than Unsloth (plain TRL/PEFT, Axolotl and others).
- RL or preference training (GRPO, DPO).
- A default LLM judge or any calls to external judge APIs.
- Hosted or SaaS observability set up by default (the OTLP endpoint can point there, but nothing is configured).
- Cloud job orchestration (Modal, RunPod, k8s), beyond the package being runnable on such hosts.
- GPU jobs in CI.
- Merging the integration branch to `main`.

## Further Notes

- **Notebook defaults to reproduce:**
  - Model: `unsloth/Qwen3-14B`, max_seq_length 2048, 4-bit load.
  - LoRA: r 32, alpha 32, dropout 0, q/k/v/o/gate/up/down projections, Unsloth gradient checkpointing, random_state 3407.
  - Data: OpenMathReasoning-mini `cot` split plus FineTome-100k. Chat is subsampled to a 25% share with seed 2407, then shuffled with seed 3407. " /no_think" is appended to chat user turns.
  - Training: SFT with batch 2, gradient accumulation 4, warmup 5, lr 2e-4, adamw_8bit, weight decay 0.01, linear scheduler, seed 3407.
  - Sampling: as listed under Inference.
- **Pins:** the notebook pins `transformers==4.57.6` and `trl==0.22.2`. The `gpu` extra should honour compatible versions.
- **Monitoring hook:** HF `TrainerCallback` works with Unsloth's trainer (`on_log` gets loss and grad_norm, and training can be stopped from a callback). The Unsloth Backend can use this for per-step monitoring. Unsloth has no built-in Rollback.
- **The merged scaffold breaks the pinning decision and must be brought in line:** `pyproject.toml` uses `>=` floors for all dependencies and extras; `.python-version` and `requires-python` are not exact patch versions; CI uses `ubuntu-latest`, `actions/checkout@v4` and `astral-sh/setup-uv@v6` (floating major tags), and does not pin the uv version.
- **Tickets:** the sub-issues #3–#15 of this spec cover the remaining work. #2 (scaffold) is done.
- **Constraint:** the dev machine has limited free disk (about 3 GB). Never install the `gpu`, `serve` or `tracking` extras there.
