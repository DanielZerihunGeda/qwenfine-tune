# Glossary

Domain vocabulary for qwenft. Use these terms (and not synonyms) in code, tests, issues and docs.

**Run**
One fine-tuning job on one GPU for one Model Config. It has a run directory holding `run.json` (git SHA, config hash, dataset fingerprints, library versions, seed, GPU, OTel trace ID), its Checkpoints and any Incident reports. A Run is resumable and idempotent. _Avoid_: job, experiment (MLflow's term for a group of Runs).

**Checkpoint**
A LoRA adapter snapshot of a Run at a given step, written to an fsspec URI with a SHA-256 manifest that is verified before resume or Rollback. The last 3 plus the best-by-eval are kept. A Checkpoint is *good* if it passed its evaluations and no Degradation Trigger fired before it. _Avoid_: snapshot, save.

**Model Config**
The pydantic-validated YAML entry in the per-model registry describing one base model: model name, LoRA settings, training hyperparameters, chat template, Degradation Trigger thresholds and Evaluation Gate settings. _Avoid_: model card, profile.

**Backend**
The implementation that actually loads a model, trains and generates. Production uses the Unsloth Backend; tests use the mock Backend (CPU-only, no weights, supports fault injection). _Avoid_: engine, driver.

**Degradation Trigger**
A rule that declares training performance degraded: NaN/Inf loss, a loss spike above 3 sigma over a rolling window persisting N steps, a grad-norm explosion, or an eval metric drop of more than 5% relative to the best Checkpoint. Thresholds live in the Model Config. _Avoid_: alarm, alert.

**Rollback**
The response to a Degradation Trigger: restore the last good Checkpoint, halve the learning rate, skip the offending data window, then resume. After 3 Rollbacks in one Run, the Run stops, is marked failed and an Incident is filed. _Avoid_: revert, restore (on its own).

**Incident**
A record that a Run degraded or failed: a Markdown + JSON report in the run directory and a GitHub issue labelled `needs-triage` (plus an optional webhook). It references `run.json`. _Avoid_: alert, ticket.

**Evaluation Gate**
A pass/fail check on a Checkpoint's evaluation results (held-out loss/perplexity, exact match on the fixed GSM8K/MATH subset, optional judge hook). The final Evaluation Gate must pass before any export (LoRA, merged 16-bit, GGUF). _Avoid_: quality check.
