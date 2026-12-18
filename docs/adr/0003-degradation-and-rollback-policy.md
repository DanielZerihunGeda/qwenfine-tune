# 3. Degradation Triggers and Rollback policy

Status: accepted

## Context
Long fine-tuning Runs can silently degrade (diverging loss, exploding gradients, regressing evals). We want automatic recovery with a hard stop.

## Decision
Degradation Triggers (thresholds per Model Config): NaN/Inf loss; a loss spike above 3 sigma over a rolling window persisting for N steps; grad-norm explosion; an eval metric drop of more than 5% relative to the best Checkpoint.

On a trigger, Rollback: restore the last good Checkpoint (manifest verified), halve the learning rate, skip the offending data window, resume. After 3 Rollbacks the Run stops, is marked failed, and an Incident is filed.

Errors: `tenacity` exponential backoff with jitter (base 2s, cap 5 min, 6 attempts) for retryable network/IO errors only. CUDA OOM gets one retry at half batch size and double gradient accumulation, then fails. Logic errors fail fast.

## Consequences
- Recovery is deterministic and testable with the mock Backend's fault injection.
- Bad data windows are skipped rather than retried forever.
