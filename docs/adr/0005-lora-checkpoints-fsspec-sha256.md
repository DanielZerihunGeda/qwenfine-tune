# 5. LoRA Checkpoints on fsspec URIs with SHA-256 manifests

Status: accepted

## Context
Runs execute on ephemeral GPU runtimes (e.g. Colab), so Checkpoints must survive the runtime and be verifiable before reuse.

## Decision
Checkpoints are LoRA adapters written every N steps to an fsspec URI (local path, Google Drive, S3 or GCS). Retention: the last 3 plus the best by eval. Each Checkpoint has a manifest listing every file with its SHA-256; the manifest is verified before resume or Rollback, and a mismatch makes the Checkpoint unusable.

## Consequences
- Storage backend is a URI choice, not a code change.
- Checkpoints are small (adapters only); merged/GGUF exports are separate, opt-in steps gated on the final Evaluation Gate.
