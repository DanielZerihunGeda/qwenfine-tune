# 2. One GPU per Run; scale by running many independent jobs

Status: accepted

## Context
Unsloth's open-source path targets a single GPU. Multi-GPU/distributed training adds substantial complexity and failure modes.

## Decision
Every Run uses exactly one GPU. Scaling means launching many independent Runs. Runs are resumable (from the latest verified Checkpoint) and idempotent (re-launching a completed Run is a no-op; re-launching an interrupted Run resumes it).

## Consequences
- No distributed-training code or launcher.
- The run directory and `run.json` are the unit of identity and state.
- Throughput is bounded per Run by one GPU's memory and speed.
