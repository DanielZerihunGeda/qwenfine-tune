# 4. OpenTelemetry + self-hosted MLflow observability stack

Status: accepted

## Context
Runs, evaluations and inference need tracing, metrics and logs, plus experiment tracking. We do not want to depend on a SaaS by default.

## Decision
Instrument with OpenTelemetry (traces, metrics, logs) exported over OTLP; the endpoint comes from the standard OTel env vars. Track experiments in self-hosted MLflow (optional `tracking` extra). A local docker-compose stack provides OTel Collector, Jaeger, Prometheus, Grafana and MLflow. A redaction filter on logging and OTel exporters keeps secrets out of logs, spans and `run.json`.

## Consequences
- With no endpoint configured, telemetry is a no-op and nothing breaks.
- SaaS backends can be used by pointing OTLP at them; no code change.
