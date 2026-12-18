"""Run-local OpenTelemetry providers. Never replace the host application's globals."""

import logging
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import cast

from opentelemetry import trace
from opentelemetry.logs import SeverityNumber
from opentelemetry.sdk.logs import LoggerProvider, LogRecordProcessor
from opentelemetry.sdk.logs.export import (
    BatchLogRecordProcessor,
    ConsoleLogRecordExporter,
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    InMemoryMetricReader,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import Attributes

from qwenft.config import RunConfig
from qwenft.security import RedactingFilter, redact, redact_mapping


class _LogHandler(logging.Handler):
    def __init__(self, provider: LoggerProvider | None) -> None:
        super().__init__()
        self.provider = provider
        self.addFilter(RedactingFilter())

    def emit(self, record: logging.LogRecord) -> None:
        if self.provider is None:
            if (
                not logging.getLogger().handlers
                and logging.lastResort
                and record.levelno >= logging.lastResort.level
            ):
                logging.lastResort.handle(record)
            return
        self.provider.get_logger(record.name).emit(
            body=self.format(record),
            severity_text=record.levelname,
            severity_number=SeverityNumber.__members__.get(
                {"WARNING": "WARN", "CRITICAL": "FATAL"}.get(record.levelname, record.levelname),
                SeverityNumber.UNSPECIFIED,
            ),
        )


def _attributes(attrs: Attributes) -> Attributes:
    return cast(Attributes, redact_mapping(attrs or {}))


class _RedactingProcessor(SpanProcessor):
    """Sanitize completed spans, including SDK-generated status and exception events."""

    def __init__(self, processor: SpanProcessor) -> None:
        self.processor = processor

    def on_end(self, span: ReadableSpan) -> None:
        description = span.status.description
        self.processor.on_end(
            ReadableSpan(
                name=redact(span.name),
                context=span.context,
                parent=span.parent,
                resource=span.resource,
                attributes=_attributes(span.attributes),
                events=[
                    Event(redact(e.name), _attributes(e.attributes), e.timestamp)
                    for e in span.events
                ],
                links=[
                    trace.Link(link.context, _attributes(link.attributes)) for link in span.links
                ],
                kind=span.kind,
                status=trace.Status(
                    span.status.status_code, redact(description) if description else None
                ),
                start_time=span.start_time,
                end_time=span.end_time,
                instrumentation_scope=span.instrumentation_scope,
            )
        )

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.processor.force_flush(timeout_millis)

    def shutdown(self) -> None:
        self.processor.shutdown()


@dataclass
class MemoryExporter:
    metrics: InMemoryMetricReader = field(default_factory=InMemoryMetricReader)
    logs: InMemoryLogRecordExporter = field(default_factory=InMemoryLogRecordExporter)
    spans: InMemorySpanExporter = field(default_factory=InMemorySpanExporter)


@dataclass
class _Providers:
    traces: TracerProvider | None
    meters: MeterProvider | None
    handler: _LogHandler
    previous_level: int


_memory: MemoryExporter | None = None
_providers: _Providers | None = None
_logger = logging.getLogger("qwenft")


def memory_exporter() -> MemoryExporter:
    """Inspect the most recent Run, including after its providers were shut down."""
    if _memory is None:
        raise RuntimeError("Set observability.exporter=memory to capture telemetry")
    return _memory


def setup_telemetry(cfg: RunConfig, run_id: str = "") -> None:
    global _memory, _providers
    shutdown()
    _memory = None
    resource = Resource(
        {"service.name": "qwenft", "run_id": redact(run_id), "model": redact(cfg.model.hf_id)}
    )
    reader: MetricReader
    spans: SpanProcessor
    logs: LogRecordProcessor
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        reader = PeriodicExportingMetricReader(OTLPMetricExporter())
        spans = BatchSpanProcessor(OTLPSpanExporter())
        logs = BatchLogRecordProcessor(OTLPLogExporter())
    elif cfg.observability.exporter == "memory":
        _memory = MemoryExporter()
        reader = _memory.metrics
        spans = SimpleSpanProcessor(_memory.spans)
        logs = SimpleLogRecordProcessor(_memory.logs)
    elif cfg.observability.exporter == "console":
        reader = PeriodicExportingMetricReader(ConsoleMetricExporter(out=sys.stdout))
        spans = SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stdout))
        logs = SimpleLogRecordProcessor(ConsoleLogRecordExporter(out=sys.stdout))
    else:
        handler = _LogHandler(None)
        _providers = _Providers(None, None, handler, _logger.level)
        _logger.addHandler(handler)
        return

    meters = MeterProvider(metric_readers=[reader], resource=resource, shutdown_on_exit=False)
    traces = TracerProvider(resource=resource, shutdown_on_exit=False)
    traces.add_span_processor(_RedactingProcessor(spans))
    provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
    provider.add_log_record_processor(logs)
    handler = _LogHandler(provider)
    _providers = _Providers(traces, meters, handler, _logger.level)
    _logger.setLevel(logging.INFO)
    _logger.addHandler(handler)


def shutdown() -> None:
    """Flush the Run's signals and restore the application's logger."""
    global _providers
    if _providers is None:
        return
    active, _providers = _providers, None
    _logger.removeHandler(active.handler)
    _logger.setLevel(active.previous_level)
    if active.handler.provider:
        active.handler.provider.shutdown()
    active.handler.close()
    if active.meters:
        active.meters.shutdown()
    if active.traces:
        active.traces.shutdown()


@contextmanager
def traced(name: str) -> Iterator[trace.Span]:
    if _providers is None or _providers.traces is None:
        yield trace.INVALID_SPAN
    else:
        with _providers.traces.get_tracer("qwenft").start_as_current_span(name) as span:
            yield span


def current_trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None


def record_metrics(values: Mapping[str, float]) -> None:
    """Count Rollback and Incident deltas, and report the latest train and eval values."""
    if _providers is None or _providers.meters is None:
        return
    meter = _providers.meters.get_meter("qwenft")
    for name, value in values.items():
        if name in {"rollbacks", "incidents"}:
            meter.create_counter(name).add(value)
        else:
            meter.create_gauge(redact(name)).set(value)
