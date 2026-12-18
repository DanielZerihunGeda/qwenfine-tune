import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from qwenft import observability as obs
from qwenft.config import load_config


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    yield
    obs.shutdown()


@pytest.fixture
def config():
    return load_config("qwen3-14b", {"observability.exporter": "memory"})


def test_decorated_steps_join_only_their_own_run(config):
    @obs.traced("train.step")
    def step():
        return obs.current_trace_id()

    assert step() is None
    ids = []
    for run_id in ("first", "second"):
        obs.setup_telemetry(config, run_id)
        with obs.traced("train.run"):
            ids.append(step())
        obs.shutdown()
        child, root = obs.memory_exporter().spans.get_finished_spans()
        assert child.name == "train.step"
        assert child.parent == root.context
        assert ids[-1] == f"{root.context.trace_id:032x}"
        assert root.resource.attributes["run_id"] == run_id
        assert root.resource.attributes["service.name"] == "qwenft"
        assert root.resource.attributes["model"] == "unsloth/Qwen3-14B"
    assert ids[0] != ids[1]


def test_exported_span_redacts_attributes_events_and_automatic_exception(config, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "raw-secret")
    obs.setup_telemetry(config, "raw-secret")
    with pytest.raises(ValueError), obs.traced("train.raw-secret") as span:
        span.set_attribute("hf_fake0123456789abcdefghij", ("raw-secret", "public"))
        span.add_event("raw-secret", {"HF_TOKEN": "another-value"})
        raise ValueError("raw-secret")
    (exported,) = obs.memory_exporter().spans.get_finished_spans()
    output = exported.to_json()
    assert "exception.stacktrace" in output
    assert "public" in output and "[REDACTED]" in output
    assert "raw-secret" not in output
    assert "another-value" not in output
    assert "hf_fake0123456789abcdefghij" not in output


def test_run_metrics_track_latest_values_and_count_occurrences(config):
    obs.setup_telemetry(config, "metrics")
    obs.record_metrics({"train.loss": 7.0, "rollbacks": 1})
    obs.record_metrics(
        {
            "train.loss": 3.0,
            "train.lr": 0.0002,
            "train.grad_norm": 2.5,
            "eval.exact_match": 0.75,
            "rollbacks": 1,
            "incidents": 1,
        }
    )
    obs.shutdown()
    (resource,) = obs.memory_exporter().metrics.get_metrics_data().resource_metrics
    assert resource.resource.attributes["run_id"] == "metrics"
    (scope,) = resource.scope_metrics
    assert {m.name: m.data.data_points[0].value for m in scope.metrics} == {
        "train.loss": 3.0,
        "train.lr": 0.0002,
        "train.grad_norm": 2.5,
        "eval.exact_match": 0.75,
        "rollbacks": 2,
        "incidents": 1,
    }


def test_run_logs_include_trace_and_redact_exception_before_propagating(config, caplog):
    for _ in range(2):
        obs.setup_telemetry(config)
        with obs.traced("eval"):
            expected_id = obs.current_trace_id()
            try:
                raise ValueError("hf_sensitive0123456789abcdefghij")
            except ValueError:
                logging.getLogger("qwenft.training").exception(
                    "failed %s", "ghp_unsafe0123456789abcdefghij"
                )
        obs.shutdown()
        (record,) = obs.memory_exporter().logs.get_finished_logs()
        assert f"{record.log_record.trace_id:032x}" == expected_id
        assert "failed [REDACTED]" in record.log_record.body
        assert "ValueError" in record.log_record.body
        for secret in ("hf_sensitive0123456789abcdefghij", "ghp_unsafe0123456789abcdefghij"):
            assert secret not in record.to_json() + caplog.text


def test_console_flushes_all_three_signals(config, capsys):
    config.observability.exporter = "console"
    obs.setup_telemetry(config)
    with obs.traced("console.trace"):
        logging.getLogger("qwenft").info("console.log")
        obs.record_metrics({"train.lr": 0.2})
    obs.shutdown()
    output = capsys.readouterr().out
    assert "console.trace" in output and "console.log" in output and "train.lr" in output


def test_default_has_no_export_and_keeps_ordinary_logs_safe(caplog, capsys):
    obs.setup_telemetry(load_config("qwen3-14b"))
    with obs.traced("off") as span:
        assert not span.is_recording()
        logging.getLogger("qwenft.training").warning("token %s", "ghp_private0123456789abcdefghij")
        obs.record_metrics({"train.loss": 1})
    obs.shutdown()
    assert "token [REDACTED]" in caplog.text
    assert capsys.readouterr().out == ""


def test_otlp_endpoint_overrides_config_and_flushes_on_shutdown(config, monkeypatch):
    received = {}

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            received[self.path] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()

    with HTTPServer(("127.0.0.1", 0), Collector) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            for signal in ("", "_TRACES", "_METRICS", "_LOGS"):
                for key in ("HEADERS", "ENDPOINT", "COMPRESSION", "PROTOCOL"):
                    monkeypatch.delenv(f"OTEL_EXPORTER_OTLP{signal}_{key}", raising=False)
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            monkeypatch.setenv(
                "OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{server.server_port}"
            )
            obs.setup_telemetry(config)
            with obs.traced("otlp.trace"):
                logging.getLogger("qwenft").info("otlp.log ghp_secret0123456789abcdefghij")
                obs.record_metrics({"train.loss": 1})
            obs.shutdown()
        finally:
            server.shutdown()
            thread.join()
    assert b"otlp.trace" in received["/v1/traces"]
    assert b"otlp.log [REDACTED]" in received["/v1/logs"]
    assert b"train.loss" in received["/v1/metrics"]


def test_binary_span_attributes_cannot_bypass_redaction(config):
    obs.setup_telemetry(config)
    with obs.traced("binary") as span:
        span.set_attribute("payload", b"\xfe hf_bytes0123456789abcdefghij")
    (exported,) = obs.memory_exporter().spans.get_finished_spans()
    assert exported.attributes["payload"] == b"\xfe [REDACTED]"
