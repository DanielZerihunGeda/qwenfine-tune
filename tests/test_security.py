import io
import logging
import sys
from types import SimpleNamespace

import pytest

from qwenft.security import RedactingFilter, get_secret, redact, redact_mapping


@pytest.mark.parametrize(
    "name",
    [
        "HF_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "MLFLOW_TRACKING_PASSWORD",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "WANDB_API_KEY",
        "MLFLOW_TRACKING_TOKEN",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_EXPORTER_OTLP_METRICS_HEADERS",
        "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ],
)
def test_known_environment_values_are_redacted(monkeypatch, name):
    monkeypatch.setenv(name, "a+secret[42]")
    assert redact("input a+secret[42]") == "input [REDACTED]"


HF_TOKEN = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
GH_TOKEN = "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"


@pytest.mark.parametrize(
    "token",
    [
        HF_TOKEN,
        "hf_abcdefghijklmnopqrst",
        GH_TOKEN,
        "gho_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
        "github_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123",
        "Bearer private.a/b+c==",
        "bearer private",
    ],
)
def test_token_patterns_are_removed_without_environment_values(token):
    assert redact(f"token={token}, ok") == "token=[REDACTED], ok"


@pytest.mark.parametrize(
    "text",
    [
        "model.hf_id",
        "hf_id: unsloth/Qwen3-14B",
        "hf_hub_download",
        "hf_abcdefghijklmnopqrs",  # Too short to be a token.
        "my_hf_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",  # Part of a longer word.
        "ghp_short",
        "github_pat_short",
    ],
)
def test_ordinary_words_that_resemble_token_prefixes_are_kept(text):
    assert redact(text) == text


def test_mapping_sanitises_nested_values_without_mutating_run_data():
    original = {"details": [{"HF_TOKEN": "secret", "step": 2}], "tags": (HF_TOKEN, "clean")}
    assert redact_mapping(original) == {
        "details": [{"HF_TOKEN": "[REDACTED]", "step": 2}],
        "tags": ("[REDACTED]", "clean"),
    }
    assert original["details"][0]["HF_TOKEN"] == "secret"


def test_log_filter_covers_formatted_arguments_exceptions_and_extra_fields(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "hidden")
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.addFilter(RedactingFilter())
    handler.setFormatter(logging.Formatter("%(message)s %(details)s"))
    logger = logging.Logger("test")
    logger.addHandler(handler)
    try:
        raise RuntimeError("hidden")
    except RuntimeError:
        logger.exception("failed %s", GH_TOKEN, extra={"details": {"error": "hidden"}})
    message = output.getvalue()
    assert "failed [REDACTED]" in message
    assert "RuntimeError: [REDACTED]" in message
    assert "hidden" not in message
    assert GH_TOKEN not in message


def test_secret_lookup_prefers_environment_and_never_logs_value(monkeypatch, caplog):
    monkeypatch.setenv("HF_TOKEN", "from-env")
    caplog.set_level(logging.DEBUG)
    assert get_secret("HF_TOKEN") == "from-env"
    assert "from-env" not in caplog.text


def test_colab_secret_is_also_redacted(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    userdata = SimpleNamespace(get={"HF_TOKEN": "colab-secret"}.get)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", userdata)
    token = get_secret("HF_TOKEN")
    assert token == "colab-secret"
    assert redact(f"token={token}") == "token=[REDACTED]"


@pytest.mark.parametrize("colab", [True, False])
def test_missing_secret_is_optional(monkeypatch, colab):
    class SecretNotFoundError(Exception):
        pass

    def missing(name):
        raise SecretNotFoundError(name)

    monkeypatch.delenv("HF_TOKEN", raising=False)
    userdata = SimpleNamespace(get=missing, SecretNotFoundError=SecretNotFoundError)
    monkeypatch.setitem(sys.modules, "google.colab.userdata", userdata if colab else None)
    assert get_secret("HF_TOKEN") is None


def test_structured_logs_handle_integer_keys_and_redact_field_names():
    record = logging.makeLogRecord({"msg": "ok", GH_TOKEN: {12: HF_TOKEN}})
    RedactingFilter().filter(record)
    assert GH_TOKEN not in vars(record)
    assert vars(record)["[REDACTED]"] == {12: "[REDACTED]"}
