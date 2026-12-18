"""Secret lookup and redaction for Run outputs."""

import logging
import os
import re
from collections.abc import Mapping
from importlib import import_module

_LOOKED_UP: set[str] = set()
_SECRET_NAMES = (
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
)
_MASK = "[REDACTED]"
# Whole words shaped like real HF and GitHub tokens, so names such as model.hf_id survive.
_TOKEN = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,})\b"
    r"|(?i:bearer)\s+[\w.~+/=-]+"
)


def redact(text: str) -> str:
    """Remove known secret values from text before logging or export."""
    values = {os.environ.get(name, "") for name in _SECRET_NAMES}
    for value in sorted(values | _LOOKED_UP, key=len, reverse=True):
        if value:
            text = text.replace(value, _MASK)
    return _TOKEN.sub(_MASK, text)


def _redact_value(value: object) -> object:
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="surrogateescape")
        return redact(text).encode("utf-8", errors="surrogateescape")
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


def redact_mapping(data: Mapping[str, object]) -> dict[str, object]:
    """Return a redacted copy of structured Run data."""
    return {
        (redact(key) if isinstance(key, str) else key): (
            _MASK if isinstance(key, str) and key.upper() in _SECRET_NAMES else _redact_value(value)
        )
        for key, value in data.items()
    }


class RedactingFilter(logging.Filter):
    """Sanitize log messages, structured fields, and traceback text."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = record.getMessage()
        record.args = ()
        if record.exc_info:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        record.__dict__ = redact_mapping(record.__dict__)
        return True


def get_secret(name: str) -> str | None:
    """Look in the environment first, then in optional Colab userdata."""
    value = os.environ.get(name)
    if not value:
        try:
            value = import_module("google.colab.userdata").get(name)
        except Exception:
            # Userdata may be unavailable, missing the key, or denied by the notebook.
            return None
    if value:
        _LOOKED_UP.add(value)
    return value
