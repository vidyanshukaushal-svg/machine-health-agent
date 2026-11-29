"""Centralized non-sensitive logging configuration for Machine Health Intelligence.

Provides rerun-safe console/stderr logging for Streamlit and CLI modules without
duplicating handlers or leaking API keys, credentials, or raw uploaded CSV rows.
"""

import logging
import os
import re
import sys

LOGGER_NAMESPACE = "machine_health"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_HANDLER_MARKER = "_machine_health_stream_handler"

_SENSITIVE_ENV_VARS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(gemini_api_key|google_api_key|api_key|secret|password|token)\s*([:=])\s*([^\s,;]+)"
)
_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{8,}")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")


def sanitize_log_text(value, max_len=240):
    """Scrub secrets, newlines, and excessive payloads from a log text fragment."""
    if value is None:
        return "None"
    text = str(value).replace("\r", " ").replace("\n", " ").strip()

    for env_name in _SENSITIVE_ENV_VARS:
        secret_val = os.environ.get(env_name)
        if secret_val and len(secret_val.strip()) >= 6:
            text = text.replace(secret_val.strip(), "[REDACTED_SECRET]")

    text = _GOOGLE_KEY_RE.sub("[REDACTED_KEY]", text)
    text = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", text)
    text = _SECRET_ASSIGN_RE.sub(r"\1\2[REDACTED]", text)

    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


class _SensitiveDataFilter(logging.Filter):
    """Scrub log records right before emission so secrets/newlines never leak."""

    def filter(self, record):
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = sanitize_log_text(rendered, max_len=400)
        record.args = ()
        return True


def configure_logging(level=logging.INFO, stream=None):
    """Configure the shared console logger idempotently across Streamlit reruns."""
    root_logger = logging.getLogger(LOGGER_NAMESPACE)
    root_logger.setLevel(level)
    root_logger.propagate = False

    existing = [
        handler
        for handler in root_logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]
    if existing:
        handler = existing[0]
        handler.setLevel(level)
        if stream is not None:
            handler.setStream(stream)
        return root_logger

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    handler.addFilter(_SensitiveDataFilter())
    setattr(handler, _HANDLER_MARKER, True)
    root_logger.addHandler(handler)
    return root_logger


def get_logger(module_name=None):
    """Return a child logger under the shared machine_health namespace."""
    configure_logging()
    if not module_name:
        return logging.getLogger(LOGGER_NAMESPACE)
    short = str(module_name).strip()
    if short == "__main__":
        short = "dashboard"
    if short.startswith(f"{LOGGER_NAMESPACE}."):
        return logging.getLogger(short)
    return logging.getLogger(f"{LOGGER_NAMESPACE}.{short}")


def log_safe_event(logger, level, operation, **metadata):
    """Emit a single sanitized structured operational log message."""
    parts = [f"operation={sanitize_log_text(operation, max_len=80)}"]
    for key in sorted(metadata):
        val = metadata[key]
        parts.append(f"{key}={sanitize_log_text(val, max_len=120)}")
    logger.log(level, " ".join(parts))
