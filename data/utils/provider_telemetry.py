"""Safe structured telemetry for pipeline and model-provider runtime events."""

from __future__ import annotations

import contextvars
import fcntl
import json
import logging
import os
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Final, TextIO


_LOGGER = logging.getLogger("provider.calls")
_EVENT_LOG_ENV: Final[str] = "PROVIDER_EVENT_LOG"
_CONTEXT: contextvars.ContextVar[Mapping[str, str]] = contextvars.ContextVar(
    "provider_call_context",
    default=MappingProxyType({}),
)
_FILE_LOCK = threading.Lock()


@contextmanager
def provider_call_scope(
    *,
    record_id: str | None = None,
    stage: str | None = None,
) -> Iterator[None]:
    """Attach safe record and stage labels to nested provider calls."""

    current = dict(_CONTEXT.get())
    if record_id is not None:
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("record_id must be a non-empty string when provided")
        current["record_id"] = record_id
    if stage is not None:
        if not isinstance(stage, str) or not stage:
            raise ValueError("stage must be a non-empty string when provided")
        current["stage"] = stage
    token = _CONTEXT.set(MappingProxyType(current))
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def emit_runtime_event(event: str, **fields: object) -> None:
    """Log one runtime event and optionally append it to a durable JSONL file."""

    if not isinstance(event, str) or not event:
        raise ValueError("event must be a non-empty string")
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": event,
        **dict(_CONTEXT.get()),
        **{key: value for key, value in fields.items() if value is not None},
    }
    line = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    _LOGGER.info("%s", line)
    event_log = os.environ.get(_EVENT_LOG_ENV)
    if not event_log:
        return
    _append_event(Path(event_log), line.encode("utf-8") + b"\n")


def emit_provider_event(event: str, **fields: object) -> None:
    """Emit one provider event through the shared runtime telemetry channel."""

    emit_runtime_event(event, **fields)


@contextmanager
def runtime_event_console(stream: TextIO | None = None) -> Iterator[None]:
    """Mirror structured runtime events to one command-line stream temporarily."""

    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    previous_level = _LOGGER.level
    previous_propagate = _LOGGER.propagate
    _LOGGER.addHandler(handler)
    _LOGGER.setLevel(logging.INFO)
    _LOGGER.propagate = False
    try:
        yield
    finally:
        _LOGGER.removeHandler(handler)
        handler.close()
        _LOGGER.setLevel(previous_level)
        _LOGGER.propagate = previous_propagate


def _append_event(path: Path, payload: bytes) -> None:
    """Append and fsync one configured event without rewriting prior history."""

    expanded = path.expanduser()
    if not expanded.is_absolute():
        raise ValueError(f"{_EVENT_LOG_ENV} must be an absolute path")
    with _FILE_LOCK:
        expanded.parent.mkdir(parents=True, exist_ok=True)
        with expanded.open("ab") as file:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX)
            try:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            finally:
                fcntl.flock(file.fileno(), fcntl.LOCK_UN)
