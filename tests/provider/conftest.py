"""Shared isolation fixtures for process-local provider runtime state."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from provider.circuit_breaker import _clear_provider_circuit_breakers


@pytest.fixture(autouse=True)
def clear_provider_circuit_breakers() -> Iterator[None]:
    """Prevent one provider outage test from affecting another test."""

    _clear_provider_circuit_breakers()
    yield
    _clear_provider_circuit_breakers()
