"""Endpoint-local circuit breaking around exhausted provider retry cycles."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from threading import Condition, Lock
from typing import Literal, TypeVar

from data.utils.provider_failure import ProviderTransportExhaustedError
from data.utils.provider_telemetry import emit_provider_event
from provider.retry import CircuitBreakerPolicy


_ResultT = TypeVar("_ResultT")
_CircuitState = Literal["closed", "open", "half_open", "exhausted"]
_ASYNC_WAIT_POLL_SECONDS = 0.25
_SYNC_WAIT_POLL_SECONDS = 0.25


@dataclass(frozen=True)
class _CircuitPermit:
    """Identify whether one admitted retry cycle owns the half-open probe."""

    is_probe: bool
    recovery_attempt: int


class ProviderCircuitBreaker:
    """Coordinate one process-local provider endpoint and operation."""

    def __init__(
        self,
        *,
        provider: str,
        endpoint: str,
        operation: str,
        scope: str = "default",
        policy: CircuitBreakerPolicy,
    ) -> None:
        """Create one closed circuit with no observed transport failures."""

        for name, value in (
            ("provider", provider),
            ("endpoint", endpoint),
            ("operation", operation),
            ("scope", scope),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(policy, CircuitBreakerPolicy):
            raise TypeError("policy must be CircuitBreakerPolicy")
        self.provider = provider
        self.endpoint = endpoint.rstrip("/")
        self.operation = operation
        self.scope = scope
        self.policy = policy
        self.circuit_id = _circuit_id(provider, self.endpoint, operation, scope)
        self._condition = Condition()
        self._state: _CircuitState = "closed"
        self._consecutive_failures = 0
        self._open_until = 0.0
        self._recovery_attempts = 0
        self._terminal_error: ProviderTransportExhaustedError | None = None

    def acquire(self) -> _CircuitPermit:
        """Wait without busy-spinning until a normal cycle or probe is admitted."""

        waiting_logged = False
        while True:
            with self._condition:
                permit, terminal_error, wait_seconds = self._admit_locked(
                    time.monotonic()
                )
                if permit is not None:
                    return permit
                if terminal_error is not None:
                    raise _copy_transport_error(terminal_error)
                if not waiting_logged:
                    self._emit_waiting(wait_seconds)
                    waiting_logged = True
                self._condition.wait(
                    timeout=max(
                        0.001,
                        min(wait_seconds, _SYNC_WAIT_POLL_SECONDS),
                    )
                )

    async def acquire_async(self) -> _CircuitPermit:
        """Asynchronously wait until a normal cycle or single probe is admitted."""

        waiting_logged = False
        while True:
            with self._condition:
                permit, terminal_error, wait_seconds = self._admit_locked(
                    time.monotonic()
                )
            if permit is not None:
                return permit
            if terminal_error is not None:
                raise _copy_transport_error(terminal_error)
            if not waiting_logged:
                self._emit_waiting(wait_seconds)
                waiting_logged = True
            await asyncio.sleep(max(0.001, min(wait_seconds, _ASYNC_WAIT_POLL_SECONDS)))

    def record_success(self, permit: _CircuitPermit) -> None:
        """Close the circuit after one endpoint response succeeds."""

        del permit
        with self._condition:
            previous_state = self._state
            previous_failures = self._consecutive_failures
            previous_recovery_attempts = self._recovery_attempts
            self._reset_locked()
            self._condition.notify_all()
        if previous_state != "closed" or previous_failures:
            emit_provider_event(
                "provider_circuit_closed",
                provider=self.provider,
                operation=self.operation,
                circuit_id=self.circuit_id,
                previous_state=previous_state,
                previous_consecutive_failures=previous_failures,
                recovery_attempts=previous_recovery_attempts,
            )

    def record_failure(
        self,
        permit: _CircuitPermit,
        error: ProviderTransportExhaustedError,
    ) -> bool:
        """Record one exhausted cycle and return whether its caller should retry."""

        if not isinstance(error, ProviderTransportExhaustedError):
            raise TypeError("error must be ProviderTransportExhaustedError")
        event = "provider_circuit_failure_observed"
        fields: dict[str, object]
        with self._condition:
            now = time.monotonic()
            if permit.is_probe and self._state == "half_open":
                if self._recovery_attempts >= self.policy.max_recovery_attempts:
                    self._state = "exhausted"
                    self._terminal_error = error
                    should_retry = False
                    event = "provider_circuit_recovery_exhausted"
                else:
                    self._state = "open"
                    self._open_until = now + self.policy.cooldown_seconds
                    should_retry = True
                    event = "provider_circuit_reopened"
            elif self._state == "closed":
                self._consecutive_failures += 1
                if self._consecutive_failures >= self.policy.failure_threshold:
                    self._state = "open"
                    self._open_until = now + self.policy.cooldown_seconds
                    self._recovery_attempts = 0
                    should_retry = True
                    event = "provider_circuit_opened"
                else:
                    should_retry = False
            elif self._state in {"open", "half_open"}:
                should_retry = True
            else:
                should_retry = False
            fields = {
                "provider": self.provider,
                "operation": self.operation,
                "circuit_id": self.circuit_id,
                "state": self._state,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self.policy.failure_threshold,
                "cooldown_seconds": float(self.policy.cooldown_seconds),
                "recovery_attempt": self._recovery_attempts,
                "max_recovery_attempts": self.policy.max_recovery_attempts,
                "action": "retry" if should_retry else "propagate",
            }
            self._condition.notify_all()
        emit_provider_event(event, **fields)
        return should_retry

    def record_non_transport_outcome(self, permit: _CircuitPermit) -> None:
        """Release a probe when the call ended for a non-transport reason."""

        self.record_success(permit)

    def abandon(self, permit: _CircuitPermit) -> None:
        """Release a cancelled probe without consuming its recovery allowance."""

        if not permit.is_probe:
            return
        with self._condition:
            if self._state != "half_open":
                return
            self._recovery_attempts = max(0, self._recovery_attempts - 1)
            self._state = "open"
            self._open_until = time.monotonic() + self.policy.cooldown_seconds
            self._condition.notify_all()
        emit_provider_event(
            "provider_circuit_probe_abandoned",
            provider=self.provider,
            operation=self.operation,
            circuit_id=self.circuit_id,
            cooldown_seconds=float(self.policy.cooldown_seconds),
        )

    def _admit_locked(
        self,
        now: float,
    ) -> tuple[
        _CircuitPermit | None,
        ProviderTransportExhaustedError | None,
        float,
    ]:
        """Return one admission, terminal failure, or bounded wait duration."""

        if self._state == "closed":
            return _CircuitPermit(is_probe=False, recovery_attempt=0), None, 0.0
        if self._state == "exhausted":
            if self._terminal_error is None:
                raise RuntimeError("exhausted provider circuit has no terminal error")
            return None, self._terminal_error, 0.0
        if self._state == "open":
            remaining = self._open_until - now
            if remaining > 0.0:
                return None, None, remaining
            self._state = "half_open"
            self._recovery_attempts += 1
            permit = _CircuitPermit(
                is_probe=True,
                recovery_attempt=self._recovery_attempts,
            )
            emit_provider_event(
                "provider_circuit_half_open",
                provider=self.provider,
                operation=self.operation,
                circuit_id=self.circuit_id,
                recovery_attempt=permit.recovery_attempt,
                max_recovery_attempts=self.policy.max_recovery_attempts,
            )
            return permit, None, 0.0
        return None, None, _ASYNC_WAIT_POLL_SECONDS

    def _reset_locked(self) -> None:
        """Restore the closed state while the condition lock is held."""

        self._state = "closed"
        self._consecutive_failures = 0
        self._open_until = 0.0
        self._recovery_attempts = 0
        self._terminal_error = None

    def _emit_waiting(self, wait_seconds: float) -> None:
        """Record one caller joining an open or half-open circuit."""

        emit_provider_event(
            "provider_circuit_waiting",
            provider=self.provider,
            operation=self.operation,
            circuit_id=self.circuit_id,
            state=self._state,
            wait_seconds=round(max(0.0, wait_seconds), 6),
        )


_CIRCUITS: dict[
    tuple[str, str, str, str, CircuitBreakerPolicy],
    ProviderCircuitBreaker,
] = {}
_CIRCUITS_LOCK = Lock()


def run_with_provider_circuit_breaker(
    call: Callable[[], _ResultT],
    *,
    provider: str,
    endpoint: str,
    operation: str,
    scope: str = "default",
    policy: CircuitBreakerPolicy,
) -> _ResultT:
    """Run retry cycles under one shared synchronous endpoint circuit."""

    breaker = _provider_circuit_breaker(
        provider=provider,
        endpoint=endpoint,
        operation=operation,
        scope=scope,
        policy=policy,
    )
    while True:
        permit = breaker.acquire()
        try:
            result = call()
        except ProviderTransportExhaustedError as error:
            if breaker.record_failure(permit, error):
                continue
            raise
        except BaseException:
            breaker.record_non_transport_outcome(permit)
            raise
        breaker.record_success(permit)
        return result


async def run_with_provider_circuit_breaker_async(
    call: Callable[[], Awaitable[_ResultT]],
    *,
    provider: str,
    endpoint: str,
    operation: str,
    scope: str = "default",
    policy: CircuitBreakerPolicy,
) -> _ResultT:
    """Run retry cycles under one shared asynchronous endpoint circuit."""

    breaker = _provider_circuit_breaker(
        provider=provider,
        endpoint=endpoint,
        operation=operation,
        scope=scope,
        policy=policy,
    )
    while True:
        permit = await breaker.acquire_async()
        try:
            result = await call()
        except ProviderTransportExhaustedError as error:
            if breaker.record_failure(permit, error):
                continue
            raise
        except asyncio.CancelledError:
            breaker.abandon(permit)
            raise
        except BaseException:
            breaker.record_non_transport_outcome(permit)
            raise
        breaker.record_success(permit)
        return result


def _provider_circuit_breaker(
    *,
    provider: str,
    endpoint: str,
    operation: str,
    scope: str,
    policy: CircuitBreakerPolicy,
) -> ProviderCircuitBreaker:
    """Return one shared circuit for an endpoint, operation, and call class."""

    normalized_endpoint = endpoint.rstrip("/")
    key = (provider, normalized_endpoint, operation, scope, policy)
    with _CIRCUITS_LOCK:
        breaker = _CIRCUITS.get(key)
        if breaker is None:
            breaker = ProviderCircuitBreaker(
                provider=provider,
                endpoint=normalized_endpoint,
                operation=operation,
                scope=scope,
                policy=policy,
            )
            _CIRCUITS[key] = breaker
        return breaker


def _clear_provider_circuit_breakers() -> None:
    """Clear process-local circuits for deterministic test isolation."""

    with _CIRCUITS_LOCK:
        _CIRCUITS.clear()


def _copy_transport_error(
    error: ProviderTransportExhaustedError,
) -> ProviderTransportExhaustedError:
    """Clone safe terminal diagnostics without sharing traceback state."""

    return ProviderTransportExhaustedError(
        str(error),
        provider=error.provider,
        operation=error.operation,
        attempts=error.attempts,
        http_status=error.http_status,
        request_id=error.request_id,
    )


def _circuit_id(
    provider: str,
    endpoint: str,
    operation: str,
    scope: str,
) -> str:
    """Return a stable opaque circuit identity without logging its URL."""

    payload = f"{provider}\0{endpoint}\0{operation}\0{scope}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
