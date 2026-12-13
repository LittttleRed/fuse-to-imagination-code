"""Tests for endpoint-local provider circuit breaking."""

from __future__ import annotations

import asyncio

import pytest

from data.utils.provider_failure import ProviderTransportExhaustedError
from provider.circuit_breaker import (
    ProviderCircuitBreaker,
    run_with_provider_circuit_breaker,
)
from provider.retry import CircuitBreakerPolicy


def _transport_error() -> ProviderTransportExhaustedError:
    """Build one safe synthetic retry-exhaustion error."""

    return ProviderTransportExhaustedError(
        "provider unavailable",
        provider="test-provider",
        operation="test.operation",
        attempts=3,
        http_status=502,
    )


def test_circuit_recovers_triggering_call_after_second_exhaustion() -> None:
    """Preserve one isolated failure, then cool down and retry the trigger call."""

    policy = CircuitBreakerPolicy(
        failure_threshold=2,
        cooldown_seconds=0.0,
        max_recovery_attempts=2,
    )
    calls = 0

    def fail() -> str:
        """Fail one complete transport retry cycle."""

        nonlocal calls
        calls += 1
        raise _transport_error()

    with pytest.raises(ProviderTransportExhaustedError):
        run_with_provider_circuit_breaker(
            fail,
            provider="test-provider",
            endpoint="https://first.example/v1",
            operation="test.operation",
            policy=policy,
        )

    outcomes = [_transport_error(), "recovered"]

    def recover_on_probe() -> str:
        """Trip on the second exhaustion and succeed on the half-open probe."""

        nonlocal calls
        calls += 1
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    result = run_with_provider_circuit_breaker(
        recover_on_probe,
        provider="test-provider",
        endpoint="https://first.example/v1",
        operation="test.operation",
        policy=policy,
    )

    assert result == "recovered"
    assert calls == 3


def test_circuit_stops_after_bounded_recovery_attempts() -> None:
    """Fail fast after both configured half-open probes are exhausted."""

    policy = CircuitBreakerPolicy(
        failure_threshold=2,
        cooldown_seconds=0.0,
        max_recovery_attempts=2,
    )
    calls = 0

    def fail() -> str:
        """Count and fail every transport retry cycle."""

        nonlocal calls
        calls += 1
        raise _transport_error()

    with pytest.raises(ProviderTransportExhaustedError):
        run_with_provider_circuit_breaker(
            fail,
            provider="test-provider",
            endpoint="https://bounded.example/v1",
            operation="test.operation",
            policy=policy,
        )
    with pytest.raises(ProviderTransportExhaustedError):
        run_with_provider_circuit_breaker(
            fail,
            provider="test-provider",
            endpoint="https://bounded.example/v1",
            operation="test.operation",
            policy=policy,
        )

    assert calls == 4

    with pytest.raises(ProviderTransportExhaustedError):
        run_with_provider_circuit_breaker(
            fail,
            provider="test-provider",
            endpoint="https://bounded.example/v1",
            operation="test.operation",
            policy=policy,
        )
    assert calls == 4


def test_circuit_isolates_provider_endpoints() -> None:
    """Keep one exhausted endpoint from blocking another endpoint type."""

    policy = CircuitBreakerPolicy(
        failure_threshold=1,
        cooldown_seconds=0.0,
        max_recovery_attempts=1,
    )

    def fail() -> str:
        """Fail every retry cycle for the broken endpoint."""

        raise _transport_error()

    with pytest.raises(ProviderTransportExhaustedError):
        run_with_provider_circuit_breaker(
            fail,
            provider="test-provider",
            endpoint="https://broken.example/v1",
            operation="test.operation",
            policy=policy,
        )

    result = run_with_provider_circuit_breaker(
        lambda: "healthy",
        provider="test-provider",
        endpoint="https://healthy.example/v1",
        operation="test.operation",
        policy=policy,
    )

    assert result == "healthy"


def test_circuit_isolates_call_scopes_on_one_endpoint() -> None:
    """Do not let a healthy VLM role reset another role's outage streak."""

    policy = CircuitBreakerPolicy(
        failure_threshold=2,
        cooldown_seconds=0.0,
        max_recovery_attempts=1,
    )

    def fail() -> str:
        """Fail one complete scoped transport cycle."""

        raise _transport_error()

    with pytest.raises(ProviderTransportExhaustedError):
        run_with_provider_circuit_breaker(
            fail,
            provider="test-provider",
            endpoint="https://shared.example/v1",
            operation="test.operation",
            scope="write:model-a",
            policy=policy,
        )

    assert (
        run_with_provider_circuit_breaker(
            lambda: "planner healthy",
            provider="test-provider",
            endpoint="https://shared.example/v1",
            operation="test.operation",
            scope="planner:model-a",
            policy=policy,
        )
        == "planner healthy"
    )

    outcomes: list[object] = [_transport_error(), "write recovered"]

    def recover_write() -> str:
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    assert (
        run_with_provider_circuit_breaker(
            recover_write,
            provider="test-provider",
            endpoint="https://shared.example/v1",
            operation="test.operation",
            scope="write:model-a",
            policy=policy,
        )
        == "write recovered"
    )


def test_half_open_circuit_admits_only_one_async_probe() -> None:
    """Hold concurrent waiters until the sole half-open probe succeeds."""

    breaker = ProviderCircuitBreaker(
        provider="test-provider",
        endpoint="https://async.example/v1",
        operation="test.operation",
        policy=CircuitBreakerPolicy(
            failure_threshold=1,
            cooldown_seconds=0.0,
            max_recovery_attempts=1,
        ),
    )
    initial = breaker.acquire()
    assert breaker.record_failure(initial, _transport_error()) is True

    async def exercise() -> None:
        """Claim one probe and prove the second waiter remains blocked."""

        probe = await breaker.acquire_async()
        waiter = asyncio.create_task(breaker.acquire_async())
        await asyncio.sleep(0.01)
        assert waiter.done() is False
        breaker.record_success(probe)
        normal = await asyncio.wait_for(waiter, timeout=1.0)
        assert normal.is_probe is False

    asyncio.run(exercise())
