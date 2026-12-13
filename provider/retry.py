"""Shared bounded retry policy for external provider transports."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from data.utils.provider_failure import (
    ProviderContentRejectedError,
    ProviderTransportExhaustedError,
)


__all__ = [
    "CircuitBreakerPolicy",
    "ProviderContentRejectedError",
    "ProviderTransportExhaustedError",
    "TransportRetryPolicy",
]


@dataclass(frozen=True)
class CircuitBreakerPolicy:
    """Bound endpoint-local recovery after repeated retry exhaustion."""

    failure_threshold: int = 2
    cooldown_seconds: float = 60.0
    max_recovery_attempts: int = 2

    def __post_init__(self) -> None:
        """Validate the finite failure, cooldown, and recovery limits."""

        if type(self.failure_threshold) is not int or self.failure_threshold < 1:
            raise ValueError("failure_threshold must be a positive integer")
        if (
            isinstance(self.cooldown_seconds, bool)
            or not isinstance(self.cooldown_seconds, int | float)
            or not math.isfinite(float(self.cooldown_seconds))
            or self.cooldown_seconds < 0.0
        ):
            raise ValueError("cooldown_seconds must be finite and nonnegative")
        if (
            type(self.max_recovery_attempts) is not int
            or self.max_recovery_attempts < 1
        ):
            raise ValueError("max_recovery_attempts must be a positive integer")

    def to_dict(self) -> dict[str, object]:
        """Return complete credential-free build metadata."""

        return {
            "failure_threshold": self.failure_threshold,
            "cooldown_seconds": float(self.cooldown_seconds),
            "max_recovery_attempts": self.max_recovery_attempts,
        }


@dataclass(frozen=True)
class TransportRetryPolicy:
    """Describe retries that do not consume an algorithm-level attempt."""

    max_attempts: int = 3
    initial_delay_seconds: float = 5.0
    backoff_multiplier: float = 2.0
    max_delay_seconds: float = 20.0
    jitter_ratio: float = 0.2

    def __post_init__(self) -> None:
        """Validate finite bounded retry settings."""

        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        for field_name in (
            "initial_delay_seconds",
            "backoff_multiplier",
            "max_delay_seconds",
            "jitter_ratio",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{field_name} must be a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{field_name} must be finite")
        if self.initial_delay_seconds < 0.0:
            raise ValueError("initial_delay_seconds must be nonnegative")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be at least 1")
        if self.max_delay_seconds < 0.0:
            raise ValueError("max_delay_seconds must be nonnegative")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be in [0, 1]")

    def delay_after(self, failed_attempt: int) -> float:
        """Return capped exponential backoff with bounded jitter."""

        if type(failed_attempt) is not int or failed_attempt < 1:
            raise ValueError("failed_attempt must be a positive integer")
        delay = min(
            float(self.initial_delay_seconds)
            * float(self.backoff_multiplier) ** (failed_attempt - 1),
            float(self.max_delay_seconds),
        )
        if delay == 0.0 or self.jitter_ratio == 0.0:
            return delay
        spread = delay * float(self.jitter_ratio)
        return random.uniform(max(0.0, delay - spread), delay + spread)

    def to_dict(self) -> dict[str, object]:
        """Return complete credential-free build metadata."""

        return {
            "max_attempts": self.max_attempts,
            "initial_delay_seconds": float(self.initial_delay_seconds),
            "backoff_multiplier": float(self.backoff_multiplier),
            "max_delay_seconds": float(self.max_delay_seconds),
            "jitter_ratio": float(self.jitter_ratio),
        }
