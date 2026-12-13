"""Shared execution gates for local model providers."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Iterator

from data.utils.provider_telemetry import emit_runtime_event


_DEFAULT_RESERVATION_GIB = {
    "vggt": 18.0,
    "sam2": 6.0,
    "orient_anything": 6.0,
    "worldstereo": 78.0,
    "qwen_image": 38.0,
}


class _DeviceExecutionBudget:
    """Coordinate FIFO weighted admission for one process-visible device."""

    def __init__(self, device_key: str, capacity_gib: float) -> None:
        """Create one shared budget with no active reservations."""

        self.device_key = device_key
        self.capacity_gib = capacity_gib
        self.condition = threading.Condition()
        self.used_gib = 0.0
        self.waiters: deque[tuple[object, float]] = deque()

    def acquire(self, reservation_gib: float) -> None:
        """Acquire one weighted slot in arrival order."""

        effective = min(reservation_gib, self.capacity_gib)
        token = object()
        with self.condition:
            self.waiters.append((token, effective))
            while self.waiters[0][0] is not token or (
                self.used_gib + effective > self.capacity_gib + 1e-9
            ):
                self.condition.wait()
            self.waiters.popleft()
            self.used_gib += effective

    def release(self, reservation_gib: float) -> None:
        """Release one weighted slot and wake all FIFO contenders."""

        effective = min(reservation_gib, self.capacity_gib)
        with self.condition:
            self.used_gib = max(0.0, self.used_gib - effective)
            self.condition.notify_all()


class DeviceExecutionGate:
    """Admit local model work under one shared device-memory budget."""

    def __init__(
        self,
        device_key: str,
        *,
        capacity_gib: float | None = None,
        reservation_gib: float | None = None,
        workload: str = "exclusive",
        _budget: _DeviceExecutionBudget | None = None,
    ) -> None:
        """Create one gate or a workload-specific view of a shared budget."""

        if not isinstance(device_key, str) or not device_key:
            raise ValueError("device_key must be a non-empty string")
        if not isinstance(workload, str) or not workload:
            raise ValueError("workload must be a non-empty string")
        self.device_key = device_key
        self.workload = workload
        if _budget is None:
            effective_capacity = (
                device_memory_budget_gib(device_key)
                if capacity_gib is None
                else _positive_finite_float(capacity_gib, "capacity_gib")
            )
            self._budget = _DeviceExecutionBudget(device_key, effective_capacity)
        else:
            if _budget.device_key != device_key:
                raise ValueError("shared device budget key must match device_key")
            if capacity_gib is not None and not math.isclose(
                float(capacity_gib),
                _budget.capacity_gib,
            ):
                raise ValueError("capacity_gib must match the shared device budget")
            self._budget = _budget
        self.reservation_gib = (
            self._budget.capacity_gib
            if reservation_gib is None
            else _positive_finite_float(reservation_gib, "reservation_gib")
        )

    @property
    def capacity_gib(self) -> float:
        """Return the shared admission capacity."""

        return self._budget.capacity_gib

    @property
    def budget_identity(self) -> int:
        """Return a process-local identity useful for ownership checks."""

        return id(self._budget)

    def for_workload(
        self,
        workload: str,
        *,
        reservation_gib: float,
    ) -> DeviceExecutionGate:
        """Return a provider-specific gate backed by this same device budget."""

        return DeviceExecutionGate(
            self.device_key,
            reservation_gib=reservation_gib,
            workload=workload,
            _budget=self._budget,
        )

    def to_dict(self) -> dict[str, object]:
        """Return credential-free execution admission metadata."""

        return {
            "device_key": self.device_key,
            "workload": self.workload,
            "capacity_gib": self.capacity_gib,
            "reservation_gib": self.reservation_gib,
        }

    @contextmanager
    def hold(self) -> Iterator[None]:
        """Hold this workload's weighted reservation until the caller exits."""

        queued_at = time.monotonic()
        self._budget.acquire(self.reservation_gib)
        started_at = time.monotonic()
        try:
            emit_runtime_event(
                "device_execution_admitted",
                device=self.device_key,
                workload=self.workload,
                capacity_gib=self.capacity_gib,
                reservation_gib=self.reservation_gib,
                queue_wait_seconds=round(started_at - queued_at, 6),
            )
            yield
        finally:
            self._budget.release(self.reservation_gib)
            emit_runtime_event(
                "device_execution_released",
                device=self.device_key,
                workload=self.workload,
                capacity_gib=self.capacity_gib,
                reservation_gib=self.reservation_gib,
                execution_seconds=round(time.monotonic() - started_at, 6),
            )


def device_memory_budget_gib(device_key: str) -> float:
    """Resolve an override or a conservative fraction of visible GPU memory."""

    normalized_key = device_key.upper().replace(":", "_").replace("-", "_")
    specific_name = f"PIPELINE_DEVICE_MEMORY_BUDGET_{normalized_key}_GIB"
    override = os.environ.get(specific_name) or os.environ.get(
        "PIPELINE_DEVICE_MEMORY_BUDGET_GIB"
    )
    if override is not None:
        return _positive_finite_float(override, specific_name)
    if not device_key.startswith("cuda:"):
        return 1.0
    try:
        import torch  # noqa: PLC0415

        index = int(device_key.split(":", maxsplit=1)[1])
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            return 1.0
        total_gib = torch.cuda.get_device_properties(index).total_memory / float(
            1024**3
        )
        return max(1.0, total_gib * 0.85)
    except (ImportError, RuntimeError, TypeError, ValueError):
        return 1.0


def execution_memory_reservation_gib(workload: str) -> float:
    """Return one workload's conservative peak-memory admission estimate."""

    if workload not in _DEFAULT_RESERVATION_GIB:
        raise ValueError(f"unsupported device workload: {workload}")
    variable = f"PIPELINE_{workload.upper()}_MEMORY_RESERVATION_GIB"
    configured = os.environ.get(variable)
    if configured is None:
        return _DEFAULT_RESERVATION_GIB[workload]
    return _positive_finite_float(configured, variable)


def _positive_finite_float(value: object, name: str) -> float:
    """Return one validated positive finite float."""

    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a number") from error
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def validate_torch_device(device: str) -> None:
    """Fail early when an explicitly requested torch device is unavailable."""

    if not isinstance(device, str) or not device:
        raise ValueError("device must be a non-empty string")
    import torch  # noqa: PLC0415

    if device == "auto":
        return
    parsed = torch.device(device)
    if parsed.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    index = parsed.index if parsed.index is not None else 0
    if index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device index {index} is unavailable; "
            f"visible device count is {torch.cuda.device_count()}"
        )


def normalized_torch_device_key(device: str) -> str:
    """Return the process-visible device identity used by execution gates."""

    if not isinstance(device, str) or not device:
        raise ValueError("device must be a non-empty string")
    import torch  # noqa: PLC0415

    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    parsed = torch.device(device)
    if parsed.type != "cuda":
        return str(parsed)
    index = parsed.index if parsed.index is not None else 0
    return f"cuda:{index}"


def subprocess_cuda_device_key(cuda_visible_device: str | None) -> str:
    """Map one isolated worker's physical selector to its parent gate key."""

    if cuda_visible_device is None:
        return normalized_torch_device_key("cuda")
    if not isinstance(cuda_visible_device, str) or not cuda_visible_device:
        raise ValueError("cuda_visible_device must be a non-empty string or None")
    if "," in cuda_visible_device:
        raise ValueError("cuda_visible_device must identify exactly one GPU")
    return f"cuda:{cuda_visible_device}"


def cuda_process_memory_telemetry(device: str) -> dict[str, object]:
    """Return non-fatal process-local CUDA allocator counters for one device."""

    if not isinstance(device, str) or not device:
        raise ValueError("device must be a non-empty string")
    try:
        import torch  # noqa: PLC0415

        effective_device = "cuda" if device == "auto" else device
        parsed = torch.device(effective_device)
        if parsed.type != "cuda" or not torch.cuda.is_available():
            return {}
        bytes_per_gib = float(1024**3)
        return {
            "cuda_device": str(parsed),
            "cuda_device_name": str(torch.cuda.get_device_name(parsed)),
            "cuda_process_allocated_gib": round(
                torch.cuda.memory_allocated(parsed) / bytes_per_gib,
                3,
            ),
            "cuda_process_reserved_gib": round(
                torch.cuda.memory_reserved(parsed) / bytes_per_gib,
                3,
            ),
            "cuda_process_peak_allocated_gib": round(
                torch.cuda.max_memory_allocated(parsed) / bytes_per_gib,
                3,
            ),
            "cuda_process_peak_reserved_gib": round(
                torch.cuda.max_memory_reserved(parsed) / bytes_per_gib,
                3,
            ),
        }
    except Exception as error:  # Telemetry must not invalidate model output.
        return {"cuda_telemetry_error_type": type(error).__name__}
