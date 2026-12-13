"""Tests for weighted local-device execution admission."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

from provider.execution import DeviceExecutionGate


def test_weighted_gate_allows_workloads_within_shared_budget() -> None:
    """Admit two providers concurrently when their reservations fit."""

    root = DeviceExecutionGate("cuda:0", capacity_gib=120.0)
    first = root.for_workload("worldstereo", reservation_gib=78.0)
    second = root.for_workload("qwen_image", reservation_gib=38.0)
    barrier = threading.Barrier(2)

    def hold(gate: DeviceExecutionGate) -> None:
        with gate.hold():
            barrier.wait(timeout=1.0)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = (executor.submit(hold, first), executor.submit(hold, second))
        for future in futures:
            future.result(timeout=2.0)


def test_weighted_gate_queues_workloads_that_exceed_shared_budget() -> None:
    """Keep an oversized combination mutually exclusive without deadlock."""

    root = DeviceExecutionGate("cuda:0", capacity_gib=100.0)
    first = root.for_workload("worldstereo", reservation_gib=78.0)
    second = root.for_workload("qwen_image", reservation_gib=38.0)
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()

    def hold_first() -> None:
        with first.hold():
            first_entered.set()
            release_first.wait(timeout=2.0)

    def hold_second() -> None:
        first_entered.wait(timeout=1.0)
        with second.hold():
            second_entered.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first_future = executor.submit(hold_first)
        second_future = executor.submit(hold_second)
        assert first_entered.wait(timeout=1.0)
        time.sleep(0.05)
        assert not second_entered.is_set()
        release_first.set()
        first_future.result(timeout=2.0)
        second_future.result(timeout=2.0)
    assert second_entered.is_set()
