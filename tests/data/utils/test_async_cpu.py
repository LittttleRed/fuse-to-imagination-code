"""Tests for bounded CPU and serialized rendering execution."""

from __future__ import annotations

import asyncio
import os
import threading
import time

from data.utils.async_cpu import (
    io_worker_count,
    render_worker_count,
    run_cpu_bound,
    run_io_bound,
    run_serialized_render,
    run_source_io_bound,
)


def test_cpu_work_does_not_block_event_loop() -> None:
    """Allow another coroutine to run while CPU work occupies a worker."""

    events: list[str] = []

    def work() -> str:
        time.sleep(0.05)
        events.append("worker")
        return "complete"

    async def run() -> str:
        task = asyncio.create_task(
            run_cpu_bound(work, task_name="test.cpu_nonblocking")
        )
        await asyncio.sleep(0)
        events.append("event_loop")
        return await task

    assert asyncio.run(run()) == "complete"
    assert events == ["event_loop", "worker"]


def test_render_work_uses_bounded_isolated_processes() -> None:
    """Keep Matplotlib state isolated while permitting bounded concurrency."""

    worker_count = render_worker_count()
    worker_pid = asyncio.run(
        run_serialized_render(os.getpid, task_name="test.render_process")
    )

    assert worker_count >= 1
    assert worker_pid != os.getpid()


def test_io_work_does_not_block_event_loop() -> None:
    """Keep checkpoint and cleanup I/O outside the asyncio event loop."""

    events: list[str] = []

    def work() -> str:
        time.sleep(0.05)
        events.append("worker")
        return "complete"

    async def run() -> str:
        task = asyncio.create_task(run_io_bound(work, task_name="test.io_nonblocking"))
        await asyncio.sleep(0)
        events.append("event_loop")
        return await task

    assert io_worker_count() >= 1
    assert asyncio.run(run()) == "complete"
    assert events == ["event_loop", "worker"]


def test_source_io_calls_keep_thread_affinity() -> None:
    """Keep stateful source iterators on their dedicated worker thread."""

    async def run_calls() -> tuple[int, int]:
        first = await run_source_io_bound(
            threading.get_ident,
            task_name="test.source.first",
        )
        second = await run_source_io_bound(
            threading.get_ident,
            task_name="test.source.second",
        )
        return first, second

    first, second = asyncio.run(run_calls())

    assert first == second
