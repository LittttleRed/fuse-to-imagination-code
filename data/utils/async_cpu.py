"""Bounded executors for CPU postprocessing called from asynchronous transforms."""

from __future__ import annotations

import asyncio
import contextvars
import multiprocessing
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from typing import ParamSpec, TypeVar, cast

from data.utils.provider_telemetry import emit_runtime_event


P = ParamSpec("P")
R = TypeVar("R")

_DEFAULT_CPU_WORKERS = min(8, max(2, os.cpu_count() or 2))
_CPU_WORKERS = int(os.environ.get("PIPELINE_CPU_WORKERS", _DEFAULT_CPU_WORKERS))
if _CPU_WORKERS <= 0:
    raise ValueError("PIPELINE_CPU_WORKERS must be a positive integer")
_DEFAULT_NATIVE_WORKERS = max(1, (os.cpu_count() or 1) // _CPU_WORKERS)
_NATIVE_WORKERS = int(
    os.environ.get("PIPELINE_NATIVE_WORKERS_PER_TASK", _DEFAULT_NATIVE_WORKERS)
)
if _NATIVE_WORKERS <= 0:
    raise ValueError("PIPELINE_NATIVE_WORKERS_PER_TASK must be a positive integer")
_DEFAULT_RENDER_WORKERS = min(3, max(1, (os.cpu_count() or 1) // 8))
_RENDER_WORKERS = int(
    os.environ.get("PIPELINE_RENDER_WORKERS", _DEFAULT_RENDER_WORKERS)
)
if _RENDER_WORKERS <= 0:
    raise ValueError("PIPELINE_RENDER_WORKERS must be a positive integer")
_DEFAULT_IO_WORKERS = min(4, max(2, (os.cpu_count() or 2) // 8))
_IO_WORKERS = int(os.environ.get("PIPELINE_IO_WORKERS", _DEFAULT_IO_WORKERS))
if _IO_WORKERS <= 0:
    raise ValueError("PIPELINE_IO_WORKERS must be a positive integer")
_IO_TELEMETRY_ENABLED = os.environ.get("PIPELINE_IO_TELEMETRY", "0") == "1"

_CPU_EXECUTOR = ThreadPoolExecutor(
    max_workers=_CPU_WORKERS,
    thread_name_prefix="pipeline-cpu",
)
_IO_EXECUTOR = ThreadPoolExecutor(
    max_workers=_IO_WORKERS,
    thread_name_prefix="pipeline-io",
)
_SOURCE_IO_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="pipeline-source",
)
_RENDER_EXECUTOR = ProcessPoolExecutor(
    max_workers=_RENDER_WORKERS,
    mp_context=multiprocessing.get_context("spawn"),
)


def native_cpu_workers() -> int:
    """Return bounded native-library workers available to one CPU-pool task."""

    return _NATIVE_WORKERS


def render_worker_count() -> int:
    """Return the number of isolated Matplotlib rendering processes."""

    return _RENDER_WORKERS


def io_worker_count() -> int:
    """Return the number of workers reserved for blocking filesystem work."""

    return _IO_WORKERS


async def run_cpu_bound(
    function: Callable[P, R],
    /,
    *args: P.args,
    task_name: str,
    **kwargs: P.kwargs,
) -> R:
    """Run deterministic CPU or artifact work without blocking the event loop."""

    return await _run_in_executor(
        _CPU_EXECUTOR,
        function,
        args,
        kwargs,
        task_name=task_name,
        execution_class="bounded_cpu",
    )


async def run_io_bound(
    function: Callable[P, R],
    /,
    *args: P.args,
    task_name: str,
    **kwargs: P.kwargs,
) -> R:
    """Run blocking persistence work without occupying CPU transform workers."""

    if not _IO_TELEMETRY_ENABLED:
        return await _run_in_executor_quiet(
            _IO_EXECUTOR,
            function,
            args,
            kwargs,
            task_name=task_name,
        )
    return await _run_in_executor(
        _IO_EXECUTOR,
        function,
        args,
        kwargs,
        task_name=task_name,
        execution_class="bounded_io",
    )


async def run_source_io_bound(
    function: Callable[P, R],
    /,
    *args: P.args,
    task_name: str,
    **kwargs: P.kwargs,
) -> R:
    """Advance a blocking source reader on one dedicated worker thread."""

    return await _run_in_executor_quiet(
        _SOURCE_IO_EXECUTOR,
        function,
        args,
        kwargs,
        task_name=task_name,
    )


async def _run_in_executor_quiet(
    executor: ThreadPoolExecutor,
    function: Callable[P, R],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    *,
    task_name: str,
) -> R:
    """Submit context-preserving I/O without generating recursive durable I/O."""

    if not isinstance(task_name, str) or not task_name:
        raise ValueError("task_name must be a non-empty string")
    context = contextvars.copy_context()
    call = partial(function, *args, **kwargs)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, context.run, call)


async def run_serialized_render(
    function: Callable[P, R],
    /,
    *args: P.args,
    task_name: str,
    **kwargs: P.kwargs,
) -> R:
    """Run Matplotlib work in a bounded pool of isolated processes.

    The compatibility name is retained because callers should not depend on the
    executor implementation. Process isolation permits concurrent figures while
    keeping Matplotlib's process-global state out of shared worker threads.
    """

    if not isinstance(task_name, str) or not task_name:
        raise ValueError("task_name must be a non-empty string")
    queued_at = time.monotonic()
    execution_class = "isolated_render_process"
    emit_runtime_event(
        "pipeline_cpu_queued",
        task=task_name,
        execution_class=execution_class,
        worker_count=_RENDER_WORKERS,
    )
    loop = asyncio.get_running_loop()
    try:
        started_at, completed_at, result = await loop.run_in_executor(
            _RENDER_EXECUTOR,
            _invoke_render_process,
            function,
            args,
            kwargs,
        )
    except Exception as error:
        failed_at = time.monotonic()
        started_at = getattr(error, "_pipeline_started_at", None)
        if isinstance(started_at, float):
            queue_wait = max(0.0, started_at - queued_at)
            emit_runtime_event(
                "pipeline_cpu_started",
                task=task_name,
                execution_class=execution_class,
                worker_count=_RENDER_WORKERS,
                queue_wait_seconds=round(queue_wait, 6),
            )
            execution_seconds = max(0.0, failed_at - started_at)
        else:
            queue_wait = None
            execution_seconds = None
        emit_runtime_event(
            "pipeline_cpu_failed",
            task=task_name,
            execution_class=execution_class,
            worker_count=_RENDER_WORKERS,
            queue_wait_seconds=(
                round(queue_wait, 6) if queue_wait is not None else None
            ),
            execution_seconds=(
                round(execution_seconds, 6) if execution_seconds is not None else None
            ),
            total_seconds=round(failed_at - queued_at, 6),
            error_type=type(error).__name__,
        )
        raise

    queue_wait = max(0.0, started_at - queued_at)
    execution_seconds = max(0.0, completed_at - started_at)
    emit_runtime_event(
        "pipeline_cpu_started",
        task=task_name,
        execution_class=execution_class,
        worker_count=_RENDER_WORKERS,
        queue_wait_seconds=round(queue_wait, 6),
    )
    emit_runtime_event(
        "pipeline_cpu_completed",
        task=task_name,
        execution_class=execution_class,
        worker_count=_RENDER_WORKERS,
        queue_wait_seconds=round(queue_wait, 6),
        execution_seconds=round(execution_seconds, 6),
    )
    return cast(R, result)


def _invoke_render_process(
    function: Callable[..., object],
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> tuple[float, float, object]:
    """Execute one picklable render call and return worker-side timings."""

    started_at = time.monotonic()
    try:
        result = function(*args, **kwargs)
    except Exception as error:
        try:
            setattr(error, "_pipeline_started_at", started_at)
        except (AttributeError, TypeError):
            pass
        raise
    return started_at, time.monotonic(), result


async def _run_in_executor(
    executor: ThreadPoolExecutor,
    function: Callable[P, R],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    *,
    task_name: str,
    execution_class: str,
) -> R:
    """Submit one context-preserving task and emit queue/worker durations."""

    if not isinstance(task_name, str) or not task_name:
        raise ValueError("task_name must be a non-empty string")
    queued_at = time.monotonic()
    emit_runtime_event(
        "pipeline_cpu_queued",
        task=task_name,
        execution_class=execution_class,
    )
    context = contextvars.copy_context()
    call = partial(function, *args, **kwargs)

    def invoke() -> R:
        """Execute one task inside its submitting provider context."""

        started_at = time.monotonic()
        queue_wait = started_at - queued_at
        emit_runtime_event(
            "pipeline_cpu_started",
            task=task_name,
            execution_class=execution_class,
            queue_wait_seconds=round(queue_wait, 6),
        )
        try:
            result = call()
        except Exception as error:
            emit_runtime_event(
                "pipeline_cpu_failed",
                task=task_name,
                execution_class=execution_class,
                queue_wait_seconds=round(queue_wait, 6),
                execution_seconds=round(time.monotonic() - started_at, 6),
                error_type=type(error).__name__,
            )
            raise
        emit_runtime_event(
            "pipeline_cpu_completed",
            task=task_name,
            execution_class=execution_class,
            queue_wait_seconds=round(queue_wait, 6),
            execution_seconds=round(time.monotonic() - started_at, 6),
        )
        return result

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, context.run, invoke)
