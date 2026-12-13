"""Bounded-lifetime concurrency helpers for finite pipeline batches."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


async def map_batch_concurrently(
    values: Sequence[InputT],
    operation: Callable[[InputT], Awaitable[OutputT]],
) -> tuple[OutputT, ...]:
    """Apply one async operation to the full finite batch in source order."""

    tasks = tuple(asyncio.create_task(operation(value)) for value in values)
    if not tasks:
        return ()
    try:
        return tuple(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
