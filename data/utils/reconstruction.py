"""Async dispatch shared by serialized dense-reconstruction providers."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Protocol, TypeVar, cast


ImageSourceT = TypeVar("ImageSourceT", contravariant=True)
ReconstructionT = TypeVar("ReconstructionT", covariant=True)


class SyncReconstructor(Protocol[ImageSourceT, ReconstructionT]):
    """Minimal reconstruction protocol with an optional async implementation."""

    def reconstruct(self, image_sources: Sequence[ImageSourceT]) -> ReconstructionT:
        """Return one reconstruction for an ordered image sequence."""


async def run_serialized_reconstruction(
    reconstructor: SyncReconstructor[ImageSourceT, ReconstructionT],
    image_sources: Sequence[ImageSourceT],
) -> ReconstructionT:
    """Use a non-blocking provider entry point while supporting simple test fakes."""

    reconstruct_async = getattr(reconstructor, "reconstruct_async", None)
    if reconstruct_async is None:
        return reconstructor.reconstruct(image_sources)
    if not callable(reconstruct_async):
        raise TypeError("reconstructor.reconstruct_async must be callable")
    result = reconstruct_async(image_sources)
    if not inspect.isawaitable(result):
        raise TypeError("reconstructor.reconstruct_async must return an awaitable")
    return cast(ReconstructionT, await result)
