"""Reconstruction input plans for Combine-BEV geometry guide generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from data.combine_bev.contracts.state import ImagePoolEntry
from data.utils.path import validate_path_segment


@dataclass(frozen=True)
class BevReconstructionPlan:
    """VGGT input ordering for one selected image fusion attempt."""

    selected_image_ids: tuple[str, ...]
    ordered_pool_image_ids: tuple[str, ...]
    selected_view_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate selected ids, ordered ids, and view indices."""

        if len(self.selected_image_ids) < 2:
            raise ValueError("selected_image_ids must contain at least two ids")
        if len(set(self.selected_image_ids)) != len(self.selected_image_ids):
            raise ValueError("selected_image_ids must be unique")
        if len(self.ordered_pool_image_ids) < len(self.selected_image_ids):
            raise ValueError("ordered_pool_image_ids is shorter than selection")
        if len(set(self.ordered_pool_image_ids)) != len(self.ordered_pool_image_ids):
            raise ValueError("ordered_pool_image_ids must be unique")
        if len(self.selected_view_indices) != len(self.selected_image_ids):
            raise ValueError("selected_view_indices must align with selection")

        for image_id in (*self.selected_image_ids, *self.ordered_pool_image_ids):
            validate_path_segment(image_id, "image_id")
        for index, view_index in enumerate(self.selected_view_indices):
            if view_index != index:
                raise ValueError(
                    "selected images must be placed first in the VGGT input order"
                )
        if self.ordered_pool_image_ids[: len(self.selected_image_ids)] != (
            self.selected_image_ids
        ):
            raise ValueError("ordered_pool_image_ids must start with selected ids")

    def to_dict(self) -> dict[str, object]:
        """Return a portable JSON representation."""

        return {
            "selected_image_ids": list(self.selected_image_ids),
            "ordered_pool_image_ids": list(self.ordered_pool_image_ids),
            "selected_view_indices": list(self.selected_view_indices),
        }


def build_bev_reconstruction_plan(
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> BevReconstructionPlan:
    """Plan full-pool reconstruction while rendering only selected views."""

    selected = tuple(str(image_id).strip() for image_id in selected_image_ids)
    _validate_selected_image_ids(selected)

    entries = tuple(image_pool)
    entries_by_id = {entry.image_id: entry for entry in entries}
    missing = [image_id for image_id in selected if image_id not in entries_by_id]
    if missing:
        raise ValueError(f"selected image ids are unknown: {missing}")

    ordered_ids = [*selected]
    selected_set = set(selected)
    for entry in entries:
        if entry.image_id not in selected_set:
            ordered_ids.append(entry.image_id)

    return BevReconstructionPlan(
        selected_image_ids=selected,
        ordered_pool_image_ids=tuple(ordered_ids),
        selected_view_indices=tuple(range(len(selected))),
    )


def _validate_selected_image_ids(selected_image_ids: tuple[str, ...]) -> None:
    """Validate one selected image-id tuple."""

    if len(selected_image_ids) < 2:
        raise ValueError("selected_image_ids must contain at least two ids")
    if len(set(selected_image_ids)) != len(selected_image_ids):
        raise ValueError("selected_image_ids must be unique")
    for image_id in selected_image_ids:
        validate_path_segment(image_id, "selected_image_id")
