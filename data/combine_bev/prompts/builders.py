"""Prompt text builders for Combine-BEV planning and generation providers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from data.combine_bev.contracts.evidence import VGGTOverlapPair
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.contracts.state import ImagePoolEntry
from data.utils.artifacts import ArtifactRef
from data.utils.text_resource import read_text_resource


_PROMPTS_ROOT = Path(__file__).resolve().parent
_DEFAULT_SELECT_IMAGES_SYSTEM_TEMPLATE = (
    _PROMPTS_ROOT / "templates" / "combine_bev_select_images_system.txt"
)
_DEFAULT_DIRECT_KEY_OBJECTS_SYSTEM_TEMPLATE = (
    _PROMPTS_ROOT / "templates" / "combine_bev_direct_key_objects_system.txt"
)
_DEFAULT_FUSION_TEMPLATE = _PROMPTS_ROOT / "templates" / "combine_bev_fusion_prompt.txt"
_DEFAULT_OBJECT_CORRESPONDENCE_TEMPLATE = (
    _PROMPTS_ROOT / "templates" / "combine_bev_object_correspondence.txt"
)


@dataclass(frozen=True)
class PromptPayload:
    """Text payload plus pool images and non-pool artifacts to attach."""

    content_text: str
    image_ids: tuple[str, ...] = ()
    artifacts: tuple[ArtifactRef, ...] = ()


def build_planner_system_prompt(
    template_path: Path | str | None = None,
) -> str:
    """Return the tool-use system prompt for the BEV planning VLM."""

    return read_text_resource(
        template_path or _DEFAULT_SELECT_IMAGES_SYSTEM_TEMPLATE
    ).format()


def build_direct_key_objects_system_prompt(
    template_path: Path | str | None = None,
) -> str:
    """Return the fixed-selection key-object prompt for the annotation VLM."""

    return read_text_resource(
        template_path or _DEFAULT_DIRECT_KEY_OBJECTS_SYSTEM_TEMPLATE
    ).format()


def build_direct_key_objects_payload(
    *,
    manifest: CombineBevManifest,
    image_pool: Sequence[ImagePoolEntry],
    selected_image_ids: Sequence[str],
) -> PromptPayload:
    """Build one annotation request for an already fixed pool-image selection."""

    selected_ids = tuple(selected_image_ids)
    if len(selected_ids) not in {1, 2, 3, 4}:
        raise ValueError("key-object annotation requires between one and four images")
    entries_by_id = {entry.image_id: entry for entry in image_pool}
    if any(image_id not in entries_by_id for image_id in selected_ids):
        raise ValueError("direct key-object annotation requires active pool images")
    payload = {
        "question": manifest.question,
        "answer": manifest.answer,
        "image_ids": list(selected_ids),
    }
    return PromptPayload(
        content_text=json.dumps(payload, ensure_ascii=False, indent=2),
        image_ids=selected_ids,
    )


def build_planner_bootstrap_payload(
    *,
    manifest: CombineBevManifest,
    image_pool: Sequence[ImagePoolEntry],
    overlap_pairs: Sequence[VGGTOverlapPair],
) -> PromptPayload:
    """Build the first planner message without point-cloud renderings."""

    source_entries = [entry for entry in image_pool if entry.kind == "source"]
    source_ids = tuple(entry.image_id for entry in source_entries)
    payload = {
        "question": manifest.question,
        "answer": manifest.answer,
        "available_original_image_ids": list(source_ids),
        "pair_overlap_candidates": [
            _format_overlap_pair(pair) for pair in overlap_pairs
        ],
    }
    return PromptPayload(
        content_text=json.dumps(payload, ensure_ascii=False, indent=2),
        image_ids=source_ids,
    )


def build_generated_image_event_payload(
    generated_entry: ImagePoolEntry,
) -> PromptPayload:
    """Build a user event that introduces one accepted generated image."""

    if generated_entry.kind != "generated":
        raise ValueError("generated image events require a generated image entry")
    payload = {
        "event": "new_fusion_image",
        "image": {
            "image_id": generated_entry.image_id,
            "parent_ids": list(generated_entry.parent_image_ids),
            "origin_image_ids": list(generated_entry.source_image_ids),
        },
    }
    if generated_entry.overlap_with_pool_images is not None:
        payload["overlap_with_pool_images"] = (
            generated_entry.overlap_with_pool_images.to_dict()
        )
    return PromptPayload(
        content_text=json.dumps(payload, ensure_ascii=False, indent=2),
        image_ids=(generated_entry.image_id,),
    )


def build_bev_generation_prompt(
    *,
    manifest: CombineBevManifest,
    selected_image_ids: Sequence[str],
    template_path: Path | str | None = None,
) -> str:
    """Build the image-generation prompt for selected BEV fusion."""

    selected_count = len(tuple(selected_image_ids))
    if selected_count < 2:
        raise ValueError("BEV fusion generation requires at least two images")
    return _read_template(
        template_path or _DEFAULT_FUSION_TEMPLATE,
    ).format(selected_count=selected_count)


def build_object_correspondence_prompt(
    *,
    manifest: CombineBevManifest,
    selected_image_count: int,
    helper_image_id: int,
    max_objects: int = 4,
    template_path: Path | str | None = None,
) -> str:
    """Build the VLM prompt for source/helper object center-point pairs."""

    if selected_image_count < 2:
        raise ValueError("object correspondence requires at least two selected images")
    if helper_image_id != selected_image_count + 1:
        raise ValueError("helper_image_id must follow the selected image ids")
    if (
        not isinstance(max_objects, int)
        or isinstance(max_objects, bool)
        or max_objects <= 0
    ):
        raise ValueError("max_objects must be positive")
    return _read_template(
        template_path or _DEFAULT_OBJECT_CORRESPONDENCE_TEMPLATE,
    ).format(
        num_source_images=selected_image_count,
        helper_image_id=helper_image_id,
        max_objects=max_objects,
        question=manifest.question,
        answer=manifest.answer,
    )


def _format_overlap_pair(pair: VGGTOverlapPair) -> dict[str, object]:
    """Format one overlap pair for planner bootstrap context."""

    left_id, right_id = pair.image_ids
    return {
        "image_ids": [left_id, right_id],
        "overlap_score": _format_score(pair.score),
    }


def _format_score(value: float) -> str:
    """Format a score with three significant digits."""

    return f"{value:.3g}"


def _read_template(path: Path | str) -> str:
    """Read a checked-in prompt template exactly as authored."""

    return read_text_resource(path, strip=True)
