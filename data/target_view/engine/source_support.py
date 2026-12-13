"""Materialize source-observation support for generated target-view pixels."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from types import MappingProxyType

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from data.utils.artifact_store import ScopedArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json


SOURCE_SUPPORT_SCHEMA = "target_view/source_support/v1"
_MASK_THRESHOLD = 127.5


@dataclass(frozen=True)
class TargetViewSourceSupportResult:
    """Training-ready source support plus inline provenance."""

    observable_mask: ArtifactRef
    support_field: ArtifactRef
    provenance: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate persisted training assets and freeze provenance."""

        if not isinstance(self.observable_mask, ArtifactRef):
            raise TypeError("observable_mask must be ArtifactRef")
        if not self.observable_mask.artifact_type.startswith("image/png"):
            raise ValueError("observable_mask must be a PNG image")
        if not isinstance(self.support_field, ArtifactRef):
            raise TypeError("support_field must be ArtifactRef")
        if not self.support_field.artifact_type.startswith("application/"):
            raise ValueError("support_field must be an application artifact")
        provenance = freeze_json(self.provenance)
        if not isinstance(provenance, Mapping):
            raise TypeError("provenance must be a JSON object")
        object.__setattr__(self, "provenance", MappingProxyType(dict(provenance)))

    def to_dict(self) -> dict[str, object]:
        """Return the compact representation embedded in generation provenance."""

        return {
            "schema_version": SOURCE_SUPPORT_SCHEMA,
            "provenance": dict(self.provenance),
            "artifacts": {
                "observable_mask": self.observable_mask.to_dict(),
                "support_field": self.support_field.to_dict(),
            },
        }


def persist_target_view_source_support(
    scope: ScopedArtifactStore,
    *,
    artifact_prefix: str,
    generated_frame: Image.Image,
    observable_mask: np.ndarray,
    metadata: Mapping[str, object],
) -> TargetViewSourceSupportResult:
    """Persist only training-ready output-aligned support arrays."""

    if not isinstance(scope, ScopedArtifactStore):
        raise TypeError("scope must be ScopedArtifactStore")
    if not isinstance(generated_frame, Image.Image):
        raise TypeError("generated_frame must be a PIL image")

    generated_rgb = generated_frame.convert("RGB")
    observable_mask = np.asarray(observable_mask)
    if observable_mask.dtype != np.bool_ or observable_mask.ndim != 2:
        raise ValueError("observable_mask must be a two-dimensional boolean array")
    if observable_mask.shape != (generated_rgb.height, generated_rgb.width):
        raise ValueError("observable_mask dimensions must match generated_frame")
    observable_mask = np.ascontiguousarray(observable_mask)
    signed_distance = signed_source_distance(observable_mask)
    distance_to_observed = np.maximum(-signed_distance, 0.0).astype(
        np.float32,
        copy=False,
    )
    observable_ratio = float(np.mean(observable_mask))
    common_metadata = {
        **dict(metadata),
        "schema_version": SOURCE_SUPPORT_SCHEMA,
        "signal_class": "estimated",
        "coordinate_space": "generated_image_pixels",
        "width": generated_rgb.width,
        "height": generated_rgb.height,
        "observable_ratio": observable_ratio,
    }
    mask_image = Image.fromarray(observable_mask.astype(np.uint8) * 255, mode="L")
    mask_artifact = scope.put_pil_image(
        f"{artifact_prefix}-source-observable-mask",
        mask_image,
        image_format="PNG",
        artifact_type="image/png",
        suffix=".png",
        metadata={
            **common_metadata,
            "pixel_semantics": "255=source_observable,0=requires_synthesis",
        },
    )
    field_artifact = scope.put_bytes(
        f"{artifact_prefix}-source-support-field",
        source_support_npz_bytes(
            observable_mask,
            signed_distance,
            distance_to_observed,
        ),
        artifact_type=(
            "application/vnd.unified-spatial-reasoning.target-view-source-support+npz"
        ),
        suffix=".npz",
        metadata={
            **common_metadata,
            "arrays": {
                "observable_mask": "uint8[H,W] in {0,1}",
                "signed_distance_px": "float32[H,W]",
                "distance_to_observed_px": "float32[H,W]",
            },
        },
    )
    return TargetViewSourceSupportResult(
        observable_mask=mask_artifact,
        support_field=field_artifact,
        provenance={
            "status": "complete",
            "signal_class": "estimated",
            "signal_meaning": (
                "input-derived source-observation coverage prior; not pixel "
                "provenance ground truth"
            ),
            "coordinate_space": {
                "name": "generated_image_pixels",
                "width": generated_rgb.width,
                "height": generated_rgb.height,
            },
            "observable_mask": {
                "dtype": "uint8",
                "values": {"0": "requires_synthesis", "1": "source_observable"},
                "source_mask_threshold": _MASK_THRESHOLD,
                "observable_ratio": observable_ratio,
            },
            "support_field": {
                "format": "numpy_npz",
                "signed_distance_semantics": (
                    "positive inside source-observable pixels; negative outside; "
                    "units are output pixels"
                ),
                "operations": {
                    "raw_mask": "signed_distance_px > 0",
                    "dilate_radius_r": "signed_distance_px >= -r",
                    "erode_radius_r": "signed_distance_px > r",
                    "outside_distance": (
                        "distance_to_observed_px = max(-signed_distance_px, 0)"
                    ),
                    "example_soft_weight": "exp(-distance_to_observed_px / tau)",
                },
                "training_weight_policy": "not_selected",
            },
        },
    )


def source_observable_mask(
    render_mask: Image.Image | np.ndarray,
    *,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Convert WorldStereo's white synthesis mask to an aligned boolean mask."""

    width, height = output_size
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("output_size must contain positive integer dimensions")
    source = np.asarray(
        render_mask.convert("RGB")
        if isinstance(render_mask, Image.Image)
        else render_mask
    )
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("render_mask must have shape [H,W,3]")
    if not np.issubdtype(source.dtype, np.number):
        raise TypeError("render_mask must contain numeric pixels")
    synthesis_mask = np.mean(source.astype(np.float32), axis=2) >= _MASK_THRESHOLD
    observable = np.logical_not(synthesis_mask)
    if observable.shape != (height, width):
        observable = cv2.resize(
            observable.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    return np.ascontiguousarray(observable, dtype=bool)


def signed_source_distance(observable_mask: np.ndarray) -> np.ndarray:
    """Return a finite signed Euclidean distance field in output pixels."""

    mask = np.asarray(observable_mask)
    if mask.ndim != 2:
        raise ValueError("observable_mask must have shape [H,W]")
    if mask.size == 0:
        raise ValueError("observable_mask must not be empty")
    mask = mask.astype(bool, copy=False)
    sentinel = np.float32(math.hypot(*mask.shape) + 1.0)
    if np.all(mask):
        return np.full(mask.shape, sentinel, dtype=np.float32)
    if not np.any(mask):
        return np.full(mask.shape, -sentinel, dtype=np.float32)
    inside = distance_transform_edt(mask)
    outside = distance_transform_edt(np.logical_not(mask))
    return np.asarray(inside - outside, dtype=np.float32)


def source_support_npz_bytes(
    observable_mask: np.ndarray,
    signed_distance_px: np.ndarray,
    distance_to_observed_px: np.ndarray,
) -> bytes:
    """Serialize training-ready support arrays without pickle payloads."""

    mask = np.asarray(observable_mask, dtype=np.uint8)
    signed = np.asarray(signed_distance_px, dtype=np.float32)
    outside = np.asarray(distance_to_observed_px, dtype=np.float32)
    if mask.ndim != 2 or signed.shape != mask.shape or outside.shape != mask.shape:
        raise ValueError("source-support arrays must share one two-dimensional shape")
    if not np.all(np.isfinite(signed)) or not np.all(np.isfinite(outside)):
        raise ValueError("source-support distance arrays must be finite")
    buffer = BytesIO()
    np.savez_compressed(
        buffer,
        observable_mask=mask,
        signed_distance_px=signed,
        distance_to_observed_px=outside,
    )
    return buffer.getvalue()


def render_source_support_contact_sheet(
    generated_frame: Image.Image,
    trajectory_render: Image.Image | np.ndarray,
    observable_mask: np.ndarray,
    signed_distance_px: np.ndarray,
) -> Image.Image:
    """Render a six-panel human audit sheet for one source-support signal."""

    generated = generated_frame.convert("RGB")
    width, height = generated.size
    render = _as_rgb_image(trajectory_render).resize(
        (width, height),
        Image.Resampling.BILINEAR,
    )
    mask = np.asarray(observable_mask, dtype=bool)
    signed = np.asarray(signed_distance_px, dtype=np.float32)
    if mask.shape != (height, width) or signed.shape != mask.shape:
        raise ValueError("contact-sheet arrays must match the generated frame")
    mask_rgb = np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=2)
    synthesis_rgb = 255 - mask_rgb
    generated_array = np.asarray(generated, dtype=np.uint8)
    overlay = generated_array.astype(np.float32)
    tint = np.asarray([30.0, 220.0, 80.0], dtype=np.float32)
    overlay[mask] = overlay[mask] * 0.55 + tint * 0.45
    distance_rgb = _distance_visualization(signed)
    panels = (
        ("Generated target view", generated),
        ("Last source-point render", render),
        ("Source-observable mask", Image.fromarray(mask_rgb, mode="RGB")),
        ("Observable overlay", Image.fromarray(overlay.astype(np.uint8), mode="RGB")),
        ("Requires synthesis", Image.fromarray(synthesis_rgb, mode="RGB")),
        ("Signed distance field", Image.fromarray(distance_rgb, mode="RGB")),
    )
    return _contact_sheet(panels, columns=3)


def _as_rgb_image(value: Image.Image | np.ndarray) -> Image.Image:
    """Normalize one PIL or array image to detached RGB pixels."""

    if isinstance(value, Image.Image):
        return value.convert("RGB").copy()
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("image array must have shape [H,W,3]")
    return Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")


def _distance_visualization(signed_distance: np.ndarray) -> np.ndarray:
    """Map inside support to green and outside distance to red for review."""

    signed = np.asarray(signed_distance, dtype=np.float32)
    scale = float(np.percentile(np.abs(signed), 95.0))
    if not math.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    magnitude = np.clip(np.abs(signed) / scale, 0.0, 1.0)
    output = np.zeros((*signed.shape, 3), dtype=np.uint8)
    inside = signed > 0.0
    output[..., 0] = np.where(inside, 0.0, magnitude * 255.0).astype(np.uint8)
    output[..., 1] = np.where(inside, magnitude * 255.0, 0.0).astype(np.uint8)
    output[..., 2] = np.uint8(32)
    return output


def _contact_sheet(
    panels: tuple[tuple[str, Image.Image], ...],
    *,
    columns: int,
) -> Image.Image:
    """Lay out equally sized labeled panels without external font assets."""

    if not panels or columns <= 0:
        raise ValueError("contact sheet requires panels and positive columns")
    width, height = panels[0][1].size
    if any(image.size != (width, height) for _, image in panels):
        raise ValueError("contact-sheet panels must share one size")
    label_height = 24
    rows = math.ceil(len(panels) / columns)
    sheet = Image.new(
        "RGB",
        (width * columns, (height + label_height) * rows),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(sheet)
    for index, (label, image) in enumerate(panels):
        x = (index % columns) * width
        y = (index // columns) * (height + label_height)
        draw.rectangle((x, y, x + width, y + label_height), fill=(24, 24, 24))
        draw.text((x + 6, y + 6), label, fill=(240, 240, 240))
        sheet.paste(image.convert("RGB"), (x, y + label_height))
    return sheet
