"""Local SAM2 box-prompt segmentation provider."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import threading
from typing import Any

import numpy as np
from PIL import Image
import torch

from data.utils.provider_telemetry import emit_provider_event
from provider.execution import (
    DeviceExecutionGate,
    cuda_process_memory_telemetry,
    validate_torch_device,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CHECKPOINT = Path("checkpoints/SAM2/sam2.1_hiera_large.pt")
_DEFAULT_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


BBoxXYXY = tuple[float, float, float, float]


def _project_relative_path(path: Path, *, field_name: str) -> Path:
    """Normalize a path so provider metadata never contains machine roots."""

    expanded = path.expanduser()
    if expanded.is_absolute():
        try:
            expanded = expanded.resolve().relative_to(_REPO_ROOT)
        except ValueError as error:
            raise ValueError(
                f"{field_name} must be relative to the project root"
            ) from error
    if any(part == ".." for part in expanded.parts):
        raise ValueError(f"{field_name} must not escape the project root")
    return expanded


@dataclass(frozen=True)
class SAM2Config:
    """Runtime configuration for a local SAM2 image predictor."""

    checkpoint: Path = _DEFAULT_CHECKPOINT
    model_cfg: str = _DEFAULT_MODEL_CFG
    device: str = "cuda:1"
    autocast_dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        """Validate static SAM2 configuration."""

        if not self.model_cfg:
            raise ValueError("model_cfg must not be empty")
        if not self.device:
            raise ValueError("device must not be empty")
        if self.autocast_dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("autocast_dtype must be bfloat16, float16, or float32")
        checkpoint = _project_relative_path(
            Path(self.checkpoint),
            field_name="checkpoint",
        )
        object.__setattr__(self, "checkpoint", checkpoint)

    def resolved_checkpoint(self) -> Path:
        """Return the absolute checkpoint path following the repository layout."""

        return (_REPO_ROOT / self.checkpoint).resolve()

    def to_dict(self) -> dict[str, object]:
        """Return portable configuration metadata."""

        return {
            "checkpoint": self.checkpoint.as_posix(),
            "model_cfg": self.model_cfg,
            "device": self.device,
            "autocast_dtype": self.autocast_dtype,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> SAM2Config:
        """Parse a strict portable SAM2 runtime configuration."""

        allowed_fields = {
            "checkpoint",
            "model_cfg",
            "device",
            "autocast_dtype",
        }
        unknown = sorted(set(payload) - allowed_fields)
        if unknown:
            raise ValueError(f"unknown sam2 config fields: {unknown}")
        defaults = cls()
        checkpoint = payload.get("checkpoint", defaults.checkpoint.as_posix())
        model_cfg = payload.get("model_cfg", defaults.model_cfg)
        device = payload.get("device", defaults.device)
        autocast_dtype = payload.get(
            "autocast_dtype",
            defaults.autocast_dtype,
        )
        for value, field_name in (
            (checkpoint, "checkpoint"),
            (model_cfg, "model_cfg"),
            (device, "device"),
            (autocast_dtype, "autocast_dtype"),
        ):
            if not isinstance(value, str) or not value:
                raise TypeError(f"sam2.{field_name} must be a non-empty string")
        return cls(
            checkpoint=Path(checkpoint),
            model_cfg=model_cfg,
            device=device,
            autocast_dtype=autocast_dtype,
        )


@dataclass(frozen=True)
class SAM2Segmentation:
    """One binary mask produced from a box prompt."""

    mask: np.ndarray
    score: float
    prompt_bbox_xyxy: BBoxXYXY

    def __post_init__(self) -> None:
        """Validate mask shape and score."""

        mask = np.asarray(self.mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError("mask must be a 2D boolean array")
        if not np.isfinite(float(self.score)):
            raise ValueError("score must be finite")
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(
            self,
            "prompt_bbox_xyxy",
            normalize_bbox_xyxy(self.prompt_bbox_xyxy),
        )

    @property
    def mask_area(self) -> int:
        """Return the number of foreground pixels."""

        return int(np.count_nonzero(self.mask))

    @property
    def mask_bbox_xyxy(self) -> BBoxXYXY | None:
        """Return the tight mask bounding box, or None for an empty mask."""

        return mask_bbox_xyxy(self.mask)

    @property
    def prompt_mask_iou(self) -> float:
        """Return IoU between the prompt box and the mask bounding box."""

        mask_bbox = self.mask_bbox_xyxy
        if mask_bbox is None:
            return 0.0
        return box_iou(self.prompt_bbox_xyxy, mask_bbox)

    def to_dict(self) -> dict[str, object]:
        """Return compact JSON metadata for this segmentation."""

        return {
            "score": self.score,
            "mask_area": self.mask_area,
            "prompt_bbox_xyxy": list(self.prompt_bbox_xyxy),
            "mask_bbox_xyxy": (
                list(self.mask_bbox_xyxy) if self.mask_bbox_xyxy is not None else None
            ),
            "prompt_mask_iou": self.prompt_mask_iou,
        }


class SAM2BoxSegmenter:
    """Segment objects from xyxy boxes with a local SAM2 predictor."""

    name = "sam2_box_segmenter"

    def __init__(
        self,
        config: SAM2Config | None = None,
        *,
        predictor: Any | None = None,
        execution_gate: DeviceExecutionGate | None = None,
    ) -> None:
        """Create a segmenter with an optional prebuilt predictor for tests."""

        self.config = config or SAM2Config()
        self._predictor = predictor
        self._execution_gate = execution_gate
        self._segment_lock = threading.Lock()

    def build_config(self) -> dict[str, object]:
        """Return effective SAM2 segmenter configuration for build identity."""

        return {
            "config": self.config.to_dict(),
            "custom_predictor": self._predictor is not None,
            "execution": {
                "mode": "async_thread_serialized",
                "max_concurrency": 1,
            },
        }

    def preflight(self) -> None:
        """Validate the optional production runtime without loading the model."""

        if self._predictor is not None:
            return
        checkpoint = self.config.resolved_checkpoint()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"SAM2 checkpoint not found: {checkpoint}. Run 'make sam2' first."
            )
        if importlib.util.find_spec("sam2") is None:
            raise ModuleNotFoundError(
                "SAM2 package is unavailable; run 'make sam2' first"
            )
        validate_torch_device(self.config.device)

    def segment(
        self,
        image_source: Path | str | bytes | Image.Image,
        bbox_xyxy: Sequence[float],
    ) -> SAM2Segmentation:
        """Segment one object in one image using a single box prompt."""

        image = load_image(image_source)
        bbox = normalize_bbox_xyxy(bbox_xyxy)
        input_box = torch.tensor(bbox, dtype=torch.float32)
        if input_box.ndim == 1:
            input_box = input_box[None, :]

        device_type = torch.device(self.config.device).type
        logical_call_id = uuid.uuid4().hex
        started = time.monotonic()
        emit_provider_event(
            "provider_execution_started",
            provider="sam2",
            operation="segment",
            logical_call_id=logical_call_id,
            image_count=1,
            device=self.config.device,
            pid=os.getpid(),
        )
        try:
            with self._segment_lock:
                if self._execution_gate is not None:
                    with self._execution_gate.hold():
                        masks, scores = self._predict_mask(
                            image,
                            input_box,
                            device_type,
                        )
                else:
                    masks, scores = self._predict_mask(
                        image,
                        input_box,
                        device_type,
                    )
            mask = np.asarray(masks[0], dtype=bool)
            score_values = np.asarray(scores, dtype=np.float32).reshape(-1)
            if score_values.size == 0:
                raise RuntimeError("SAM2 predictor returned no mask score")
            result = SAM2Segmentation(
                mask=mask,
                score=float(score_values[0]),
                prompt_bbox_xyxy=bbox,
            )
        except Exception as error:
            emit_provider_event(
                "provider_execution_failed",
                provider="sam2",
                operation="segment",
                logical_call_id=logical_call_id,
                image_count=1,
                device=self.config.device,
                pid=os.getpid(),
                duration_seconds=round(time.monotonic() - started, 6),
                error_type=type(error).__name__,
                **cuda_process_memory_telemetry(self.config.device),
            )
            raise
        emit_provider_event(
            "provider_execution_completed",
            provider="sam2",
            operation="segment",
            logical_call_id=logical_call_id,
            image_count=1,
            device=self.config.device,
            pid=os.getpid(),
            duration_seconds=round(time.monotonic() - started, 6),
            **cuda_process_memory_telemetry(self.config.device),
        )
        return result

    def _predict_mask(
        self,
        image: Image.Image,
        input_box: torch.Tensor,
        device_type: str,
    ) -> tuple[Any, Any]:
        """Load once and run one predictor call while execution is serialized."""

        predictor = self._load_predictor()
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type,
                dtype=_autocast_dtype(self.config.autocast_dtype),
                enabled=device_type == "cuda",
            ),
        ):
            predictor.set_image(image)
            masks, scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box.to(self.config.device),
                multimask_output=False,
            )
        return masks, scores

    async def segment_async(
        self,
        image_source: Path | str | bytes | Image.Image,
        bbox_xyxy: Sequence[float],
    ) -> SAM2Segmentation:
        """Run serialized box segmentation without blocking the event loop."""

        return await asyncio.to_thread(self.segment, image_source, bbox_xyxy)

    def segment_many(
        self,
        image_source: Path | str | bytes | Image.Image,
        boxes_xyxy: Sequence[Sequence[float]],
    ) -> tuple[SAM2Segmentation, ...]:
        """Segment several boxes on the same source image."""

        image = load_image(image_source)
        return tuple(self.segment(image, box) for box in boxes_xyxy)

    def _load_predictor(self) -> Any:
        """Load and cache the local SAM2 predictor."""

        if self._predictor is not None:
            return self._predictor

        checkpoint = self.config.resolved_checkpoint()
        if not checkpoint.exists():
            raise FileNotFoundError(
                "SAM2 checkpoint not found: "
                f"{checkpoint}. Install tools/third_party/sam2 and run "
                "'make sam2' first."
            )

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self._predictor = SAM2ImagePredictor(
            build_sam2(
                self.config.model_cfg,
                str(checkpoint),
                device=self.config.device,
            )
        )
        return self._predictor


def _autocast_dtype(name: str) -> torch.dtype:
    """Resolve one configured autocast dtype."""

    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported autocast dtype: {name}")


def load_image(source: Path | str | bytes | Image.Image) -> Image.Image:
    """Load one image source as RGB."""

    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    return Image.open(source).convert("RGB")


def normalize_bbox_xyxy(bbox_xyxy: Sequence[float]) -> BBoxXYXY:
    """Validate and normalize one xyxy box."""

    if len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy must contain exactly 4 values")
    values = tuple(float(value) for value in bbox_xyxy)
    if not all(np.isfinite(value) for value in values):
        raise ValueError("bbox_xyxy values must be finite")
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox_xyxy must satisfy x2 > x1 and y2 > y1")
    return values


def mask_bbox_xyxy(mask: np.ndarray) -> BBoxXYXY | None:
    """Return the tight xyxy bounding box around a binary mask."""

    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    rows, cols = np.where(mask)
    if rows.size == 0:
        return None
    return (
        float(cols.min()),
        float(rows.min()),
        float(cols.max()),
        float(rows.max()),
    )


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    """Return inclusive-edge agnostic IoU for two xyxy boxes."""

    left_box = normalize_bbox_xyxy(left)
    right_box = normalize_bbox_xyxy(right)
    x1 = max(left_box[0], right_box[0])
    y1 = max(left_box[1], right_box[1])
    x2 = min(left_box[2], right_box[2])
    y2 = min(left_box[3], right_box[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = (left_box[2] - left_box[0]) * (left_box[3] - left_box[1])
    right_area = (right_box[2] - right_box[0]) * (right_box[3] - right_box[1])
    union = left_area + right_area - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)
