"""VGGT reconstruction wrapper shared by spatial transforms."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from PIL import Image
import torch

from data.utils.provider_telemetry import emit_provider_event
from provider.execution import (
    DeviceExecutionGate,
    cuda_process_memory_telemetry,
    validate_torch_device,
)
from provider.reconstruction_images import (
    detach_reconstruction_output,
    load_and_preprocess_reconstruction_images,
    load_reconstruction_image,
)
from provider.model_versions import VGGT_MODEL_REVISION


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _project_relative_path(path: Path, *, field_name: str) -> Path:
    """Normalize a path so build metadata never contains machine roots."""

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
class VGGTReconstruction:
    """Raw VGGT outputs in the camera-0 world coordinate system."""

    world_points: object
    world_points_conf: object
    extrinsic: object
    intrinsic: object
    image_tensor: object
    depth: object
    depth_conf: object
    transform_info: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class VGGTConfig:
    """Runtime configuration for a local VGGT model."""

    model_id: str = "facebook/VGGT-1B"
    model_revision: str | None = VGGT_MODEL_REVISION
    device: str = "cuda:1"
    cache_dir: Path | None = None
    preprocess_mode: str = "pad"

    def __post_init__(self) -> None:
        """Validate portable VGGT runtime configuration."""

        if not self.model_id:
            raise ValueError("model_id must not be empty")
        if self.model_revision is not None and not self.model_revision:
            raise ValueError("model_revision must not be empty when provided")
        if not self.device:
            raise ValueError("device must not be empty")
        if self.preprocess_mode not in {"crop", "pad"}:
            raise ValueError('preprocess_mode must be either "crop" or "pad"')
        cache_dir = (
            _project_relative_path(Path(self.cache_dir), field_name="cache_dir")
            if self.cache_dir is not None
            else None
        )
        object.__setattr__(self, "cache_dir", cache_dir)

    def to_dict(self) -> dict[str, object]:
        """Return portable VGGT runner configuration metadata."""

        return {
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "device": self.device,
            "cache_dir": (
                self.cache_dir.as_posix() if self.cache_dir is not None else None
            ),
            "preprocess_mode": self.preprocess_mode,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> VGGTConfig:
        """Parse a strict VGGT configuration object."""

        allowed_fields = {
            "model_id",
            "model_revision",
            "device",
            "cache_dir",
            "preprocess_mode",
        }
        unknown = sorted(set(payload) - allowed_fields)
        if unknown:
            raise ValueError(f"unknown vggt config fields: {unknown}")
        defaults = cls()
        model_id = payload.get("model_id", defaults.model_id)
        model_revision = payload.get("model_revision", defaults.model_revision)
        device = payload.get("device", defaults.device)
        preprocess_mode = payload.get("preprocess_mode", defaults.preprocess_mode)
        cache_dir = payload.get("cache_dir")
        for value, field_name in (
            (model_id, "model_id"),
            (device, "device"),
            (preprocess_mode, "preprocess_mode"),
        ):
            if not isinstance(value, str) or not value:
                raise TypeError(f"vggt.{field_name} must be a non-empty string")
        if model_revision is not None and (
            not isinstance(model_revision, str) or not model_revision
        ):
            raise TypeError("vggt.model_revision must be null or a non-empty string")
        if cache_dir is not None and (not isinstance(cache_dir, str) or not cache_dir):
            raise TypeError("vggt.cache_dir must be null or a non-empty path string")
        return cls(
            model_id=model_id,
            model_revision=model_revision,
            device=device,
            cache_dir=Path(cache_dir) if cache_dir is not None else None,
            preprocess_mode=preprocess_mode,
        )


class VGGTReconstructor:
    """Thin local VGGT runner backed by the installed VGGT package."""

    name = "VGGT"

    def __init__(
        self,
        config: VGGTConfig | None = None,
        *,
        execution_gate: DeviceExecutionGate | None = None,
    ) -> None:
        """Store runtime config and lazily load model weights."""

        self.config = config or VGGTConfig()
        self._execution_gate = execution_gate
        self._model = None
        self._device: str | None = None
        self._reconstruction_lock = Lock()

    def reconstruct(
        self,
        image_sources: Sequence[Path | str | bytes | Image.Image],
    ) -> VGGTReconstruction:
        """Run one serialized VGGT reconstruction for an ordered image set."""

        logical_call_id = uuid.uuid4().hex
        queued_at = time.monotonic()
        was_loaded = self._model is not None
        emit_provider_event(
            "provider_execution_queued",
            provider="vggt",
            operation="reconstruct",
            model=self.config.model_id,
            logical_call_id=logical_call_id,
            image_count=len(image_sources),
            device=self.config.device,
            pid=os.getpid(),
            model_loaded=was_loaded,
        )
        started: float | None = None
        try:
            with self._reconstruction_lock:
                if self._execution_gate is not None:
                    with self._execution_gate.hold():
                        started = time.monotonic()
                        self._emit_execution_started(
                            logical_call_id=logical_call_id,
                            image_count=len(image_sources),
                            model_loaded=was_loaded,
                            queue_wait_seconds=started - queued_at,
                        )
                        result = self._reconstruct_unlocked(image_sources)
                else:
                    started = time.monotonic()
                    self._emit_execution_started(
                        logical_call_id=logical_call_id,
                        image_count=len(image_sources),
                        model_loaded=was_loaded,
                        queue_wait_seconds=started - queued_at,
                    )
                    result = self._reconstruct_unlocked(image_sources)
        except Exception as error:
            failed_at = time.monotonic()
            emit_provider_event(
                "provider_execution_failed",
                provider="vggt",
                operation="reconstruct",
                model=self.config.model_id,
                logical_call_id=logical_call_id,
                image_count=len(image_sources),
                device=self.config.device,
                pid=os.getpid(),
                duration_seconds=round(
                    failed_at - (started if started is not None else queued_at),
                    6,
                ),
                queue_wait_seconds=round(
                    (started if started is not None else failed_at) - queued_at,
                    6,
                ),
                error_type=type(error).__name__,
                **cuda_process_memory_telemetry(self._device or self.config.device),
            )
            raise
        if started is None:
            raise AssertionError("VGGT execution completed without acquiring its gate")
        emit_provider_event(
            "provider_execution_completed",
            provider="vggt",
            operation="reconstruct",
            model=self.config.model_id,
            logical_call_id=logical_call_id,
            image_count=len(image_sources),
            device=self._device or self.config.device,
            pid=os.getpid(),
            duration_seconds=round(time.monotonic() - started, 6),
            queue_wait_seconds=round(started - queued_at, 6),
            model_loaded_before_call=was_loaded,
            **cuda_process_memory_telemetry(self._device or self.config.device),
        )
        return result

    def _emit_execution_started(
        self,
        *,
        logical_call_id: str,
        image_count: int,
        model_loaded: bool,
        queue_wait_seconds: float,
    ) -> None:
        """Record acquisition of both the reconstructor and device gates."""

        emit_provider_event(
            "provider_execution_started",
            provider="vggt",
            operation="reconstruct",
            model=self.config.model_id,
            logical_call_id=logical_call_id,
            image_count=image_count,
            device=self.config.device,
            pid=os.getpid(),
            model_loaded=model_loaded,
            queue_wait_seconds=round(queue_wait_seconds, 6),
        )

    def preflight(self) -> None:
        """Validate package, optional cache root, and device without loading weights."""

        if importlib.util.find_spec("vggt") is None:
            raise ModuleNotFoundError(
                "VGGT package is unavailable; run 'make vggt' first"
            )
        if self.config.cache_dir is not None:
            cache_dir = (_REPO_ROOT / self.config.cache_dir).resolve()
            if not cache_dir.is_dir():
                raise FileNotFoundError(f"VGGT cache directory is missing: {cache_dir}")
        validate_torch_device(self.config.device)

    async def reconstruct_async(
        self,
        image_sources: Sequence[Path | str | bytes | Image.Image],
    ) -> VGGTReconstruction:
        """Run serialized VGGT work without blocking the asyncio event loop."""

        return await asyncio.to_thread(self.reconstruct, tuple(image_sources))

    def _reconstruct_unlocked(
        self,
        image_sources: Sequence[Path | str | bytes | Image.Image],
    ) -> VGGTReconstruction:
        """Execute one reconstruction while the instance lock is held."""

        if not image_sources:
            raise ValueError("VGGT reconstruction requires at least one image")
        image_tensor, transform_info = load_and_preprocess_reconstruction_images(
            [load_reconstruction_image(source) for source in image_sources],
            mode=self.config.preprocess_mode,
        )
        device = self._resolve_device()
        device_type = torch.device(device).type
        image_tensor = image_tensor.to(device)

        model = self._load_model()
        dtype = torch.bfloat16 if device_type == "cuda" else torch.float32
        with torch.no_grad():
            with torch.amp.autocast(
                device_type,
                dtype=dtype,
                enabled=(device_type == "cuda"),
            ):
                predictions = model(image_tensor)

        from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: PLC0415

        extrinsic, intrinsic = pose_encoding_to_extri_intri(
            predictions["pose_enc"],
            image_tensor.shape[-2:],
        )
        extrinsic_homo = torch.zeros(
            (extrinsic.shape[1], 4, 4), device=extrinsic.device
        )
        extrinsic_homo[:, :3, :4] = extrinsic.squeeze(0)
        extrinsic_homo[:, 3, 3] = 1.0

        return VGGTReconstruction(
            world_points=detach_reconstruction_output(predictions["world_points"][0]),
            world_points_conf=detach_reconstruction_output(
                predictions["world_points_conf"][0]
            ),
            extrinsic=detach_reconstruction_output(extrinsic_homo),
            intrinsic=detach_reconstruction_output(intrinsic[0]),
            image_tensor=detach_reconstruction_output(predictions["images"][0]),
            depth=detach_reconstruction_output(predictions["depth"][0]),
            depth_conf=detach_reconstruction_output(predictions["depth_conf"][0]),
            transform_info=tuple(dict(item) for item in transform_info),
        )

    def _resolve_device(self) -> str:
        """Resolve auto device."""

        if self._device is not None:
            return self._device
        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device
        return self._device

    def _load_model(self) -> object:
        """Load and cache the local VGGT model."""

        if self._model is not None:
            return self._model
        from vggt.models.vggt import VGGT  # noqa: PLC0415

        cache_dir = (
            str((_REPO_ROOT / self.config.cache_dir).resolve())
            if self.config.cache_dir is not None
            else None
        )
        load_kwargs: dict[str, object] = {"cache_dir": cache_dir}
        if self.config.model_revision is not None:
            load_kwargs["revision"] = self.config.model_revision
        model = VGGT.from_pretrained(
            self.config.model_id,
            **load_kwargs,
        ).to(self._resolve_device())
        model.eval()
        self._model = model
        return self._model

    def build_config(self) -> dict[str, object]:
        """Return effective VGGT runner configuration for build identity."""

        return {
            **self.config.to_dict(),
            "execution": {
                "mode": "async_thread_serialized",
                "max_concurrency": 1,
            },
        }
