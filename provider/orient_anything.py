"""Local Orient Anything provider for isolated object crops."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import math
import os
import random
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator, TypeAlias

from PIL import Image
import torch

from data.utils.provider_telemetry import emit_provider_event
from provider.execution import (
    DeviceExecutionGate,
    cuda_process_memory_telemetry,
    validate_torch_device,
)
from provider.model_versions import (
    DINOV2_LARGE_REVISION,
    ORIENT_ANYTHING_MODEL_REVISION,
)


_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SOURCE_ROOT = Path("tools/third_party/Orient-Anything")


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
class OrientAnythingConfig:
    """Runtime and model configuration for Orient Anything inference."""

    source_root: Path = _DEFAULT_SOURCE_ROOT
    model_repo_id: str = "Viglong/Orient-Anything"
    model_filename: str = "ronormsigma1/dino_weight.pt"
    model_revision: str | None = ORIENT_ANYTHING_MODEL_REVISION
    backbone_model_id: str = "facebook/dinov2-large"
    backbone_revision: str | None = DINOV2_LARGE_REVISION
    cache_dir: Path | None = None
    device: str = "cuda:1"
    tta_crop_count: int = 3
    tta_min_scale: float = 0.80
    tta_max_scale: float = 0.95
    tta_seed: int = 0

    def __post_init__(self) -> None:
        """Validate model identity, portable paths, and deterministic TTA."""

        for value, name in (
            (self.model_repo_id, "model_repo_id"),
            (self.model_filename, "model_filename"),
            (self.backbone_model_id, "backbone_model_id"),
            (self.device, "device"),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        for value, name in (
            (self.model_revision, "model_revision"),
            (self.backbone_revision, "backbone_revision"),
        ):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must be non-empty when provided")
        if type(self.tta_crop_count) is not int or self.tta_crop_count <= 0:
            raise ValueError("tta_crop_count must be a positive integer")
        if type(self.tta_seed) is not int:
            raise TypeError("tta_seed must be an integer")
        min_scale = _finite_float(self.tta_min_scale, "tta_min_scale")
        max_scale = _finite_float(self.tta_max_scale, "tta_max_scale")
        if not 0.0 < min_scale <= max_scale <= 1.0:
            raise ValueError("TTA scales must satisfy 0 < min <= max <= 1")
        source_root = _project_relative_path(
            Path(self.source_root),
            field_name="source_root",
        )
        cache_dir = (
            _project_relative_path(Path(self.cache_dir), field_name="cache_dir")
            if self.cache_dir is not None
            else None
        )
        object.__setattr__(self, "source_root", source_root)
        object.__setattr__(self, "cache_dir", cache_dir)
        object.__setattr__(self, "tta_min_scale", min_scale)
        object.__setattr__(self, "tta_max_scale", max_scale)

    def resolved_source_root(self) -> Path:
        """Return the absolute third-party source directory."""

        return (_REPO_ROOT / self.source_root).resolve()

    def resolved_cache_dir(self) -> Path | None:
        """Return the optional absolute Hugging Face cache directory."""

        return (
            (_REPO_ROOT / self.cache_dir).resolve()
            if self.cache_dir is not None
            else None
        )

    def to_dict(self) -> dict[str, object]:
        """Return complete portable model and deterministic TTA identity."""

        return {
            "source_root": self.source_root.as_posix(),
            "model_repo_id": self.model_repo_id,
            "model_filename": self.model_filename,
            "model_revision": self.model_revision,
            "backbone_model_id": self.backbone_model_id,
            "backbone_revision": self.backbone_revision,
            "cache_dir": self.cache_dir.as_posix() if self.cache_dir else None,
            "device": self.device,
            "tta": {
                "crop_count_per_input": self.tta_crop_count,
                "min_scale": self.tta_min_scale,
                "max_scale": self.tta_max_scale,
                "seed": self.tta_seed,
                "inputs": ["object_crop", "sam2_isolated_object_crop"],
            },
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> OrientAnythingConfig:
        """Parse a strict portable Orient Anything runtime configuration."""

        allowed_fields = {
            "source_root",
            "model_repo_id",
            "model_filename",
            "model_revision",
            "backbone_model_id",
            "backbone_revision",
            "cache_dir",
            "device",
            "tta_crop_count",
            "tta_min_scale",
            "tta_max_scale",
            "tta_seed",
        }
        unknown = sorted(set(payload) - allowed_fields)
        if unknown:
            raise ValueError(f"unknown orient_anything config fields: {unknown}")
        defaults = cls()
        source_root = _mapping_string(
            payload,
            "source_root",
            defaults.source_root.as_posix(),
        )
        cache_dir_value = payload.get(
            "cache_dir",
            defaults.cache_dir.as_posix() if defaults.cache_dir else None,
        )
        if cache_dir_value is not None and (
            not isinstance(cache_dir_value, str) or not cache_dir_value
        ):
            raise TypeError(
                "orient_anything.cache_dir must be null or a non-empty string"
            )
        return cls(
            source_root=Path(source_root),
            model_repo_id=_mapping_string(
                payload,
                "model_repo_id",
                defaults.model_repo_id,
            ),
            model_filename=_mapping_string(
                payload,
                "model_filename",
                defaults.model_filename,
            ),
            model_revision=_mapping_optional_string(
                payload,
                "model_revision",
                defaults.model_revision,
            ),
            backbone_model_id=_mapping_string(
                payload,
                "backbone_model_id",
                defaults.backbone_model_id,
            ),
            backbone_revision=_mapping_optional_string(
                payload,
                "backbone_revision",
                defaults.backbone_revision,
            ),
            cache_dir=(Path(cache_dir_value) if cache_dir_value is not None else None),
            device=_mapping_string(payload, "device", defaults.device),
            tta_crop_count=_mapping_int(
                payload,
                "tta_crop_count",
                defaults.tta_crop_count,
            ),
            tta_min_scale=_mapping_float(
                payload,
                "tta_min_scale",
                defaults.tta_min_scale,
            ),
            tta_max_scale=_mapping_float(
                payload,
                "tta_max_scale",
                defaults.tta_max_scale,
            ),
            tta_seed=_mapping_int(payload, "tta_seed", defaults.tta_seed),
        )


@dataclass(frozen=True)
class OrientAnythingPrediction:
    """One camera-relative object-orientation estimate."""

    azimuth_degrees: float
    polar_degrees: float
    rotation_degrees: float
    confidence: float

    def __post_init__(self) -> None:
        """Validate finite angles and a bounded confidence."""

        for field_name in (
            "azimuth_degrees",
            "polar_degrees",
            "rotation_degrees",
        ):
            object.__setattr__(
                self,
                field_name,
                _finite_float(getattr(self, field_name), field_name),
            )
        confidence = _finite_float(self.confidence, "confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", confidence)

    def to_dict(self) -> dict[str, float]:
        """Return portable camera-relative angle evidence."""

        return {
            "azimuth_degrees": self.azimuth_degrees,
            "polar_degrees": self.polar_degrees,
            "rotation_degrees": self.rotation_degrees,
            "confidence": self.confidence,
        }


OrientAnythingPredictor: TypeAlias = Callable[
    [Image.Image, Image.Image],
    Sequence[float] | OrientAnythingPrediction,
]


class OrientAnythingEstimator:
    """Estimate object orientation with one serialized local model instance."""

    name = "orient_anything_estimator"
    version = "v1"

    def __init__(
        self,
        config: OrientAnythingConfig | None = None,
        *,
        predictor: OrientAnythingPredictor | None = None,
        execution_gate: DeviceExecutionGate | None = None,
    ) -> None:
        """Store configuration and an optional lightweight test predictor."""

        self.config = config or OrientAnythingConfig()
        self._predictor = predictor
        self._execution_gate = execution_gate
        self._inference_lock = threading.Lock()

    def build_config(self) -> dict[str, object]:
        """Return effective provider identity without credentials or host paths."""

        return {
            "config": self.config.to_dict(),
            "custom_predictor": self._predictor is not None,
            "architecture": "DINOv2-large plus 902-way orientation head",
            "execution": {
                "mode": "async_thread_serialized",
                "max_concurrency": 1,
            },
        }

    def preflight(self) -> None:
        """Validate source, cached head checkpoint, packages, and device."""

        if self._predictor is not None:
            return
        source_root = self.config.resolved_source_root()
        missing = [
            source_root / name
            for name in ("vision_tower.py", "paths.py")
            if not (source_root / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Orient Anything source is incomplete; missing: "
                + ", ".join(str(path) for path in missing)
            )
        for package in ("huggingface_hub", "transformers"):
            if importlib.util.find_spec(package) is None:
                raise ModuleNotFoundError(f"{package} is required by Orient Anything")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        hf_hub_download(
            repo_id=self.config.model_repo_id,
            filename=self.config.model_filename,
            repo_type="model",
            revision=self.config.model_revision,
            cache_dir=_optional_path_text(self.config.resolved_cache_dir()),
            local_files_only=True,
        )
        validate_torch_device(self.config.device)

    def download_checkpoint(self) -> Path:
        """Download or resolve the configured orientation checkpoint."""

        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=self.config.model_repo_id,
            filename=self.config.model_filename,
            repo_type="model",
            revision=self.config.model_revision,
            cache_dir=_optional_path_text(self.config.resolved_cache_dir()),
        )
        return Path(path)

    def estimate(
        self,
        object_crop: Image.Image,
        isolated_object_crop: Image.Image,
    ) -> OrientAnythingPrediction:
        """Estimate angles from an object crop and its SAM2-isolated version."""

        crop = _validated_rgb_image(object_crop, "object_crop")
        isolated = _validated_rgb_image(
            isolated_object_crop,
            "isolated_object_crop",
        )
        logical_call_id = uuid.uuid4().hex
        started = time.monotonic()
        emit_provider_event(
            "provider_execution_started",
            provider="orient-anything",
            operation="estimate",
            logical_call_id=logical_call_id,
            image_count=2,
            device=self.config.device,
            pid=os.getpid(),
        )
        try:
            with self._inference_lock:
                if self._execution_gate is not None:
                    with self._execution_gate.hold():
                        prediction = self._estimate_locked(crop, isolated)
                else:
                    prediction = self._estimate_locked(crop, isolated)
            result = _prediction(prediction)
        except Exception as error:
            emit_provider_event(
                "provider_execution_failed",
                provider="orient-anything",
                operation="estimate",
                logical_call_id=logical_call_id,
                image_count=2,
                device=self.config.device,
                pid=os.getpid(),
                duration_seconds=round(time.monotonic() - started, 6),
                error_type=type(error).__name__,
                **cuda_process_memory_telemetry(self.config.device),
            )
            raise
        emit_provider_event(
            "provider_execution_completed",
            provider="orient-anything",
            operation="estimate",
            logical_call_id=logical_call_id,
            image_count=2,
            device=self.config.device,
            pid=os.getpid(),
            duration_seconds=round(time.monotonic() - started, 6),
            **cuda_process_memory_telemetry(self.config.device),
        )
        return result

    def _estimate_locked(
        self,
        crop: Image.Image,
        isolated: Image.Image,
    ) -> Sequence[float] | OrientAnythingPrediction:
        """Load once and infer while the instance and device gates are held."""

        predictor = self._predictor or self._load_predictor()
        return predictor(crop, isolated)

    async def estimate_async(
        self,
        object_crop: Image.Image,
        isolated_object_crop: Image.Image,
    ) -> OrientAnythingPrediction:
        """Run serialized orientation inference without blocking the event loop."""

        return await asyncio.to_thread(
            self.estimate,
            object_crop,
            isolated_object_crop,
        )

    def _load_predictor(self) -> OrientAnythingPredictor:
        """Load the third-party architecture, checkpoint, and image processor."""

        source_root = self.config.resolved_source_root()
        required_files = ("vision_tower.py", "paths.py")
        missing = [
            name for name in required_files if not (source_root / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Orient Anything source is incomplete under "
                f"{source_root}; missing {missing!r}. Run "
                "'make orientanything' first."
            )

        from transformers import AutoImageProcessor, Dinov2Config

        with _isolated_orient_import(source_root) as vision_tower:
            base_class = vision_tower.DINOv2_MLP
            flip_dinov2 = vision_tower.FLIP_DINOv2
            config = self.config
            cache_dir = _optional_path_text(config.resolved_cache_dir())

            class DINOv2MLPAdapter(base_class):
                """Construct the released head without an implicit backbone download."""

                def __init__(self, **kwargs: object) -> None:
                    """Replace the third-party hard-coded backbone construction."""

                    kwargs.pop("dino_mode", None)
                    super().__init__(dino_mode=None, **kwargs)
                    backbone_config = Dinov2Config.from_pretrained(
                        config.backbone_model_id,
                        revision=config.backbone_revision,
                        cache_dir=cache_dir,
                    )
                    self.dinov2 = flip_dinov2(backbone_config)

            model = DINOv2MLPAdapter(
                dino_mode="large",
                in_dim=1024,
                out_dim=360 + 180 + 360 + 2,
                evaluate=True,
                mask_dino=False,
                frozen_back=False,
            ).eval()

        checkpoint = self.download_checkpoint()
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(self.config.device)
        preprocessor = AutoImageProcessor.from_pretrained(
            self.config.backbone_model_id,
            revision=self.config.backbone_revision,
            cache_dir=_optional_path_text(self.config.resolved_cache_dir()),
        )

        def predict(
            object_crop: Image.Image,
            isolated_object_crop: Image.Image,
        ) -> OrientAnythingPrediction:
            """Run deterministic test-time crop augmentation and aggregation."""

            return _infer_orientation(
                model=model,
                preprocessor=preprocessor,
                object_crop=object_crop,
                isolated_object_crop=isolated_object_crop,
                config=self.config,
            )

        self._predictor = predict
        return predict


@contextmanager
def _isolated_orient_import(source_root: Path) -> Iterator[ModuleType]:
    """Import the non-package third-party module without leaking generic names."""

    module_names = ("paths", "vision_tower")
    previous_modules = {name: sys.modules.get(name) for name in module_names}
    for name in module_names:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(source_root))
    try:
        yield importlib.import_module("vision_tower")
    finally:
        if sys.path and sys.path[0] == str(source_root):
            sys.path.pop(0)
        for name in module_names:
            sys.modules.pop(name, None)
            previous = previous_modules[name]
            if previous is not None:
                sys.modules[name] = previous


def _infer_orientation(
    *,
    model: Any,
    preprocessor: Any,
    object_crop: Image.Image,
    isolated_object_crop: Image.Image,
    config: OrientAnythingConfig,
) -> OrientAnythingPrediction:
    """Apply the released six-crop estimator with deterministic crop sampling."""

    rng = random.Random(config.tta_seed)
    images = [
        *_random_crops(object_crop, config=config, rng=rng),
        *_random_crops(isolated_object_crop, config=config, rng=rng),
    ]
    model_inputs = preprocessor(images=images, return_tensors="pt")
    pixel_values = model_inputs["pixel_values"].to(config.device)
    with torch.inference_mode():
        logits = model({"pixel_values": pixel_values})
    azimuth = torch.argmax(logits[:, :360], dim=-1).to(torch.float32)
    polar = torch.argmax(logits[:, 360:540], dim=-1).to(torch.float32)
    rotation = torch.argmax(logits[:, 540:900], dim=-1).to(torch.float32)
    confidence = torch.mean(torch.softmax(logits[:, -2:], dim=-1), dim=0)[0]
    return OrientAnythingPrediction(
        azimuth_degrees=float(_circular_robust_mean(azimuth).item()),
        polar_degrees=float(_robust_mean(polar).item() - 90.0),
        rotation_degrees=float(_robust_mean(rotation).item() - 180.0),
        confidence=float(confidence.item()),
    )


def _random_crops(
    image: Image.Image,
    *,
    config: OrientAnythingConfig,
    rng: random.Random,
) -> tuple[Image.Image, ...]:
    """Generate deterministic crops matching the released TTA scale range."""

    width, height = image.size
    crops: list[Image.Image] = []
    for _ in range(config.tta_crop_count):
        crop_width = rng.randint(
            max(1, int(width * config.tta_min_scale)),
            max(1, int(width * config.tta_max_scale)),
        )
        crop_height = rng.randint(
            max(1, int(height * config.tta_min_scale)),
            max(1, int(height * config.tta_max_scale)),
        )
        left = rng.randint(0, width - crop_width)
        top = rng.randint(0, height - crop_height)
        crops.append(image.crop((left, top, left + crop_width, top + crop_height)))
    return tuple(crops)


def _robust_mean(values: torch.Tensor, *, threshold: float = 1.5) -> torch.Tensor:
    """Return the released IQR-filtered arithmetic mean."""

    lower_quartile = torch.quantile(values, 0.25)
    upper_quartile = torch.quantile(values, 0.75)
    spread = upper_quartile - lower_quartile
    retained = values[
        (values >= lower_quartile - threshold * spread)
        & (values <= upper_quartile + threshold * spread)
    ]
    return values.mean() if retained.numel() == 0 else retained.mean()


def _circular_robust_mean(
    values: torch.Tensor,
    *,
    threshold: float = 1.5,
) -> torch.Tensor:
    """Return the released IQR-filtered circular mean in [0, 360)."""

    radians = torch.deg2rad(values)
    mean_x = torch.mean(torch.cos(radians))
    mean_y = torch.mean(torch.sin(radians))
    distance = torch.sqrt(
        (torch.cos(radians) - mean_x) ** 2 + (torch.sin(radians) - mean_y) ** 2
    )
    lower_quartile = torch.quantile(distance, 0.25)
    upper_quartile = torch.quantile(distance, 0.75)
    spread = upper_quartile - lower_quartile
    retained = values[
        (distance >= lower_quartile - threshold * spread)
        & (distance <= upper_quartile + threshold * spread)
    ]
    final = values if retained.numel() == 0 else retained
    final_radians = torch.deg2rad(final)
    angle = torch.rad2deg(
        torch.atan2(
            torch.mean(torch.sin(final_radians)),
            torch.mean(torch.cos(final_radians)),
        )
    )
    return torch.remainder(angle + 360.0, 360.0)


def _prediction(
    value: Sequence[float] | OrientAnythingPrediction,
) -> OrientAnythingPrediction:
    """Normalize an injected or production predictor result."""

    if isinstance(value, OrientAnythingPrediction):
        return value
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise TypeError("Orient Anything predictor must return four numeric values")
    if len(value) != 4:
        raise ValueError("Orient Anything predictor must return four values")
    return OrientAnythingPrediction(
        azimuth_degrees=value[0],
        polar_degrees=value[1],
        rotation_degrees=value[2],
        confidence=value[3],
    )


def _validated_rgb_image(image: object, name: str) -> Image.Image:
    """Return one non-empty RGB image copy."""

    if not isinstance(image, Image.Image):
        raise TypeError(f"{name} must be a PIL image")
    if image.width <= 0 or image.height <= 0:
        raise ValueError(f"{name} must not be empty")
    return image.convert("RGB")


def _finite_float(value: object, name: str) -> float:
    """Return one finite non-boolean number."""

    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _optional_path_text(path: Path | None) -> str | None:
    """Return an optional filesystem path for third-party loaders."""

    return str(path) if path is not None else None


def _mapping_string(
    payload: Mapping[str, object],
    key: str,
    default: str,
) -> str:
    """Read one required non-empty string from a provider config mapping."""

    value = payload.get(key, default)
    if not isinstance(value, str) or not value:
        raise TypeError(f"orient_anything.{key} must be a non-empty string")
    return value


def _mapping_optional_string(
    payload: Mapping[str, object],
    key: str,
    default: str | None,
) -> str | None:
    """Read one optional non-empty string from a provider config mapping."""

    value = payload.get(key, default)
    if value is not None and (not isinstance(value, str) or not value):
        raise TypeError(f"orient_anything.{key} must be null or a non-empty string")
    return value


def _mapping_int(
    payload: Mapping[str, object],
    key: str,
    default: int,
) -> int:
    """Read one strict integer from a provider config mapping."""

    value = payload.get(key, default)
    if type(value) is not int:
        raise TypeError(f"orient_anything.{key} must be an integer")
    return value


def _mapping_float(
    payload: Mapping[str, object],
    key: str,
    default: float,
) -> float:
    """Read one finite number from a provider config mapping."""

    return _finite_float(payload.get(key, default), f"orient_anything.{key}")
