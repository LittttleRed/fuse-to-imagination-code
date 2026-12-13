"""Image-generation adapters for Combine-BEV fusion attempts."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from data.combine_bev.contracts.guide import GeometryGuideArtifacts
from data.combine_bev.contracts.manifest import CombineBevManifest
from data.combine_bev.engine.loop import BevTrajectoryContext
from data.combine_bev.engine.qwen_postprocess import QwenBevFusionPostprocessor
from data.combine_bev.prompts.builders import build_bev_generation_prompt
from data.pipeline.record import ProcessedRecord
from data.target_view.contracts.config import TARGET_VIEW_IMAGE_SIZE
from data.utils.async_cpu import run_cpu_bound, run_io_bound
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from data.utils.json import freeze_json
from provider.seedream import (
    DEFAULT_N,
    DEFAULT_RESPONSE_FORMAT,
    DEFAULT_SIZE,
    DEFAULT_TIMEOUT_SECONDS,
    SeedreamConfig,
    invoke_seedream_async,
)


SeedreamImageSource = str | Path
SeedreamInvoker = Callable[
    [str, Sequence[SeedreamImageSource]],
    Awaitable[Image.Image],
]


@dataclass(frozen=True)
class SeedreamBevImageGenerator:
    """Generate and persist one Combine-BEV helper image with Seedream."""

    artifact_store: LocalArtifactStore
    invoke_image: SeedreamInvoker | None = None
    seedream_config: SeedreamConfig | None = None
    postprocessor: QwenBevFusionPostprocessor | None = None
    model: str | None = None
    size: str | None = None
    response_format: str | None = None
    n: int | None = None
    extra_body: Mapping[str, object] = field(default_factory=dict)
    timeout: int = DEFAULT_TIMEOUT_SECONDS
    name: str = "seedream_bev_image_generator"
    version: str = "v5"

    def __post_init__(self) -> None:
        """Freeze generation request overrides."""

        if self.invoke_image is None and self.seedream_config is None:
            raise ValueError(
                "seedream_config is required when invoke_image is not provided"
            )
        extra_body = freeze_json(
            {
                "watermark": False,
                **dict(self.extra_body),
            }
        )
        if not isinstance(extra_body, Mapping):
            raise TypeError("extra_body must be a JSON object")
        if self.n is not None and self.n <= 0:
            raise ValueError("n must be positive when provided")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        object.__setattr__(self, "extra_body", extra_body)

    def build_config(self) -> dict[str, object]:
        """Return effective image-generation configuration for build identity."""

        seedream_config = (
            self.seedream_config.to_dict() if self.seedream_config is not None else None
        )
        return {
            "custom_image_invoker": self.invoke_image is not None,
            "seedream_config": seedream_config,
            "request_overrides": {
                "model": self.model,
                "size": self._effective_size(),
                "response_format": self.response_format or DEFAULT_RESPONSE_FORMAT,
                "n": self.n if self.n is not None else DEFAULT_N,
                "extra_body": dict(self.extra_body),
                "timeout": self.timeout,
            },
            "output_image": {
                "size": list(TARGET_VIEW_IMAGE_SIZE),
                "resize_method": "lanczos",
                "original_seedream_output_persisted": False,
            },
            "artifact_store": self.artifact_store.to_dict(),
            "postprocessor": (
                self.postprocessor.build_config()
                if self.postprocessor is not None
                else None
            ),
        }

    def preflight(self) -> None:
        """Validate the optional local Qwen postprocessing runtime."""

        if self.postprocessor is not None:
            self.postprocessor.preflight()

    async def generate(
        self,
        record: ProcessedRecord,
        manifest: CombineBevManifest,
        estimated_evidence: Mapping[str, object],
        context: BevTrajectoryContext,
        selected_image_ids: tuple[str, ...],
        guide_artifacts: GeometryGuideArtifacts | None,
        attempt_index: int,
    ) -> ArtifactRef:
        """Generate a helper from annotated selections and their marked guide."""

        if guide_artifacts is None:
            raise ValueError("Seedream generation requires geometry guide artifacts")
        if len(guide_artifacts.annotated_selected_images) != len(selected_image_ids):
            raise ValueError(
                "annotated selected image count must match selected image ids"
            )

        prompt = build_bev_generation_prompt(
            manifest=manifest,
            selected_image_ids=selected_image_ids,
        )
        image_sources = _guide_image_sources(self.artifact_store, guide_artifacts)
        seedream_image = await self._invoke(prompt, tuple(image_sources))
        original_size = seedream_image.size
        image = await run_cpu_bound(
            _downsample_seedream_output,
            seedream_image,
            task_name="combine_bev.downsample_seedream_output",
        )
        artifact_id = f"fusion-{attempt_index:04d}"
        metadata = {
            "provider": self.name,
            "version": self.version,
            "attempt_index": attempt_index,
            "selected_image_ids": list(selected_image_ids),
            **guide_artifacts.to_dict(),
            "prompt": prompt,
            "seedream_output_resize": {
                "source_size": list(original_size),
                "output_size": list(TARGET_VIEW_IMAGE_SIZE),
                "resampling": "lanczos",
                "source_persisted": False,
            },
        }
        scope = self.artifact_store.scoped(record.id)
        if self.postprocessor is not None:
            return await self.postprocessor.process(
                scope,
                artifact_id=artifact_id,
                source=image,
                metadata=metadata,
            )
        return await run_io_bound(
            scope.put_pil_image,
            artifact_id,
            image,
            metadata=metadata,
            task_name="combine_bev.persist_generated_fusion",
        )

    async def _invoke(
        self,
        prompt: str,
        image_sources: Sequence[SeedreamImageSource],
    ) -> Image.Image:
        """Call the injected invoker or the shared Seedream provider."""

        if self.invoke_image is not None:
            return await self.invoke_image(prompt, image_sources)
        return await invoke_seedream_async(
            prompt,
            image_sources=image_sources,
            config=self.seedream_config,
            model=self.model,
            size=self._effective_size(),
            response_format=self.response_format,
            n=self.n,
            extra_body=self.extra_body,
            timeout=self.timeout,
        )

    def _effective_size(self) -> str:
        """Resolve the effective request size recorded and sent to Seedream."""

        if self.size is not None:
            return self.size
        if self.seedream_config is not None:
            return self.seedream_config.size
        return DEFAULT_SIZE


def _guide_image_sources(
    artifact_store: LocalArtifactStore,
    guide_artifacts: GeometryGuideArtifacts,
) -> tuple[SeedreamImageSource, ...]:
    """Resolve selections followed by annotated and clean point-cloud guides."""

    annotated_sources = tuple(
        artifact_store.path_for(artifact)
        for artifact in guide_artifacts.annotated_selected_images
    )
    return (
        *annotated_sources,
        artifact_store.path_for(guide_artifacts.geometry_guide),
        artifact_store.path_for(guide_artifacts.unannotated_geometry_guide),
    )


def _downsample_seedream_output(image: Image.Image) -> Image.Image:
    """Convert one provider result to the shared persisted image geometry."""

    if not isinstance(image, Image.Image):
        raise TypeError("Seedream output must be a PIL image")
    image_rgb = image.convert("RGB")
    if image_rgb.size == TARGET_VIEW_IMAGE_SIZE:
        return image_rgb.copy()
    return image_rgb.resize(TARGET_VIEW_IMAGE_SIZE, Image.Resampling.LANCZOS)
