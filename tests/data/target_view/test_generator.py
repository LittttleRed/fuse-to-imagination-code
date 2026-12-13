"""Tests for local WorldStereo target-view generation and provenance."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import data.target_view.engine.generator as generator_module
from data.pipeline.record import ProcessedRecord, RecordItem
from data.spatial_interleave.contracts import (
    SpatialInterleaveImage,
    SpatialInterleaveManifest,
)
from data.target_view.contracts.candidate import (
    TargetViewCandidatePrecheck,
    TargetViewResolvedCamera,
)
from data.target_view.contracts.config import (
    TARGET_VIEW_IMAGE_SIZE,
    WORLDSTEREO_IMAGE_SIZE,
    TargetViewGenerationConfig,
)
from data.target_view.contracts.planner import TargetViewCameraPose
from data.target_view.engine.candidate_preparation import PreparedTargetViewCandidate
from data.target_view.engine.generator import WorldStereoTargetViewGenerator
from data.target_view.engine.scene_evidence import FrozenTargetViewScene
from data.target_view.engine.qwen_postprocess import (
    QwenTargetViewPostprocessResult,
)
from data.utils.artifact_store import ScopedArtifactStore
from data.utils.artifact_store import LocalArtifactStore
from data.utils.artifacts import ArtifactRef
from provider.worldstereo import WorldStereoRenderResult


class _Renderer:
    """Persist deterministic WorldStereo-shaped outputs without loading a model."""

    name = "fake_worldstereo"
    version = "v1"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def build_config(self) -> dict[str, object]:
        """Return stable fake-renderer identity."""

        return {"runtime": "synthetic"}

    async def render_async(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Write one complete local result and record the request."""

        self.calls.append(
            {"scene_path": scene_path, "output_path": output_path, "seed": seed}
        )
        output_path.mkdir(parents=True, exist_ok=True)
        generated_video = output_path / "generated.mp4"
        reference_video = output_path / "references.mp4"
        reference_selection = output_path / "selection.json"
        reference_camera = output_path / "camera.json"
        runtime_manifest = output_path / "runtime.json"
        generated_video.write_bytes(b"generated-video")
        reference_video.write_bytes(b"reference-video")
        reference_selection.write_text('{"references": [0, 1]}', encoding="utf-8")
        reference_camera.write_text("[]", encoding="utf-8")
        runtime_manifest.write_text('{"peak_reserved_gib": 72.0}', encoding="utf-8")
        return WorldStereoRenderResult(
            final_frame=Image.new("RGB", WORLDSTEREO_IMAGE_SIZE, (12, 34, 56)),
            generated_video_path=generated_video,
            reference_video_path=reference_video,
            reference_selection_path=reference_selection,
            reference_camera_path=reference_camera,
            runtime_manifest_path=runtime_manifest,
            diagnostics={"peak_reserved_gib": 72.0},
        )


class _Postprocessor:
    """Persist deterministic Qwen-shaped outputs without an API call."""

    name = "fake_qwen_postprocessor"
    version = "v1"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def build_config(self) -> dict[str, object]:
        """Return stable fake postprocessor identity."""

        return {"runtime": "synthetic"}

    async def process(
        self,
        scope: ScopedArtifactStore,
        *,
        artifact_prefix: str,
        source: Image.Image,
        synthesis_mask: object,
        metadata: object,
    ) -> QwenTargetViewPostprocessResult:
        """Return a complete edited image and provenance bundle."""

        self.calls.append(
            {
                "source": source.copy(),
                "synthesis_mask": synthesis_mask,
                "metadata": metadata,
            }
        )
        final_image = scope.put_pil_image(
            f"{artifact_prefix}-final-image",
            Image.new("RGB", source.size, (90, 80, 70)),
        )
        generated_raw = scope.put_pil_image(
            f"{artifact_prefix}-qwen-generated-raw",
            source,
        )
        return QwenTargetViewPostprocessResult(
            route="qwen_completion",
            final_image=final_image,
            generated_raw=generated_raw,
            provenance={"status": "complete"},
            runtime={"attempt_count": 1},
        )


def test_generator_persists_only_durable_training_and_review_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Keep model conditions ephemeral and persist the compact durable set."""

    prepared: dict[str, object] = {}

    def fake_prepare_vggt_scene(**kwargs: object) -> dict[str, object]:
        """Write the scene files consumed by the fake local renderer."""

        prepared.update(kwargs)
        scene_path = Path(kwargs["output_scene"])
        trajectory = scene_path / "target_view" / "traj0"
        trajectory.mkdir(parents=True)
        (trajectory / "camera.json").write_text("{}", encoding="utf-8")
        (trajectory / "render.mp4").write_bytes(b"render-video")
        (trajectory / "render_mask.mp4").write_bytes(b"mask-video")
        Image.new("RGB", WORLDSTEREO_IMAGE_SIZE, (100, 110, 120)).save(
            trajectory / "render_last_frame.png"
        )
        mask = Image.new("RGB", WORLDSTEREO_IMAGE_SIZE, (255, 255, 255))
        mask.paste(
            (0, 0, 0),
            (0, 0, WORLDSTEREO_IMAGE_SIZE[0] // 2, WORLDSTEREO_IMAGE_SIZE[1]),
        )
        mask.save(trajectory / "render_mask_last_frame.png")
        return {"schema_version": "target_view/worldstereo_scene_adapter/v2"}

    monkeypatch.setattr(
        generator_module,
        "prepare_vggt_scene",
        fake_prepare_vggt_scene,
    )
    store = LocalArtifactStore(tmp_path / "artifacts", uri_prefix="sidecars")
    candidate = _candidate(store)
    renderer = _Renderer()
    postprocessor = _Postprocessor()
    generator = WorldStereoTargetViewGenerator(
        artifact_store=store,
        renderer=renderer,
        postprocessor=postprocessor,
    )

    result = asyncio.run(
        generator.generate(
            _record(),
            _manifest(),
            _scene(store),
            candidate,
            attempt_index=1,
        )
    )

    assert prepared["include_bev_helpers"] is True
    assert prepared["trajectory_frames"] == 21
    assert prepared["render_size"] == (768, 576)
    assert len(renderer.calls) == 1
    assert len(postprocessor.calls) == 1
    assert store.path_for(result.generated_image).is_file()
    assert store.path_for(result.worldstereo_video_artifact).read_bytes() == (
        b"generated-video"
    )
    assert result.qwen_generated_raw_artifact is not None
    assert store.path_for(result.qwen_generated_raw_artifact).is_file()
    assert result.generated_image == result.qwen_generated_raw_artifact
    assert Image.open(store.path_for(result.generated_image)).size == (768, 576)
    assert postprocessor.calls[0]["source"].size == TARGET_VIEW_IMAGE_SIZE
    assert np.asarray(postprocessor.calls[0]["synthesis_mask"]).shape == (576, 768)
    assert Image.open(store.path_for(result.source_observable_mask_artifact)).size == (
        768,
        576,
    )
    assert store.path_for(result.source_support_field_artifact).suffix == ".npz"
    artifact_prefix = f"{candidate.candidate_id}-generation-01"
    generation_files = {
        path.name
        for path in (tmp_path / "artifacts" / "sample").glob(f"{artifact_prefix}-*")
    }
    assert generation_files == {
        f"{artifact_prefix}-final-image.png",
        f"{artifact_prefix}-manifest.json",
        f"{artifact_prefix}-qwen-generated-raw.png",
        f"{artifact_prefix}-source-observable-mask.png",
        f"{artifact_prefix}-source-support-field.npz",
        f"{artifact_prefix}-worldstereo-video.mp4",
    }

    generation = json.loads(
        store.path_for(result.manifest_artifact).read_text(encoding="utf-8")
    )
    assert generation["input_policy"]["roles"] == [
        "reference_video",
        "camera_trajectory",
        "trajectory_render",
        "trajectory_mask",
    ]
    assert generation["input_policy"]["persistence"] == "ephemeral"
    assert generation["answer_visible_to_generator"] is False
    assert "SECRET_ANSWER" not in json.dumps(generation)
    assert generation["worldstereo"]["reference_selection"] == {"references": [0, 1]}
    assert (
        generation["artifacts"]["generated_image"]
        == generation["artifacts"]["qwen_generated_raw"]
    )
    assert result.to_dict()["schema_version"] == "target_view/generation/v10"


def test_generator_rejects_failed_precheck_before_worldstereo(
    tmp_path: Path,
) -> None:
    """Never spend local GPU work on a blank failed candidate."""

    store = LocalArtifactStore(tmp_path / "artifacts")
    renderer = _Renderer()
    generator = WorldStereoTargetViewGenerator(
        artifact_store=store,
        renderer=renderer,
        postprocessor=_Postprocessor(),
    )

    with pytest.raises(ValueError, match="failed precheck"):
        asyncio.run(
            generator.generate(
                _record(),
                _manifest(),
                _scene(store),
                _candidate(store, passed=False),
                attempt_index=1,
            )
        )

    assert renderer.calls == []


def test_generator_build_config_is_complete_and_portable(tmp_path: Path) -> None:
    """Record local model and scene preparation without absolute paths."""

    store = LocalArtifactStore(tmp_path / "private-root")
    generator = WorldStereoTargetViewGenerator(
        artifact_store=store,
        renderer=_Renderer(),
        postprocessor=_Postprocessor(),
        config=TargetViewGenerationConfig(max_attempts=3),
    )

    payload = generator.build_config()
    encoded = json.dumps(payload, sort_keys=True)

    assert payload["config"] == {
        "max_attempts": 3,
        "max_accepted_views": 2,
        "include_bev_helpers": True,
        "max_scene_points": 1_200_000,
        "point_confidence_percentile": 5.0,
        "trajectory_frames": 21,
        "render_width": 768,
        "render_height": 576,
    }
    assert payload["input_policy"] == (
        "reference_video_then_camera_trajectory_then_trajectory_render_then_mask"
    )
    assert payload["prompt"]["answer_visible"] is False
    assert len(payload["prompt"]["template_sha256"]) == 64
    assert str(tmp_path) not in encoded
    assert "fake_qwen_postprocessor" in encoded
    assert "worldmirror" not in encoded.lower()


def test_generator_rejects_low_resolution_worldstereo_frame() -> None:
    """Do not hide an outdated worker configuration through upsampling."""

    with pytest.raises(ValueError, match="configured native size"):
        generator_module._validate_worldstereo_frame(
            Image.new("RGB", (640, 480)),
            native_size=WORLDSTEREO_IMAGE_SIZE,
            output_size=TARGET_VIEW_IMAGE_SIZE,
        )


def _scene(store: LocalArtifactStore) -> FrozenTargetViewScene:
    """Return an opaque frozen scene with persisted reconstruction provenance."""

    reconstruction_manifest = store.scoped("sample").put_json(
        "target-scene-reconstruction",
        {"schema_version": "test/reconstruction/v1"},
    )
    scene = object.__new__(FrozenTargetViewScene)
    object.__setattr__(
        scene,
        "evidence",
        SimpleNamespace(reconstruction_artifact=reconstruction_manifest),
    )
    return scene


def _candidate(
    store: LocalArtifactStore,
    *,
    passed: bool = True,
) -> PreparedTargetViewCandidate:
    """Persist a minimal candidate artifact set."""

    scope = store.scoped("sample")
    image = Image.new("RGB", (20, 10), (100, 110, 120))
    artifacts: dict[str, ArtifactRef] = {
        "resolved_camera": scope.put_json("candidate-camera", _camera().to_dict()),
        "depth_guide": scope.put_pil_image(
            "candidate-depth",
            Image.new("RGB", (20, 10), (20, 20, 20)),
        ),
        "point_guide_raw": scope.put_pil_image("candidate-point-raw", image),
        "point_guide_cleaned": scope.put_pil_image(
            "candidate-point-cleaned",
            image,
        ),
        "point_guide": scope.put_pil_image("candidate-point", image),
        "lab_cleanup_mask": scope.put_pil_image(
            "candidate-lab-mask",
            Image.new("L", (20, 10), 0),
        ),
        "object_visibility": scope.put_json(
            "candidate-object-visibility",
            {"objects": []},
        ),
        "candidate_manifest": scope.put_json(
            "candidate-manifest",
            {"candidate_id": "candidate-0001"},
        ),
    }
    precheck = TargetViewCandidatePrecheck(
        candidate_id="candidate-0001",
        status="passed" if passed else "failed",
        reason="ok" if passed else "discarded_blank_pointcloud_preview",
        blank_region_ratio=0.5 if passed else 0.91,
        blank_region_threshold=0.9,
        white_threshold=250,
    )
    return PreparedTargetViewCandidate(
        camera=_camera(),
        precheck=precheck,
        object_visibility=(),
        artifacts=artifacts,
    )


def _camera() -> TargetViewResolvedCamera:
    """Return one compact resolved camera with an exact horizontal FOV."""

    focal = 20.0 / (2.0 * math.tan(math.radians(90.0) * 0.5))
    return TargetViewResolvedCamera(
        candidate_id="candidate-0001",
        reconstruction_id="reconstruction-001",
        coordinate_frame_id="frame-001",
        planner_pose=TargetViewCameraPose(
            coordinate_frame_id="frame-001",
            position=(0.0, 0.0, 0.0),
            forward=(0.0, 0.0, 1.0),
        ),
        position_world=(0.0, 0.0, 0.0),
        forward_world=(0.0, 0.0, 1.0),
        up_hint_world=(0.0, -1.0, 0.0),
        intrinsic=((focal, 0.0, 9.5), (0.0, focal, 4.5), (0.0, 0.0, 1.0)),
        image_width=20,
        image_height=10,
        fov_degrees=90.0,
    )


def _record() -> ProcessedRecord:
    """Return one generation record identity."""

    return ProcessedRecord(
        subset="default",
        split="test",
        id="sample",
        media=(),
        items=(RecordItem(type="text", role="user", text="Where is the chair?"),),
        metadata={},
    )


def _manifest() -> SpatialInterleaveManifest:
    """Return a two-view task while keeping the answer secret from generation."""

    return SpatialInterleaveManifest(
        question="Where is the chair?",
        answer="SECRET_ANSWER",
        images=(
            SpatialInterleaveImage(image_id="left", media_id="media-left"),
            SpatialInterleaveImage(image_id="right", media_id="media-right"),
        ),
    )
