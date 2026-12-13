"""Tests for the isolated WorldStereo provider contract."""

from __future__ import annotations

import asyncio
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from provider.worldstereo import (
    WorldStereoConfig,
    WorldStereoRenderResult,
    WorldStereoRenderer,
    WorldStereoRendererPool,
)


def test_worldstereo_config_is_strict_and_portable() -> None:
    """Keep runtime paths project-relative and reject unknown switches."""

    config = WorldStereoConfig.from_mapping(
        {
            "source_root": "tools/third_party/custom-worldstereo",
            "runtime_python": "tools/third_party/custom-worldstereo/.venv/bin/python",
            "checkpoint_root": "checkpoints/custom-worldstereo",
            "model_type": "worldstereo-memory",
            "attention_backend": "fa3",
            "sdpa_backend": "cudnn",
            "ssm_optimization": "none",
            "compile_transformer": True,
            "compile_text_encoder": True,
            "compile_vae": False,
            "allow_tf32": True,
            "cudnn_benchmark": True,
            "max_references": 6,
            "fps": 12,
            "seed": 7,
            "worker_cuda_visible_devices": ["0", "1"],
        }
    )

    payload = config.to_dict()
    assert payload["source_root"] == "tools/third_party/custom-worldstereo"
    assert payload["checkpoint_root"] == "checkpoints/custom-worldstereo"
    assert payload["model_type"] == "worldstereo-memory"
    assert payload["attention_backend"] == "fa3"
    assert payload["sdpa_backend"] == "cudnn"
    assert payload["ssm_optimization"] == "none"
    assert payload["compile_transformer"] is True
    assert payload["compile_text_encoder"] is True
    assert payload["compile_vae"] is False
    assert payload["allow_tf32"] is True
    assert payload["cudnn_benchmark"] is True
    assert payload["max_references"] == 6
    assert payload["fps"] == 12
    assert payload["seed"] == 7
    assert payload["worker_cuda_visible_devices"] == ["0", "1"]
    assert all(
        not Path(value).is_absolute()
        for key, value in payload.items()
        if key.endswith(("root", "python", "script"))
    )

    with pytest.raises(ValueError, match="unknown worldstereo config fields"):
        WorldStereoConfig.from_mapping({"unknown": True})
    with pytest.raises(ValueError, match="at most eight"):
        WorldStereoConfig(max_references=9)
    with pytest.raises(ValueError, match="relative to the project root"):
        WorldStereoConfig(source_root=Path("/outside/project"))
    with pytest.raises(ValueError, match="must identify exactly one visible GPU"):
        WorldStereoConfig(worker_cuda_visible_devices=("0,1",))
    with pytest.raises(ValueError, match="must be unique"):
        WorldStereoConfig(worker_cuda_visible_devices=("0", "0"))
    with pytest.raises(ValueError, match="unknown worldstereo config fields"):
        WorldStereoConfig.from_mapping({"native_batch_size": 2})
    with pytest.raises(ValueError, match="unknown worldstereo config fields"):
        WorldStereoConfig.from_mapping({"precision": "fp8_dynamic"})
    with pytest.raises(TypeError, match="compile_transformer"):
        WorldStereoConfig.from_mapping({"compile_transformer": 1})
    with pytest.raises(ValueError, match="attention_backend"):
        WorldStereoConfig(attention_backend="unknown")
    with pytest.raises(ValueError, match="sdpa_backend"):
        WorldStereoConfig(sdpa_backend="unknown")
    with pytest.raises(ValueError, match="ssm_optimization"):
        WorldStereoConfig(ssm_optimization="unknown")
    with pytest.raises(TypeError, match="compile_text_encoder"):
        WorldStereoConfig.from_mapping({"compile_text_encoder": 1})


def test_worldstereo_defaults_to_two_b1_workers() -> None:
    """Place one independent B1 worker on each H200 by default."""

    assert WorldStereoConfig().worker_cuda_visible_devices == ("0", "1")
    assert WorldStereoConfig().attention_backend == "sdpa"
    assert WorldStereoConfig().ssm_optimization == "none"
    assert WorldStereoConfig().compile_vae is False
    assert WorldStereoConfig().source_root == Path(
        "tools/third_party/WorldStereo-official"
    )


def test_worldstereo_result_copies_final_frame_and_freezes_diagnostics(
    tmp_path: Path,
) -> None:
    """Validate every worker output before exposing it to the pipeline."""

    paths = _result_paths(tmp_path)
    image = Image.new("RGB", (4, 3), (1, 2, 3))
    diagnostics = {"peak_reserved_gib": 72.0}

    result = WorldStereoRenderResult(
        final_frame=image,
        diagnostics=diagnostics,
        **paths,
    )
    image.putpixel((0, 0), (9, 9, 9))
    diagnostics["peak_reserved_gib"] = 0.0

    assert result.final_frame.getpixel((0, 0)) == (1, 2, 3)
    assert result.diagnostics["peak_reserved_gib"] == 72.0


def test_renderer_emits_worker_peak_memory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Promote isolated worker timing and CUDA peaks into provider telemetry."""

    paths = _result_paths(tmp_path)
    events: list[tuple[str, dict[str, object]]] = []
    result = WorldStereoRenderResult(
        final_frame=Image.new("RGB", (4, 3)),
        diagnostics={
            "elapsed_seconds": 12.5,
            "peak_allocated_gib": 68.0,
            "peak_reserved_gib": 72.0,
            "precision": "bf16",
            "transformer_compiled": True,
            "text_encoder_compiled": False,
            "vae_compiled": True,
            "attention_backend": "fa3",
            "ssm_optimization": "elementwise",
            "ssm_patched_blocks": 40,
            "sdpa_backend": "cudnn",
            "tf32_enabled": True,
            "cudnn_benchmark": True,
            "preparation_seconds": 1.5,
            "pipeline_seconds": 9.5,
            "output_transfer_seconds": 0.1,
            "video_encode_seconds": 0.4,
            "prompt_embedding_cache_hit": True,
            "image_embedding_cache_hit": False,
            "reference_latent_cache_hit": True,
            "text_encoder_offloaded": True,
        },
        **paths,
    )
    renderer = WorldStereoRenderer()
    monkeypatch.setattr(renderer, "_render_unobserved", lambda **_kwargs: result)
    monkeypatch.setattr(
        "provider.worldstereo.emit_provider_event",
        lambda event, **fields: events.append((event, fields)),
    )

    renderer.render(
        scene_path=tmp_path,
        output_path=tmp_path / "output",
        seed=42,
    )

    completed = events[-1]
    assert completed[0] == "provider_execution_completed"
    assert completed[1]["worker_elapsed_seconds"] == 12.5
    assert completed[1]["cuda_peak_allocated_gib"] == 68.0
    assert completed[1]["cuda_peak_reserved_gib"] == 72.0
    assert completed[1]["precision"] == "bf16"
    assert completed[1]["transformer_compiled"] is True
    assert completed[1]["text_encoder_compiled"] is False
    assert completed[1]["vae_compiled"] is True
    assert completed[1]["attention_backend"] == "fa3"
    assert completed[1]["ssm_optimization"] == "elementwise"
    assert completed[1]["ssm_patched_blocks"] == 40
    assert completed[1]["sdpa_backend"] == "cudnn"
    assert completed[1]["tf32_enabled"] is True
    assert completed[1]["cudnn_benchmark"] is True
    assert completed[1]["preparation_seconds"] == 1.5
    assert completed[1]["pipeline_seconds"] == 9.5
    assert completed[1]["output_transfer_seconds"] == 0.1
    assert completed[1]["video_encode_seconds"] == 0.4
    assert completed[1]["prompt_embedding_cache_hit"] is True
    assert completed[1]["image_embedding_cache_hit"] is False
    assert completed[1]["reference_latent_cache_hit"] is True
    assert completed[1]["text_encoder_offloaded"] is True


def test_renderer_writes_one_worker_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Send absolute scene/output paths and materialize a complete response."""

    scene = tmp_path / "scene"
    output = tmp_path / "output"
    scene.mkdir()
    final_frame = tmp_path / "final.png"
    Image.new("RGB", (4, 3), (1, 2, 3)).save(final_frame)
    paths = _result_paths(tmp_path)
    stdin = io.StringIO()
    process = SimpleNamespace(stdin=stdin)
    renderer = WorldStereoRenderer()
    renderer._control_dir = tempfile.TemporaryDirectory(  # noqa: SLF001
        prefix="test-worldstereo-"
    )
    monkeypatch.setattr(renderer, "_ensure_worker", lambda: process)
    monkeypatch.setattr(
        renderer,
        "_wait_for_response",
        lambda _process, response_path, **_kwargs: {
            "status": "complete",
            "request_id": response_path.stem.removeprefix("response-"),
            "result": {
                "final_frame": str(final_frame.resolve()),
                "generated_video": str(paths["generated_video_path"].resolve()),
                "reference_video": str(paths["reference_video_path"].resolve()),
                "reference_selection": str(paths["reference_selection_path"].resolve()),
                "reference_camera": str(paths["reference_camera_path"].resolve()),
                "runtime_manifest": str(paths["runtime_manifest_path"].resolve()),
                "diagnostics": {"peak_reserved_gib": 72.0},
            },
        },
    )

    result = renderer.render(scene_path=scene, output_path=output, seed=42)
    request = json.loads(stdin.getvalue())

    assert request["scene_path"] == str(scene.resolve())
    assert request["output_path"] == str(output.resolve())
    assert request["seed"] == 42
    assert result.final_frame.size == (4, 3)
    assert result.diagnostics["peak_reserved_gib"] == 72.0
    renderer._control_dir.cleanup()  # noqa: SLF001
    renderer._control_dir = None  # noqa: SLF001


def test_renderer_pool_runs_two_b1_workers_concurrently(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Dispatch simultaneous requests to separate persistent GPU workers."""

    renderer = WorldStereoRendererPool()
    used_devices: list[str] = []
    active = 0
    peak_active = 0

    for worker in renderer._workers:  # noqa: SLF001
        device = worker.cuda_visible_device

        async def render_one(
            *,
            scene_path: Path,
            output_path: Path,
            seed: int,
            selected_device: str = device,
        ) -> str:
            """Record worker assignment while holding both requests in flight."""

            nonlocal active, peak_active
            del scene_path, output_path, seed
            active += 1
            peak_active = max(peak_active, active)
            used_devices.append(selected_device)
            await asyncio.sleep(0.01)
            active -= 1
            return selected_device

        monkeypatch.setattr(worker, "render_async", render_one)

    async def run() -> list[object]:
        return await asyncio.gather(
            renderer.render_async(
                scene_path=tmp_path / "scene-a",
                output_path=tmp_path / "output-a",
                seed=1,
            ),
            renderer.render_async(
                scene_path=tmp_path / "scene-b",
                output_path=tmp_path / "output-b",
                seed=2,
            ),
        )

    try:
        results = asyncio.run(run())
    finally:
        renderer.close()

    assert set(results) == {"0", "1"}
    assert set(used_devices) == {"0", "1"}
    assert peak_active == 2


def test_renderer_binds_worker_to_one_visible_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map the configured physical GPU to worker-local cuda:0."""

    captured: dict[str, object] = {}

    class Process:
        """Minimal live subprocess returned by the fake launcher."""

        def poll(self) -> None:
            return None

    def popen(command: list[str], **kwargs: object) -> Process:
        captured["command"] = command
        captured.update(kwargs)
        return Process()

    renderer = WorldStereoRenderer(
        WorldStereoConfig(
            attention_backend="fa3",
            sdpa_backend="cudnn",
            ssm_optimization="elementwise",
            compile_transformer=True,
            compile_text_encoder=True,
            compile_vae=False,
            allow_tf32=True,
            cudnn_benchmark=True,
            worker_cuda_visible_devices=("1",),
        )
    )
    monkeypatch.setattr(renderer, "_validate_runtime", lambda: None)
    monkeypatch.setattr(
        renderer,
        "_wait_for_response",
        lambda *args, **kwargs: {"status": "ready"},
    )
    monkeypatch.setattr("provider.worldstereo.subprocess.Popen", popen)

    renderer._ensure_worker()  # noqa: SLF001

    environment = captured["env"]
    assert isinstance(environment, dict)
    assert environment["CUDA_VISIBLE_DEVICES"] == "1"
    command = captured["command"]
    assert isinstance(command, list)
    assert "--native-batch-size" not in command
    assert command[command.index("--physical-device-label") + 1] == "1"
    assert "--precision" not in command
    assert command[command.index("--attention-backend") + 1] == "fa3"
    assert command[command.index("--sdpa-backend") + 1] == "cudnn"
    assert command[command.index("--ssm-optimization") + 1] == "elementwise"
    assert "--compile-transformer" in command
    assert "--compile-text-encoder" in command
    assert "--no-compile-vae" in command
    assert "--allow-tf32" in command
    assert "--cudnn-benchmark" in command
    renderer._process = None  # noqa: SLF001
    renderer.close()


def _result_paths(root: Path) -> dict[str, Path]:
    """Write a complete synthetic worker result set."""

    paths = {
        "generated_video_path": root / "generated.mp4",
        "reference_video_path": root / "reference.mp4",
        "reference_selection_path": root / "selection.json",
        "reference_camera_path": root / "camera.json",
        "runtime_manifest_path": root / "runtime.json",
    }
    for path in paths.values():
        path.write_bytes(b"payload")
    return paths
