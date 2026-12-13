"""Persistent local WorldStereo 2.0 worker used by target-view generation."""

from __future__ import annotations

import atexit
import asyncio
import json
import os
import queue
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from PIL import Image

from data.utils.json import freeze_json
from data.utils.provider_telemetry import emit_provider_event
from provider.execution import DeviceExecutionGate, validate_torch_device


_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SOURCE_ROOT = Path("tools/third_party/WorldStereo-official")
_DEFAULT_RUNTIME_PYTHON = _DEFAULT_SOURCE_ROOT / ".venv/bin/python"
_DEFAULT_CHECKPOINT_ROOT = Path("checkpoints/WorldStereo")
_DEFAULT_WORKER_SCRIPT = Path("scripts/worldstereo_worker.py")
_SUPPORTED_MODEL_TYPES = {"worldstereo-memory", "worldstereo-memory-dmd"}
_SUPPORTED_ATTENTION_BACKENDS = {"auto", "fa2", "fa3", "sdpa"}
_SUPPORTED_SDPA_BACKENDS = {"auto", "cudnn", "efficient", "flash", "math"}
_SUPPORTED_SSM_OPTIMIZATIONS = {"none", "elementwise"}
_DEFAULT_HF_HOME = Path.home() / ".cache/huggingface"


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
class WorldStereoConfig:
    """Portable runtime configuration for the isolated WorldStereo worker pool."""

    source_root: Path = _DEFAULT_SOURCE_ROOT
    runtime_python: Path = _DEFAULT_RUNTIME_PYTHON
    checkpoint_root: Path = _DEFAULT_CHECKPOINT_ROOT
    worker_script: Path = _DEFAULT_WORKER_SCRIPT
    model_type: str = "worldstereo-memory-dmd"
    attention_backend: str = "sdpa"
    sdpa_backend: str = "auto"
    ssm_optimization: str = "none"
    compile_transformer: bool = False
    compile_text_encoder: bool = False
    compile_vae: bool = False
    allow_tf32: bool = False
    cudnn_benchmark: bool = False
    local_files_only: bool = True
    max_references: int = 8
    fps: int = 16
    seed: int = 1024
    startup_timeout_seconds: float = 900.0
    request_timeout_seconds: float = 900.0
    poll_interval_seconds: float = 0.25
    worker_cuda_visible_devices: tuple[str, ...] = ("0", "1")

    def __post_init__(self) -> None:
        """Validate model identity, portable paths, and worker limits."""

        for value, field_name in (
            (self.source_root, "source_root"),
            (self.runtime_python, "runtime_python"),
            (self.checkpoint_root, "checkpoint_root"),
            (self.worker_script, "worker_script"),
        ):
            object.__setattr__(
                self,
                field_name,
                _project_relative_path(Path(value), field_name=field_name),
            )
        if self.model_type not in _SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"model_type must be one of {sorted(_SUPPORTED_MODEL_TYPES)}"
            )
        if self.attention_backend not in _SUPPORTED_ATTENTION_BACKENDS:
            raise ValueError(
                "attention_backend must be one of "
                f"{sorted(_SUPPORTED_ATTENTION_BACKENDS)}"
            )
        if self.sdpa_backend not in _SUPPORTED_SDPA_BACKENDS:
            raise ValueError(
                f"sdpa_backend must be one of {sorted(_SUPPORTED_SDPA_BACKENDS)}"
            )
        if self.ssm_optimization not in _SUPPORTED_SSM_OPTIMIZATIONS:
            raise ValueError(
                "ssm_optimization must be one of "
                f"{sorted(_SUPPORTED_SSM_OPTIMIZATIONS)}"
            )
        for value, field_name in (
            (self.compile_transformer, "compile_transformer"),
            (self.compile_text_encoder, "compile_text_encoder"),
            (self.compile_vae, "compile_vae"),
            (self.allow_tf32, "allow_tf32"),
            (self.cudnn_benchmark, "cudnn_benchmark"),
        ):
            if type(value) is not bool:
                raise TypeError(f"{field_name} must be a boolean")
        if type(self.local_files_only) is not bool:
            raise TypeError("local_files_only must be a boolean")
        for value, field_name in (
            (self.max_references, "max_references"),
            (self.fps, "fps"),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        if self.max_references > 8:
            raise ValueError("WorldStereo supports at most eight references")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        devices = self.worker_cuda_visible_devices
        if not isinstance(devices, tuple) or not devices:
            raise TypeError("worker_cuda_visible_devices must be a non-empty tuple")
        normalized_devices: list[str] = []
        for device in devices:
            if not isinstance(device, str):
                raise TypeError("worker_cuda_visible_devices must contain only strings")
            normalized = device.strip()
            if not normalized or "," in normalized:
                raise ValueError(
                    "each WorldStereo worker must identify exactly one visible GPU"
                )
            normalized_devices.append(normalized)
        if len(set(normalized_devices)) != len(normalized_devices):
            raise ValueError("WorldStereo worker GPU selectors must be unique")
        object.__setattr__(
            self,
            "worker_cuda_visible_devices",
            tuple(normalized_devices),
        )
        for value, field_name in (
            (self.startup_timeout_seconds, "startup_timeout_seconds"),
            (self.request_timeout_seconds, "request_timeout_seconds"),
            (self.poll_interval_seconds, "poll_interval_seconds"),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{field_name} must be a number")
            if float(value) <= 0.0:
                raise ValueError(f"{field_name} must be positive")
            object.__setattr__(self, field_name, float(value))

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> WorldStereoConfig:
        """Parse a strict WorldStereo configuration object."""

        allowed_fields = {
            "source_root",
            "runtime_python",
            "checkpoint_root",
            "worker_script",
            "model_type",
            "attention_backend",
            "sdpa_backend",
            "ssm_optimization",
            "compile_transformer",
            "compile_text_encoder",
            "compile_vae",
            "allow_tf32",
            "cudnn_benchmark",
            "local_files_only",
            "max_references",
            "fps",
            "seed",
            "startup_timeout_seconds",
            "request_timeout_seconds",
            "poll_interval_seconds",
            "worker_cuda_visible_devices",
        }
        unknown = sorted(set(payload) - allowed_fields)
        if unknown:
            raise ValueError(f"unknown worldstereo config fields: {unknown}")
        defaults = cls()
        path_fields = {
            "source_root": defaults.source_root,
            "runtime_python": defaults.runtime_python,
            "checkpoint_root": defaults.checkpoint_root,
            "worker_script": defaults.worker_script,
        }
        parsed_paths: dict[str, Path] = {}
        for field_name, default in path_fields.items():
            value = payload.get(field_name, default.as_posix())
            if not isinstance(value, str) or not value:
                raise TypeError(
                    f"worldstereo.{field_name} must be a non-empty path string"
                )
            parsed_paths[field_name] = Path(value)
        model_type = payload.get("model_type", defaults.model_type)
        if not isinstance(model_type, str) or not model_type:
            raise TypeError("worldstereo.model_type must be a non-empty string")
        attention_backend = payload.get(
            "attention_backend",
            defaults.attention_backend,
        )
        if not isinstance(attention_backend, str) or not attention_backend:
            raise TypeError("worldstereo.attention_backend must be a non-empty string")
        sdpa_backend = payload.get("sdpa_backend", defaults.sdpa_backend)
        if not isinstance(sdpa_backend, str) or not sdpa_backend:
            raise TypeError("worldstereo.sdpa_backend must be a non-empty string")
        ssm_optimization = payload.get(
            "ssm_optimization",
            defaults.ssm_optimization,
        )
        if not isinstance(ssm_optimization, str) or not ssm_optimization:
            raise TypeError("worldstereo.ssm_optimization must be a non-empty string")
        local_files_only = payload.get(
            "local_files_only",
            defaults.local_files_only,
        )
        if type(local_files_only) is not bool:
            raise TypeError("worldstereo.local_files_only must be a boolean")
        raw_devices = payload.get(
            "worker_cuda_visible_devices",
            defaults.worker_cuda_visible_devices,
        )
        if isinstance(raw_devices, str):
            worker_cuda_visible_devices = (raw_devices,)
        elif isinstance(raw_devices, list | tuple):
            worker_cuda_visible_devices = tuple(raw_devices)
        else:
            raise TypeError(
                "worldstereo.worker_cuda_visible_devices must be a string or list"
            )
        return cls(
            **parsed_paths,
            model_type=model_type,
            attention_backend=attention_backend,
            sdpa_backend=sdpa_backend,
            ssm_optimization=ssm_optimization,
            compile_transformer=_mapping_bool(
                payload,
                "compile_transformer",
                defaults.compile_transformer,
            ),
            compile_text_encoder=_mapping_bool(
                payload,
                "compile_text_encoder",
                defaults.compile_text_encoder,
            ),
            compile_vae=_mapping_bool(
                payload,
                "compile_vae",
                defaults.compile_vae,
            ),
            allow_tf32=_mapping_bool(
                payload,
                "allow_tf32",
                defaults.allow_tf32,
            ),
            cudnn_benchmark=_mapping_bool(
                payload,
                "cudnn_benchmark",
                defaults.cudnn_benchmark,
            ),
            local_files_only=local_files_only,
            max_references=_mapping_int(
                payload,
                "max_references",
                defaults.max_references,
            ),
            fps=_mapping_int(payload, "fps", defaults.fps),
            seed=_mapping_int(payload, "seed", defaults.seed),
            startup_timeout_seconds=_mapping_number(
                payload,
                "startup_timeout_seconds",
                defaults.startup_timeout_seconds,
            ),
            request_timeout_seconds=_mapping_number(
                payload,
                "request_timeout_seconds",
                defaults.request_timeout_seconds,
            ),
            poll_interval_seconds=_mapping_number(
                payload,
                "poll_interval_seconds",
                defaults.poll_interval_seconds,
            ),
            worker_cuda_visible_devices=worker_cuda_visible_devices,
        )

    def resolved_source_root(self) -> Path:
        """Return the absolute WorldStereo checkout path."""

        return (_REPO_ROOT / self.source_root).resolve()

    def resolved_runtime_python(self) -> Path:
        """Return the absolute venv entrypoint without resolving its symlink."""

        return (_REPO_ROOT / self.runtime_python).absolute()

    def resolved_checkpoint_root(self) -> Path:
        """Return the absolute local checkpoint repository path."""

        return (_REPO_ROOT / self.checkpoint_root).resolve()

    def resolved_worker_script(self) -> Path:
        """Return the absolute worker entrypoint path."""

        return (_REPO_ROOT / self.worker_script).resolve()

    def to_dict(self) -> dict[str, object]:
        """Return credential-free, project-relative runtime metadata."""

        return {
            "source_root": self.source_root.as_posix(),
            "runtime_python": self.runtime_python.as_posix(),
            "checkpoint_root": self.checkpoint_root.as_posix(),
            "worker_script": self.worker_script.as_posix(),
            "model_type": self.model_type,
            "attention_backend": self.attention_backend,
            "sdpa_backend": self.sdpa_backend,
            "ssm_optimization": self.ssm_optimization,
            "compile_transformer": self.compile_transformer,
            "compile_text_encoder": self.compile_text_encoder,
            "compile_vae": self.compile_vae,
            "allow_tf32": self.allow_tf32,
            "cudnn_benchmark": self.cudnn_benchmark,
            "local_files_only": self.local_files_only,
            "max_references": self.max_references,
            "fps": self.fps,
            "seed": self.seed,
            "startup_timeout_seconds": self.startup_timeout_seconds,
            "request_timeout_seconds": self.request_timeout_seconds,
            "poll_interval_seconds": self.poll_interval_seconds,
            "worker_cuda_visible_devices": list(self.worker_cuda_visible_devices),
        }


@dataclass(frozen=True)
class WorldStereoRenderResult:
    """Paths and diagnostics emitted for one generated target-view video."""

    final_frame: Image.Image
    generated_video_path: Path
    reference_video_path: Path
    reference_selection_path: Path
    reference_camera_path: Path
    runtime_manifest_path: Path
    diagnostics: Mapping[str, object]

    def __post_init__(self) -> None:
        """Validate complete worker output before it reaches artifact storage."""

        if not isinstance(self.final_frame, Image.Image):
            raise TypeError("final_frame must be a PIL image")
        for value, field_name in (
            (self.generated_video_path, "generated_video_path"),
            (self.reference_video_path, "reference_video_path"),
            (self.reference_selection_path, "reference_selection_path"),
            (self.reference_camera_path, "reference_camera_path"),
            (self.runtime_manifest_path, "runtime_manifest_path"),
        ):
            path = Path(value)
            if not path.is_file():
                raise FileNotFoundError(f"WorldStereo output is missing: {path}")
            object.__setattr__(self, field_name, path)
        diagnostics = freeze_json(self.diagnostics)
        if not isinstance(diagnostics, Mapping):
            raise TypeError("diagnostics must be a JSON object")
        object.__setattr__(self, "final_frame", self.final_frame.convert("RGB").copy())
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(diagnostics)))


class WorldStereoRenderer:
    """Manage one persistent B1 WorldStereo subprocess on one physical GPU."""

    name = "worldstereo_target_view_renderer"
    version = "v7"

    def __init__(
        self,
        config: WorldStereoConfig | None = None,
        *,
        cuda_visible_device: str | None = None,
        execution_gate: DeviceExecutionGate | None = None,
    ) -> None:
        """Store configuration without loading model weights eagerly."""

        self.config = config or WorldStereoConfig()
        configured_devices = self.config.worker_cuda_visible_devices
        selected_device = cuda_visible_device or configured_devices[0]
        if selected_device not in configured_devices:
            raise ValueError(
                "cuda_visible_device must belong to config.worker_cuda_visible_devices"
            )
        self.cuda_visible_device = selected_device
        if execution_gate is not None and not isinstance(
            execution_gate, DeviceExecutionGate
        ):
            raise TypeError("execution_gate must be DeviceExecutionGate or None")
        self._execution_gate = execution_gate
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._control_dir: tempfile.TemporaryDirectory[str] | None = None
        atexit.register(self.close)

    @property
    def execution_gate_key(self) -> str | None:
        """Return the parent-visible device gate identity, when configured."""

        if self._execution_gate is None:
            return None
        return self._execution_gate.device_key

    def build_config(self) -> dict[str, object]:
        """Return effective runtime identity without local absolute paths."""

        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "execution": {
                "mode": "persistent_isolated_subprocess",
                "max_concurrency": 1,
                "model_lifetime": "one_worker_per_provider_instance",
                "request_batch_size": 1,
                "physical_cuda_device": self.cuda_visible_device,
                "huggingface_cache": "environment_or_shared_user_cache",
                "conditioning_cache": "single_entry_per_worker_gpu",
                "text_encoder_lifetime": (
                    "gpu_until_first_prompt_then_cpu_with_embedding_cache"
                ),
                "cuda_allocator_flush": "text_encoder_offload_only",
                "device_execution_gate": (
                    self._execution_gate.device_key
                    if self._execution_gate is not None
                    else None
                ),
            },
        }

    def preflight(self) -> None:
        """Validate files and configured GPU visibility without loading weights."""

        self._validate_runtime()
        if self.cuda_visible_device.isdigit():
            validate_torch_device(f"cuda:{self.cuda_visible_device}")

    async def render_async(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Run one B1 request without blocking the event loop."""

        return await asyncio.to_thread(
            self._render_with_telemetry,
            scene_path=scene_path,
            output_path=output_path,
            seed=seed,
        )

    def render(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Generate one video immediately, bypassing asynchronous coalescing."""

        return self._render_with_telemetry(
            scene_path=scene_path,
            output_path=output_path,
            seed=seed,
        )

    def _render_with_telemetry(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Render one request and expose worker timing and CUDA diagnostics."""

        logical_call_id = uuid.uuid4().hex
        started = time.monotonic()
        emit_provider_event(
            "provider_execution_started",
            provider="worldstereo",
            operation="render",
            model=self.config.model_type,
            logical_call_id=logical_call_id,
            device=self.cuda_visible_device,
            pid=os.getpid(),
        )
        try:
            result = self._render_unobserved(
                scene_path=scene_path,
                output_path=output_path,
                seed=seed,
            )
        except Exception as error:
            emit_provider_event(
                "provider_execution_failed",
                provider="worldstereo",
                operation="render",
                model=self.config.model_type,
                logical_call_id=logical_call_id,
                device=self.cuda_visible_device,
                pid=os.getpid(),
                duration_seconds=round(time.monotonic() - started, 6),
                error_type=type(error).__name__,
            )
            raise
        emit_provider_event(
            "provider_execution_completed",
            provider="worldstereo",
            operation="render",
            model=self.config.model_type,
            logical_call_id=logical_call_id,
            device=self.cuda_visible_device,
            pid=os.getpid(),
            duration_seconds=round(time.monotonic() - started, 6),
            worker_elapsed_seconds=result.diagnostics.get("elapsed_seconds"),
            cuda_peak_allocated_gib=result.diagnostics.get("peak_allocated_gib"),
            cuda_peak_reserved_gib=result.diagnostics.get("peak_reserved_gib"),
            cuda_current_allocated_gib=result.diagnostics.get("current_allocated_gib"),
            cuda_current_reserved_gib=result.diagnostics.get("current_reserved_gib"),
            cuda_device_name=result.diagnostics.get("device_name"),
            cuda_device_total_gib=result.diagnostics.get("device_total_gib"),
            precision=result.diagnostics.get("precision"),
            transformer_compiled=result.diagnostics.get("transformer_compiled"),
            text_encoder_compiled=result.diagnostics.get("text_encoder_compiled"),
            vae_compiled=result.diagnostics.get("vae_compiled"),
            attention_backend=result.diagnostics.get("attention_backend"),
            ssm_optimization=result.diagnostics.get("ssm_optimization"),
            ssm_patched_blocks=result.diagnostics.get("ssm_patched_blocks"),
            sdpa_backend=result.diagnostics.get("sdpa_backend"),
            tf32_enabled=result.diagnostics.get("tf32_enabled"),
            cudnn_benchmark=result.diagnostics.get("cudnn_benchmark"),
            preparation_seconds=result.diagnostics.get("preparation_seconds"),
            pipeline_seconds=result.diagnostics.get("pipeline_seconds"),
            output_transfer_seconds=result.diagnostics.get("output_transfer_seconds"),
            video_encode_seconds=result.diagnostics.get("video_encode_seconds"),
            prompt_embedding_cache_hit=result.diagnostics.get(
                "prompt_embedding_cache_hit"
            ),
            image_embedding_cache_hit=result.diagnostics.get(
                "image_embedding_cache_hit"
            ),
            reference_latent_cache_hit=result.diagnostics.get(
                "reference_latent_cache_hit"
            ),
            text_encoder_offloaded=result.diagnostics.get("text_encoder_offloaded"),
            generated_frame_count=result.diagnostics.get("generated_frame_count"),
            reference_count=result.diagnostics.get("reference_count"),
            worker_physical_device=self.cuda_visible_device,
        )
        return result

    def _render_unobserved(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Execute the unchanged worker request behind telemetry."""

        scene, output = self._validate_render_request(
            scene_path=scene_path,
            output_path=output_path,
            seed=seed,
        )
        with self._lock:
            if self._execution_gate is not None:
                with self._execution_gate.hold():
                    payload = self._submit_request(
                        scene=scene,
                        output=output,
                        seed=seed,
                    )
            else:
                payload = self._submit_request(
                    scene=scene,
                    output=output,
                    seed=seed,
                )
        return self._result_from_payload(payload)

    def _validate_render_request(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> tuple[Path, Path]:
        """Resolve and validate one request before worker submission."""

        scene = Path(scene_path).resolve()
        output = Path(output_path).resolve()
        if not scene.is_dir():
            raise FileNotFoundError(f"WorldStereo scene does not exist: {scene}")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        output.mkdir(parents=True, exist_ok=True)
        return scene, output

    def _result_from_payload(
        self,
        payload: Mapping[str, object],
    ) -> WorldStereoRenderResult:
        """Validate one item response and load its final frame."""

        if payload.get("status") != "complete":
            error_type = payload.get("error_type", "WorldStereoWorkerError")
            message = payload.get("message", "WorldStereo worker failed")
            traceback_text = payload.get("traceback")
            details = (
                f"\nWorker traceback:\n{traceback_text}"
                if isinstance(traceback_text, str) and traceback_text
                else ""
            )
            raise RuntimeError(f"{error_type}: {message}{details}")
        result = payload.get("result")
        if not isinstance(result, Mapping):
            raise RuntimeError("WorldStereo worker returned no result object")
        final_frame_path = _response_path(result, "final_frame")
        diagnostics = result.get("diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            raise RuntimeError("WorldStereo diagnostics must be an object")
        with Image.open(final_frame_path) as image:
            final_frame = image.convert("RGB").copy()
        return WorldStereoRenderResult(
            final_frame=final_frame,
            generated_video_path=_response_path(result, "generated_video"),
            reference_video_path=_response_path(result, "reference_video"),
            reference_selection_path=_response_path(
                result,
                "reference_selection",
            ),
            reference_camera_path=_response_path(result, "reference_camera"),
            runtime_manifest_path=_response_path(result, "runtime_manifest"),
            diagnostics=diagnostics,
        )

    def _submit_request(
        self,
        *,
        scene: Path,
        output: Path,
        seed: int,
    ) -> dict[str, object]:
        """Submit one request while the provider and optional device gates are held."""

        process = self._ensure_worker()
        request_id = uuid.uuid4().hex
        assert self._control_dir is not None
        response_path = Path(self._control_dir.name) / f"response-{request_id}.json"
        request = {
            "schema_version": "worldstereo/worker_request/v1",
            "request_id": request_id,
            "scene_path": str(scene),
            "output_path": str(output),
            "response_path": str(response_path),
            "seed": seed,
        }
        payload = self._exchange_request(
            process,
            request=request,
            response_path=response_path,
        )
        if payload.get("request_id") != request_id:
            self._close_worker()
            raise RuntimeError("WorldStereo worker response request_id does not match")
        return payload

    def _exchange_request(
        self,
        process: subprocess.Popen[str],
        *,
        request: Mapping[str, object],
        response_path: Path,
    ) -> dict[str, object]:
        """Write one atomic worker command and wait for its response file."""

        if process.stdin is None:
            self._close_worker()
            raise RuntimeError("WorldStereo worker stdin is unavailable")
        try:
            process.stdin.write(json.dumps(request, sort_keys=True) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self._close_worker()
            raise RuntimeError("WorldStereo worker request channel failed") from error
        try:
            return self._wait_for_response(
                process,
                response_path,
                timeout=self.config.request_timeout_seconds,
            )
        except Exception:
            self._close_worker()
            raise
        finally:
            response_path.unlink(missing_ok=True)

    def close(self) -> None:
        """Stop the persistent worker and release its control directory."""

        self._close_worker()

    def _close_worker(self) -> None:
        """Stop only the child process while leaving the renderer reusable."""

        with self._lock:
            process = self._process
            self._process = None
            if process is not None and process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.write('{"command":"shutdown"}\n')
                        process.stdin.flush()
                    process.wait(timeout=10.0)
                except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5.0)
            if self._control_dir is not None:
                self._control_dir.cleanup()
                self._control_dir = None

    def _ensure_worker(self) -> subprocess.Popen[str]:
        """Start the worker once and wait until all model weights are loaded."""

        if self._process is not None and self._process.poll() is None:
            return self._process
        self._validate_runtime()
        if self._control_dir is not None:
            self._control_dir.cleanup()
        self._control_dir = tempfile.TemporaryDirectory(prefix="worldstereo-worker-")
        ready_path = Path(self._control_dir.name) / "ready.json"
        command = [
            str(self.config.resolved_runtime_python()),
            "-u",
            str(self.config.resolved_worker_script()),
            "--source-root",
            str(self.config.resolved_source_root()),
            "--checkpoint-root",
            str(self.config.resolved_checkpoint_root()),
            "--model-type",
            self.config.model_type,
            "--attention-backend",
            self.config.attention_backend,
            "--sdpa-backend",
            self.config.sdpa_backend,
            "--ssm-optimization",
            self.config.ssm_optimization,
            "--physical-device-label",
            self.cuda_visible_device,
            "--max-references",
            str(self.config.max_references),
            "--fps",
            str(self.config.fps),
            "--ready-path",
            str(ready_path),
        ]
        if self.config.compile_transformer:
            command.append("--compile-transformer")
        if self.config.compile_text_encoder:
            command.append("--compile-text-encoder")
        if not self.config.compile_vae:
            command.append("--no-compile-vae")
        if self.config.allow_tf32:
            command.append("--allow-tf32")
        if self.config.cudnn_benchmark:
            command.append("--cudnn-benchmark")
        if self.config.local_files_only:
            command.append("--local-files-only")
        environment = os.environ.copy()
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        environment.setdefault("HF_HOME", str(_DEFAULT_HF_HOME))
        environment.setdefault(
            "HF_HUB_CACHE", str(Path(environment["HF_HOME"]) / "hub")
        )
        environment.setdefault(
            "HF_XET_CACHE", str(Path(environment["HF_HOME"]) / "xet")
        )
        environment["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_device
        process = subprocess.Popen(
            command,
            cwd=_REPO_ROOT,
            env=environment,
            stdin=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._process = process
        payload = self._wait_for_response(
            process,
            ready_path,
            timeout=self.config.startup_timeout_seconds,
        )
        ready_path.unlink(missing_ok=True)
        if payload.get("status") != "ready":
            self._close_worker()
            raise RuntimeError(f"WorldStereo worker failed to start: {payload}")
        return process

    def _validate_runtime(self) -> None:
        """Fail with actionable setup instructions before launching a worker."""

        required = {
            "runtime Python": self.config.resolved_runtime_python(),
            "WorldStereo source": self.config.resolved_source_root(),
            "worker script": self.config.resolved_worker_script(),
            "checkpoint root": self.config.resolved_checkpoint_root(),
        }
        missing = [
            f"{name}: {path}" for name, path in required.items() if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "WorldStereo runtime is incomplete. Run 'make worldstereo'. "
                "Missing:\n- " + "\n- ".join(missing)
            )
        model_directory = (
            self.config.resolved_checkpoint_root() / self.config.model_type
        )
        for file_name in ("config.json", "model.safetensors"):
            if not (model_directory / file_name).is_file():
                raise FileNotFoundError(
                    f"WorldStereo checkpoint is missing {model_directory / file_name}"
                )

    def _wait_for_response(
        self,
        process: subprocess.Popen[str],
        response_path: Path,
        *,
        timeout: float,
    ) -> dict[str, object]:
        """Poll one atomic response file while detecting worker termination."""

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if response_path.is_file():
                try:
                    payload = json.loads(response_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    time.sleep(self.config.poll_interval_seconds)
                    continue
                if not isinstance(payload, dict):
                    raise RuntimeError("WorldStereo worker response must be an object")
                return payload
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"WorldStereo worker exited with status {return_code}"
                )
            time.sleep(self.config.poll_interval_seconds)
        raise RuntimeError(f"WorldStereo worker timed out after {timeout:.1f} seconds")


class WorldStereoRendererPool:
    """Dispatch independent B1 requests across persistent single-GPU workers."""

    name = "worldstereo_target_view_renderer"
    version = "v6"

    def __init__(
        self,
        config: WorldStereoConfig | None = None,
        *,
        execution_gates: Mapping[str, DeviceExecutionGate] | None = None,
    ) -> None:
        """Create one lazy worker per configured physical GPU."""

        self.config = config or WorldStereoConfig()
        gates = dict(execution_gates or {})
        unknown_gates = sorted(
            set(gates) - set(self.config.worker_cuda_visible_devices)
        )
        if unknown_gates:
            raise ValueError(
                "execution gate devices are not configured WorldStereo workers: "
                f"{unknown_gates}"
            )
        for device, gate in gates.items():
            if not isinstance(gate, DeviceExecutionGate):
                raise TypeError(
                    f"execution_gates[{device!r}] must be DeviceExecutionGate"
                )
        self._workers = tuple(
            WorldStereoRenderer(
                self.config,
                cuda_visible_device=device,
                execution_gate=gates.get(device),
            )
            for device in self.config.worker_cuda_visible_devices
        )
        self._available: queue.Queue[WorldStereoRenderer] = queue.Queue(
            maxsize=len(self._workers)
        )
        for worker in self._workers:
            self._available.put_nowait(worker)
        self._state_lock = threading.Lock()
        self._closed = False
        atexit.register(self.close)

    def build_config(self) -> dict[str, object]:
        """Return the dual-worker B1 execution identity."""

        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "execution": {
                "mode": "persistent_isolated_subprocess_pool",
                "worker_count": len(self._workers),
                "max_concurrency": len(self._workers),
                "request_batch_size_per_worker": 1,
                "scheduling": "first_available_worker_fifo",
                "worker_devices": [
                    worker.cuda_visible_device for worker in self._workers
                ],
                "device_execution_gates": [
                    worker.execution_gate_key for worker in self._workers
                ],
                "model_lifetime": "one_persistent_worker_per_device",
                "huggingface_cache": "environment_or_shared_user_cache",
                "conditioning_cache": "single_entry_per_worker_gpu",
                "text_encoder_lifetime": (
                    "gpu_until_first_prompt_then_cpu_with_embedding_cache"
                ),
                "cuda_allocator_flush": "text_encoder_offload_only",
            },
        }

    def preflight(self) -> None:
        """Validate the shared runtime and every configured physical GPU."""

        for worker in self._workers:
            worker.preflight()

    async def render_async(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Render on the next available worker without blocking the event loop."""

        self._require_open()
        logical_call_id = uuid.uuid4().hex
        queued_at = time.monotonic()
        emit_provider_event(
            "provider_pool_queued",
            provider="worldstereo",
            operation="acquire_worker",
            model=self.config.model_type,
            logical_call_id=logical_call_id,
            worker_count=len(self._workers),
            pid=os.getpid(),
        )
        worker = await asyncio.to_thread(self._available.get)
        emit_provider_event(
            "provider_pool_slot_acquired",
            provider="worldstereo",
            operation="acquire_worker",
            model=self.config.model_type,
            logical_call_id=logical_call_id,
            worker_device=worker.cuda_visible_device,
            queue_wait_seconds=round(time.monotonic() - queued_at, 6),
            pid=os.getpid(),
        )
        render_task = asyncio.create_task(
            worker.render_async(
                scene_path=scene_path,
                output_path=output_path,
                seed=seed,
            )
        )
        try:
            return await asyncio.shield(render_task)
        except asyncio.CancelledError:
            try:
                await render_task
            except Exception:
                pass
            raise
        finally:
            self._available.put_nowait(worker)

    def render(
        self,
        *,
        scene_path: Path,
        output_path: Path,
        seed: int,
    ) -> WorldStereoRenderResult:
        """Synchronously render on the next available worker."""

        self._require_open()
        worker = self._available.get()
        try:
            return worker.render(
                scene_path=scene_path,
                output_path=output_path,
                seed=seed,
            )
        finally:
            self._available.put_nowait(worker)

    def close(self) -> None:
        """Stop every persistent worker exactly once."""

        with self._state_lock:
            if self._closed:
                return
            self._closed = True
        for worker in self._workers:
            worker.close()

    def _require_open(self) -> None:
        """Reject new requests after runtime shutdown begins."""

        with self._state_lock:
            if self._closed:
                raise RuntimeError("WorldStereo renderer pool is closed")


def _response_path(payload: Mapping[str, object], key: str) -> Path:
    """Return one existing absolute path from a worker result object."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"WorldStereo result is missing path: {key}")
    path = Path(value)
    if not path.is_absolute() or not path.is_file():
        raise RuntimeError(f"WorldStereo result path is invalid: {key}={value!r}")
    return path


def _mapping_int(
    payload: Mapping[str, object],
    key: str,
    default: int,
) -> int:
    """Parse one strict integer configuration field."""

    value = payload.get(key, default)
    if type(value) is not int:
        raise TypeError(f"worldstereo.{key} must be an integer")
    return value


def _mapping_number(
    payload: Mapping[str, object],
    key: str,
    default: float,
) -> float:
    """Parse one strict finite number configuration field."""

    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"worldstereo.{key} must be a number")
    result = float(value)
    if not result < float("inf"):
        raise ValueError(f"worldstereo.{key} must be finite")
    return result


def _mapping_bool(
    payload: Mapping[str, object],
    key: str,
    default: bool,
) -> bool:
    """Parse one strict boolean configuration field."""

    value = payload.get(key, default)
    if type(value) is not bool:
        raise TypeError(f"worldstereo.{key} must be a boolean")
    return value
