"""Persistent isolated Qwen-Image-2.1 provider for local image completion."""

from __future__ import annotations

import atexit
import asyncio
import json
import os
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
_DEFAULT_SOURCE_ROOT = Path("tools/third_party/Qwen-Image-2.1")
_DEFAULT_RUNTIME_PYTHON = _DEFAULT_SOURCE_ROOT / ".venv-standalone/bin/python"
_DEFAULT_CHECKPOINT_MANIFEST = Path("checkpoints/Qwen-Image-2.1/download-manifest.json")
_DEFAULT_WORKER_SCRIPT = Path("scripts/qwen_image_worker.py")
_DEFAULT_HF_HOME = Path.home() / ".cache/huggingface"
_MODEL_ID = "Qwen/Qwen-Image-2.1"
_MODEL_REVISION = "790c92633540aa0cb11d9abf19eb46d861714758"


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
class QwenImageConfig:
    """Portable configuration for the isolated Qwen-Image-2.1 worker."""

    source_root: Path = _DEFAULT_SOURCE_ROOT
    runtime_python: Path = _DEFAULT_RUNTIME_PYTHON
    checkpoint_manifest: Path = _DEFAULT_CHECKPOINT_MANIFEST
    worker_script: Path = _DEFAULT_WORKER_SCRIPT
    model_id: str = _MODEL_ID
    model_revision: str = _MODEL_REVISION
    device: str = "cuda"
    local_files_only: bool = True
    num_inference_steps: int = 40
    true_cfg_scale: float = 1.0
    use_kv_cache: bool = True
    seed: int = 42
    minimum_opaque_fraction: float = 0.99
    startup_timeout_seconds: float = 900.0
    request_timeout_seconds: float = 600.0
    poll_interval_seconds: float = 0.25
    cuda_visible_devices: str | None = "0"

    def __post_init__(self) -> None:
        """Validate paths, fixed model identity, and inference settings."""

        for value, field_name in (
            (self.source_root, "source_root"),
            (self.runtime_python, "runtime_python"),
            (self.checkpoint_manifest, "checkpoint_manifest"),
            (self.worker_script, "worker_script"),
        ):
            object.__setattr__(
                self,
                field_name,
                _project_relative_path(Path(value), field_name=field_name),
            )
        if self.model_id != _MODEL_ID:
            raise ValueError(f"model_id must remain {_MODEL_ID!r}")
        if self.model_revision != _MODEL_REVISION:
            raise ValueError(
                "model_revision must remain pinned to the validated checkpoint"
            )
        if self.device not in {"cuda", "cpu"}:
            raise ValueError("device must be 'cuda' or 'cpu'")
        for value, field_name in (
            (self.local_files_only, "local_files_only"),
            (self.use_kv_cache, "use_kv_cache"),
        ):
            if type(value) is not bool:
                raise TypeError(f"{field_name} must be a boolean")
        if type(self.num_inference_steps) is not int or self.num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if isinstance(self.true_cfg_scale, bool) or not isinstance(
            self.true_cfg_scale, int | float
        ):
            raise TypeError("true_cfg_scale must be a number")
        if float(self.true_cfg_scale) != 1.0:
            raise ValueError("the validated Qwen completion path requires CFG 1.0")
        object.__setattr__(self, "true_cfg_scale", float(self.true_cfg_scale))
        if isinstance(self.minimum_opaque_fraction, bool) or not isinstance(
            self.minimum_opaque_fraction, int | float
        ):
            raise TypeError("minimum_opaque_fraction must be a number")
        opaque_fraction = float(self.minimum_opaque_fraction)
        if not 0.0 <= opaque_fraction <= 1.0:
            raise ValueError("minimum_opaque_fraction must be in [0, 1]")
        object.__setattr__(self, "minimum_opaque_fraction", opaque_fraction)
        if self.cuda_visible_devices is not None:
            if not isinstance(self.cuda_visible_devices, str):
                raise TypeError("cuda_visible_devices must be a string or None")
            visible_device = self.cuda_visible_devices.strip()
            if not visible_device or "," in visible_device:
                raise ValueError(
                    "cuda_visible_devices must identify exactly one visible GPU"
                )
            object.__setattr__(self, "cuda_visible_devices", visible_device)
        for value, field_name in (
            (self.startup_timeout_seconds, "startup_timeout_seconds"),
            (self.request_timeout_seconds, "request_timeout_seconds"),
            (self.poll_interval_seconds, "poll_interval_seconds"),
        ):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise TypeError(f"{field_name} must be a number")
            parsed = float(value)
            if not 0.0 < parsed < float("inf"):
                raise ValueError(f"{field_name} must be positive and finite")
            object.__setattr__(self, field_name, parsed)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> QwenImageConfig:
        """Parse one strict Qwen provider configuration object."""

        allowed_fields = {
            "source_root",
            "runtime_python",
            "checkpoint_manifest",
            "worker_script",
            "model_id",
            "model_revision",
            "device",
            "local_files_only",
            "num_inference_steps",
            "true_cfg_scale",
            "use_kv_cache",
            "seed",
            "minimum_opaque_fraction",
            "startup_timeout_seconds",
            "request_timeout_seconds",
            "poll_interval_seconds",
            "cuda_visible_devices",
        }
        unknown = sorted(set(payload) - allowed_fields)
        if unknown:
            raise ValueError(f"unknown qwen_image config fields: {unknown}")
        defaults = cls()
        values: dict[str, object] = {}
        for field_name in (
            "source_root",
            "runtime_python",
            "checkpoint_manifest",
            "worker_script",
        ):
            default = getattr(defaults, field_name)
            value = payload.get(field_name, default.as_posix())
            if not isinstance(value, str) or not value:
                raise TypeError(
                    f"qwen_image.{field_name} must be a non-empty path string"
                )
            values[field_name] = Path(value)
        for field_name in ("model_id", "model_revision", "device"):
            value = payload.get(field_name, getattr(defaults, field_name))
            if not isinstance(value, str) or not value:
                raise TypeError(f"qwen_image.{field_name} must be a non-empty string")
            values[field_name] = value
        for field_name in ("local_files_only", "use_kv_cache"):
            value = payload.get(field_name, getattr(defaults, field_name))
            if type(value) is not bool:
                raise TypeError(f"qwen_image.{field_name} must be a boolean")
            values[field_name] = value
        cuda_visible_devices = payload.get(
            "cuda_visible_devices", defaults.cuda_visible_devices
        )
        if cuda_visible_devices is not None and (
            not isinstance(cuda_visible_devices, str) or not cuda_visible_devices
        ):
            raise TypeError(
                "qwen_image.cuda_visible_devices must be null or a non-empty string"
            )
        values["cuda_visible_devices"] = cuda_visible_devices
        return cls(
            **values,
            num_inference_steps=_mapping_int(
                payload,
                "num_inference_steps",
                defaults.num_inference_steps,
            ),
            seed=_mapping_int(payload, "seed", defaults.seed),
            true_cfg_scale=_mapping_number(
                payload,
                "true_cfg_scale",
                defaults.true_cfg_scale,
            ),
            minimum_opaque_fraction=_mapping_number(
                payload,
                "minimum_opaque_fraction",
                defaults.minimum_opaque_fraction,
            ),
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
        )

    def resolved_source_root(self) -> Path:
        """Return the absolute Qwen source checkout path."""

        return (_REPO_ROOT / self.source_root).resolve()

    def resolved_runtime_python(self) -> Path:
        """Return the absolute venv entrypoint without resolving its symlink."""

        return (_REPO_ROOT / self.runtime_python).absolute()

    def resolved_checkpoint_manifest(self) -> Path:
        """Return the absolute pinned-checkpoint manifest path."""

        return (_REPO_ROOT / self.checkpoint_manifest).resolve()

    def resolved_worker_script(self) -> Path:
        """Return the absolute worker entrypoint path."""

        return (_REPO_ROOT / self.worker_script).resolve()

    def to_dict(self) -> dict[str, object]:
        """Return portable, credential-free provider metadata."""

        return {
            "source_root": self.source_root.as_posix(),
            "runtime_python": self.runtime_python.as_posix(),
            "checkpoint_manifest": self.checkpoint_manifest.as_posix(),
            "worker_script": self.worker_script.as_posix(),
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "device": self.device,
            "local_files_only": self.local_files_only,
            "num_inference_steps": self.num_inference_steps,
            "true_cfg_scale": self.true_cfg_scale,
            "use_kv_cache": self.use_kv_cache,
            "seed": self.seed,
            "minimum_opaque_fraction": self.minimum_opaque_fraction,
            "startup_timeout_seconds": self.startup_timeout_seconds,
            "request_timeout_seconds": self.request_timeout_seconds,
            "poll_interval_seconds": self.poll_interval_seconds,
            "cuda_visible_devices": self.cuda_visible_devices,
        }


@dataclass(frozen=True)
class QwenImageCompletionResult:
    """One locally generated image and worker runtime diagnostics."""

    image: Image.Image
    diagnostics: Mapping[str, object]

    def __post_init__(self) -> None:
        """Freeze the image and diagnostics returned across the worker boundary."""

        if not isinstance(self.image, Image.Image):
            raise TypeError("image must be a PIL image")
        diagnostics = freeze_json(self.diagnostics)
        if not isinstance(diagnostics, Mapping):
            raise TypeError("diagnostics must be a JSON object")
        object.__setattr__(self, "image", self.image.copy())
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(diagnostics)))


class QwenImageCompleter:
    """Manage one persistent Qwen worker and serialize mixed-image requests."""

    name = "qwen_image_2_1_completer"
    version = "v1"

    def __init__(
        self,
        config: QwenImageConfig | None = None,
        *,
        execution_gate: DeviceExecutionGate | None = None,
    ) -> None:
        """Store configuration without loading model weights eagerly."""

        self.config = config or QwenImageConfig()
        if execution_gate is not None and not isinstance(
            execution_gate, DeviceExecutionGate
        ):
            raise TypeError("execution_gate must be DeviceExecutionGate or None")
        self._execution_gate = execution_gate
        self._lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._control_dir: tempfile.TemporaryDirectory[str] | None = None
        atexit.register(self.close)

    def build_config(self) -> dict[str, object]:
        """Return exact local-model identity and execution policy."""

        return {
            "name": self.name,
            "version": self.version,
            "config": self.config.to_dict(),
            "execution": {
                "mode": "persistent_isolated_subprocess",
                "max_concurrency": 1,
                "model_lifetime": "one_worker_per_provider_instance",
                "mixed_condition_native_batching": False,
                "batching_reason": (
                    "QwenImage21Pipeline applies one flat condition-image set to "
                    "every prompt; unrelated target-view images are serialized"
                ),
                "device_execution_gate": (
                    self._execution_gate.device_key
                    if self._execution_gate is not None
                    else None
                ),
            },
        }

    def preflight(self) -> None:
        """Validate files, checkpoint identity, and configured device."""

        self._validate_runtime()
        if self.config.device != "cuda":
            return
        visible_device = self.config.cuda_visible_devices
        if visible_device is None:
            validate_torch_device("cuda")
        elif visible_device.isdigit():
            validate_torch_device(f"cuda:{visible_device}")

    async def complete_async(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Complete one image without blocking the caller's event loop."""

        return await asyncio.to_thread(
            self.complete,
            prompt=prompt,
            reference_path=reference_path,
            seed=seed,
        )

    def complete(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
    ) -> QwenImageCompletionResult:
        """Generate one image from a white-region completion reference."""

        logical_call_id = uuid.uuid4().hex
        queued_at = time.monotonic()
        emit_provider_event(
            "provider_execution_queued",
            provider="qwen-image-2.1",
            operation="complete",
            model=self.config.model_id,
            logical_call_id=logical_call_id,
            image_count=1,
            device=self.config.cuda_visible_devices or self.config.device,
            pid=os.getpid(),
        )
        started: float | None = None
        try:
            result, started = self._complete_unobserved(
                prompt=prompt,
                reference_path=reference_path,
                seed=seed,
                logical_call_id=logical_call_id,
                queued_at=queued_at,
            )
        except Exception as error:
            failed_at = time.monotonic()
            emit_provider_event(
                "provider_execution_failed",
                provider="qwen-image-2.1",
                operation="complete",
                model=self.config.model_id,
                logical_call_id=logical_call_id,
                image_count=1,
                device=self.config.cuda_visible_devices or self.config.device,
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
            )
            raise
        if started is None:
            raise AssertionError("Qwen execution completed without acquiring its gate")
        emit_provider_event(
            "provider_execution_completed",
            provider="qwen-image-2.1",
            operation="complete",
            model=self.config.model_id,
            logical_call_id=logical_call_id,
            image_count=1,
            device=self.config.cuda_visible_devices or self.config.device,
            pid=os.getpid(),
            duration_seconds=round(time.monotonic() - started, 6),
            queue_wait_seconds=round(started - queued_at, 6),
            worker_elapsed_seconds=result.diagnostics.get("elapsed_seconds"),
            cuda_peak_allocated_gib=result.diagnostics.get("cuda_peak_allocated_gib"),
            cuda_peak_reserved_gib=result.diagnostics.get(
                "cuda_peak_reserved_gib",
                result.diagnostics.get("peak_reserved_gib"),
            ),
            cuda_allocated_after_gib=_bytes_to_gib(
                result.diagnostics.get("cuda_allocated_after_bytes")
            ),
            cuda_reserved_after_gib=_bytes_to_gib(
                result.diagnostics.get("cuda_reserved_after_bytes")
            ),
            cuda_device_name=result.diagnostics.get("cuda_device_name"),
            output_width=result.diagnostics.get("width"),
            output_height=result.diagnostics.get("height"),
        )
        return result

    def _complete_unobserved(
        self,
        *,
        prompt: str,
        reference_path: Path,
        seed: int | None = None,
        logical_call_id: str,
        queued_at: float,
    ) -> tuple[QwenImageCompletionResult, float]:
        """Execute the unchanged worker request behind telemetry."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        reference = Path(reference_path).resolve()
        if not reference.is_file():
            raise FileNotFoundError(f"Qwen reference image is missing: {reference}")
        effective_seed = self.config.seed if seed is None else seed
        if type(effective_seed) is not int or effective_seed < 0:
            raise ValueError("seed must be a nonnegative integer")

        with Image.open(reference) as opened:
            width, height = opened.size
        if width < 1 or height < 1:
            raise ValueError("Qwen reference image dimensions must be positive")

        with self._lock:
            if self._execution_gate is not None:
                with self._execution_gate.hold():
                    started = time.monotonic()
                    self._emit_execution_started(
                        logical_call_id=logical_call_id,
                        queue_wait_seconds=started - queued_at,
                    )
                    payload, output_path = self._submit_request(
                        prompt=prompt.strip(),
                        reference=reference,
                        width=width,
                        height=height,
                        seed=effective_seed,
                    )
            else:
                started = time.monotonic()
                self._emit_execution_started(
                    logical_call_id=logical_call_id,
                    queue_wait_seconds=started - queued_at,
                )
                payload, output_path = self._submit_request(
                    prompt=prompt.strip(),
                    reference=reference,
                    width=width,
                    height=height,
                    seed=effective_seed,
                )
            if payload.get("status") != "complete":
                error_type = payload.get("error_type", "QwenImageWorkerError")
                message = payload.get("message", "Qwen worker failed")
                traceback_text = payload.get("traceback")
                details = (
                    f"\nWorker traceback:\n{traceback_text}"
                    if isinstance(traceback_text, str) and traceback_text
                    else ""
                )
                raise RuntimeError(f"{error_type}: {message}{details}")
            result = payload.get("result")
            if not isinstance(result, Mapping):
                raise RuntimeError("Qwen worker returned no result object")
            diagnostics = result.get("diagnostics", {})
            if not isinstance(diagnostics, Mapping):
                raise RuntimeError("Qwen worker diagnostics must be an object")
            try:
                with Image.open(output_path) as opened:
                    image = opened.copy()
            finally:
                output_path.unlink(missing_ok=True)
        return QwenImageCompletionResult(image=image, diagnostics=diagnostics), started

    def _emit_execution_started(
        self,
        *,
        logical_call_id: str,
        queue_wait_seconds: float,
    ) -> None:
        """Record acquisition of both provider and optional device gates."""

        emit_provider_event(
            "provider_execution_started",
            provider="qwen-image-2.1",
            operation="complete",
            model=self.config.model_id,
            logical_call_id=logical_call_id,
            image_count=1,
            device=self.config.cuda_visible_devices or self.config.device,
            pid=os.getpid(),
            queue_wait_seconds=round(queue_wait_seconds, 6),
        )

    def _submit_request(
        self,
        *,
        prompt: str,
        reference: Path,
        width: int,
        height: int,
        seed: int,
    ) -> tuple[dict[str, object], Path]:
        """Submit one request while the provider and optional device gates are held."""

        process = self._ensure_worker()
        request_id = uuid.uuid4().hex
        assert self._control_dir is not None
        control_root = Path(self._control_dir.name)
        response_path = control_root / f"response-{request_id}.json"
        output_path = control_root / f"output-{request_id}.png"
        request = {
            "schema_version": "qwen_image_2_1/worker_request/v1",
            "request_id": request_id,
            "prompt": prompt,
            "reference_path": str(reference),
            "output_path": str(output_path),
            "response_path": str(response_path),
            "width": width,
            "height": height,
            "seed": seed,
        }
        if process.stdin is None:
            self.close()
            raise RuntimeError("Qwen worker stdin is unavailable")
        try:
            process.stdin.write(json.dumps(request, sort_keys=True) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self.close()
            raise RuntimeError("Qwen worker request channel failed") from error
        try:
            payload = self._wait_for_response(
                process,
                response_path,
                timeout=self.config.request_timeout_seconds,
            )
        except Exception:
            self.close()
            raise
        finally:
            response_path.unlink(missing_ok=True)

        if payload.get("request_id") != request_id:
            self.close()
            raise RuntimeError("Qwen worker response request_id does not match")
        return payload, output_path

    def close(self) -> None:
        """Stop the persistent worker and release temporary control files."""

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
        """Start the worker once and wait until the model is resident."""

        if self._process is not None and self._process.poll() is None:
            return self._process
        model_path = self._validate_runtime()
        if self._control_dir is not None:
            self._control_dir.cleanup()
        self._control_dir = tempfile.TemporaryDirectory(prefix="qwen-image-worker-")
        ready_path = Path(self._control_dir.name) / "ready.json"
        command = [
            str(self.config.resolved_runtime_python()),
            "-u",
            str(self.config.resolved_worker_script()),
            "--model-path",
            str(model_path),
            "--device",
            self.config.device,
            "--num-inference-steps",
            str(self.config.num_inference_steps),
            "--true-cfg-scale",
            str(self.config.true_cfg_scale),
            "--ready-path",
            str(ready_path),
        ]
        if self.config.local_files_only:
            command.append("--local-files-only")
        if self.config.use_kv_cache:
            command.append("--use-kv-cache")
        environment = os.environ.copy()
        environment.setdefault("TOKENIZERS_PARALLELISM", "false")
        environment.setdefault("HF_HOME", str(_DEFAULT_HF_HOME))
        environment.setdefault(
            "HF_HUB_CACHE", str(Path(environment["HF_HOME"]) / "hub")
        )
        environment.setdefault(
            "HF_XET_CACHE", str(Path(environment["HF_HOME"]) / "xet")
        )
        if self.config.local_files_only:
            environment["HF_HUB_OFFLINE"] = "1"
            environment["TRANSFORMERS_OFFLINE"] = "1"
        if self.config.cuda_visible_devices is not None:
            environment["CUDA_VISIBLE_DEVICES"] = self.config.cuda_visible_devices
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
            self.close()
            raise RuntimeError(f"Qwen worker failed to start: {payload}")
        return process

    def _validate_runtime(self) -> Path:
        """Validate setup and resolve the exact local snapshot directory."""

        required = {
            "runtime Python": self.config.resolved_runtime_python(),
            "Qwen source": self.config.resolved_source_root(),
            "worker script": self.config.resolved_worker_script(),
            "checkpoint manifest": self.config.resolved_checkpoint_manifest(),
        }
        missing = [
            f"{name}: {path}" for name, path in required.items() if not path.exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Qwen-Image-2.1 runtime is incomplete. Run 'make qwen-image'. "
                "Missing:\n- " + "\n- ".join(missing)
            )
        manifest = json.loads(
            self.config.resolved_checkpoint_manifest().read_text(encoding="utf-8")
        )
        if not isinstance(manifest, Mapping):
            raise RuntimeError("Qwen checkpoint manifest must be a JSON object")
        if manifest.get("model_id") != self.config.model_id:
            raise RuntimeError("Qwen checkpoint manifest model_id does not match")
        if manifest.get("resolved_revision") != self.config.model_revision:
            raise RuntimeError("Qwen checkpoint manifest revision does not match")
        snapshot = manifest.get("snapshot_path")
        if not isinstance(snapshot, str) or not snapshot:
            raise RuntimeError("Qwen checkpoint manifest has no snapshot_path")
        snapshot_path = Path(snapshot)
        required_snapshot_files = (
            snapshot_path / "model_index.json",
            snapshot_path / "transformer/config.json",
            snapshot_path / "text_encoder/config.json",
            snapshot_path / "vae/config.json",
        )
        missing_snapshot_files = [
            str(path) for path in required_snapshot_files if not path.is_file()
        ]
        if missing_snapshot_files:
            raise FileNotFoundError(
                "Qwen checkpoint snapshot is incomplete:\n- "
                + "\n- ".join(missing_snapshot_files)
            )
        return snapshot_path.resolve()

    def _wait_for_response(
        self,
        process: subprocess.Popen[str],
        response_path: Path,
        *,
        timeout: float,
    ) -> dict[str, object]:
        """Poll one atomic response while detecting worker termination."""

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if response_path.is_file():
                try:
                    payload = json.loads(response_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    time.sleep(self.config.poll_interval_seconds)
                    continue
                if not isinstance(payload, dict):
                    raise RuntimeError("Qwen worker response must be an object")
                return payload
            return_code = process.poll()
            if return_code is not None:
                raise RuntimeError(f"Qwen worker exited with status {return_code}")
            time.sleep(self.config.poll_interval_seconds)
        raise TimeoutError(f"Qwen worker timed out after {timeout:.1f} seconds")


def _mapping_int(payload: Mapping[str, object], key: str, default: int) -> int:
    """Parse one strict integer field."""

    value = payload.get(key, default)
    if type(value) is not int:
        raise TypeError(f"qwen_image.{key} must be an integer")
    return value


def _mapping_number(
    payload: Mapping[str, object],
    key: str,
    default: float,
) -> float:
    """Parse one strict finite numeric field."""

    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"qwen_image.{key} must be a number")
    result = float(value)
    if not -float("inf") < result < float("inf"):
        raise ValueError(f"qwen_image.{key} must be finite")
    return result


def _bytes_to_gib(value: object) -> float | None:
    """Convert one optional nonnegative byte counter into rounded GiB."""

    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        return None
    return round(float(value) / float(1024**3), 3)
