"""Persistent single-GPU Qwen-Image-2.1 completion worker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    """Parse immutable model settings supplied by the parent provider."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), required=True)
    parser.add_argument("--num-inference-steps", type=int, required=True)
    parser.add_argument("--true-cfg-scale", type=float, required=True)
    parser.add_argument("--ready-path", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--use-kv-cache", action="store_true")
    return parser.parse_args()


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Publish one response atomically for the polling parent process."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_pipeline(args: argparse.Namespace) -> tuple[Any, Any, dict[str, object]]:
    """Load the pinned local pipeline and report model-resident CUDA memory."""

    try:
        import torch
        from diffusers import QwenImage21Pipeline
    except ImportError as error:
        raise RuntimeError("Qwen runtime is incomplete; run make qwen-image") from error
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if args.num_inference_steps < 1:
        raise ValueError("num_inference_steps must be positive")
    if args.true_cfg_scale != 1.0:
        raise ValueError("validated target-view completion requires CFG 1.0")
    if not args.model_path.is_dir():
        raise FileNotFoundError(f"Qwen model snapshot is missing: {args.model_path}")

    cuda_enabled = args.device == "cuda"
    if cuda_enabled:
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        allocated_before = int(torch.cuda.memory_allocated(args.device))
        reserved_before = int(torch.cuda.memory_reserved(args.device))
    else:
        allocated_before = 0
        reserved_before = 0
    started = time.perf_counter()
    pipeline = QwenImage21Pipeline.from_pretrained(
        str(args.model_path.resolve()),
        torch_dtype=torch.bfloat16,
        local_files_only=args.local_files_only,
    )
    pipeline.to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    if cuda_enabled:
        torch.cuda.synchronize(args.device)
    runtime: dict[str, object] = {
        "elapsed_seconds": time.perf_counter() - started,
        "cuda_available": cuda_enabled,
    }
    if cuda_enabled:
        runtime.update(
            _cuda_memory_snapshot(
                torch,
                device=args.device,
                allocated_before=allocated_before,
                reserved_before=reserved_before,
            )
        )
    return pipeline, torch, runtime


def _process_request(
    request: dict[str, object],
    *,
    args: argparse.Namespace,
    pipeline: Any,
    torch_module: Any,
) -> dict[str, object]:
    """Generate and atomically persist one completion image."""

    from PIL import Image

    request_id = _required_string(request, "request_id")
    prompt = _required_string(request, "prompt")
    reference_path = _required_absolute_path(request, "reference_path", must_exist=True)
    output_path = _required_absolute_path(request, "output_path", must_exist=False)
    width = _required_positive_int(request, "width")
    height = _required_positive_int(request, "height")
    seed = _required_nonnegative_int(request, "seed")
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError("Qwen request dimensions must be divisible by 32")
    with Image.open(reference_path) as opened:
        reference = opened.convert("RGB").copy()
    if reference.size != (width, height):
        raise ValueError(
            f"Qwen reference size mismatch: {reference.size} != {(width, height)}"
        )

    generator_device = args.device if args.device == "cuda" else "cpu"
    generator = torch_module.Generator(device=generator_device).manual_seed(seed)
    cuda_enabled = args.device == "cuda"
    if cuda_enabled:
        torch_module.cuda.synchronize(args.device)
        torch_module.cuda.reset_peak_memory_stats(args.device)
        allocated_before = int(torch_module.cuda.memory_allocated(args.device))
        reserved_before = int(torch_module.cuda.memory_reserved(args.device))
    else:
        allocated_before = 0
        reserved_before = 0
    started = time.perf_counter()
    with torch_module.inference_mode():
        output = pipeline(
            prompt=prompt,
            image=[reference],
            width=width,
            height=height,
            num_inference_steps=args.num_inference_steps,
            true_cfg_scale=args.true_cfg_scale,
            generator=generator,
            use_kv_cache=args.use_kv_cache,
        )
    if cuda_enabled:
        torch_module.cuda.synchronize(args.device)
    images = output.images
    if len(images) != 1:
        raise RuntimeError(f"Qwen returned {len(images)} images; expected exactly one")
    generated = images[0]
    if not isinstance(generated, Image.Image):
        import numpy as np

        generated = Image.fromarray(np.asarray(generated))
    if generated.size != (width, height):
        raise RuntimeError(
            f"Qwen output size mismatch: {generated.size} != {(width, height)}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.{os.getpid()}.tmp.png")
    generated.save(temporary)
    temporary.replace(output_path)

    runtime: dict[str, object] = {
        "elapsed_seconds": time.perf_counter() - started,
        "cuda_available": cuda_enabled,
        "seed": seed,
        "width": width,
        "height": height,
        "num_inference_steps": args.num_inference_steps,
        "true_cfg_scale": args.true_cfg_scale,
        "use_kv_cache": args.use_kv_cache,
    }
    if cuda_enabled:
        runtime.update(
            _cuda_memory_snapshot(
                torch_module,
                device=args.device,
                allocated_before=allocated_before,
                reserved_before=reserved_before,
            )
        )
    return {
        "request_id": request_id,
        "status": "complete",
        "result": {
            "output_path": str(output_path),
            "diagnostics": runtime,
        },
    }


def _cuda_memory_snapshot(
    torch_module: Any,
    *,
    device: str,
    allocated_before: int,
    reserved_before: int,
) -> dict[str, int | float | str]:
    """Return absolute CUDA counters for one worker operation."""

    allocated_after = int(torch_module.cuda.memory_allocated(device))
    reserved_after = int(torch_module.cuda.memory_reserved(device))
    peak_allocated = int(torch_module.cuda.max_memory_allocated(device))
    peak_reserved = int(torch_module.cuda.max_memory_reserved(device))
    return {
        "cuda_device": device,
        "cuda_device_name": str(torch_module.cuda.get_device_name(device)),
        "cuda_allocated_before_bytes": allocated_before,
        "cuda_reserved_before_bytes": reserved_before,
        "cuda_allocated_after_bytes": allocated_after,
        "cuda_reserved_after_bytes": reserved_after,
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
        "cuda_peak_allocated_gib": peak_allocated / float(1024**3),
        "cuda_peak_reserved_gib": peak_reserved / float(1024**3),
    }


def _required_string(payload: dict[str, object], key: str) -> str:
    """Read one required non-empty string."""

    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"request field {key!r} must be a non-empty string")
    return value


def _required_absolute_path(
    payload: dict[str, object],
    key: str,
    *,
    must_exist: bool,
) -> Path:
    """Read one absolute worker path and optionally require an existing file."""

    path = Path(_required_string(payload, key))
    if not path.is_absolute():
        raise ValueError(f"request field {key!r} must be an absolute path")
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"request file is missing: {path}")
    return path


def _required_positive_int(payload: dict[str, object], key: str) -> int:
    """Read one required positive integer."""

    value = payload.get(key)
    if type(value) is not int or value < 1:
        raise ValueError(f"request field {key!r} must be a positive integer")
    return value


def _required_nonnegative_int(payload: dict[str, object], key: str) -> int:
    """Read one required nonnegative integer."""

    value = payload.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"request field {key!r} must be a nonnegative integer")
    return value


def main() -> int:
    """Load once, then process newline-delimited requests until shutdown."""

    args = _parse_args()
    try:
        pipeline, torch_module, model_runtime = _load_pipeline(args)
    except Exception as error:  # noqa: BLE001 - startup failure must reach parent
        _write_json_atomic(
            args.ready_path,
            {
                "status": "error",
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        return 1
    _write_json_atomic(
        args.ready_path,
        {
            "status": "ready",
            "schema_version": "qwen_image_2_1/worker_ready/v1",
            "model_runtime": model_runtime,
        },
    )
    for line in sys.stdin:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            request = json.loads(stripped)
            if not isinstance(request, dict):
                raise ValueError("worker request must be a JSON object")
            if request.get("command") == "shutdown":
                return 0
            response_path = _required_absolute_path(
                request,
                "response_path",
                must_exist=False,
            )
            try:
                response = _process_request(
                    request,
                    args=args,
                    pipeline=pipeline,
                    torch_module=torch_module,
                )
            except Exception as error:  # noqa: BLE001 - isolate per-request failure
                response = {
                    "request_id": request.get("request_id"),
                    "status": "error",
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                }
            _write_json_atomic(response_path, response)
        except Exception:  # noqa: BLE001 - malformed request has no safe response path
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
