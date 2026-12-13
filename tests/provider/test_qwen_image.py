"""Tests for the persistent local Qwen-Image-2.1 provider."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from provider.qwen_image import QwenImageCompleter, QwenImageConfig


def test_qwen_config_is_strict_portable_and_defaults_to_first_gpu() -> None:
    """Pin model identity and colocate Qwen with the gated GPU-0 B1 worker."""

    config = QwenImageConfig.from_mapping({"num_inference_steps": 24})
    payload = config.to_dict()

    assert payload["model_id"] == "Qwen/Qwen-Image-2.1"
    assert payload["num_inference_steps"] == 24
    assert payload["cuda_visible_devices"] == "0"
    assert all(
        not Path(value).is_absolute()
        for key, value in payload.items()
        if key.endswith(("root", "python", "script", "manifest"))
    )

    with pytest.raises(ValueError, match="unknown qwen_image config fields"):
        QwenImageConfig.from_mapping({"unknown": True})
    with pytest.raises(ValueError, match="exactly one visible GPU"):
        QwenImageConfig(cuda_visible_devices="0,1")


def test_completer_writes_one_worker_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Send exact image dimensions and return the worker's generated image."""

    reference = tmp_path / "reference.png"
    Image.new("RGB", (12, 9), (1, 2, 3)).save(reference)
    stdin = io.StringIO()
    process = SimpleNamespace(stdin=stdin)
    completer = QwenImageCompleter(QwenImageConfig(device="cpu"))
    completer._control_dir = tempfile.TemporaryDirectory(  # noqa: SLF001
        prefix="test-qwen-image-"
    )
    monkeypatch.setattr(completer, "_ensure_worker", lambda: process)

    def respond(
        _process: object,
        response_path: Path,
        **_kwargs: object,
    ) -> dict[str, object]:
        request_id = response_path.stem.removeprefix("response-")
        output_path = response_path.with_name(f"output-{request_id}.png")
        Image.new("RGB", (12, 9), (4, 5, 6)).save(output_path)
        return {
            "status": "complete",
            "request_id": request_id,
            "result": {"diagnostics": {"peak_reserved_gib": 40.0}},
        }

    monkeypatch.setattr(completer, "_wait_for_response", respond)

    result = completer.complete(prompt="complete the room", reference_path=reference)
    request = json.loads(stdin.getvalue())

    assert request["width"] == 12
    assert request["height"] == 9
    assert request["seed"] == 42
    assert result.image.size == (12, 9)
    assert result.image.getpixel((0, 0)) == (4, 5, 6)
    assert result.diagnostics["peak_reserved_gib"] == 40.0
    completer._control_dir.cleanup()  # noqa: SLF001
    completer._control_dir = None  # noqa: SLF001


def test_completer_emits_worker_peak_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Promote Qwen worker timing and CUDA peaks into provider telemetry."""

    events: list[tuple[str, dict[str, object]]] = []
    result = SimpleNamespace(
        diagnostics={
            "elapsed_seconds": 4.5,
            "cuda_peak_allocated_gib": 31.0,
            "cuda_peak_reserved_gib": 34.0,
        }
    )
    completer = QwenImageCompleter(QwenImageConfig(device="cpu"))
    monkeypatch.setattr(
        completer,
        "_complete_unobserved",
        lambda **kwargs: (result, kwargs["queued_at"]),
    )
    monkeypatch.setattr(
        "provider.qwen_image.emit_provider_event",
        lambda event, **fields: events.append((event, fields)),
    )

    assert (
        completer.complete(prompt="complete", reference_path=Path("unused.png"))
        is result
    )

    completed = events[-1]
    assert completed[0] == "provider_execution_completed"
    assert events[0][0] == "provider_execution_queued"
    assert completed[1]["queue_wait_seconds"] == 0.0
    assert completed[1]["worker_elapsed_seconds"] == 4.5
    assert completed[1]["cuda_peak_allocated_gib"] == 31.0
    assert completed[1]["cuda_peak_reserved_gib"] == 34.0
