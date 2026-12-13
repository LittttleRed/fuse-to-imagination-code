"""Tests for WorldStereo worker-local conditioning caches."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from PIL import Image

from scripts.worldstereo_worker import (
    _Runtime,
    _SingleEntryCache,
    _pil_image_sha256,
    _text_conditioning_key,
)


_REFERENCE_ENCODE_CALLS = 0


def keyframe_vae_encode(_vae: object, video: Any, *_args: Any, **_kwargs: Any) -> Any:
    """Stand in for WorldStereo's module-level keyframe encoder."""

    global _REFERENCE_ENCODE_CALLS
    _REFERENCE_ENCODE_CALLS += 1
    return _FakeTensor(video.shape, value=f"latent-{_REFERENCE_ENCODE_CALLS}")


class _FakeTensor:
    """Minimal tensor protocol used by the worker cache wrappers."""

    def __init__(self, shape: tuple[int, ...], *, value: str) -> None:
        self.shape = shape
        self.ndim = len(shape)
        self.value = value

    def detach(self) -> _FakeTensor:
        """Match the tensor detach contract without allocating a copy."""

        return self


class _FakePipeline:
    """Expose the two model encoders intercepted by the runtime."""

    def __init__(self) -> None:
        self.image_encode_calls = 0

    def encode_image(self, _image: object, _device: object = None) -> _FakeTensor:
        """Return a distinct embedding for each real encoder invocation."""

        self.image_encode_calls += 1
        return _FakeTensor((1, 257, 1280), value=f"clip-{self.image_encode_calls}")

    def __call__(self, reference_video: _FakeTensor) -> tuple[Any, Any]:
        """Exercise the same module-global lookup used by WorldStereo."""

        image_embedding = self.encode_image(object(), "cuda")
        reference_latent = keyframe_vae_encode(object(), reference_video)
        return image_embedding, reference_latent


class _FakeTextEncoder:
    """Record CPU/GPU moves made by prompt-cache lifecycle management."""

    def __init__(self) -> None:
        self.moves: list[object] = []

    def to(self, *, device: object) -> _FakeTextEncoder:
        """Record one device move and preserve identity."""

        self.moves.append(device)
        return self


class _FakePromptPipeline:
    """Return deterministic prompt embeddings without importing torch."""

    def __init__(self) -> None:
        self.text_encoder = _FakeTextEncoder()
        self.encode_calls = 0

    def encode_prompt(self, **_kwargs: object) -> tuple[_FakeTensor, None]:
        """Return one embedding and no unused classifier-free embedding."""

        self.encode_calls += 1
        return _FakeTensor((1, 512, 4096), value="prompt"), None


class _FakeCuda:
    """Count allocator flushes without touching a CUDA runtime."""

    def __init__(self) -> None:
        self.empty_cache_calls = 0

    def empty_cache(self) -> None:
        """Record the one-time flush after T5 offload."""

        self.empty_cache_calls += 1


def test_single_entry_cache_replaces_only_on_put() -> None:
    """Keep one value and require an exact content key for reuse."""

    cache = _SingleEntryCache()
    first = object()
    second = object()

    assert cache.get("first") is None
    cache.put("first", first)
    assert cache.get("first") is first
    assert cache.get("second") is None
    cache.put("second", second)
    assert cache.get("first") is None
    assert cache.get("second") is second


def test_content_keys_bind_text_budget_and_exact_pixels() -> None:
    """Prevent cache reuse when text settings or decoded pixels differ."""

    assert _text_conditioning_key(
        "room",
        negative_prompt=None,
        classifier_free_guidance=False,
        max_sequence_length=512,
    ) != _text_conditioning_key(
        "room",
        negative_prompt=None,
        classifier_free_guidance=False,
        max_sequence_length=256,
    )
    assert _text_conditioning_key(
        "room",
        negative_prompt=None,
        classifier_free_guidance=False,
        max_sequence_length=512,
    ) != _text_conditioning_key(
        "hall",
        negative_prompt=None,
        classifier_free_guidance=False,
        max_sequence_length=512,
    )
    first = Image.new("RGB", (4, 3), (1, 2, 3))
    second = first.copy()
    second.putpixel((0, 0), (3, 2, 1))
    assert _pil_image_sha256(first) != _pil_image_sha256(second)


def test_visual_conditioning_cache_reuses_and_restores_encoders() -> None:
    """Reuse CLIP/reference tensors while restoring third-party methods."""

    global _REFERENCE_ENCODE_CALLS
    _REFERENCE_ENCODE_CALLS = 0
    runtime = object.__new__(_Runtime)
    pipeline = _FakePipeline()
    runtime.model = SimpleNamespace(pipeline=pipeline)
    runtime.args = SimpleNamespace(max_references=8)
    runtime._image_embedding_cache = _SingleEntryCache()
    runtime._reference_latent_cache = _SingleEntryCache()
    reference = _FakeTensor((1, 3, 4, 480, 640), value="reference")
    kwargs = {"reference_video": reference}
    prepared = {"image_cache_key": "image-a", "reference_cache_key": "refs-a"}
    original_global_encoder = keyframe_vae_encode

    first_diagnostics: dict[str, object] = {}
    with runtime._reuse_visual_conditioning(
        kwargs,
        prepared=prepared,
        diagnostics=first_diagnostics,
    ):
        first = pipeline(reference)

    second_diagnostics: dict[str, object] = {}
    with runtime._reuse_visual_conditioning(
        kwargs,
        prepared=prepared,
        diagnostics=second_diagnostics,
    ):
        second = pipeline(reference)

    assert first[0] is second[0]
    assert first[1] is second[1]
    assert pipeline.image_encode_calls == 1
    assert _REFERENCE_ENCODE_CALLS == 1
    assert first_diagnostics["image_embedding_cache_hit"] is False
    assert first_diagnostics["reference_latent_cache_hit"] is False
    assert second_diagnostics["image_embedding_cache_hit"] is True
    assert second_diagnostics["reference_latent_cache_hit"] is True
    assert keyframe_vae_encode is original_global_encoder
    assert "encode_image" not in vars(pipeline)


def test_prompt_cache_offloads_t5_and_reencodes_only_for_new_text() -> None:
    """Keep fixed prompt embeddings and make changed text an explicit miss."""

    runtime = object.__new__(_Runtime)
    pipeline = _FakePromptPipeline()
    cuda = _FakeCuda()
    runtime.model = SimpleNamespace(pipeline=pipeline)
    runtime.torch = SimpleNamespace(cuda=cuda)
    runtime.device = "cuda:0"
    runtime.args = SimpleNamespace(model_type="worldstereo-memory-dmd")
    runtime._prompt_embedding_cache = _SingleEntryCache()
    runtime._text_encoder_offloaded = False

    first = {"prompt": "fixed", "negative_prompt": "", "max_sequence_length": 512}
    first_diagnostics: dict[str, object] = {}
    runtime._apply_prompt_embedding_cache(first, diagnostics=first_diagnostics)
    first_embedding = first["prompt_embeds"]

    second = {"prompt": "fixed", "negative_prompt": "", "max_sequence_length": 512}
    second_diagnostics: dict[str, object] = {}
    runtime._apply_prompt_embedding_cache(second, diagnostics=second_diagnostics)

    changed = {"prompt": "changed", "negative_prompt": "", "max_sequence_length": 512}
    runtime._apply_prompt_embedding_cache(changed, diagnostics={})

    assert first["prompt"] is None
    assert second["prompt"] is None
    assert second["prompt_embeds"] is first_embedding
    assert pipeline.encode_calls == 2
    assert first_diagnostics["prompt_embedding_cache_hit"] is False
    assert second_diagnostics["prompt_embedding_cache_hit"] is True
    assert pipeline.text_encoder.moves == ["cpu", "cuda:0", "cpu"]
    assert cuda.empty_cache_calls == 2
