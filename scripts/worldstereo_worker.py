"""Persistent single-GPU WorldStereo inference worker.

This script runs inside WorldStereo's isolated virtual environment. Requests are
JSON objects on stdin; each response is written atomically to the requested path
so upstream model logs may continue using stdout and stderr.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any

from PIL import Image


class _SingleEntryCache:
    """Keep only the most recently used GPU conditioning tensor."""

    def __init__(self) -> None:
        self._key: str | None = None
        self._value: Any = None

    def get(self, key: str) -> Any | None:
        """Return the cached value only when the complete content key matches."""

        if key != self._key:
            return None
        return self._value

    def put(self, key: str, value: Any) -> None:
        """Replace the previous entry without forcing a CUDA allocator flush."""

        self._key = key
        self._value = value


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument(
        "--model-type",
        choices=("worldstereo-memory", "worldstereo-memory-dmd"),
        required=True,
    )
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "fa2", "fa3", "sdpa"),
        default="sdpa",
    )
    parser.add_argument(
        "--sdpa-backend",
        choices=("auto", "cudnn", "efficient", "flash", "math"),
        default="auto",
    )
    parser.add_argument(
        "--ssm-optimization",
        choices=("none", "elementwise"),
        default="none",
    )
    parser.add_argument("--compile-transformer", action="store_true")
    parser.add_argument("--compile-text-encoder", action="store_true")
    parser.add_argument(
        "--no-compile-vae",
        action="store_false",
        dest="compile_vae",
    )
    parser.set_defaults(compile_vae=False)
    parser.add_argument("--allow-tf32", action="store_true")
    parser.add_argument("--cudnn-benchmark", action="store_true")
    parser.add_argument("--physical-device-label", required=True)
    parser.add_argument("--max-references", type=int, default=8)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--ready-path", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


class _Runtime:
    """Own one loaded WorldStereo model and its single-process distributed state."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._dist_init_file: tempfile._TemporaryFileWrapper[bytes] | None = None
        self.source_root = args.source_root.resolve()
        sys.path.insert(0, str(self.source_root))
        if args.local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        import torch
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from transformers import AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("WorldStereo requires a visible CUDA device")
        self.torch = torch
        self.dist = dist
        self.device = torch.device("cuda", 0)
        torch.cuda.set_device(self.device)
        math_diagnostics = _configure_h200_runtime(
            torch,
            allow_tf32=args.allow_tf32,
            cudnn_benchmark=args.cudnn_benchmark,
        )
        attention_diagnostics = _prepare_attention_backend(
            args.attention_backend,
            torch=torch,
        )
        if not dist.is_initialized():
            self._dist_init_file = tempfile.NamedTemporaryFile(
                prefix="worldstereo-dist-",
                delete=False,
            )
            self._dist_init_file.close()
            dist.init_process_group(
                backend="cpu:gloo,cuda:nccl",
                init_method=f"file://{self._dist_init_file.name}",
                rank=0,
                world_size=1,
            )
        elif dist.get_world_size() != 1 or dist.get_rank() != 0:
            raise RuntimeError("WorldStereo worker requires a rank-0 world of size one")
        self.device_mesh = init_device_mesh(
            "cuda",
            (1, 1),
            mesh_dim_names=("rep", "shard"),
        )

        original_tokenizer_loader = AutoTokenizer.from_pretrained

        def _load_t5_tokenizer(*loader_args: Any, **loader_kwargs: Any) -> Any:
            loader_kwargs.setdefault("tokenizer_type", "t5")
            return original_tokenizer_loader(*loader_args, **loader_kwargs)

        AutoTokenizer.from_pretrained = _load_t5_tokenizer
        from models.worldstereo_wrapper import WorldStereo
        from src.sp_utils.parallel_states import initialize_parallel_state

        initialize_parallel_state(sp=1)
        torch.set_default_dtype(torch.float32)
        _set_seed(torch, 1024)
        self.model = WorldStereo.from_pretrained(
            str(args.checkpoint_root.resolve()),
            subfolder=args.model_type,
            local_files_only=args.local_files_only,
            sp_world_size=1,
            fsdp=False,
            device_mesh=self.device_mesh,
            device=self.device,
        )
        selected_attention = _selected_attention_backend()
        requested_attention = str(attention_diagnostics["attention_backend_requested"])
        if requested_attention != "auto" and selected_attention != requested_attention:
            raise RuntimeError(
                "WorldStereo attention backend mismatch: requested "
                f"{requested_attention}, selected {selected_attention}"
            )
        ssm_diagnostics = _configure_ssm_runtime(
            self.model,
            optimization=args.ssm_optimization,
        )
        self.runtime_diagnostics = {
            **math_diagnostics,
            **attention_diagnostics,
            "attention_backend": selected_attention,
            **ssm_diagnostics,
            **_configure_auxiliary_runtime(
                self.model,
                compile_text_encoder=args.compile_text_encoder,
                compile_vae=args.compile_vae,
                torch=torch,
            ),
            **_configure_transformer_runtime(
                self.model,
                compile_transformer=args.compile_transformer,
                torch=torch,
            ),
        }
        self._prompt_embedding_cache = _SingleEntryCache()
        self._image_embedding_cache = _SingleEntryCache()
        self._reference_latent_cache = _SingleEntryCache()
        self._text_encoder_offloaded = False
        dist.barrier()

    def close(self) -> None:
        """Release process-group and temporary rendezvous resources."""

        if self.dist.is_initialized():
            self.dist.destroy_process_group()
        if self._dist_init_file is not None:
            Path(self._dist_init_file.name).unlink(missing_ok=True)
            self._dist_init_file = None

    def generate(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run one target trajectory and return absolute output paths."""

        torch = self.torch
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.monotonic()
        prepared: dict[str, Any] | None = None
        pipeline_kwargs: dict[str, Any] | None = None
        output_batch: Any = None
        cache_diagnostics: dict[str, object] = {}
        phase_diagnostics: dict[str, float] = {}
        try:
            preparation_started = time.monotonic()
            with torch.inference_mode():
                prepared = self._prepare_request(request)
            phase_diagnostics["preparation_seconds"] = (
                time.monotonic() - preparation_started
            )
            self.dist.barrier()
            pipeline_kwargs = self._pipeline_kwargs(prepared)
            if torch.cuda.is_bf16_supported():
                autocast_dtype = torch.bfloat16
            elif torch.cuda.get_device_capability(self.device)[0] >= 7:
                autocast_dtype = torch.float16
            else:
                autocast_dtype = None
            pipeline_started = time.monotonic()
            with (
                torch.inference_mode(),
                torch.autocast(
                    "cuda",
                    dtype=autocast_dtype,
                    enabled=autocast_dtype is not None,
                ),
                _sdpa_kernel_policy(torch, self.args.sdpa_backend),
            ):
                self._apply_prompt_embedding_cache(
                    pipeline_kwargs,
                    diagnostics=cache_diagnostics,
                )
                with self._reuse_visual_conditioning(
                    pipeline_kwargs,
                    prepared=prepared,
                    diagnostics=cache_diagnostics,
                ):
                    output_batch = self.model.pipeline(**pipeline_kwargs).frames
            if not torch.is_tensor(output_batch) or output_batch.ndim != 5:
                raise RuntimeError(
                    "WorldStereo batch output must be a [batch,frames,channels,height,width] tensor"
                )
            if output_batch.shape[0] != 1:
                raise RuntimeError(
                    "WorldStereo B1 output count mismatch: expected 1, got "
                    f"{output_batch.shape[0]}"
                )
            self.dist.barrier()
            torch.cuda.synchronize(self.device)
            phase_diagnostics["pipeline_seconds"] = time.monotonic() - pipeline_started
            shared_diagnostics = dict(self.runtime_diagnostics)
            shared_diagnostics.update(_cuda_diagnostics(torch, self.device))
            shared_diagnostics.update(cache_diagnostics)
            shared_diagnostics.update(phase_diagnostics)
            shared_diagnostics.update(
                {
                    "worker_batch_size": 1,
                    "worker_physical_device": self.args.physical_device_label,
                }
            )
            return self._persist_result(
                prepared,
                output_batch[0],
                shared_diagnostics=shared_diagnostics,
                request_started=started,
            )
        finally:
            del pipeline_kwargs, output_batch, prepared

    def _prepare_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Load one scene and persist its exact reference selection."""

        torch = self.torch
        scene_path = Path(_required_string(request, "scene_path")).resolve()
        output_path = Path(_required_string(request, "output_path")).resolve()
        seed = request.get("seed")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not scene_path.is_dir():
            raise FileNotFoundError(f"scene path does not exist: {scene_path}")
        output_path.mkdir(parents=True, exist_ok=True)
        view_id = "target_view"
        traj_id = "traj0"
        result_dir = output_path / view_id / traj_id
        memory_dir = result_dir / "memory_inputs"
        memory_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad():
            camera_payload = _load_json(scene_path / view_id / traj_id / "camera.json")
            tar_w2cs = torch.tensor(
                camera_payload["extrinsic"],
                dtype=torch.float32,
                device=self.device,
            )
            retrieval = _retrieve_references(
                scene_path,
                tar_w2cs,
                max_references=self.args.max_references,
            )
            retrieved_frames = retrieval["frames"]
            ref_index = retrieval["anchor_indices"]
            ref_index_dict = retrieval["assignments"]
            ref_w2cs = retrieval["world_to_camera"]
            memory_indices = retrieval["memory_indices"]

        reference_video_path = memory_dir / f"{self.args.model_type}.mp4"
        reference_selection_path = memory_dir / f"{self.args.model_type}_ref_index.json"
        reference_camera_path = memory_dir / f"{self.args.model_type}_ref_w2cs.json"
        _save_video(
            retrieved_frames,
            reference_video_path,
            fps=self.args.fps,
        )
        _write_json_atomic(
            reference_selection_path,
            {
                "schema_version": "worldstereo/reference_selection/v1",
                "reference_count": int(retrieved_frames.shape[0]),
                "memory_bank_indices": [int(value) for value in memory_indices],
                "target_assignments": ref_index_dict,
            },
        )
        _write_json_atomic(
            reference_camera_path,
            ref_w2cs.detach().cpu().numpy().tolist(),
        )
        self.dist.barrier()

        metadata = _load_worldstereo_inputs(
            cfg=self.model.cfg,
            scene_path=scene_path,
            output_path=output_path,
            view_id=view_id,
            traj_id=traj_id,
            device=self.device,
            ref_index=ref_index,
            reference_w2cs=ref_w2cs,
            model_type=self.args.model_type,
        )
        return {
            "seed": seed,
            "output_path": output_path,
            "result_dir": result_dir,
            "reference_video_path": reference_video_path,
            "reference_selection_path": reference_selection_path,
            "reference_camera_path": reference_camera_path,
            "reference_count": int(retrieved_frames.shape[0]),
            "image_cache_key": _pil_image_sha256(metadata["image"]),
            "reference_cache_key": _reference_conditioning_key(
                reference_video_path,
                width=int(metadata["width"]),
                height=int(metadata["height"]),
            ),
            "metadata": metadata,
        }

    def _pipeline_kwargs(
        self,
        prepared: dict[str, Any],
    ) -> dict[str, Any]:
        """Build the original single-scene WorldStereo pipeline arguments."""

        torch = self.torch
        metadata = prepared["metadata"]
        pipeline_kwargs = {
            key: value for key, value in metadata.items() if value is not None
        }
        pipeline_kwargs.update(
            negative_prompt=self.model.cfg.get("negative_prompt", ""),
            generator=torch.Generator(device=self.device).manual_seed(
                int(prepared["seed"])
            ),
            output_type="pt",
            latent_cond_mode=self.model.cfg.latent_cond_mode,
        )
        if self.args.model_type == "worldstereo-memory-dmd":
            pipeline_kwargs["mode"] = "test"
        else:
            pipeline_kwargs["guidance_scale"] = 5.0
        return pipeline_kwargs

    def _apply_prompt_embedding_cache(
        self,
        pipeline_kwargs: dict[str, Any],
        *,
        diagnostics: dict[str, object],
    ) -> None:
        """Reuse the fixed target-view T5 embedding and offload T5 between calls."""

        pipeline = self.model.pipeline
        prompt = pipeline_kwargs.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("WorldStereo prompt cache requires a non-empty prompt")
        negative_prompt = pipeline_kwargs.get("negative_prompt")
        if negative_prompt is not None and not isinstance(negative_prompt, str):
            raise TypeError("WorldStereo negative prompt must be a string or None")
        max_sequence_length = int(pipeline_kwargs.get("max_sequence_length", 512))
        classifier_free_guidance = self.args.model_type == "worldstereo-memory"
        cache_key = _text_conditioning_key(
            prompt,
            negative_prompt=negative_prompt,
            classifier_free_guidance=classifier_free_guidance,
            max_sequence_length=max_sequence_length,
        )
        cached = self._prompt_embedding_cache.get(cache_key)
        cache_hit = cached is not None
        if cached is None:
            self._restore_text_encoder()
            prompt_embeds, negative_prompt_embeds = pipeline.encode_prompt(
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=classifier_free_guidance,
                num_videos_per_prompt=int(
                    pipeline_kwargs.get("num_videos_per_prompt", 1)
                ),
                max_sequence_length=max_sequence_length,
                device=self.device,
            )
            if classifier_free_guidance != (negative_prompt_embeds is not None):
                raise RuntimeError(
                    "WorldStereo prompt encoding returned inconsistent "
                    "classifier-free guidance embeddings"
                )
            cached = (
                prompt_embeds.detach(),
                (
                    negative_prompt_embeds.detach()
                    if negative_prompt_embeds is not None
                    else None
                ),
            )
            self._prompt_embedding_cache.put(cache_key, cached)
            self._offload_text_encoder()
        prompt_embeds, negative_prompt_embeds = cached
        pipeline_kwargs["prompt"] = None
        pipeline_kwargs["negative_prompt"] = None
        pipeline_kwargs["prompt_embeds"] = prompt_embeds
        pipeline_kwargs["negative_prompt_embeds"] = negative_prompt_embeds
        diagnostics.update(
            {
                "prompt_embedding_cache_hit": cache_hit,
                "prompt_embedding_cache_entries": 1,
                "text_encoder_offloaded": self._text_encoder_offloaded,
            }
        )

    def _restore_text_encoder(self) -> None:
        """Move T5 back only when a genuinely new prompt must be encoded."""

        if not self._text_encoder_offloaded:
            return
        self.model.pipeline.text_encoder.to(device=self.device)
        self._text_encoder_offloaded = False

    def _offload_text_encoder(self) -> None:
        """Keep the fixed embedding on GPU while moving the unused T5 to CPU."""

        if self._text_encoder_offloaded:
            return
        self.model.pipeline.text_encoder.to(device="cpu")
        self._text_encoder_offloaded = True
        gc.collect()
        self.torch.cuda.empty_cache()

    @contextmanager
    def _reuse_visual_conditioning(
        self,
        pipeline_kwargs: dict[str, Any],
        *,
        prepared: dict[str, Any],
        diagnostics: dict[str, object],
    ) -> Iterator[None]:
        """Cache CLIP and reference VAE outputs without changing pipeline math."""

        pipeline = self.model.pipeline
        original_encode_image = pipeline.encode_image
        had_instance_encode_image = "encode_image" in vars(pipeline)
        previous_instance_encode_image = vars(pipeline).get("encode_image")
        pipeline_call_globals = type(pipeline).__call__.__globals__
        original_keyframe_encode = pipeline_call_globals.get("keyframe_vae_encode")
        if not callable(original_keyframe_encode):
            raise RuntimeError(
                "WorldStereo pipeline does not expose keyframe_vae_encode"
            )

        image_key = str(prepared["image_cache_key"])
        reference_key = str(prepared["reference_cache_key"])
        reference_video = pipeline_kwargs.get("reference_video")
        if reference_video is None:
            raise ValueError("WorldStereo reference video must not be empty")
        reference_shape = tuple(reference_video.shape)
        image_cache_hit = self._image_embedding_cache.get(image_key) is not None
        reference_cache_hit = (
            self._reference_latent_cache.get(reference_key) is not None
        )

        def encode_image_cached(image: Any, device: Any = None) -> Any:
            cached = self._image_embedding_cache.get(image_key)
            if cached is not None:
                return cached
            encoded = original_encode_image(image, device)
            self._image_embedding_cache.put(image_key, encoded.detach())
            return encoded

        def keyframe_vae_encode_cached(
            vae: Any,
            video: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            is_reference = video is reference_video or (
                getattr(video, "ndim", None) == 5
                and tuple(video.shape) == reference_shape
                and reference_shape[2] <= self.args.max_references
            )
            if not is_reference:
                return original_keyframe_encode(vae, video, *args, **kwargs)
            cached = self._reference_latent_cache.get(reference_key)
            if cached is not None:
                return cached
            encoded = original_keyframe_encode(vae, video, *args, **kwargs)
            self._reference_latent_cache.put(reference_key, encoded.detach())
            return encoded

        pipeline.encode_image = encode_image_cached
        pipeline_call_globals["keyframe_vae_encode"] = keyframe_vae_encode_cached
        diagnostics.update(
            {
                "image_embedding_cache_hit": image_cache_hit,
                "reference_latent_cache_hit": reference_cache_hit,
                "visual_conditioning_cache_entries": {
                    "image_embedding": 1,
                    "reference_latent": 1,
                },
            }
        )
        try:
            yield
        finally:
            if had_instance_encode_image:
                pipeline.encode_image = previous_instance_encode_image
            else:
                delattr(pipeline, "encode_image")
            pipeline_call_globals["keyframe_vae_encode"] = original_keyframe_encode

    def _persist_result(
        self,
        prepared: dict[str, Any],
        output: Any,
        *,
        shared_diagnostics: dict[str, Any],
        request_started: float,
    ) -> dict[str, Any]:
        """Persist one B1 result using the established artifact layout."""

        metadata = prepared["metadata"]
        expected_width = int(metadata["width"])
        expected_height = int(metadata["height"])
        transfer_started = time.monotonic()
        frames = (
            output.detach()
            .to(device="cpu", dtype=self.torch.float32)
            .permute(0, 2, 3, 1)
            .numpy()
        )
        output_transfer_seconds = time.monotonic() - transfer_started
        if frames.shape[1:3] != (expected_height, expected_width):
            raise RuntimeError(
                "WorldStereo output size mismatch: expected "
                f"{expected_width}x{expected_height}, "
                f"got {frames.shape[2]}x{frames.shape[1]}"
            )
        result_dir = prepared["result_dir"]
        output_path = prepared["output_path"]
        generated_video_path = result_dir / f"{self.args.model_type}_result.mp4"
        video_started = time.monotonic()
        _save_video(frames, generated_video_path, fps=self.args.fps)
        video_encode_seconds = time.monotonic() - video_started
        final_frame = (frames[-1].clip(0.0, 1.0) * 255.0).astype("uint8")
        final_frame_path = result_dir / "final_frame.png"
        Image.fromarray(final_frame, mode="RGB").save(final_frame_path)
        diagnostics = dict(shared_diagnostics)
        diagnostics.update(
            {
                "generated_frame_count": int(frames.shape[0]),
                "generated_image_size": [int(frames.shape[2]), int(frames.shape[1])],
                "reference_count": prepared["reference_count"],
                "seed": prepared["seed"],
                "output_transfer_seconds": output_transfer_seconds,
                "video_encode_seconds": video_encode_seconds,
                "elapsed_seconds": time.monotonic() - request_started,
            }
        )
        runtime_manifest_path = result_dir / "runtime_manifest.json"
        _write_json_atomic(
            runtime_manifest_path,
            {
                "schema_version": "worldstereo/runtime_result/v1",
                "model_type": self.args.model_type,
                "local_files_only": self.args.local_files_only,
                "diagnostics": diagnostics,
                "artifacts": {
                    "generated_video": generated_video_path.relative_to(
                        output_path
                    ).as_posix(),
                    "final_frame": final_frame_path.relative_to(output_path).as_posix(),
                    "reference_video": prepared["reference_video_path"]
                    .relative_to(output_path)
                    .as_posix(),
                    "reference_selection": prepared["reference_selection_path"]
                    .relative_to(output_path)
                    .as_posix(),
                    "reference_camera": prepared["reference_camera_path"]
                    .relative_to(output_path)
                    .as_posix(),
                },
            },
        )
        return {
            "generated_video": str(generated_video_path),
            "final_frame": str(final_frame_path),
            "reference_video": str(prepared["reference_video_path"]),
            "reference_selection": str(prepared["reference_selection_path"]),
            "reference_camera": str(prepared["reference_camera_path"]),
            "runtime_manifest": str(runtime_manifest_path),
            "diagnostics": diagnostics,
        }


def _retrieve_references(
    scene_path: Path,
    target_w2cs: Any,
    *,
    max_references: int,
) -> dict[str, Any]:
    """Select camera-nearest references while guaranteeing full source coverage."""

    import numpy as np
    import torch

    camera_payload = _load_json(scene_path / "pano_bank/cameras.json")
    image_paths = sorted((scene_path / "pano_bank/images").glob("*.png"))
    if not image_paths:
        raise ValueError("WorldStereo panorama bank contains no reference images")
    if len(image_paths) > max_references:
        raise ValueError(
            f"WorldStereo reference count {len(image_paths)} exceeds "
            f"max_references={max_references}"
        )
    reference_images: list[np.ndarray] = []
    reference_w2cs: list[np.ndarray] = []
    for image_path in image_paths:
        key = image_path.stem
        camera = camera_payload.get(key)
        if not isinstance(camera, dict):
            raise ValueError(f"reference camera is missing for {key}")
        world_to_camera = np.asarray(camera.get("extrinsic"), dtype=np.float64)
        if world_to_camera.shape != (4, 4) or not np.isfinite(world_to_camera).all():
            raise ValueError(f"reference camera {key} must be a finite 4x4 matrix")
        with Image.open(image_path) as image:
            reference_images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
        reference_w2cs.append(world_to_camera)

    targets = target_w2cs.detach().cpu().numpy().astype(np.float64, copy=False)
    if targets.shape[0] < 2:
        raise ValueError("WorldStereo trajectory requires at least two cameras")
    references = np.stack(reference_w2cs)
    target_c2ws = np.linalg.inv(targets[1:])
    reference_c2ws = np.linalg.inv(references)
    target_positions = target_c2ws[:, :3, 3]
    reference_positions = reference_c2ws[:, :3, 3]
    target_forward = target_c2ws[:, :3, 2]
    reference_forward = reference_c2ws[:, :3, 2]
    combined_positions = np.concatenate((target_positions, reference_positions), axis=0)
    lower = np.percentile(combined_positions, 5.0, axis=0)
    upper = np.percentile(combined_positions, 95.0, axis=0)
    scene_scale = max(float(np.linalg.norm(upper - lower)), 1e-6)
    cosine = np.clip(target_forward @ reference_forward.T, -1.0, 1.0)
    angles = np.degrees(np.arccos(cosine))
    distances = np.linalg.norm(
        target_positions[:, None, :] - reference_positions[None, :, :],
        axis=2,
    )
    scores = angles / 180.0 + 0.25 * distances / scene_scale
    chosen = np.argmin(scores, axis=1).astype(np.int64)

    counts = np.bincount(chosen, minlength=len(reference_images))
    for missing_index in np.flatnonzero(counts == 0):
        replaceable = np.flatnonzero(counts[chosen] > 1)
        if replaceable.size == 0:
            raise RuntimeError("cannot allocate every reference to the trajectory")
        position = int(replaceable[np.argmin(scores[replaceable, missing_index])])
        counts[chosen[position]] -= 1
        chosen[position] = missing_index
        counts[missing_index] += 1

    selected_indices: list[int] = []
    anchor_positions: list[int] = []
    for position, reference_index in enumerate(chosen.tolist()):
        if reference_index not in selected_indices:
            selected_indices.append(reference_index)
            anchor_positions.append(position)
    assignments: dict[int, dict[str, Any]] = {}
    for compact_index, (reference_index, anchor_position) in enumerate(
        zip(selected_indices, anchor_positions, strict=True)
    ):
        target_frames = {
            str(position + 1): {
                "score": float(scores[position, reference_index]),
                "angle_diff": float(angles[position, reference_index]),
            }
            for position in np.flatnonzero(chosen == reference_index).tolist()
        }
        assignments[compact_index] = {
            "target_anchor_index": anchor_position,
            "target_frames": target_frames,
            "memory_bank_index": reference_index,
        }
    return {
        "frames": np.stack(
            [reference_images[index] for index in selected_indices],
            axis=0,
        ),
        "anchor_indices": torch.tensor(anchor_positions, dtype=torch.long),
        "assignments": assignments,
        "world_to_camera": target_w2cs.new_tensor(references[selected_indices]),
        "memory_indices": selected_indices,
    }


def _load_worldstereo_inputs(
    *,
    cfg: Any,
    scene_path: Path,
    output_path: Path,
    view_id: str,
    traj_id: str,
    device: Any,
    ref_index: Any,
    reference_w2cs: Any,
    model_type: str,
) -> dict[str, Any]:
    """Build official WorldStereo panorama tensors without single-view imports."""

    import einops
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from torchvision import transforms

    from models.camera import (
        get_camera_embedding,
        matrix_to_quaternion,
        unified_camera_normalization,
    )

    trajectory_dir = scene_path / view_id / traj_id
    result_dir = output_path / view_id / traj_id
    with Image.open(scene_path / view_id / "start_frame.png") as image:
        start_image = image.convert("RGB").copy()
    origin_width, origin_height = start_image.size
    height, width = _validate_scene_size(origin_height, origin_width)
    image_tensor = transforms.ToTensor()(start_image) * 2.0 - 1.0

    render_frames = _load_video(trajectory_dir / "render.mp4")
    render_video = torch.stack(
        [transforms.ToTensor()(frame) for frame in render_frames],
        dim=0,
    )
    render_video = render_video * 2.0 - 1.0
    render_video = functional.interpolate(
        render_video,
        size=(height, width),
        mode="bicubic",
    )[None]
    render_video[0, 0] = image_tensor
    render_video = torch.clip(render_video, -1.0, 1.0)

    mask_frames = _load_video(trajectory_dir / "render_mask.mp4")
    render_mask = torch.stack(
        [transforms.ToTensor()(frame) for frame in mask_frames],
        dim=0,
    )[:, 0:1]
    render_mask = functional.interpolate(
        render_mask,
        size=(height, width),
        mode="nearest",
    )[None]
    render_video = einops.rearrange(render_video, "b f c h w -> b c f h w")
    render_mask = einops.rearrange(render_mask, "b f c h w -> b c f h w")
    render_mask = (render_mask >= 0.5).to(render_mask.dtype)
    if render_video.shape[2] > cfg.nframe:
        indices = np.linspace(0, render_video.shape[2] - 1, cfg.nframe, dtype=int)
        render_video = render_video[:, :, indices]
        render_mask = render_mask[:, :, indices]

    camera_payload = _load_json(trajectory_dir / "camera.json")
    world_to_camera = torch.tensor(
        camera_payload["extrinsic"],
        dtype=torch.float32,
        device=device,
    )
    intrinsic = torch.tensor(
        camera_payload["intrinsic"],
        dtype=torch.float32,
        device=device,
    )
    intrinsic[:, 0, :] = intrinsic[:, 0, :] / origin_width * width
    intrinsic[:, 1, :] = intrinsic[:, 1, :] / origin_height * height
    if world_to_camera.shape[0] > cfg.nframe:
        indices = np.linspace(
            0,
            world_to_camera.shape[0] - 1,
            cfg.nframe,
            dtype=int,
        )
        world_to_camera = world_to_camera[indices]
        intrinsic = intrinsic[indices]
    camera_embedding = get_camera_embedding(
        intrinsic,
        world_to_camera,
        intrinsic.shape[0],
        height,
        width,
        normalize=True,
        is_w2c=True,
    )

    if not torch.is_tensor(reference_w2cs) or reference_w2cs.ndim != 3:
        raise ValueError("reference_w2cs must be a rank-three tensor")
    reference_w2cs = reference_w2cs.to(device=device, dtype=torch.float32)
    normalized_w2cs, normalized_reference_w2cs = unified_camera_normalization(
        world_to_camera,
        reference_w2cs,
    )
    camera_qt = torch.cat(
        (
            matrix_to_quaternion(normalized_w2cs[:, :3, :3]),
            normalized_w2cs[:, :3, 3],
        ),
        dim=-1,
    ).unsqueeze(0)
    camera_qt_ref = torch.cat(
        (
            matrix_to_quaternion(normalized_reference_w2cs[:, :3, :3]),
            normalized_reference_w2cs[:, :3, 3],
        ),
        dim=-1,
    ).unsqueeze(0)

    reference_frames = _load_video(result_dir / "memory_inputs" / f"{model_type}.mp4")
    reference_video = torch.stack(
        [transforms.ToTensor()(frame) for frame in reference_frames],
        dim=0,
    )
    reference_video = reference_video * 2.0 - 1.0
    reference_video = functional.interpolate(
        reference_video,
        size=(height, width),
        mode="bicubic",
    )
    prompt_payload = _load_json(trajectory_dir / "traj_caption.json")
    prompt = prompt_payload.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("WorldStereo trajectory prompt must be non-empty")
    return {
        "image": start_image,
        "render_video": render_video.to(device),
        "render_mask": render_mask.to(device),
        "camera_qt": camera_qt.to(device),
        "camera_qt_ref": camera_qt_ref.to(device),
        "camera_embedding": camera_embedding.to(device),
        "extrinsics": world_to_camera.to(device),
        "intrinsics": intrinsic.to(device),
        "reference_video": einops.rearrange(
            reference_video[None],
            "b f c h w -> b c f h w",
        ).to(device),
        "ref_index": ref_index,
        "prompt": prompt,
        "width": width,
        "height": height,
    }


def _validate_scene_size(height: int, width: int) -> tuple[int, int]:
    """Keep the adapter's exact 4:3 size when it satisfies model constraints."""

    if width <= 0 or height <= 0:
        raise ValueError("WorldStereo scene dimensions must be positive")
    if width * 3 != height * 4:
        raise ValueError(
            f"WorldStereo scene must use a 4:3 canvas, got {width}x{height}"
        )
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(
            "WorldStereo scene dimensions must both be divisible by 16, got "
            f"{width}x{height}"
        )
    latent_cells = (width // 16) * (height // 16)
    if latent_cells % 8 != 0:
        raise ValueError(
            "WorldStereo latent grid area must be divisible by 8, got "
            f"{width // 16}x{height // 16}"
        )
    return height, width


def _save_video(path_frames: Any, path: Path, *, fps: int) -> None:
    """Persist RGB frames without codec-driven spatial resizing."""

    import imageio.v2 as imageio
    import numpy as np

    frames = np.asarray(path_frames)
    if frames.ndim != 4 or frames.shape[-1] not in {1, 3}:
        raise ValueError("video frames must have shape [frames,height,width,1|3]")
    if np.issubdtype(frames.dtype, np.floating):
        frames = (np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    if frames.shape[-1] == 1:
        frames = np.repeat(frames, 3, axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        macro_block_size=1,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)


def _load_video(path: Path) -> list[Any]:
    """Read one RGB MP4 as a complete ordered frame list."""

    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {path}")
    frames: list[Any] = []
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"video contains no frames: {path}")
    return frames


def _set_seed(torch: Any, seed: int) -> None:
    """Seed CPU, CUDA, NumPy, and Python random sources."""

    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _text_conditioning_key(
    prompt: str,
    *,
    negative_prompt: str | None,
    classifier_free_guidance: bool,
    max_sequence_length: int,
) -> str:
    """Bind a prompt embedding cache entry to exact text and token budget."""

    payload = (
        f"{max_sequence_length}\0{int(classifier_free_guidance)}\0"
        f"{prompt}\0{negative_prompt or ''}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pil_image_sha256(image: Any) -> str:
    """Hash exact decoded RGB pixels without another filesystem round trip."""

    if not isinstance(image, Image.Image):
        raise TypeError("image cache input must be a PIL image")
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"{rgb.width}x{rgb.height}\0RGB\0".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    """Hash one exact worker input using bounded host memory."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_conditioning_key(path: Path, *, width: int, height: int) -> str:
    """Bind cached reference latents to exact video bytes and VAE resolution."""

    payload = f"{width}x{height}\0{_file_sha256(path)}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _configure_h200_runtime(
    torch: Any,
    *,
    allow_tf32: bool,
    cudnn_benchmark: bool,
) -> dict[str, Any]:
    """Apply opt-in CUDA math policies and report their effective values."""

    capability = torch.cuda.get_device_capability()
    if allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    return {
        "cuda_compute_capability": [int(capability[0]), int(capability[1])],
        "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_tf32_enabled": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def _prepare_attention_backend(
    requested: str,
    *,
    torch: Any,
) -> dict[str, Any]:
    """Make the pinned WorldStereo import select the requested attention kernel."""

    import importlib

    capability = torch.cuda.get_device_capability()
    fa3_error: str | None = None
    if requested in {"auto", "fa3"} and capability[0] >= 9:
        try:
            interface = importlib.import_module("flash_attn_3.flash_attn_interface")
        except (ImportError, OSError) as error:
            fa3_error = f"{type(error).__name__}: {error}"
            if requested == "fa3":
                raise RuntimeError(
                    "FlashAttention 3 was requested but flash-attn-3 could not be "
                    "imported; the default WorldStereo setup only supports SDPA"
                ) from error
        else:
            sys.modules["flash_attn_interface"] = interface
    elif requested == "fa3":
        raise RuntimeError(
            "FlashAttention 3 requires a Hopper-class CUDA device for this runtime"
        )

    if requested in {"fa2", "sdpa"}:
        sys.modules["flash_attn_interface"] = None
    if requested == "sdpa":
        sys.modules["flash_attn"] = None

    return {
        "attention_backend_requested": requested,
        "flash_attention_3_import_error": fa3_error,
    }


def _selected_attention_backend() -> str:
    """Inspect the imported pinned WorldStereo module and name its actual backend."""

    from models import attention

    if not bool(getattr(attention, "FLASH_ATTN_AVAILABLE", False)):
        return "sdpa"
    implementation = getattr(attention, "flash_attn_func", None)
    module_name = str(getattr(implementation, "__module__", ""))
    if module_name == "flash_attn_interface" or module_name.startswith("flash_attn_3."):
        return "fa3"
    return "fa2"


def _configure_auxiliary_runtime(
    model: Any,
    *,
    compile_text_encoder: bool,
    compile_vae: bool,
    torch: Any,
) -> dict[str, Any]:
    """Keep or remove lazy compile wrappers around the auxiliary encoders."""

    pipeline = model.pipeline
    pipeline.text_encoder = _set_module_compilation(
        pipeline.text_encoder,
        enabled=compile_text_encoder,
        torch=torch,
    )
    pipeline.vae = _set_module_compilation(
        pipeline.vae,
        enabled=compile_vae,
        torch=torch,
    )
    return {
        "text_encoder_compiled": _is_compiled_module(pipeline.text_encoder),
        "vae_compiled": _is_compiled_module(pipeline.vae),
    }


def _configure_ssm_runtime(
    model: Any,
    *,
    optimization: str,
) -> dict[str, Any]:
    """Apply an explicitly requested sparse-spatial optimization."""

    if optimization == "none":
        return {"ssm_optimization": "none", "ssm_patched_blocks": 0}

    if __package__:
        from scripts.worldstereo_ssm_optimization import (  # noqa: PLC0415
            install_worldstereo_ssm_optimization,
        )
    else:
        from worldstereo_ssm_optimization import (  # noqa: PLC0415
            install_worldstereo_ssm_optimization,
        )

    patched_blocks = install_worldstereo_ssm_optimization(model, optimization)
    return {
        "ssm_optimization": optimization,
        "ssm_patched_blocks": patched_blocks,
    }


def _set_module_compilation(module: Any, *, enabled: bool, torch: Any) -> Any:
    """Return one module in the requested eager or lazy-compiled form."""

    compiled = _is_compiled_module(module)
    if enabled and not compiled:
        return torch.compile(module)
    if not enabled and compiled:
        return module._orig_mod
    return module


def _is_compiled_module(module: Any) -> bool:
    """Return whether torch.compile wrapped one module in OptimizedModule."""

    return callable(getattr(module, "_orig_mod", None))


@contextmanager
def _sdpa_kernel_policy(torch: Any, requested: str) -> Iterator[None]:
    """Prefer one PyTorch SDPA kernel while retaining safe fused fallbacks."""

    if requested == "auto":
        yield
        return

    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend_by_name = {
        "cudnn": getattr(SDPBackend, "CUDNN_ATTENTION", None),
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
    }
    preferred = backend_by_name[requested]
    if preferred is None:
        raise RuntimeError(
            f"PyTorch {torch.__version__} does not expose the {requested} SDPA backend"
        )
    if requested == "math":
        backends = [SDPBackend.MATH]
    else:
        candidates = [
            preferred,
            getattr(SDPBackend, "CUDNN_ATTENTION", None),
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        backends = []
        for backend in candidates:
            if backend is not None and backend not in backends:
                backends.append(backend)
    try:
        manager = sdpa_kernel(backends, set_priority=True)
    except TypeError:
        manager = sdpa_kernel(backends)
    with manager:
        yield


def _configure_transformer_runtime(
    model: Any,
    *,
    compile_transformer: bool,
    torch: Any,
) -> dict[str, Any]:
    """Apply the optional BF16 transformer compilation policy."""

    transformer = model.pipeline.transformer
    diagnostics: dict[str, Any] = {
        "precision": "bf16",
        "transformer_compiled": compile_transformer,
        "transformer_compile_mode": (
            "max-autotune-no-cudagraphs" if compile_transformer else None
        ),
    }
    if compile_transformer:
        transformer = torch.compile(
            transformer,
            mode="max-autotune-no-cudagraphs",
            fullgraph=False,
            dynamic=False,
        )
        model.pipeline.transformer = transformer
    return diagnostics


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _cuda_diagnostics(torch: Any, device: Any) -> dict[str, Any]:
    bytes_per_gib = 1024**3
    properties = torch.cuda.get_device_properties(device)
    return {
        "measurement": "pytorch_cuda_allocator",
        "device": str(device),
        "device_name": properties.name,
        "device_total_gib": round(properties.total_memory / bytes_per_gib, 3),
        "current_allocated_gib": round(
            torch.cuda.memory_allocated(device) / bytes_per_gib,
            3,
        ),
        "current_reserved_gib": round(
            torch.cuda.memory_reserved(device) / bytes_per_gib,
            3,
        ),
        "peak_allocated_gib": round(
            torch.cuda.max_memory_allocated(device) / bytes_per_gib,
            3,
        ),
        "peak_reserved_gib": round(
            torch.cuda.max_memory_reserved(device) / bytes_per_gib,
            3,
        ),
    }


def main() -> None:
    args = _parse_args()
    try:
        runtime = _Runtime(args)
    except Exception as error:
        _write_json_atomic(
            args.ready_path,
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    _write_json_atomic(
        args.ready_path,
        {
            "status": "ready",
            "pid": os.getpid(),
            "model_type": args.model_type,
            "runtime": runtime.runtime_diagnostics,
        },
    )
    try:
        for line in sys.stdin:
            response_path: Path | None = None
            request_id: object = None
            try:
                request = json.loads(line)
                if request == {"command": "shutdown"}:
                    break
                if not isinstance(request, dict):
                    raise ValueError("worker request must be a JSON object")
                request_id = request.get("request_id")
                response_path = Path(_required_string(request, "response_path"))
                if request.get("schema_version") != "worldstereo/worker_request/v1":
                    raise ValueError("unsupported WorldStereo worker request schema")
                result = runtime.generate(request)
                response = {
                    "status": "complete",
                    "request_id": request_id,
                    "result": result,
                }
            except Exception as error:
                response = {
                    "status": "failed",
                    "request_id": request_id,
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                }
                if response_path is None:
                    print(json.dumps(response, ensure_ascii=False), file=sys.stderr)
                    continue
            _write_json_atomic(response_path, response)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
