"""Process-local heavy resources shared by one resolved transform chain."""

from __future__ import annotations

from _thread import LockType
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from data.utils.artifact_store import LocalArtifactStore
from data.utils.json import canonical_json_text, normalize_json
from provider.execution import (
    DeviceExecutionGate,
    execution_memory_reservation_gib,
    normalized_torch_device_key,
    subprocess_cuda_device_key,
)
from provider.orient_anything import OrientAnythingConfig, OrientAnythingEstimator
from provider.qwen_image import QwenImageCompleter, QwenImageConfig
from provider.sam2 import SAM2BoxSegmenter, SAM2Config
from provider.vggt import VGGTConfig, VGGTReconstructor
from provider.worldstereo import WorldStereoConfig, WorldStereoRendererPool


@dataclass
class SpatialInterleaveRuntimeResources:
    """Own lazily created model providers for one recipe invocation."""

    _vggt: dict[VGGTConfig, VGGTReconstructor] = field(default_factory=dict)
    _sam2: dict[SAM2Config, SAM2BoxSegmenter] = field(default_factory=dict)
    _orient_anything: dict[OrientAnythingConfig, OrientAnythingEstimator] = field(
        default_factory=dict
    )
    _worldstereo: dict[WorldStereoConfig, WorldStereoRendererPool] = field(
        default_factory=dict
    )
    _qwen_image: dict[QwenImageConfig, QwenImageCompleter] = field(default_factory=dict)
    _device_gates: dict[str, DeviceExecutionGate] = field(default_factory=dict)
    _artifact_stores: dict[
        tuple[Path, str, str],
        LocalArtifactStore,
    ] = field(default_factory=dict)
    _artifact_manifest_locks: dict[Path, LockType] = field(default_factory=dict)

    def artifact_store(
        self,
        root: Path,
        *,
        uri_prefix: str,
        metadata: Mapping[str, object],
    ) -> LocalArtifactStore:
        """Share one manifest lock for every writer targeting the same root."""

        store_root = Path(root)
        normalized_metadata = normalize_json(metadata)
        if not isinstance(normalized_metadata, dict):
            raise TypeError("artifact metadata must be a JSON object")
        store_key = (
            store_root,
            uri_prefix,
            canonical_json_text(normalized_metadata),
        )
        store = self._artifact_stores.get(store_key)
        if store is None:
            manifest_lock = self._artifact_manifest_locks.get(store_root)
            if manifest_lock is None:
                manifest_lock = Lock()
                self._artifact_manifest_locks[store_root] = manifest_lock
            store = LocalArtifactStore(
                store_root,
                uri_prefix=uri_prefix,
                metadata=normalized_metadata,
                manifest_lock=manifest_lock,
            )
            self._artifact_stores[store_key] = store
            return store
        return store

    def vggt(self, config: VGGTConfig) -> VGGTReconstructor:
        """Return the sole VGGT reconstructor for one complete configuration."""

        provider = self._vggt.get(config)
        if provider is None:
            provider = VGGTReconstructor(
                config,
                execution_gate=self._device_gate(config.device, workload="vggt"),
            )
            self._vggt[config] = provider
        return provider

    def sam2(self, config: SAM2Config) -> SAM2BoxSegmenter:
        """Return the sole SAM2 segmenter for one complete configuration."""

        provider = self._sam2.get(config)
        if provider is None:
            provider = SAM2BoxSegmenter(
                config,
                execution_gate=self._device_gate(config.device, workload="sam2"),
            )
            self._sam2[config] = provider
        return provider

    def orient_anything(
        self,
        config: OrientAnythingConfig,
    ) -> OrientAnythingEstimator:
        """Return the sole orientation estimator for one configuration."""

        provider = self._orient_anything.get(config)
        if provider is None:
            provider = OrientAnythingEstimator(
                config,
                execution_gate=self._device_gate(
                    config.device,
                    workload="orient_anything",
                ),
            )
            self._orient_anything[config] = provider
        return provider

    def worldstereo(self, config: WorldStereoConfig) -> WorldStereoRendererPool:
        """Return one shared pool of persistent B1 WorldStereo workers."""

        provider = self._worldstereo.get(config)
        if provider is None:
            provider = WorldStereoRendererPool(
                config,
                execution_gates={
                    device: self._device_gate(
                        subprocess_cuda_device_key(device),
                        workload="worldstereo",
                    )
                    for device in config.worker_cuda_visible_devices
                },
            )
            self._worldstereo[config] = provider
        return provider

    def qwen_image(self, config: QwenImageConfig) -> QwenImageCompleter:
        """Return the sole persistent Qwen worker for one configuration."""

        provider = self._qwen_image.get(config)
        if provider is None:
            execution_gate = (
                self._device_gate(
                    subprocess_cuda_device_key(config.cuda_visible_devices),
                    workload="qwen_image",
                )
                if config.device == "cuda"
                else None
            )
            provider = QwenImageCompleter(config, execution_gate=execution_gate)
            self._qwen_image[config] = provider
        return provider

    def close(self) -> None:
        """Stop subprocess-backed resources owned by this invocation."""

        for renderer in self._worldstereo.values():
            renderer.close()
        for completer in self._qwen_image.values():
            completer.close()

    def _device_gate(self, device: str, *, workload: str) -> DeviceExecutionGate:
        """Return one weighted workload view over a shared device budget."""

        device_key = normalized_torch_device_key(device)
        root_gate = self._device_gates.get(device_key)
        if root_gate is None:
            root_gate = DeviceExecutionGate(device_key)
            self._device_gates[device_key] = root_gate
        return root_gate.for_workload(
            workload,
            reservation_gib=execution_memory_reservation_gib(workload),
        )
