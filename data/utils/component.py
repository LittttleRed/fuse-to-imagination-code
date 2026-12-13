"""Portable build identity for configurable data-pipeline components."""

from __future__ import annotations

from collections.abc import Mapping

from data.utils.json import normalize_json


def component_identity(
    component: object,
    *,
    label: str = "component",
) -> dict[str, object]:
    """Return stable component identity plus effective configuration."""

    name = getattr(component, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label}.name must be a non-empty string")

    identity: dict[str, object] = {"name": name}
    version = getattr(component, "version", None)
    if version is not None:
        if not isinstance(version, str) or not version:
            raise ValueError(f"{label}.version must be a non-empty string")
        identity["version"] = version

    build_config = getattr(component, "build_config", None)
    if build_config is None:
        return identity
    if not callable(build_config):
        raise TypeError(f"{label}.build_config must be callable")
    effective_config = normalize_json(build_config())
    if not isinstance(effective_config, Mapping):
        raise TypeError(f"{label}.build_config() must return a JSON object")
    identity["effective_config"] = dict(effective_config)
    return identity
