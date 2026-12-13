"""Provider identity helpers for Combine-BEV build metadata."""

from __future__ import annotations

from data.utils.component import component_identity


def provider_identity(provider: object) -> dict[str, object]:
    """Return stable provider identity plus optional effective configuration."""

    return component_identity(provider, label="provider")
