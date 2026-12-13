"""Acceptance policy carried by routed Combine-BEV generation artifacts."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

from data.utils.artifacts import ArtifactRef


GenerationRoute = Literal["seedream", "worldstereo_two_view_shortcut"]
GenerationAcceptancePolicy = Literal[
    "content_verification_required",
    "direct_accept",
]

GENERATION_ROUTE_METADATA_KEY = "generation_route"
GENERATION_ACCEPTANCE_POLICY_METADATA_KEY = "generation_acceptance_policy"
SEEDREAM_GENERATION_ROUTE: GenerationRoute = "seedream"
WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE: GenerationRoute = "worldstereo_two_view_shortcut"
CONTENT_VERIFICATION_REQUIRED: GenerationAcceptancePolicy = (
    "content_verification_required"
)
DIRECT_ACCEPT: GenerationAcceptancePolicy = "direct_accept"


def attach_generation_acceptance_policy(
    artifact: ArtifactRef,
    *,
    route: GenerationRoute,
    policy: GenerationAcceptancePolicy,
) -> ArtifactRef:
    """Return an artifact carrying the router-owned acceptance decision."""

    if not isinstance(artifact, ArtifactRef):
        raise TypeError("artifact must be ArtifactRef")
    if route not in {SEEDREAM_GENERATION_ROUTE, WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE}:
        raise ValueError(f"unsupported generation route: {route}")
    if policy not in {CONTENT_VERIFICATION_REQUIRED, DIRECT_ACCEPT}:
        raise ValueError(f"unsupported generation acceptance policy: {policy}")
    if policy == DIRECT_ACCEPT and route != WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE:
        raise ValueError("direct acceptance is reserved for the WorldStereo shortcut")
    return replace(
        artifact,
        metadata={
            **dict(artifact.metadata),
            GENERATION_ROUTE_METADATA_KEY: route,
            GENERATION_ACCEPTANCE_POLICY_METADATA_KEY: policy,
        },
    )


def requires_content_verification(artifact: ArtifactRef) -> bool:
    """Fail closed unless the router explicitly marks a WorldStereo direct accept."""

    if not isinstance(artifact, ArtifactRef):
        raise TypeError("artifact must be ArtifactRef")
    route = artifact.metadata.get(GENERATION_ROUTE_METADATA_KEY)
    policy = artifact.metadata.get(GENERATION_ACCEPTANCE_POLICY_METADATA_KEY)
    return not (
        route == WORLDSTEREO_TWO_VIEW_GENERATION_ROUTE and policy == DIRECT_ACCEPT
    )
