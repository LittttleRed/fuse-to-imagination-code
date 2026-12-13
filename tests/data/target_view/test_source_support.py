"""Tests for output-aligned target-view source-support artifacts."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from data.target_view.engine.source_support import (
    render_source_support_contact_sheet,
    signed_source_distance,
    source_observable_mask,
    source_support_npz_bytes,
)


def test_worldstereo_mask_is_inverted_and_nearest_resized() -> None:
    """Treat black pixels as observed and preserve hard edges while resizing."""

    render_mask = np.zeros((2, 3, 3), dtype=np.uint8)
    render_mask[:, 2] = 255

    observable = source_observable_mask(render_mask, output_size=(6, 4))

    assert observable.dtype == np.bool_
    assert observable.shape == (4, 6)
    assert np.all(observable[:, :4])
    assert not np.any(observable[:, 4:])


def test_signed_distance_supports_raw_dilation_and_soft_decay() -> None:
    """Recover the raw mask and derive arbitrary-radius or soft support later."""

    observable = np.zeros((5, 5), dtype=bool)
    observable[1:4, 1:4] = True

    signed = signed_source_distance(observable)
    outside = np.maximum(-signed, 0.0).astype(np.float32)

    np.testing.assert_array_equal(signed > 0.0, observable)
    assert signed.dtype == np.float32
    assert signed[2, 2] > signed[1, 1] > 0.0
    assert signed[0, 0] < -1.0
    assert np.count_nonzero(signed >= -1.0) == 21
    assert np.all(outside[observable] == 0.0)
    weights = np.exp(-outside / 5.0)
    assert np.all(weights[observable] == 1.0)
    assert 0.0 < weights[0, 0] < 1.0


def test_source_support_npz_is_typed_and_pickle_free() -> None:
    """Persist stable numeric arrays that a training loader can select directly."""

    observable = np.array([[True, False], [True, False]])
    signed = signed_source_distance(observable)
    outside = np.maximum(-signed, 0.0).astype(np.float32)

    encoded = source_support_npz_bytes(observable, signed, outside)

    with np.load(BytesIO(encoded), allow_pickle=False) as payload:
        assert set(payload.files) == {
            "observable_mask",
            "signed_distance_px",
            "distance_to_observed_px",
        }
        assert payload["observable_mask"].dtype == np.uint8
        assert payload["signed_distance_px"].dtype == np.float32
        assert payload["distance_to_observed_px"].dtype == np.float32
        np.testing.assert_array_equal(payload["observable_mask"], observable)


def test_degenerate_masks_keep_finite_distance_fields() -> None:
    """Avoid infinities when a target frame is fully observed or unsupported."""

    fully_observed = signed_source_distance(np.ones((3, 4), dtype=bool))
    fully_unsupported = signed_source_distance(np.zeros((3, 4), dtype=bool))

    assert np.all(np.isfinite(fully_observed))
    assert np.all(np.isfinite(fully_unsupported))
    assert np.all(fully_observed > 0.0)
    assert np.all(fully_unsupported < 0.0)


def test_contact_sheet_keeps_human_review_panels_separate() -> None:
    """Render diagnostics without turning them into model-visible record items."""

    generated = Image.new("RGB", (8, 6), (80, 90, 100))
    trajectory = Image.new("RGB", (4, 3), (10, 20, 30))
    observable = np.zeros((6, 8), dtype=bool)
    observable[:, :4] = True
    signed = signed_source_distance(observable)

    contact = render_source_support_contact_sheet(
        generated,
        trajectory,
        observable,
        signed,
    )

    assert contact.mode == "RGB"
    assert contact.size == (24, 60)
