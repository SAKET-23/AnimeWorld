import numpy as np
import pytest

from studio.spikes.art.shading import screentone, shade, shadows_layer

from .helpers import sphere_mask, sphere_normals


def test_sphere_terminator() -> None:
    m = shade(sphere_normals(256), (1, 0, 0), np.ones((256, 256), np.uint16), {1})
    assert (m[sphere_mask(256)] == 1).mean() == pytest.approx(0.50, abs=0.02)


def test_clipped_to_labels() -> None:  # label 9 = set/wall, excluded from shade_ids
    n = sphere_normals(64)
    lab = np.ones((64, 64), np.uint16)
    lab[:, :32] = 9
    assert (shade(n, (1, 0, 0), lab, {1})[lab == 9] == 0).all()


def test_steps2_core() -> None:
    # Replaces the plan's tautology ((m == 2) <= (m >= 1)): check the core's real geometry.
    n = sphere_normals(64)
    lab = np.ones((64, 64), np.uint16)
    m = shade(n, (1, 0, 0), lab, {1}, steps=2)
    core = m == 2
    ndl = n @ np.array([1, 0, 0], np.float32)
    assert core.any()
    assert sphere_mask(64)[core].all()
    assert (ndl[core] < -0.4).all()  # core lies on the side facing away from the light
    assert (m[(ndl < 0) & (ndl >= -0.4)] == 1).all()  # outside the core it stays plain shadow
    assert (shade(n, (1, 0, 0), lab, {1}) <= 1).all()  # steps=1 never emits core


def test_shade_is_deterministic() -> None:
    n = sphere_normals(64)
    lab = np.ones((64, 64), np.uint16)
    assert (shade(n, (1, 1, 0), lab, {1}, steps=2) == shade(n, (1, 1, 0), lab, {1}, steps=2)).all()


def test_shadows_layer_colours() -> None:
    out = shadows_layer(np.array([[0, 1, 2]], np.uint8))
    assert out[0, 0, 3] == 0
    assert tuple(out[0, 1]) == (0x8C, 0x82, 0xA0, 255)
    assert tuple(out[0, 2]) == (0x6E, 0x64, 0x88, 255)


def test_screentone_coverage() -> None:
    t = screentone(np.ones((600, 600), np.uint8), dpi=600, lpi=60.0, angle_deg=45.0)
    assert (t[..., 3] > 0).mean() == pytest.approx(0.30, abs=0.03)
    assert t.shape == (600, 600, 4)
    assert not t[..., :3].any()  # black dots
    core = screentone(np.full((600, 600), 2, np.uint8), dpi=600, lpi=60.0, angle_deg=45.0)
    assert (core[..., 3] > 0).mean() == pytest.approx(0.50, abs=0.03)


def test_screentone_gated_by_mask() -> None:
    m = np.zeros((100, 100), np.uint8)
    m[:, 50:] = 1
    assert not screentone(m, 600, 60.0, 45.0)[:, :50, 3].any()


def test_manga_shadows_are_neutral_grey() -> None:
    m = np.array([[0, 1, 2]], np.uint8)
    out = shadows_layer(m, "manga")
    for px in (out[0, 1], out[0, 2]):
        assert px[0] == px[1] == px[2] and px[3] == 255
    assert out[0, 2, 0] < out[0, 1, 0]  # core darker than shadow
    assert (shadows_layer(m, "webtoon") == shadows_layer(m)).all()  # webtoon keeps its tint


def test_signatures_match_outline() -> None:
    from typing import Literal, get_type_hints

    assert get_type_hints(shade)["steps"] == Literal[1, 2]
    m = np.ones((60, 60), np.uint8)
    assert (screentone(m) == screentone(m, dpi=600, lpi=60.0, angle_deg=45.0)).all()
