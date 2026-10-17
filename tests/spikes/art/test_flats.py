from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import TypeAdapter

from studio.contracts.v0 import HexColour
from studio.spikes.art.flats import (
    FlatsParams,
    fill_flats,
    mask_only_flats,
    palette_for_labels,
    restamp_ids,
)

HexAdapter = TypeAdapter(HexColour)
PAL = {16: "#ff0000", 32: "#0000ff", 48: "#00ff00"}
P = FlatsParams(ref_width=400)
H, W = 300, 400
Case = tuple[NDArray[np.bool_], NDArray[np.uint16], SimpleNamespace]

# Case builders live here (helpers.py is shared and frozen in this wave).


def _blank() -> tuple[NDArray[np.bool_], NDArray[np.uint16]]:
    return np.zeros((H, W), bool), np.full((H, W), 16, np.uint16)


def two_label_boundary_with_line_5px_inside() -> Case:
    lines, labels = _blank()
    labels[:, 200:] = 32
    lines[:, 195:197] = True  # 2-px line, mask boundary at x=200
    left, right, strip = np.zeros((H, W), bool), np.zeros((H, W), bool), np.zeros((H, W), bool)
    left[:, :196], right[:, 196:], strip[:, 196:200] = True, True, True
    return (
        lines,
        labels,
        SimpleNamespace(left=left, right=right, strip_area=int(strip.sum()), foreground_area=H * W),
    )


def interior_line_case() -> Case:
    lines, labels = _blank()
    lines[:, 200] = True
    return lines, labels, SimpleNamespace(fg=labels != 0)


def gap_case() -> Case:
    lines, labels = _blank()
    labels[:, 200:] = 32
    lines[:140, 199] = True
    lines[160:, 199] = True  # 20-px gap, wider than the closing disc
    return lines, labels, SimpleNamespace()


def tiny_region_case() -> Case:
    lines, labels = _blank()
    yy, xx = np.mgrid[:H, :W]
    d2 = (yy - 150) ** 2 + (xx - 150) ** 2
    lines[(d2 > 6.25) & (d2 <= 16)] = True  # ring around a 21-px hole
    labels[d2 <= 6.25] = 32
    return lines, labels, SimpleNamespace(centre=(150, 150))


def test_bounded_fill_stops_at_lines():
    lines, labels, e = two_label_boundary_with_line_5px_inside()
    r = fill_flats(lines, labels, PAL, P)
    assert (r.label_map[e.left] == 16).all() and (r.label_map[e.right] == 32).all()
    assert r.disagree_pct == pytest.approx(e.strip_area / e.foreground_area * 100, abs=0.05)


def test_extra_line_same_label():
    lines, labels, e = interior_line_case()
    r = fill_flats(lines, labels, PAL, P)
    assert r.n_regions == 2 and len(set(r.label_map[e.fg])) == 1


def test_missing_line_split():
    lines, labels, _ = gap_case()
    r = fill_flats(lines, labels, PAL, P)
    assert r.n_split == 1 and r.n_regions == 1
    assert (r.label_map == labels).all()


def test_tiny_region_neighbour():
    lines, labels, e = tiny_region_case()
    r = fill_flats(lines, labels, PAL, P)
    assert r.n_ambiguous == 1 and r.label_map[e.centre] == 16


def test_no_halo():
    lines, labels, _ = two_label_boundary_with_line_5px_inside()
    r = fill_flats(lines, labels, PAL, P)
    assert not (r.label_map[(labels != 0) & lines] == 0).any()


def test_no_halo_on_silhouette_outline():
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(yy - 150, xx - 200)
    labels = np.where(d <= 100, 16, 0).astype(np.uint16)
    lines = (d >= 97) & (d <= 103)  # 6-px outline straddling the mask edge
    r = fill_flats(lines, labels, PAL, P)
    assert not (r.label_map[(labels != 0) & lines] == 0).any()


def test_deterministic():
    lines, labels, _ = interior_line_case()
    a, b = fill_flats(lines, labels, PAL, P), fill_flats(lines, labels, PAL, P)
    assert a.rgba.tobytes() == b.rgba.tobytes() and (a.label_map == b.label_map).all()


def test_rgba_uses_palette_and_transparent_background():
    lines, labels, _ = two_label_boundary_with_line_5px_inside()
    labels[:10] = 0
    lines[10] = True
    r = fill_flats(lines, labels, PAL, P)
    assert tuple(r.rgba[100, 10]) == (255, 0, 0, 255)
    assert tuple(r.rgba[100, 300]) == (0, 0, 255, 255)
    assert r.rgba[0, 0, 3] == 0


def test_mask_only_matches_labels():
    _, labels, _ = interior_line_case()
    r = mask_only_flats(labels, PAL)
    assert (r.label_map == labels).all() and r.disagree_pct == 0.0


def test_palette_for_labels_covers_fixture_table(art_data_dir: Path):
    table = {
        16: "char_aiko/skin",
        32: "char_aiko/bandage",
        48: "char_aiko/mark",
        64: "prop_sword",
        80: "set/dojo_floor",
    }
    for target in ("manga", "webtoon"):
        pal = palette_for_labels(table, {"char_aiko": "B"}, target, art_data_dir)
        assert set(pal) == set(table) and all(
            HexAdapter.validate_python(v[:7]) for v in pal.values()
        )
    with pytest.raises(KeyError):
        palette_for_labels({16: "mystery"}, {}, "manga", art_data_dir)


@pytest.mark.parametrize("name", ["prop_../sets/dojo", "prop_/abs/x", "char_../x/skin"])
def test_palette_for_labels_rejects_path_names(art_data_dir: Path, name: str):
    with pytest.raises(ValueError):
        palette_for_labels({1: name}, {name.split("/")[0]: "A"}, "manga", art_data_dir)


def test_set_labels_transparent_in_flats(art_data_dir: Path):
    pal = palette_for_labels(
        {16: "char_aiko/skin", 80: "set/dojo_floor"}, {"char_aiko": "A"}, "manga", art_data_dir
    )
    lines, labels = _blank()
    labels[:, 200:] = 80
    for r in (fill_flats(lines, labels, pal, P), mask_only_flats(labels, pal)):
        assert r.rgba[100, 300, 3] == 0  # set: Background shows through
        assert r.rgba[100, 10, 3] == 255  # character stays opaque


def test_small_mark_not_enclosed_by_lines_survives():
    lines, labels = _blank()
    lines[:, 200] = True
    labels[100:105, 50:58] = 48  # 40-px scar decal inside skin, no line around it
    mark = labels == 48
    assert not (fill_flats(lines, labels, PAL, P).label_map[mark] == 48).any()  # the vote erases it
    r = fill_flats(lines, labels, PAL, P, restamp={48})
    assert (r.label_map[mark] == 48).all() and (r.label_map[~mark] == 16).all()
    assert tuple(r.rgba[102, 54]) == (0, 255, 0, 255)


def test_restamp_ids_picks_continuity_parts():
    table = {1: "char_aiko/skin", 2: "char_aiko/mark", 3: "char_ren/bandage", 4: "char_ren/eyes"}
    assert restamp_ids({**table, 5: "prop_sword", 6: "set/floor"}) == {2, 3, 4}
