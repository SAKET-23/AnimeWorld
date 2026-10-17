import json
import tomllib
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from studio.contracts.v0 import HexColour
from studio.licence import load_register
from studio.spikes.art.data import (
    BONES,
    GEN_BUCKETS,
    SET_COLOUR,
    SHOT_TYPE_NAMES,
    load_palette,
    load_pose,
    load_shot_type,
    manga_size,
)

DATA = Path(__file__).parents[3] / "src/studio/spikes/art/data"
POSES, PALETTES, PROPS = DATA / "poses", DATA / "palettes", DATA / "props"
TATEGAKI, SHOT_TYPES, FONTS = (
    DATA / "tategaki_map.json",
    DATA / "shot_types.json",
    DATA / "fonts.toml",
)
HexAdapter = TypeAdapter(HexColour)
PARTS = {"skin", "hair", "eyes", "mark", "top", "bottom", "shoes", "bandage"}


def test_data_valid():
    for f in POSES.glob("*.json"):
        assert set(json.loads(f.read_text())) <= set(BONES), f
    assert len(BONES) == 19 and len(set(BONES)) == 19
    assert len(list(PALETTES.glob("*.json"))) == 3
    for f in PALETTES.glob("*.json"):
        d = json.loads(f.read_text())
        for target in ("manga", "webtoon"):
            for outfit in ("A", "B"):
                assert all(HexAdapter.validate_python(v) for v in d[target][outfit].values())
                assert set(d[target][outfit]) == PARTS
    for f in PROPS.glob("*.json"):
        c = json.loads(f.read_text())["colour"]
        assert all(HexAdapter.validate_python(c[t]) for t in ("manga", "webtoon"))
    for v in json.loads(TATEGAKI.read_text())["vertical_forms"].values():
        assert len(v) == 1


def test_props_sword_and_lantern():
    for name in ("prop_sword", "prop_lantern"):
        p = json.loads((PROPS / f"{name}.json").read_text())
        assert len(p["default_position"]) == 3
        assert all(HexAdapter.validate_python(p["colour"][t]) for t in ("manga", "webtoon"))


@pytest.mark.parametrize("name", sorted(json.loads(SHOT_TYPES.read_text())))
def test_shot_type_entry(name):
    assert load_shot_type(name).gen in GEN_BUCKETS


def test_unknown_shot_type_raises():
    with pytest.raises(KeyError):
        load_shot_type("nope")


@pytest.mark.parametrize("gen", GEN_BUCKETS)
def test_manga_size_same_aspect_and_fits_frame(gen):
    m = manga_size(gen)
    assert abs(m[0] / m[1] - gen[0] / gen[1]) < 0.005
    assert max(m) <= 2835 and min(m) <= 2008
    assert abs(max(m) - 2835) <= 1 or abs(min(m) - 2008) <= 1


@pytest.mark.parametrize("cid", ["char_aiko", "char_ren", "char_mei"])
@pytest.mark.parametrize("target", ["manga", "webtoon"])
def test_outfit_palettes_differ_on_garments_only(cid, target):
    a, b = load_palette(cid, target, "A"), load_palette(cid, target, "B")
    assert all(a[k] == b[k] for k in ("skin", "hair", "eyes", "mark", "bandage"))
    assert a["top"] != b["top"] and any(a[k] != b[k] for k in ("bottom", "shoes"))


def test_shot_type_names_match_file():
    assert set(SHOT_TYPE_NAMES) == set(json.loads(SHOT_TYPES.read_text()))


def test_t_pose_exists():
    pose = load_pose("t_pose")
    assert pose and set(pose) <= set(BONES)


def test_fonts_toml_ids_registered():
    ids = {e.id for e in load_register()}
    assert {v["register_id"] for v in tomllib.loads(FONTS.read_text()).values()} <= ids


def test_tategaki_exclaim_rules():
    m = json.loads(TATEGAKI.read_text())
    assert {"！", "？", "…"} <= set(m["kinsoku_no_start"]) and {"！", "？"} <= set(m["upright"])


CIDS = ("char_aiko", "char_ren", "char_mei")


def _dist(a: str, b: str) -> int:
    return max(abs(int(a[i : i + 2], 16) - int(b[i : i + 2], 16)) for i in (1, 3, 5))


def _prop_colours(target):
    return {f.stem: json.loads(f.read_text())["colour"][target] for f in PROPS.glob("*.json")}


@pytest.mark.parametrize("cid", CIDS)
@pytest.mark.parametrize("target", ["manga", "webtoon"])
@pytest.mark.parametrize("outfit", ["A", "B"])
def test_palette_parts_separable(cid, target, outfit):
    p = load_palette(cid, target, outfit)
    named = {**p, "SET": SET_COLOUR[target], **_prop_colours(target)}
    names = sorted(named)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert _dist(named[a], named[b]) >= 16, (a, b)
    assert all(_dist(p["bandage"], p[k]) >= 24 for k in ("skin", "top", "bottom"))


@pytest.mark.parametrize("target", ["manga", "webtoon"])
@pytest.mark.parametrize("outfit", ["A", "B"])
def test_palettes_separable_across_characters(target, outfit):
    ps = {c: load_palette(c, target, outfit) for c in CIDS}
    parts = ("top", "hair") if target == "webtoon" else ("top",)
    for part in parts:
        for i, a in enumerate(CIDS):
            for b in CIDS[i + 1 :]:
                assert _dist(ps[a][part], ps[b][part]) >= 24, (part, a, b)


def test_bones_json_matches_bones():
    assert json.loads((DATA / "bones.json").read_text()) == list(BONES)


@pytest.mark.parametrize("name", ["../poses/idle", str(POSES / "idle"), "Idle", ""])
def test_load_pose_rejects_non_names(name):
    with pytest.raises(ValueError):
        load_pose(name)


def test_load_pose_reads_data_dir(tmp_path):
    (tmp_path / "poses").mkdir()
    (tmp_path / "poses" / "only_here.json").write_text('{"head": [1, 2, 3]}')
    assert load_pose("only_here", tmp_path) == {"head": (1.0, 2.0, 3.0)}


@pytest.mark.parametrize("cid", ["../palettes/char_aiko", "char_aiko/../char_ren"])
def test_load_palette_rejects_non_names(cid):
    with pytest.raises(ValueError):
        load_palette(cid, "manga", "A")
