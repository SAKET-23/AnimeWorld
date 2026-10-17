import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from studio.spikes.art.data import COCO18, GEN_BUCKETS, manga_size
from studio.spikes.art.staging import ApplyPose, LoadSet, StageScript, StagingError, compile_shot

from .helpers import (
    LAYOUT_FILES,
    alpha_sha,
    hatched_figure,
    imports_of,
    make_cfg,
    outline_figure,
    outline_of,
    place,
    rp,
    sphere_mask,
    sphere_normals,
)


def test_compile_fixture(fixture_shot, fixture_packs, art_data_dir):
    s = compile_shot(fixture_shot, fixture_packs, art_data_dir)
    n = len(fixture_shot.characters_in_shot)
    assert [c.op for c in s.commands] == (
        ["load_set"]
        + ["place_character"] * n
        + ["apply_pose"] * n
        + ["attach_prop"] * len(fixture_shot.props_in_shot)
        + ["set_camera", "set_key_light", "render_passes"]
    )


def test_unknown_pose_raises(fixture_shot, fixture_packs, art_data_dir):
    bad = fixture_shot.model_copy(deep=True)
    bad.characters_in_shot[0].pose = "no_such_pose"
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


def test_unknown_state_raises(fixture_shot, fixture_packs, art_data_dir):
    bad = fixture_shot.model_copy(deep=True)
    bad.characters_in_shot[0].state_id = "state_zzz"
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


def test_unknown_shot_type_raises(fixture_shot, fixture_packs, art_data_dir):
    bad = fixture_shot.model_copy(deep=True)
    bad.camera_spec.shot_type = "nope"
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


def test_unknown_set_raises(fixture_shot, fixture_packs, art_data_dir):
    bad = fixture_shot.model_copy(deep=True)
    bad.scene_environment.set_uri = "set:nowhere"
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


def test_mark_side_from_pack(fixture_script):
    assert place(fixture_script, "char_aiko").mark_side == "left"
    assert place(fixture_script, "char_ren").mark_side == "right"


def test_state_b_outfit(fixture_shot, fixture_packs, art_data_dir):
    shot = fixture_shot.model_copy(deep=True)
    shot.characters_in_shot[0].state_id = "state_b"
    pc = place(compile_shot(shot, fixture_packs, art_data_dir), "char_aiko")
    assert pc.outfit == "B" and pc.injuries == ["bandaged forearm"]


def test_prop_not_accessory_placed(fixture_shot, fixture_packs, art_data_dir):
    shot = fixture_shot.model_copy(deep=True)
    shot.props_in_shot = ["prop_lantern"]
    ap = next(
        c for c in compile_shot(shot, fixture_packs, art_data_dir).commands if c.op == "attach_prop"
    )
    assert ap.character_id is None and ap.bone is None and ap.position_xyz is not None


def test_accessory_prop_attached_to_bone(fixture_script):
    ap = next(c for c in fixture_script.commands if c.op == "attach_prop")
    assert (ap.character_id, ap.bone, ap.position_xyz) == ("char_aiko", "r_hand", None)


def test_extra_field_rejected():
    with pytest.raises(ValidationError):
        StageScript.model_validate(
            {"schema_version": "stagescript.v0", "shot_id": "ch01_p01_s01", "commands": [], "x": 1}
        )


def test_render_sizes_same_aspect(fixture_script):
    sizes = rp(fixture_script).sizes
    assert set(sizes) == {"gen", "out_webtoon", "out_manga"} and sizes["out_webtoon"][0] == 1600
    g = sizes["gen"][0] / sizes["gen"][1]
    for k in ("out_webtoon", "out_manga"):
        assert abs(sizes[k][0] / sizes[k][1] - g) < 0.005
    assert sizes["out_manga"] == manga_size(sizes["gen"])


def test_helpers_contracts(tmp_path):
    assert len(COCO18) == 18 and len(GEN_BUCKETS) == 7 and len(LAYOUT_FILES) == 18
    assert make_cfg(tmp_path).paths.var_dir == tmp_path / "var"
    o, h = outline_figure(), hatched_figure()
    assert o.shape == h.shape == (1024, 1024) and 0 < o.sum() < h.sum()
    assert 0 < outline_of(h).sum() < h.sum()
    n, m = sphere_normals(32), sphere_mask(32)
    assert abs(float((n[m] ** 2).sum(-1).mean()) - 1) < 1e-4 and m[16, 16]
    assert "pydantic" in imports_of("studio.spikes.art.staging")
    assert alpha_sha is not None


def _data_copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


@pytest.mark.parametrize("uri", ["set:../sets/dojo", "set:{abs}/sets/dojo", "set:Dojo"])
def test_set_name_allowlisted(fixture_shot, fixture_packs, art_data_dir, uri):
    bad = fixture_shot.model_copy(deep=True)
    bad.scene_environment.set_uri = uri.format(abs=art_data_dir)
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


@pytest.mark.parametrize("pose", ["../poses/idle", "{abs}/poses/idle"])
def test_pose_name_allowlisted(fixture_shot, fixture_packs, art_data_dir, pose):
    bad = fixture_shot.model_copy(deep=True)
    bad.characters_in_shot[0].pose = pose.format(abs=art_data_dir)
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


@pytest.mark.parametrize(
    "body", ["{not json", '{"tail": [0, 0, 0]}', '{"head": [0]}', "[1, 2]", '{"head": "abc"}']
)
def test_malformed_pose_is_staging_error(fixture_shot, fixture_packs, art_data_dir, tmp_path, body):
    data = _data_copy(art_data_dir, tmp_path / "data")
    (data / "poses" / "broken.json").write_text(body)
    bad = fixture_shot.model_copy(deep=True)
    bad.characters_in_shot[0].pose = "broken"
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, data)


def test_poses_read_from_data_dir(fixture_shot, fixture_packs, art_data_dir, tmp_path):
    data = _data_copy(art_data_dir, tmp_path / "data")
    (data / "poses" / "only_here.json").write_text('{"head": [1, 2, 3]}')
    shot = fixture_shot.model_copy(deep=True)
    shot.characters_in_shot[0].pose = "only_here"
    s = compile_shot(shot, fixture_packs, data)
    ap = next(c for c in s.commands if c.op == "apply_pose")
    assert ap.bones == {"head": (1.0, 2.0, 3.0)}


def test_prop_id_allowlisted(fixture_shot, fixture_packs, art_data_dir):
    bad = fixture_shot.model_copy(deep=True)
    bad.props_in_shot = ["../sets/dojo"]
    with pytest.raises(StagingError):
        compile_shot(bad, fixture_packs, art_data_dir)


def test_attach_bone_must_be_known(fixture_shot, fixture_packs, art_data_dir):
    packs = {k: v.model_copy(deep=True) for k, v in fixture_packs.items()}
    packs["char_aiko"].accessories[0].attach_bone = "../tail"
    with pytest.raises(StagingError):
        compile_shot(fixture_shot, packs, art_data_dir)


def test_injuries_allowlisted(fixture_shot, fixture_packs, art_data_dir):
    packs = {k: v.model_copy(deep=True) for k, v in fixture_packs.items()}
    packs["char_aiko"].temporal_states[0].active_injuries = ["../../etc/passwd"]
    with pytest.raises(StagingError):
        compile_shot(fixture_shot, packs, art_data_dir)


def test_commands_reject_unsafe_strings():
    with pytest.raises(ValidationError):
        LoadSet(op="load_set", set_name="../x")
    with pytest.raises(ValidationError):
        ApplyPose(op="apply_pose", character_id="char_aiko", bones={"tail": (0, 0, 0)})
