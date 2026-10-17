import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from studio.contracts.v0 import CharacterPack, CriticReport, Defect, Dialogue, ShotSpec

FIX = Path(__file__).parent / "fixtures" / "contracts"
base = {
    "type": "speech",
    "speaker_id": "char_kael",
    "reading_order_index": 0,
    "safe_zone_bbox_norm": (0.1, 0.1, 0.5, 0.5),
}
defect_kw = {
    "severity": "LOW",
    "failed_dimension": "state",
    "target_entity": None,
    "description": "x",
    "detected_by": "vqa",
    "grounding": None,
}


def load(name: str) -> dict:
    return json.loads((FIX / f"{name}_prd_trimmed.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name,model",
    [("shotspec", ShotSpec), ("characterpack", CharacterPack), ("criticreport", CriticReport)],
)
def test_prd_examples_validate(name, model):
    assert model.model_validate(load(name))


def test_roundtrip():
    m = ShotSpec.model_validate(load("shotspec"))
    assert ShotSpec.model_validate_json(m.model_dump_json()) == m


@pytest.mark.parametrize("bad", ["#2E86AZ", "2E86AB"])
def test_bad_hex(bad):
    d = load("characterpack")
    d["physical_invariants"]["eye_colour_hex"] = bad
    with pytest.raises(ValidationError):
        CharacterPack.model_validate(d)


@pytest.mark.parametrize("bbox", [[0.1, 0.2, 1.2, 0.9], [0.6, 0.2, 0.1, 0.9]])
def test_bbox_out_of_range(bbox):
    d = load("shotspec")
    d["characters_in_shot"][0]["screen_bbox_norm"] = bbox
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(d)


def test_missing_schema_version():
    d = load("shotspec")
    del d["schema_version"]
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(d)


def test_wrong_schema_version():
    d = load("shotspec")
    d["schema_version"] = "shotspec.v1"
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(d)


def test_bad_prefixed_ids():
    d = load("characterpack")
    d["character_id"] = "kael_01"
    with pytest.raises(ValidationError):
        CharacterPack.model_validate(d)
    d = load("shotspec")
    d["shot_id"] = "ch4_p3_s2"
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(d)


def test_extra_field_rejected():
    d = load("shotspec")
    d["surprise"] = 1
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(d)


def test_localised_text():
    assert Dialogue(**base, text={"en": "Too slow!", "ja": "遅い！"})
    bads: list[dict] = [{}, {"fr": "x"}, {"en": ""}]
    for bad in bads:
        with pytest.raises(ValidationError):
            Dialogue(**base, text=bad)  # type: ignore[arg-type]


def test_defect_code_pattern():
    assert Defect(**defect_kw, defect_code="ERR_STATE_MISSING_INJURY")
    with pytest.raises(ValidationError):
        Defect(**defect_kw, defect_code="missing_injury")


def test_all_submodels_exported():
    from studio.contracts import v0

    for n in (
        "DeterministicChecks", "Defect", "Grounding", "Vqa", "CharacterInShot", "Dialogue",
        "Sfx", "CameraSpec", "TemporalState", "Accessory", "PermanentMark", "SourceTextSpan",
        "ContinuityLinkage", "SceneEnvironment", "Generation", "PhysicalInvariants",
        "Design2D", "ModelArtifacts", "AlignmentScores",
    ):  # fmt: skip
        assert hasattr(v0, n)


def test_turnaround_requires_front():
    d = load("characterpack")
    del d["design_2d"]["turnaround_uris"]["front"]
    with pytest.raises(ValidationError):
        CharacterPack.model_validate(d)


def test_iteration_attempt_min_one():
    d = load("criticreport")
    d["iteration_attempt"] = 0
    with pytest.raises(ValidationError):
        CriticReport.model_validate(d)


@pytest.mark.parametrize("v", [-0.1, 1.1])
def test_score01_bounds(v):
    d = load("criticreport")
    d["alignment_scores"]["action"] = v
    with pytest.raises(ValidationError):
        CriticReport.model_validate(d)


def test_negative_identity_cosine_allowed():
    d = load("criticreport")
    d["identity_scores"] = {"char_kael": -0.3}
    assert CriticReport.model_validate(d)


def test_deliberate_axis_cross_default_and_roundtrip():
    d = load("shotspec")
    assert ShotSpec.model_validate(d).continuity_linkage.deliberate_axis_cross is False
    d["continuity_linkage"]["deliberate_axis_cross"] = True
    m = ShotSpec.model_validate(d)
    assert (
        ShotSpec.model_validate_json(m.model_dump_json()).continuity_linkage.deliberate_axis_cross
        is True
    )


def test_json_schema_exports():
    assert ShotSpec.model_json_schema()["properties"]["schema_version"]


def test_sfx_with_dialogue_type_rejected():
    d = load("shotspec")
    d["dialogue_and_sfx"][1]["type"] = (
        "speech"  # Sfx payload (style, no speaker) tagged as Dialogue
    )
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(d)
