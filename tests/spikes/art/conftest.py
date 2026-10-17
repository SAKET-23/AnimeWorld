"""Fixtures for the art spike tests (Task 5)."""

from pathlib import Path

import pytest

from studio.contracts.v0 import CharacterId, CharacterPack, ShotSpec
from studio.licence import verify_weights
from studio.spikes.art.data import load_packs, load_shot_type
from studio.spikes.art.staging import StageScript, compile_shot

_TESTS = Path(__file__).resolve().parents[2]
GEN_SIZE_FIXTURE: tuple[int, int] = tuple(load_shot_type("medium").gen)  # pyright: ignore[reportAssignmentType]
TEST_FONT = _TESTS / "fixtures" / "fonts" / "test_font_ofl.otf"


@pytest.fixture
def art_data_dir() -> Path:
    from studio.spikes.art import data

    return Path(data.__file__).parent


@pytest.fixture
def fixture_shot() -> ShotSpec:
    def char(cid: str, x: float, facing: float, bbox: tuple[float, float, float, float]) -> dict:
        return {
            "character_id": cid,
            "state_id": "state_a",
            "stage_position_xyz": [x, 0.0, 0.0],
            "facing_deg": facing,
            "pose": "fight_stance",
            "expression": "determined",
            "screen_bbox_norm": bbox,
        }

    return ShotSpec.model_validate(
        {
            "schema_version": "shotspec.v0",
            "shot_id": "ch01_p01_s01",
            "scene_id": "ch01_sc01",
            "panel_index": 0,
            "source_text_span": None,
            "continuity_linkage": {"previous_shot_id": None, "line_of_action_axis_deg": 0.0},
            "scene_environment": {
                "location_id": "loc_dojo",
                "set_uri": "set:dojo",
                "mood_lighting": "day",
                "key_light_dir": [0.5, -0.3, 0.8],
            },
            "camera_spec": {
                "shot_type": "medium",
                "focal_length_mm": 50,
                "position_xyz": [0.0, -3.5, 1.4],
                "look_at_xyz": [0.0, 0.0, 1.1],
                "roll_deg": 0.0,
            },
            "characters_in_shot": [
                char("char_aiko", -0.4, 90.0, (0.15, 0.1, 0.55, 0.95)),
                char("char_ren", 0.4, -90.0, (0.45, 0.1, 0.85, 0.95)),
            ],
            "props_in_shot": ["prop_sword"],
            "dialogue_and_sfx": [
                {
                    "type": "speech",
                    "speaker_id": "char_aiko",
                    "text": {"en": "Not today!", "ja": "今日は負けない！"},
                    "reading_order_index": 0,
                    "safe_zone_bbox_norm": [0.05, 0.02, 0.45, 0.2],
                }
            ],
            "generation": {"style_profile_id": None, "seed": 1, "model_hashes": {}},
        }
    )


def _pack(cid: str, name: str, mark: str) -> CharacterPack:
    def state(sid: str, injuries: list[str]) -> dict:
        return {
            "state_id": sid,
            "valid_from_chapter": 1,
            "valid_to_chapter": None,
            "wardrobe_item_ids": [],
            "equipped_props": [],
            "active_injuries": injuries,
        }

    return CharacterPack.model_validate(
        {
            "schema_version": "characterpack.v0",
            "character_id": cid,
            "canonical_name": name,
            "importance_tier": "A",
            "canonical_source": "2d",
            "physical_invariants": {
                "height_cm": 165.0,
                "eye_colour_hex": "#336699",
                "hair_colour_hex": "#222222",
                "hair_style": "short",
                "permanent_marks": [{"type": "scar", "location": mark, "added_at_chapter": 1}],
            },
            "design_2d": {
                "version": 1,
                "turnaround_uris": {"front": f"{cid}_front.png"},
                "expression_sheet_uri": None,
            },
            "model_artifacts": {"identity_embedding_uri": None},
            "temporal_states": [state("state_a", []), state("state_b", ["bandaged forearm"])],
            "accessories": (
                [{"item_id": "prop_sword", "attach_bone": "r_hand"}] if cid == "char_aiko" else []
            ),
        }
    )


@pytest.fixture
def fixture_packs() -> dict[CharacterId, CharacterPack]:
    return {
        "char_aiko": _pack("char_aiko", "Aiko", "scar on left cheek"),
        "char_ren": _pack("char_ren", "Ren", "scar on right cheek"),
    }


@pytest.fixture
def real_packs(art_data_dir: Path) -> dict[CharacterId, CharacterPack]:
    return load_packs(art_data_dir)  # needs Task 8's pack files


@pytest.fixture
def fonts() -> dict[str, Path]:
    assert verify_weights(TEST_FONT).entry.id == "font_test_ofl"  # raises until signed off
    return {"en": TEST_FONT, "ja": TEST_FONT}


@pytest.fixture
def layout_fixture() -> Path:
    return _TESTS / "fixtures" / "art" / "layout_fixture"  # committed by Task 6


@pytest.fixture
def fixture_script(
    fixture_shot: ShotSpec, fixture_packs: dict[CharacterId, CharacterPack], art_data_dir: Path
) -> StageScript:
    return compile_shot(fixture_shot, fixture_packs, art_data_dir)
