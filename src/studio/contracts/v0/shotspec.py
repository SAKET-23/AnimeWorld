from typing import Annotated, Literal

from pydantic import Field

from studio.contracts.v0.common import (
    BBoxNorm,
    CharacterId,
    ContractModel,
    Lang,
    LocalisedText,
    LocationId,
    PropId,
    Sha256Ref,
    ShotId,
    Vec3,
)


class SourceTextSpan(ContractModel):
    chapter: int
    paragraph_index: int
    raw_text: str
    lang: Lang


class ContinuityLinkage(ContractModel):
    previous_shot_id: ShotId | None
    line_of_action_axis_deg: float
    deliberate_axis_cross: bool = False


class SceneEnvironment(ContractModel):
    location_id: LocationId
    set_uri: str
    mood_lighting: str
    key_light_dir: Vec3


class CameraSpec(ContractModel):
    shot_type: str
    focal_length_mm: float = Field(gt=0)
    position_xyz: Vec3
    look_at_xyz: Vec3
    roll_deg: float


class CharacterInShot(ContractModel):
    character_id: CharacterId
    state_id: str
    stage_position_xyz: Vec3
    facing_deg: float
    pose: str
    expression: str
    expression_mode: Literal["normal", "exaggerated", "chibi"] = "normal"
    screen_bbox_norm: BBoxNorm


class Dialogue(ContractModel):
    type: Literal["speech", "shout", "thought", "narration"]
    speaker_id: CharacterId | None
    text: LocalisedText
    reading_order_index: int
    safe_zone_bbox_norm: BBoxNorm


class Sfx(ContractModel):
    type: Literal["sfx"]
    text: LocalisedText
    style: str


class Generation(ContractModel):
    style_profile_id: str | None
    seed: int
    model_hashes: dict[str, Sha256Ref]


class ShotSpec(ContractModel):
    schema_version: Literal["shotspec.v0"]
    shot_id: ShotId
    scene_id: str
    panel_index: int = Field(ge=0)
    source_text_span: SourceTextSpan | None
    continuity_linkage: ContinuityLinkage
    scene_environment: SceneEnvironment
    camera_spec: CameraSpec
    characters_in_shot: list[CharacterInShot]
    props_in_shot: list[PropId]
    dialogue_and_sfx: list[Annotated[Dialogue | Sfx, Field(discriminator="type")]]
    generation: Generation
