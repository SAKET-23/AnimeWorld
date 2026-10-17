from typing import Annotated, Literal

from pydantic import AfterValidator

from studio.contracts.v0.common import CharacterId, ContractModel, HexColour, PropId

Turnaround = Literal["front", "three_quarter", "side", "back"]


def _needs_front(v: dict[Turnaround, str]) -> dict[Turnaround, str]:
    if "front" not in v:
        raise ValueError("turnaround_uris must contain 'front'")
    return v


class PermanentMark(ContractModel):
    type: str
    location: str
    added_at_chapter: int


class PhysicalInvariants(ContractModel):
    height_cm: float
    eye_colour_hex: HexColour
    hair_colour_hex: HexColour
    hair_style: str
    permanent_marks: list[PermanentMark]


class Design2D(ContractModel):
    version: int
    turnaround_uris: Annotated[dict[Turnaround, str], AfterValidator(_needs_front)]
    expression_sheet_uri: str | None


class ModelArtifacts(ContractModel):
    identity_embedding_uri: str | None


class TemporalState(ContractModel):
    state_id: str
    valid_from_chapter: int
    valid_to_chapter: int | None
    wardrobe_item_ids: list[str]
    equipped_props: list[PropId]
    active_injuries: list[str]


class Accessory(ContractModel):
    item_id: PropId
    attach_bone: str


class CharacterPack(ContractModel):
    schema_version: Literal["characterpack.v0"]
    character_id: CharacterId
    canonical_name: str
    importance_tier: Literal["A", "B", "C"]
    canonical_source: Literal["2d"]
    physical_invariants: PhysicalInvariants
    design_2d: Design2D
    model_artifacts: ModelArtifacts
    temporal_states: list[TemporalState]
    accessories: list[Accessory]
