from typing import Literal

from pydantic import Field

from studio.contracts.v0.common import (
    BBoxNorm,
    CharacterId,
    ContractModel,
    DefectCode,
    Score01,
    ShotId,
)


class DeterministicChecks(ContractModel):
    schema_valid: bool
    camera_180_axis_passed: bool | None
    flats_match_colour_keys: bool | None
    bubble_face_occlusion_ratio: Score01 | None


class AlignmentScores(ContractModel):
    characters: Score01 | None
    action: Score01 | None
    scene: Score01 | None
    composition: Score01 | None
    relationships: Score01 | None


class Vqa(ContractModel):
    question: str
    answer: str
    expected: str
    target_entity: CharacterId | None


class Grounding(ContractModel):
    method: str
    bbox_norm: BBoxNorm | None
    mask_uri: str | None


class Defect(ContractModel):
    defect_code: DefectCode
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    failed_dimension: str
    target_entity: str | None
    description: str
    detected_by: Literal["deterministic", "caption", "vqa", "identity"]
    grounding: Grounding | None


class CriticReport(ContractModel):
    schema_version: Literal["criticreport.v0"]
    shot_id: ShotId
    iteration_attempt: int = Field(ge=1)
    overall_verdict: Literal["PASS", "NEEDS_REPAIR", "NEEDS_REVIEW"]
    deterministic_checks: DeterministicChecks
    alignment_scores: AlignmentScores
    identity_scores: dict[CharacterId, float]
    targeted_vqa: list[Vqa]
    detected_defects: list[Defect]
    model_versions: dict[str, str]
    cost_usd: float = Field(ge=0)
