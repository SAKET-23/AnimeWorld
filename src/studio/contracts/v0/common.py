"""Shared v0 contract types (interfaces.md section 2)."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

Lang = Literal["en", "ja"]


def _check_localised(v: dict[Lang, str]) -> dict[Lang, str]:
    if not v or any(not s.strip() for s in v.values()):
        raise ValueError("LocalisedText needs at least one key and no empty strings")
    return v


def _check_bbox(v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = v
    if not all(0.0 <= c <= 1.0 for c in v) or x0 > x1 or y0 > y1:
        raise ValueError("bbox must be [x0, y0, x1, y1] in [0,1] with x0<=x1, y0<=y1")
    return v


LocalisedText = Annotated[dict[Lang, str], AfterValidator(_check_localised)]
HexColour = Annotated[str, StringConstraints(pattern=r"^#[0-9A-Fa-f]{6}$")]
Vec3 = tuple[float, float, float]
BBoxNorm = Annotated[tuple[float, float, float, float], AfterValidator(_check_bbox)]
Sha256Ref = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
CharacterId = Annotated[str, StringConstraints(pattern=r"^char_[a-z0-9_]+$")]
PropId = Annotated[str, StringConstraints(pattern=r"^prop_[a-z0-9_]+$")]
LocationId = Annotated[str, StringConstraints(pattern=r"^loc_[a-z0-9_]+$")]
ShotId = Annotated[str, StringConstraints(pattern=r"^ch\d{2,3}_p\d{2,3}_s\d{2}$")]
DefectCode = Annotated[str, StringConstraints(pattern=r"^ERR_[A-Z]+_[A-Z0-9_]+$")]
Score01 = Annotated[float, Field(ge=0.0, le=1.0)]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
