"""Static data for the art spike: poses, palettes, shot types, sets, props, fonts, tategaki map."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from studio.contracts.v0 import CharacterId, CharacterPack, Vec3

_DIR = Path(__file__).parent

BONES: tuple[str, ...] = ("pelvis", "spine", "chest", "neck", "head") + tuple(
    f"{s}_{b}"
    for s in ("l", "r")
    for b in ("shoulder", "upper_arm", "forearm", "hand", "thigh", "shin", "foot")
)
# The 7 SDXL generation sizes; Task 5 helpers import this.
GEN_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1152, 896),
    (896, 1152),
    (1216, 832),
    (832, 1216),
    (1344, 768),
    (768, 1344),
)
# The 18 COCO joints of pose.json; the test helpers import this.
COCO18: tuple[str, ...] = (
    "nose",
    "neck",
    "shoulder_r",
    "elbow_r",
    "wrist_r",
    "shoulder_l",
    "elbow_l",
    "wrist_l",
    "hip_r",
    "knee_r",
    "ankle_r",
    "hip_l",
    "knee_l",
    "ankle_l",
    "eye_r",
    "eye_l",
    "ear_r",
    "ear_l",
)
_NAME = re.compile(r"[a-z0-9_]+")


def check_name(name: str, what: str) -> str:
    """Allowlist a name before it becomes a path or a Blender input: [a-z0-9_]+ (ids keep prefixes)."""
    if not _NAME.fullmatch(name):
        raise ValueError(f"bad {what} name {name!r}")
    return name


SET_COLOUR: dict[str, str] = {"webtoon": "#B8B8B8", "manga": "#D9D9D9"}

_SHOT_TYPES: dict[str, dict[str, list[int]]] = json.loads((_DIR / "shot_types.json").read_text())
SHOT_TYPE_NAMES: tuple[str, ...] = tuple(_SHOT_TYPES)


@dataclass(frozen=True)
class ShotTypeEntry:
    gen: tuple[int, int]


def load_shot_type(name: str) -> ShotTypeEntry:
    w, h = _SHOT_TYPES[name]["gen"]  # unknown name -> KeyError
    return ShotTypeEntry(gen=(w, h))


def manga_size(gen: tuple[int, int]) -> tuple[int, int]:
    """Same aspect as gen at 600 dpi, fitted into the 120x85 mm frame."""
    long, short = max(gen), min(gen)
    k = min(2835 / long, 2008 / short)
    return (round(gen[0] * k), round(gen[1] * k))


def load_pose(name: str, data_dir: Path = _DIR) -> dict[str, Vec3]:
    """Bone -> Euler degrees. FileNotFoundError if unknown; ValueError for a bad name or file."""
    raw: dict[str, list[float]] = json.loads(
        (data_dir / "poses" / f"{check_name(name, 'pose')}.json").read_text()
    )
    try:
        pose = {bone: (float(x), float(y), float(z)) for bone, (x, y, z) in raw.items()}
    except (AttributeError, TypeError, ValueError):
        raise ValueError(f"malformed pose {name!r}") from None
    if unknown := sorted(set(pose) - set(BONES)):
        raise ValueError(f"pose {name!r} has unknown bones {unknown}")
    return pose


def load_palette(
    character_id: CharacterId, target: Literal["manga", "webtoon"], outfit: Literal["A", "B"]
) -> dict[str, str]:
    d = json.loads(
        (_DIR / "palettes" / f"{check_name(character_id, 'character')}.json").read_text()
    )
    return d[target][outfit]


def load_packs(data_dir: Path) -> dict[CharacterId, CharacterPack]:
    """Exactly the three spike packs; never globs, so pins/ is excluded."""
    ids = ("char_aiko", "char_ren", "char_mei")
    return {
        i: CharacterPack.model_validate_json(
            (data_dir / "characters" / "packs" / f"{i}.json").read_text()
        )
        for i in ids
    }
