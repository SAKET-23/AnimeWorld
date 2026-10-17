"""ShotSpec + CharacterPacks -> StageScript: typed staging commands only (ADR-13), no bpy."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
)

from studio.contracts.v0 import CharacterId, CharacterPack, PropId, ShotId, ShotSpec, Vec3
from studio.spikes.art.data import BONES, check_name, load_pose, load_shot_type, manga_size


class StagingError(ValueError):
    """The ShotSpec cannot be staged (unknown pose, state, shot type, set, prop or pack)."""


def _bone(name: str) -> str:
    if name not in BONES:
        raise ValueError(f"unknown bone {name!r}")
    return name


# Strings a Blender worker will consume are allowlisted, never free text (ADR-13).
SetName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+$")]
Bone = Annotated[str, AfterValidator(_bone)]
Injury = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9 _-]+$")]


class _Cmd(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoadSet(_Cmd):
    op: Literal["load_set"]
    set_name: SetName


class PlaceCharacter(_Cmd):
    op: Literal["place_character"]
    character_id: CharacterId
    height_cm: float
    position_xyz: Vec3
    facing_deg: float
    mark_side: Literal["left", "right"] | None
    outfit: Literal["A", "B"]
    injuries: list[Injury]


class ApplyPose(_Cmd):
    op: Literal["apply_pose"]
    character_id: CharacterId
    bones: dict[Bone, Vec3]  # Euler degrees


class AttachProp(_Cmd):
    op: Literal["attach_prop"]
    prop_id: PropId
    character_id: CharacterId | None
    bone: Bone | None
    position_xyz: Vec3 | None


class SetCamera(_Cmd):
    op: Literal["set_camera"]
    focal_length_mm: float
    position_xyz: Vec3
    look_at_xyz: Vec3
    roll_deg: float
    sensor_width_mm: float = 36.0


class SetKeyLight(_Cmd):
    op: Literal["set_key_light"]
    direction_xyz: Vec3  # points toward the light (SD-01-05)


class RenderPasses(_Cmd):
    op: Literal["render_passes"]
    sizes: dict[Literal["gen", "out_webtoon", "out_manga"], tuple[int, int]]


Command = Annotated[
    LoadSet | PlaceCharacter | ApplyPose | AttachProp | SetCamera | SetKeyLight | RenderPasses,
    Field(discriminator="op"),
]


class StageScript(_Cmd):
    schema_version: Literal["stagescript.v0"]
    shot_id: ShotId
    commands: list[Command]


def _mark_side(pack: CharacterPack) -> Literal["left", "right"] | None:
    locs = [m.location.lower() for m in pack.physical_invariants.permanent_marks]
    if any("left" in loc for loc in locs):
        return "left"
    if any("right" in loc for loc in locs):
        return "right"
    return None


def compile_shot(
    shot: ShotSpec, packs: Mapping[CharacterId, CharacterPack], data_dir: Path
) -> StageScript:
    try:
        return _compile(shot, packs, data_dir)
    except ValidationError as exc:  # an unsafe bone or injury string from a pack
        raise StagingError(str(exc)) from None


def _known(name: str, what: str, folder: Path) -> bool:
    """True if `name` is an allowlisted name with a JSON file in `folder` (no path splicing)."""
    try:
        check_name(name, what)
    except ValueError:
        return False
    return (folder / f"{name}.json").is_file()


def _compile(
    shot: ShotSpec, packs: Mapping[CharacterId, CharacterPack], data_dir: Path
) -> StageScript:
    uri = shot.scene_environment.set_uri
    set_name = uri.removeprefix("set:")
    if not uri.startswith("set:") or not _known(set_name, "set", data_dir / "sets"):
        raise StagingError(f"unknown set {uri!r}")
    try:
        gen = load_shot_type(shot.camera_spec.shot_type).gen
    except KeyError:
        raise StagingError(f"unknown shot type {shot.camera_spec.shot_type!r}") from None

    places: list[Command] = []
    poses: list[Command] = []
    for c in shot.characters_in_shot:
        pack = packs.get(c.character_id)
        if pack is None:
            raise StagingError(f"no pack for {c.character_id}")
        ids = [s.state_id for s in pack.temporal_states]
        if c.state_id not in ids[:2]:
            raise StagingError(f"{c.character_id} has no state {c.state_id!r}")
        idx = ids.index(c.state_id)
        places.append(
            PlaceCharacter(
                op="place_character",
                character_id=c.character_id,
                height_cm=pack.physical_invariants.height_cm,
                position_xyz=c.stage_position_xyz,
                facing_deg=c.facing_deg,
                mark_side=_mark_side(pack),
                outfit="A" if idx == 0 else "B",
                injuries=list(pack.temporal_states[idx].active_injuries),
            )
        )
        try:
            bones = load_pose(c.pose, data_dir)
        except FileNotFoundError:
            raise StagingError(f"unknown pose {c.pose!r}") from None
        except ValueError as exc:  # bad name, bad JSON or unknown bones
            raise StagingError(str(exc)) from None
        poses.append(ApplyPose(op="apply_pose", character_id=c.character_id, bones=bones))

    props: list[Command] = []
    for prop_id in shot.props_in_shot:
        held = next(
            (
                (c.character_id, a.attach_bone)
                for c in shot.characters_in_shot
                for a in packs[c.character_id].accessories
                if a.item_id == prop_id
            ),
            None,
        )
        if held is not None:
            props.append(
                AttachProp(
                    op="attach_prop",
                    prop_id=prop_id,
                    character_id=held[0],
                    bone=held[1],
                    position_xyz=None,
                )
            )
            continue
        if not _known(prop_id, "prop", data_dir / "props"):
            raise StagingError(f"unknown prop {prop_id!r}")
        x, y, z = json.loads((data_dir / "props" / f"{prop_id}.json").read_text())[
            "default_position"
        ]
        props.append(
            AttachProp(
                op="attach_prop",
                prop_id=prop_id,
                character_id=None,
                bone=None,
                position_xyz=(x, y, z),
            )
        )

    cam = shot.camera_spec
    return StageScript(
        schema_version="stagescript.v0",
        shot_id=shot.shot_id,
        commands=[
            LoadSet(op="load_set", set_name=set_name),
            *places,
            *poses,
            *props,
            SetCamera(
                op="set_camera",
                focal_length_mm=cam.focal_length_mm,
                position_xyz=cam.position_xyz,
                look_at_xyz=cam.look_at_xyz,
                roll_deg=cam.roll_deg,
            ),
            SetKeyLight(op="set_key_light", direction_xyz=shot.scene_environment.key_light_dir),
            RenderPasses(
                op="render_passes",
                sizes={
                    "gen": gen,
                    "out_webtoon": (1600, round(1600 * gen[1] / gen[0])),
                    "out_manga": manga_size(gen),
                },
            ),
        ],
    )
