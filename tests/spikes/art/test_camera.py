import pytest

from studio.contracts.v0 import CameraSpec
from studio.spikes.art.camera import world_to_camera_dir


def _cam(pos: tuple[float, float, float], roll: float = 0) -> CameraSpec:
    return CameraSpec(
        shot_type="medium",
        focal_length_mm=50,
        position_xyz=pos,
        look_at_xyz=(0, 0, 0),
        roll_deg=roll,
    )


def test_axes() -> None:
    cam = _cam((0, -10, 0))
    assert world_to_camera_dir((1, 0, 0), cam) == pytest.approx((1, 0, 0), abs=1e-6)
    assert world_to_camera_dir((0, 1, 0), cam) == pytest.approx((0, 0, -1), abs=1e-6)
    assert world_to_camera_dir((0, 0, 1), cam) == pytest.approx((0, 1, 0), abs=1e-6)


def test_flipped_camera() -> None:
    assert world_to_camera_dir((1, 0, 0), _cam((0, 10, 0))) == pytest.approx((-1, 0, 0), abs=1e-6)


def test_roll_quarter_turn() -> None:
    # counter-clockwise roll: the scene turns clockwise in frame, so world up lands on camera +X
    assert world_to_camera_dir((0, 0, 1), _cam((0, -10, 0), 90)) == pytest.approx(
        (1, 0, 0), abs=1e-6
    )


def test_straight_down_is_finite() -> None:
    # camera above looking down: the view axis (-Z) points at world -Z, so world -Z maps to camera -Z
    assert world_to_camera_dir((0, 0, -1), _cam((0, 0, 10))) == pytest.approx((0, 0, -1), abs=1e-6)
