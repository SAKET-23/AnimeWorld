"""Pure-numpy camera helpers shared by the art spike (Blender camera space: -Z forward, +X right, +Y up)."""

import numpy as np

from studio.contracts.v0 import CameraSpec, Vec3


def world_to_camera_dir(direction: Vec3, camera: CameraSpec) -> Vec3:
    """Rotate a world-space direction (Z-up, right-handed) into camera space.

    Positive roll_deg turns the camera counter-clockwise about its view axis.
    """
    fwd = np.subtract(camera.look_at_xyz, camera.position_xyz).astype(np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, (0.0, 0.0, 1.0))
    if np.linalg.norm(right) < 1e-9:  # shortcut: looking straight up/down, take world +X as right
        right = np.array((1.0, 0.0, 0.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    r = np.radians(camera.roll_deg)
    right, up = right * np.cos(r) + up * np.sin(r), up * np.cos(r) - right * np.sin(r)
    d = np.asarray(direction, dtype=np.float64)
    return (float(d @ right), float(d @ up), float(-(d @ fwd)))
