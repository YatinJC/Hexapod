"""Rotation matrices, transforms, and vector utilities.

All angles in radians. All vectors are numpy arrays of shape (3,).
"""

import numpy as np


def rotation_x(angle: float) -> np.ndarray:
    """3x3 rotation matrix about the X axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [1, 0,  0],
        [0, c, -s],
        [0, s,  c],
    ])


def rotation_y(angle: float) -> np.ndarray:
    """3x3 rotation matrix about the Y axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [ c, 0, s],
        [ 0, 1, 0],
        [-s, 0, c],
    ])


def rotation_z(angle: float) -> np.ndarray:
    """3x3 rotation matrix about the Z axis."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])


def rotation_from_euler_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """3x3 rotation matrix from ZYX Euler angles.

    Convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    return rotation_z(yaw) @ rotation_y(pitch) @ rotation_x(roll)


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric matrix from a 3-vector.

    skew(v) @ w == np.cross(v, w) for any w.
    """
    return np.array([
        [    0, -v[2],  v[1]],
        [ v[2],     0, -v[0]],
        [-v[1],  v[0],     0],
    ])


def normalize(v: np.ndarray) -> np.ndarray:
    """Return the unit vector of v. Raises ValueError if zero-length."""
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return v / n
