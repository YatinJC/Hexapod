"""Joint constraint helpers for hip (2-DOF) and knee (1-DOF hinge)."""

import numpy as np
from hexapod.geometry import normalize


class HipJoint:
    """2-DOF hip joint: azimuth (about body normal) + elevation."""

    @staticmethod
    def compute_axes(body_orientation: np.ndarray,
                     anchor_direction_body: np.ndarray) -> np.ndarray:
        """Compute the two rotation axes in world frame.

        Args:
            body_orientation: 3x3 rotation matrix of the body.
            anchor_direction_body: unit vector from body center toward this
                hip's anchor point, in body frame.

        Returns:
            (2, 3) array of [azimuth_axis, elevation_axis] in world frame.
        """
        # Azimuth axis = body normal (body's local Z in world frame)
        azimuth_axis = body_orientation[:, 2]

        # Outward direction from body center to anchor, in world frame
        outward = body_orientation @ anchor_direction_body

        # Elevation axis = perpendicular to both azimuth and outward
        elevation_axis = normalize(np.cross(azimuth_axis, outward))

        return np.array([azimuth_axis, elevation_axis])

    @staticmethod
    def compute_torque(hip_pos: np.ndarray,
                       foot_force: np.ndarray,
                       foot_pos: np.ndarray) -> np.ndarray:
        """3D torque at the hip from the foot reaction force.

        tau_hip = -(foot_pos - hip_pos) x F_foot
        """
        r = foot_pos - hip_pos
        return -np.cross(r, foot_force)


class KneeJoint:
    """1-DOF knee hinge joint."""

    @staticmethod
    def compute_hinge_axis(hip_pos: np.ndarray,
                           knee_pos: np.ndarray,
                           foot_pos: np.ndarray) -> np.ndarray:
        """Compute the knee hinge axis from the leg geometry.

        The axis is perpendicular to the plane of (hip, knee, foot).
        Falls back to world Z if the three points are collinear.
        """
        upper = hip_pos - knee_pos
        lower = foot_pos - knee_pos
        axis = np.cross(upper, lower)
        norm = np.linalg.norm(axis)
        if norm < 1e-10:
            return np.array([0.0, 0.0, 1.0])
        return axis / norm

    @staticmethod
    def compute_torque(knee_pos: np.ndarray,
                       foot_force: np.ndarray,
                       foot_pos: np.ndarray,
                       hinge_axis: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute knee torque.

        Returns:
            torque_3d: full 3D torque vector at the knee
            torque_about_hinge: scalar component along the hinge axis
        """
        r = foot_pos - knee_pos
        torque_3d = -np.cross(r, foot_force)
        torque_about_hinge = float(np.dot(torque_3d, hinge_axis))
        return torque_3d, torque_about_hinge
