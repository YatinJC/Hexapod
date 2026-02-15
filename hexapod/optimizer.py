"""Stance optimizer: find foot positions that maximize stability.

Given which feet are in contact and their surface constraints, find the
(x, y) placement of each contact foot that maximizes the stability margin
(distance from CoM projection to the nearest edge of the support polygon),
subject to reachability and torque limits.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hexapod.robot import HexapodRobot


def stability_margin(contact_xy: np.ndarray, com_xy: np.ndarray) -> float:
    """Minimum distance from CoM to the edges of the support polygon.

    Positive = CoM inside polygon (stable).
    Negative = CoM outside polygon (unstable).

    Args:
        contact_xy: (N, 2) array of contact foot positions projected to XY.
        com_xy: (2,) array of CoM projected to XY.

    Returns:
        Stability margin in meters.
    """
    n = len(contact_xy)
    if n < 2:
        return -np.inf
    if n == 2:
        # Two contacts form a line segment, not a polygon.
        # Margin = 0 if CoM is on the segment, negative otherwise.
        a, b = contact_xy[0], contact_xy[1]
        ab = b - a
        ab_len = np.linalg.norm(ab)
        if ab_len < 1e-12:
            return -np.linalg.norm(com_xy - a)
        t = np.clip(np.dot(com_xy - a, ab) / (ab_len**2), 0, 1)
        closest = a + t * ab
        return -np.linalg.norm(com_xy - closest)

    # N >= 3: compute convex hull
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(contact_xy)
    except Exception:
        return -np.inf

    # hull.equations: each row is [a, b, c] where a*x + b*y + c <= 0
    # for points inside the hull.  The normals [a, b] are unit vectors.
    # Signed distance from com to each half-plane boundary:
    #   d_i = a_i * com_x + b_i * com_y + c_i
    # Inside means d_i <= 0, so the stability margin is -max(d_i).
    distances = hull.equations[:, :2] @ com_xy + hull.equations[:, 2]
    return float(-np.max(distances))


def optimize_stance(
    robot: HexapodRobot,
    ik_mode: str = "min_torque",
    torque_safety_factor: float = 0.9,
    friction_coeff: float = 0.8,
) -> dict:
    """Find foot positions that maximize the stability margin.

    Optimizes the (x, y) position of each contact foot on its surface
    plane, subject to:
      - Reachability: each foot within the leg's kinematic range
      - Torque limits: all joint torques <= max_torque * safety_factor

    The body pose (position + orientation) is held fixed.

    Args:
        robot: HexapodRobot with body pose, foot_contacts, and
               foot_surface_normals already set.  foot_positions are
               used as the initial guess and will be updated in-place
               with the optimal solution.
        ik_mode: IK mode passed to solve_statics.
        torque_safety_factor: Fraction of max_torque allowed (0..1).
        friction_coeff: Friction coefficient for contact force solver.

    Returns:
        Dict with keys:
          "margin": final stability margin (m)
          "success": whether the optimizer converged
          "message": optimizer status message
          "iterations": number of function evaluations
    """
    from scipy.optimize import minimize
    from hexapod.statics import solve_statics

    contact_indices = [i for i in range(6) if robot.foot_contacts[i]]
    n_contacts = len(contact_indices)

    if n_contacts < 3:
        warnings.warn("Need at least 3 contact feet to form a support polygon.")
        return {"margin": -np.inf, "success": False,
                "message": "< 3 contacts", "iterations": 0}

    # Precompute hip positions and leg limits (fixed for duration of optimization)
    anchors = robot.anchor_positions_world()
    leg_configs = [robot.leg_configs[i] for i in contact_indices]
    hip_positions = anchors[contact_indices]

    # Surface planes: each contact foot lies on a plane defined by
    # its current z and its surface normal.  For optimization we
    # parameterize (x, y) and derive z from the plane equation.
    surface_origins = robot.foot_positions[contact_indices].copy()
    surface_normals = robot.foot_surface_normals[contact_indices].copy()

    def foot_z_from_xy(x, y, origin, normal):
        """Z coordinate on the surface plane given (x, y)."""
        if abs(normal[2]) < 1e-10:
            return origin[2]
        return origin[2] - (normal[0] * (x - origin[0])
                            + normal[1] * (y - origin[1])) / normal[2]

    # Pack initial guess: [x0, y0, x1, y1, ...]
    x0 = robot.foot_positions[contact_indices, :2].flatten()

    com_xy = robot.body_position[:2]

    def unpack_and_set(x):
        """Write optimization variables back to robot foot positions."""
        for j in range(n_contacts):
            ci = contact_indices[j]
            fx, fy = x[2 * j], x[2 * j + 1]
            fz = foot_z_from_xy(fx, fy, surface_origins[j], surface_normals[j])
            robot.foot_positions[ci] = [fx, fy, fz]

    def objective(x):
        """Negative stability margin (we minimize)."""
        contact_xy = x.reshape(n_contacts, 2)
        return -stability_margin(contact_xy, com_xy)

    # Reachability constraints (inequality: value >= 0)
    reach_constraints = []
    for j in range(n_contacts):
        lc = leg_configs[j]
        hip_xy = hip_positions[j]
        max_reach = lc.upper_length + lc.lower_length
        min_reach = abs(lc.upper_length - lc.lower_length)

        def _max_reach(x, _j=j, _hip=hip_xy, _max=max_reach,
                        _orig=surface_origins[j], _norm=surface_normals[j]):
            fx, fy = x[2 * _j], x[2 * _j + 1]
            fz = foot_z_from_xy(fx, fy, _orig, _norm)
            foot = np.array([fx, fy, fz])
            d = np.linalg.norm(foot - _hip)
            return _max - d  # >= 0

        def _min_reach(x, _j=j, _hip=hip_xy, _min=min_reach,
                        _orig=surface_origins[j], _norm=surface_normals[j]):
            fx, fy = x[2 * _j], x[2 * _j + 1]
            fz = foot_z_from_xy(fx, fy, _orig, _norm)
            foot = np.array([fx, fy, fz])
            d = np.linalg.norm(foot - _hip)
            return d - _min  # >= 0

        reach_constraints.append({"type": "ineq", "fun": _max_reach})
        reach_constraints.append({"type": "ineq", "fun": _min_reach})

    # Torque constraints: solve statics and check each joint
    def torque_constraint(x):
        """Minimum (torque_limit - actual_torque) across all joints. >= 0 means OK."""
        unpack_and_set(x)
        try:
            solve_statics(robot, friction_coeff=friction_coeff, ik_mode=ik_mode)
        except Exception:
            return -1.0

        worst_margin = np.inf
        for i in range(6):
            for prefix in ("hip", "knee"):
                node = robot.graph.nodes[f"{prefix}_L{i}"]
                if node.torque_magnitude is not None:
                    limit = node.max_torque * torque_safety_factor
                    margin = limit - node.torque_magnitude
                    worst_margin = min(worst_margin, margin)
        return float(worst_margin)

    all_constraints = reach_constraints + [
        {"type": "ineq", "fun": torque_constraint},
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            constraints=all_constraints,
            options={"maxiter": 200, "ftol": 1e-8},
        )

    # Apply the final solution
    unpack_and_set(result.x)
    solve_statics(robot, friction_coeff=friction_coeff, ik_mode=ik_mode)

    final_margin = -result.fun

    return {
        "margin": final_margin,
        "success": result.success,
        "message": result.message,
        "iterations": result.nfev,
    }
