"""Inverse statics solver: contact forces and joint torques.

Phase 1: Solve ground reaction forces at contact feet.
Phase 2: Propagate forces foot-to-body to compute joint torques.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from hexapod.geometry import skew_symmetric, normalize
from hexapod.joints import HipJoint, KneeJoint

if TYPE_CHECKING:
    from hexapod.robot import HexapodRobot


def solve_statics(
    robot: HexapodRobot,
    friction_coeff: float = 0.8,
    ik_mode: str = "preferred_down",
    max_iterations: int = 5,
) -> None:
    """Run the full inverse statics pipeline on the robot.

    Args:
        robot: The hexapod robot to solve.
        friction_coeff: Coulomb friction coefficient for contact constraints.
        ik_mode: "preferred_down" uses the default knee-down heuristic.
                 "min_torque" iteratively adjusts knee positions to minimize
                 knee joint torques. It solves contact forces first, then
                 re-runs IK using the solved forces as hints, and repeats
                 until convergence.
        max_iterations: Maximum iterations for the min_torque IK loop.

    Updates the graph nodes in-place with contact forces and joint torques.
    """
    if ik_mode == "min_torque":
        # Phase 0: initial solve with default IK to get force estimates
        robot.update_positions(ik_mode="preferred_down")
        _solve_contact_forces(robot, friction_coeff)

        for iteration in range(max_iterations):
            # Gather current foot forces as hints for IK
            force_hints = np.zeros((6, 3))
            for i in range(6):
                fn = robot.graph.nodes[f"foot_L{i}"].normal_force
                if fn is not None:
                    force_hints[i] = fn

            # Re-solve IK with torque-minimizing knee placement
            robot.update_positions(ik_mode="min_torque", force_hints=force_hints)

            # Re-solve contact forces (foot positions unchanged, but knee
            # positions affect nothing here since legs are massless — so
            # contact forces are actually independent of knee position.
            # One iteration is sufficient.)
            break

        _solve_contact_forces(robot, friction_coeff)
    else:
        robot.update_positions(ik_mode="preferred_down")
        _solve_contact_forces(robot, friction_coeff)

    _solve_joint_torques(robot)
    _verify_equilibrium(robot)


# ----------------------------------------------------------------------
# Phase 1: Contact forces
# ----------------------------------------------------------------------

def _solve_contact_forces(robot: HexapodRobot, friction_coeff: float) -> None:
    """Solve for ground reaction forces at contact feet."""
    contact_indices = [i for i in range(6) if robot.foot_contacts[i]]
    n = len(contact_indices)

    if n == 0:
        warnings.warn("No contact feet — equilibrium impossible.")
        return

    weight = robot.body_config.mass * robot.gravity  # points down

    contact_positions = np.array([
        robot.graph.nodes[f"foot_L{i}"].position for i in contact_indices
    ])
    contact_normals = np.array([
        robot.foot_surface_normals[i] for i in contact_indices
    ])

    # Assemble equilibrium: A @ f = b
    # f = [F0x, F0y, F0z, F1x, F1y, F1z, ...], length 3n
    A = np.zeros((6, 3 * n))
    b = np.zeros(6)

    # Force balance: sum(F_i) = -weight
    for j in range(n):
        A[0:3, 3 * j:3 * j + 3] = np.eye(3)
    b[0:3] = -weight

    # Moment balance about CoM: sum(r_i x F_i) = 0
    for j in range(n):
        r = contact_positions[j] - robot.body_position
        A[3:6, 3 * j:3 * j + 3] = skew_symmetric(r)
    b[3:6] = 0.0

    # Solve
    if n <= 2:
        # Exactly determined or under-determined (n=1 is over-constrained
        # for moments but we do least-squares anyway)
        f, *_ = np.linalg.lstsq(A, b, rcond=None)
    else:
        f = _solve_qp(A, b, n, contact_normals, friction_coeff)

    # Store forces on foot nodes
    forces = f.reshape(n, 3)
    for idx, leg_i in enumerate(contact_indices):
        robot.graph.nodes[f"foot_L{leg_i}"].normal_force = forces[idx]

    # Non-contact feet get zero force
    for i in range(6):
        if not robot.foot_contacts[i]:
            robot.graph.nodes[f"foot_L{i}"].normal_force = np.zeros(3)


def _solve_qp(
    A: np.ndarray,
    b: np.ndarray,
    n: int,
    normals: np.ndarray,
    friction_coeff: float,
) -> np.ndarray:
    """Minimum-norm contact forces with non-tensile + friction constraints.

    Tries scipy first; falls back to numpy pseudoinverse.
    """
    try:
        from scipy.optimize import minimize

        def objective(f: np.ndarray) -> float:
            return float(np.dot(f, f))

        def grad(f: np.ndarray) -> np.ndarray:
            return 2.0 * f

        # Equality: A @ f = b
        eq_constraint = {
            "type": "eq",
            "fun": lambda f: A @ f - b,
            "jac": lambda f: A,
        }

        # Inequality constraints: normal force >= 0, friction cone
        ineq_constraints = []
        for j in range(n):
            nj = normals[j]
            j3 = 3 * j

            # f_i . n_i >= 0  (non-tensile)
            def _normal_constraint(f, _j3=j3, _nj=nj):
                return float(np.dot(f[_j3:_j3 + 3], _nj))

            ineq_constraints.append({
                "type": "ineq",
                "fun": _normal_constraint,
            })

            # Friction cone: mu * f_normal - ||f_tangential|| >= 0
            def _friction_constraint(f, _j3=j3, _nj=nj, _mu=friction_coeff):
                fi = f[_j3:_j3 + 3]
                f_normal = np.dot(fi, _nj)
                f_tangential = fi - f_normal * _nj
                return _mu * f_normal - np.linalg.norm(f_tangential)

            ineq_constraints.append({
                "type": "ineq",
                "fun": _friction_constraint,
            })

        # Initial guess: pseudoinverse solution
        f0 = A.T @ np.linalg.solve(A @ A.T, b)

        result = minimize(
            objective,
            f0,
            jac=grad,
            method="SLSQP",
            constraints=[eq_constraint] + ineq_constraints,
            options={"maxiter": 500, "ftol": 1e-12},
        )

        if not result.success:
            warnings.warn(f"QP solver did not converge: {result.message}. "
                          "Using pseudoinverse fallback.")
            return f0
        return result.x

    except ImportError:
        warnings.warn("scipy not installed — using pseudoinverse (no friction "
                       "constraints).")
        return A.T @ np.linalg.solve(A @ A.T, b)


# ----------------------------------------------------------------------
# Phase 2: Joint torques
# ----------------------------------------------------------------------

def _solve_joint_torques(robot: HexapodRobot) -> None:
    """Compute torques at every hip and knee, working from foot to body."""
    R = robot.body_rotation_matrix
    anchors_body = robot.anchor_positions_body_frame()

    for i in range(6):
        hip_node = robot.graph.nodes[f"hip_L{i}"]
        knee_node = robot.graph.nodes[f"knee_L{i}"]
        foot_node = robot.graph.nodes[f"foot_L{i}"]

        foot_force = foot_node.normal_force
        if foot_force is None:
            foot_force = np.zeros(3)

        hip_pos = hip_node.position
        knee_pos = knee_node.position
        foot_pos = foot_node.position

        # --- Knee torque ---
        hinge_axis = KneeJoint.compute_hinge_axis(hip_pos, knee_pos, foot_pos)
        knee_node.rotation_axes = hinge_axis

        tau_knee_3d, tau_knee_hinge = KneeJoint.compute_torque(
            knee_pos, foot_force, foot_pos, hinge_axis)
        knee_node.torque_vector = tau_knee_3d
        knee_node.torque_magnitude = abs(tau_knee_hinge)
        knee_node.torque_components = {"hinge": tau_knee_hinge}

        # --- Hip torque ---
        anchor_dir = anchors_body[i]
        anchor_norm = np.linalg.norm(anchor_dir)
        if anchor_norm > 1e-10:
            anchor_dir = anchor_dir / anchor_norm
        else:
            anchor_dir = np.array([1.0, 0.0, 0.0])

        hip_axes = HipJoint.compute_axes(R, anchor_dir)
        hip_node.rotation_axes = hip_axes

        tau_hip_3d = HipJoint.compute_torque(hip_pos, foot_force, foot_pos)
        # yaw: about body normal (perpendicular to body plane) — swings leg fore/aft
        # lift: about elevation axis (parallel to body plane) — raises/lowers leg
        tau_hip_yaw = float(np.dot(tau_hip_3d, hip_axes[0]))
        tau_hip_lift = float(np.dot(tau_hip_3d, hip_axes[1]))

        hip_node.torque_vector = tau_hip_3d
        hip_node.torque_magnitude = np.sqrt(tau_hip_yaw**2 + tau_hip_lift**2)
        hip_node.torque_components = {"yaw": tau_hip_yaw, "lift": tau_hip_lift}


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------

def _verify_equilibrium(robot: HexapodRobot, tol: float = 1e-4) -> None:
    """Sanity-check that contact forces satisfy static equilibrium."""
    weight = robot.body_config.mass * robot.gravity
    total_force = np.zeros(3)
    total_moment = np.zeros(3)

    for foot in robot.graph.get_all_feet():
        f = foot.normal_force if foot.normal_force is not None else np.zeros(3)
        total_force += f
        r = foot.position - robot.body_position
        total_moment += np.cross(r, f)

    force_residual = total_force + weight  # should be ~0
    moment_residual = total_moment         # should be ~0

    if np.linalg.norm(force_residual) > tol:
        warnings.warn(f"Force balance residual: {force_residual} "
                       f"(norm={np.linalg.norm(force_residual):.6f})")
    if np.linalg.norm(moment_residual) > tol:
        warnings.warn(f"Moment balance residual: {moment_residual} "
                       f"(norm={np.linalg.norm(moment_residual):.6f})")

    # Check max torque violations
    for joint in robot.graph.get_all_joints():
        if (joint.torque_magnitude is not None
                and joint.torque_magnitude > joint.max_torque):
            warnings.warn(
                f"{joint.node_id}: torque {joint.torque_magnitude:.3f} Nm "
                f"exceeds max {joint.max_torque:.3f} Nm")
