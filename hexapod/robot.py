"""HexapodRobot: builds the graph, solves 2-link IK, updates pose.

Leg numbering and anchor positions (body frame, origin at center):
    L0: (-length/2, -width/2, 0)  rear left
    L1: (-length/2, +width/2, 0)  rear right
    L2: (0,         -width/2, 0)  mid left
    L3: (0,         +width/2, 0)  mid right
    L4: (+length/2, -width/2, 0)  front left
    L5: (+length/2, +width/2, 0)  front right

Body frame: X = forward (along length), Y = left, Z = up.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from hexapod.geometry import rotation_from_euler_zyx, normalize
from hexapod.graph import RobotGraph, JointNode, SegmentEdge, NodeType


@dataclass
class BodyConfig:
    length: float  # along X (longer side)
    width: float   # along Y (shorter side)
    mass: float    # kg, point mass at center


@dataclass
class LegConfig:
    upper_length: float  # hip to knee
    lower_length: float  # knee to foot
    max_hip_torque: float = 10.0   # Nm
    max_knee_torque: float = 8.0   # Nm


@dataclass
class HexapodRobot:
    body_config: BodyConfig
    leg_configs: list[LegConfig]  # length 6

    # Body pose
    body_position: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.15]))
    body_orientation_euler: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0]))  # yaw, pitch, roll

    # Foot state (set by user before solving)
    foot_positions: np.ndarray | None = None       # (6, 3)
    foot_contacts: np.ndarray | None = None        # (6,) bool
    foot_surface_normals: np.ndarray | None = None  # (6, 3)

    # Built internally
    graph: RobotGraph = field(init=False)

    def __post_init__(self) -> None:
        self.graph = RobotGraph()
        self._build_graph()
        if self.foot_positions is None:
            self.foot_positions = self._default_foot_positions()
        if self.foot_contacts is None:
            self.foot_contacts = np.ones(6, dtype=bool)
        if self.foot_surface_normals is None:
            self.foot_surface_normals = np.tile([0.0, 0.0, 1.0], (6, 1))
        self.update_positions()

    # ------------------------------------------------------------------
    # Body geometry
    # ------------------------------------------------------------------

    @property
    def body_rotation_matrix(self) -> np.ndarray:
        return rotation_from_euler_zyx(*self.body_orientation_euler)

    @property
    def gravity(self) -> np.ndarray:
        return np.array([0.0, 0.0, -9.81])

    def anchor_positions_body_frame(self) -> np.ndarray:
        """(6, 3) anchor positions in body frame."""
        L = self.body_config.length
        W = self.body_config.width
        return np.array([
            [-L / 2, -W / 2, 0.0],
            [-L / 2, +W / 2, 0.0],
            [   0.0, -W / 2, 0.0],
            [   0.0, +W / 2, 0.0],
            [+L / 2, -W / 2, 0.0],
            [+L / 2, +W / 2, 0.0],
        ])

    def anchor_positions_world(self) -> np.ndarray:
        """(6, 3) anchor positions in world frame."""
        R = self.body_rotation_matrix
        anchors_body = self.anchor_positions_body_frame()
        return (R @ anchors_body.T).T + self.body_position

    def body_rectangle_corners(self) -> np.ndarray:
        """4 corners of the body rectangle in world frame, for drawing."""
        L = self.body_config.length
        W = self.body_config.width
        corners_body = np.array([
            [-L / 2, -W / 2, 0.0],
            [+L / 2, -W / 2, 0.0],
            [+L / 2, +W / 2, 0.0],
            [-L / 2, +W / 2, 0.0],
        ])
        R = self.body_rotation_matrix
        return (R @ corners_body.T).T + self.body_position

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> None:
        for i in range(6):
            lc = self.leg_configs[i]

            hip = JointNode(
                node_id=f"hip_L{i}",
                node_type=NodeType.HIP,
                position=np.zeros(3),
                joint_dof=2,
                max_torque=lc.max_hip_torque,
            )
            knee = JointNode(
                node_id=f"knee_L{i}",
                node_type=NodeType.KNEE,
                position=np.zeros(3),
                joint_dof=1,
                max_torque=lc.max_knee_torque,
            )
            foot = JointNode(
                node_id=f"foot_L{i}",
                node_type=NodeType.FOOT,
                position=np.zeros(3),
            )

            self.graph.add_node(hip)
            self.graph.add_node(knee)
            self.graph.add_node(foot)

            self.graph.add_edge(SegmentEdge(
                edge_id=f"upper_L{i}",
                parent_node_id=hip.node_id,
                child_node_id=knee.node_id,
                length=lc.upper_length,
            ))
            self.graph.add_edge(SegmentEdge(
                edge_id=f"lower_L{i}",
                parent_node_id=knee.node_id,
                child_node_id=foot.node_id,
                length=lc.lower_length,
            ))

    # ------------------------------------------------------------------
    # Position update (forward geometry + IK for knees)
    # ------------------------------------------------------------------

    def update_positions(
        self,
        ik_mode: str = "preferred_down",
        force_hints: np.ndarray | None = None,
    ) -> None:
        """Recompute all node positions from the current body pose and foot positions.

        Args:
            ik_mode: "preferred_down" uses the classic heuristic (knee bends down).
                     "min_torque" places the knee to minimize knee joint torque,
                     using force_hints as the expected force direction at each foot.
            force_hints: (6, 3) array of expected force vectors at each foot.
                         Only used when ik_mode="min_torque".
        """
        anchors_world = self.anchor_positions_world()

        for i in range(6):
            hip_pos = anchors_world[i]
            foot_pos = self.foot_positions[i]
            lc = self.leg_configs[i]

            if ik_mode == "min_torque" and force_hints is not None:
                knee_pos = self._solve_knee_min_torque(
                    hip_pos, foot_pos,
                    lc.upper_length, lc.lower_length,
                    force_direction=force_hints[i],
                )
            else:
                knee_pos = self._solve_knee_position(
                    hip_pos, foot_pos,
                    lc.upper_length, lc.lower_length,
                    preferred_down=np.array([0.0, 0.0, -1.0]),
                )

            self.graph.nodes[f"hip_L{i}"].position = hip_pos
            self.graph.nodes[f"knee_L{i}"].position = knee_pos
            self.graph.nodes[f"foot_L{i}"].position = foot_pos
            self.graph.nodes[f"foot_L{i}"].is_contact = bool(self.foot_contacts[i])
            self.graph.nodes[f"foot_L{i}"].surface_normal = self.foot_surface_normals[i]

    # ------------------------------------------------------------------
    # 2-link IK
    # ------------------------------------------------------------------

    @staticmethod
    def _knee_circle_params(
        hip: np.ndarray,
        foot: np.ndarray,
        upper_len: float,
        lower_len: float,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray] | None:
        """Compute the knee circle parameterization.

        Returns (center, radius, u, v, w) where the knee position at angle
        theta is:  center + radius * (cos(theta) * v + sin(theta) * w)

        u = unit vector along hip->foot
        v, w = orthonormal basis vectors in the circle plane

        Returns None if the geometry is degenerate (unreachable, coincident, etc.)
        """
        hip_to_foot = foot - hip
        d = np.linalg.norm(hip_to_foot)

        if d < 1e-12 or d > upper_len + lower_len or d < abs(upper_len - lower_len):
            return None

        cos_alpha = np.clip(
            (upper_len**2 + d**2 - lower_len**2) / (2 * upper_len * d),
            -1.0, 1.0,
        )
        sin_alpha = np.sqrt(1.0 - cos_alpha**2)

        u = hip_to_foot / d
        center = hip + u * (upper_len * cos_alpha)
        radius = upper_len * sin_alpha

        # Build orthonormal basis (v, w) perpendicular to u
        arb = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(u, arb)) > 0.9:
            arb = np.array([0.0, 1.0, 0.0])
        v = arb - np.dot(arb, u) * u
        v = v / np.linalg.norm(v)
        w = np.cross(u, v)

        return center, radius, u, v, w

    @staticmethod
    def _solve_knee_position(
        hip: np.ndarray,
        foot: np.ndarray,
        upper_len: float,
        lower_len: float,
        preferred_down: np.ndarray,
    ) -> np.ndarray:
        """Find the knee position given hip and foot using geometric 2-link IK.

        The knee lies on a circle in 3D.  *preferred_down* biases which
        point on that circle is chosen (typically downward so the knee
        bends "down" like a real leg).
        """
        params = HexapodRobot._knee_circle_params(hip, foot, upper_len, lower_len)
        if params is None:
            return HexapodRobot._knee_fallback(hip, foot, upper_len, lower_len)

        center, radius, u, v, w = params

        # Project preferred_down into the circle plane (v, w basis)
        pv = np.dot(preferred_down, v)
        pw = np.dot(preferred_down, w)
        pn = np.sqrt(pv**2 + pw**2)
        if pn < 1e-10:
            theta = 0.0
        else:
            theta = np.arctan2(pw, pv)

        return center + radius * (np.cos(theta) * v + np.sin(theta) * w)

    @staticmethod
    def _solve_knee_min_torque(
        hip: np.ndarray,
        foot: np.ndarray,
        upper_len: float,
        lower_len: float,
        force_direction: np.ndarray,
    ) -> np.ndarray:
        """Find the knee position that minimizes the knee joint torque.

        The 3D knee torque magnitude is |F| * d_perp, where d_perp is the
        perpendicular distance from the knee to the line of action of the
        force through the foot.  Minimizing torque = minimizing d_perp =
        finding the point on the knee circle closest to the force line.

        The knee position on the circle is K(θ) = center + R*(cos θ·v + sin θ·w).
        The force line is L(t) = foot + t·f̂.

        The squared distance from K(θ) to the line is:
            d²(θ) = |K - foot|² - ((K - foot)·f̂)²

        Expanding with p = center - foot:
            K - foot = p + R*(cos θ·v + sin θ·w)

        d²(θ) = |p|² + R² + 2R*(cos θ·(p·v) + sin θ·(p·w))
               - [(p·f̂) + R*(cos θ·(v·f̂) + sin θ·(w·f̂))]²

        This is minimized analytically (it reduces to minimizing
        A + B cos θ + C sin θ for the non-squared terms, but the squared
        projection makes it quartic in cos/sin). We use a fast analytical
        approach: sample + refine, or solve the derivative.

        In practice we solve dg/dθ = 0 analytically.
        """
        params = HexapodRobot._knee_circle_params(hip, foot, upper_len, lower_len)
        if params is None:
            return HexapodRobot._knee_fallback(hip, foot, upper_len, lower_len)

        center, radius, u, v, w = params
        p = center - foot

        f_norm = np.linalg.norm(force_direction)
        if f_norm < 1e-12:
            # Zero force — fall back to preferred-down heuristic
            return HexapodRobot._solve_knee_position(
                hip, foot, upper_len, lower_len, np.array([0., 0., -1.]))

        fhat = force_direction / f_norm

        # Precompute dot products
        pv = np.dot(p, v)
        pw = np.dot(p, w)
        pf = np.dot(p, fhat)
        vf = np.dot(v, fhat)
        wf = np.dot(w, fhat)
        R = radius

        # d²(θ) = |p + R(cθ·v + sθ·w)|² - (p·f̂ + R(cθ·vf + sθ·wf))²
        #
        # Let g(θ) = d²(θ). We want to minimize g.
        #
        # g(θ) = [|p|² + R² + 2R(cθ·pv + sθ·pw)]
        #       - [pf² + 2R·pf(cθ·vf + sθ·wf) + R²(cθ·vf + sθ·wf)²]
        #
        # dg/dθ = 2R(-sθ·pv + cθ·pw)
        #        - 2R·pf(-sθ·vf + cθ·wf)
        #        - 2R²(cθ·vf + sθ·wf)(-sθ·vf + cθ·wf)
        #
        # Factor out 2R:
        # dg/dθ = 2R [(-sθ·pv + cθ·pw) - pf(-sθ·vf + cθ·wf)
        #             - R(cθ·vf + sθ·wf)(-sθ·vf + cθ·wf)]
        #
        # Let a = pv - pf·vf,  b = pw - pf·wf (linear terms)
        # Let the quadratic term use q = vf² + wf² (≤ 1)
        #
        # The derivative has the form:
        # dg/dθ ∝ (-sθ·a + cθ·b) - R·(cθ·vf + sθ·wf)(-sθ·vf + cθ·wf)
        #
        # The second part expands to:
        # -R·(cθ·sθ·(wf² - vf²) + (cθ² - sθ²)·vf·wf)  ... wait, let me redo:
        #
        # (cθ·vf + sθ·wf)(-sθ·vf + cθ·wf)
        # = -cθ·sθ·vf² + cθ²·vf·wf - sθ²·vf·wf + sθ·cθ·wf²
        # = cθ·sθ·(wf² - vf²) + (cθ² - sθ²)·vf·wf
        # = ½ sin(2θ)·(wf² - vf²) + cos(2θ)·vf·wf
        #
        # This is getting complex. Solve numerically over [0, 2π) — it's fast.

        # Evaluate d² at N uniform samples, then refine with golden section
        N = 72  # 5-degree steps
        thetas = np.linspace(0, 2 * np.pi, N, endpoint=False)
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)

        # Vectorized d² computation
        # K - foot = p + R*(cos·v + sin·w), shape (N, 3)
        K_minus_foot = p[None, :] + R * (cos_t[:, None] * v[None, :]
                                         + sin_t[:, None] * w[None, :])
        dist_sq = np.sum(K_minus_foot**2, axis=1)
        proj_sq = (K_minus_foot @ fhat) ** 2
        d_sq = dist_sq - proj_sq

        best_idx = np.argmin(d_sq)

        # Refine with golden section search around the best sample
        lo = thetas[best_idx] - 2 * np.pi / N
        hi = thetas[best_idx] + 2 * np.pi / N

        def d_sq_func(t):
            c, s = np.cos(t), np.sin(t)
            kf = p + R * (c * v + s * w)
            return np.dot(kf, kf) - np.dot(kf, fhat) ** 2

        gr = (np.sqrt(5) + 1) / 2
        for _ in range(50):  # converges to machine precision
            if hi - lo < 1e-14:
                break
            c1 = hi - (hi - lo) / gr
            c2 = lo + (hi - lo) / gr
            if d_sq_func(c1) < d_sq_func(c2):
                hi = c2
            else:
                lo = c1

        theta_opt = (lo + hi) / 2
        return center + radius * (np.cos(theta_opt) * v + np.sin(theta_opt) * w)

    @staticmethod
    def _knee_fallback(
        hip: np.ndarray, foot: np.ndarray, upper_len: float, lower_len: float,
    ) -> np.ndarray:
        """Fallback knee position for degenerate cases."""
        hip_to_foot = foot - hip
        d = np.linalg.norm(hip_to_foot)
        if d < 1e-12:
            warnings.warn("Hip and foot coincide; placing knee straight down.")
            return hip + np.array([0.0, 0.0, -upper_len])
        if d > upper_len + lower_len:
            warnings.warn(
                f"Foot unreachable (distance {d:.4f} m > "
                f"max reach {upper_len + lower_len:.4f} m). "
                "Extending leg straight.")
        elif d < abs(upper_len - lower_len):
            warnings.warn(
                f"Foot too close (distance {d:.4f} m < "
                f"min reach {abs(upper_len - lower_len):.4f} m). "
                "Extending leg straight.")
        return hip + (hip_to_foot / d) * upper_len

    # ------------------------------------------------------------------
    # Default foot positions
    # ------------------------------------------------------------------

    def _default_foot_positions(self) -> np.ndarray:
        """Neutral stance: feet splayed outward from anchors, on the ground."""
        anchors_world = self.anchor_positions_world()
        feet = np.empty((6, 3))

        for i in range(6):
            anchor = anchors_world[i]
            lc = self.leg_configs[i]
            # Direction outward from body center, projected to XY plane
            outward = anchor - self.body_position
            outward[2] = 0.0
            out_norm = np.linalg.norm(outward)
            if out_norm < 1e-10:
                outward = np.array([1.0, 0.0, 0.0])
            else:
                outward = outward / out_norm

            # Place foot outward from anchor, on the ground
            reach = lc.upper_length + lc.lower_length
            foot_xy = anchor[:2] + outward[:2] * reach * 0.5
            feet[i] = np.array([foot_xy[0], foot_xy[1], 0.0])

        return feet
