"""3D matplotlib visualization of the hexapod robot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

if TYPE_CHECKING:
    from hexapod.robot import HexapodRobot
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import Axes3D


class HexapodVisualizer:
    def __init__(self, robot: HexapodRobot):
        self.robot = robot
        self.cmap = cm.RdYlGn_r  # green=low torque, red=high

    def draw(self, show: bool = True) -> tuple:
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.set_title("Hexapod Robot — Static Pose")

        self._draw_ground_plane(ax)
        self._draw_body(ax)
        self._draw_legs(ax)
        self._draw_joints(ax, fig)
        self._draw_force_vectors(ax)
        self._set_equal_aspect(ax)

        ax.view_init(elev=25, azim=-60)

        if show:
            plt.tight_layout()
            plt.show()
        return fig, ax

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_ground_plane(self, ax) -> None:
        # Gather all foot positions to size the ground
        feet = [n.position for n in self.robot.graph.get_all_feet()]
        all_xy = np.array(feet)[:, :2]
        margin = 0.1
        x_min, x_max = all_xy[:, 0].min() - margin, all_xy[:, 0].max() + margin
        y_min, y_max = all_xy[:, 1].min() - margin, all_xy[:, 1].max() + margin

        verts = [
            [x_min, y_min, 0],
            [x_max, y_min, 0],
            [x_max, y_max, 0],
            [x_min, y_max, 0],
        ]
        poly = Poly3DCollection([verts], alpha=0.12, facecolor="lightgray",
                                edgecolor="gray", linewidth=0.5)
        ax.add_collection3d(poly)

    def _draw_body(self, ax) -> None:
        corners = self.robot.body_rectangle_corners()
        poly = Poly3DCollection([corners.tolist()], alpha=0.35,
                                facecolor="skyblue", edgecolor="black",
                                linewidth=1.5)
        ax.add_collection3d(poly)

        # Center of mass
        c = self.robot.body_position
        ax.scatter(*c, color="black", s=100, zorder=10, depthshade=False)

    def _draw_legs(self, ax) -> None:
        for i in range(6):
            hip = self.robot.graph.nodes[f"hip_L{i}"].position
            knee = self.robot.graph.nodes[f"knee_L{i}"].position
            foot = self.robot.graph.nodes[f"foot_L{i}"].position

            # Upper segment
            ax.plot(*zip(hip, knee), color="dimgray", linewidth=2.5,
                    solid_capstyle="round")
            # Lower segment
            ax.plot(*zip(knee, foot), color="dimgray", linewidth=2.0,
                    solid_capstyle="round")

    def _draw_joints(self, ax, fig) -> None:
        # Collect torque ratios for colormap normalization
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)

        for i in range(6):
            hip = self.robot.graph.nodes[f"hip_L{i}"]
            knee = self.robot.graph.nodes[f"knee_L{i}"]
            foot = self.robot.graph.nodes[f"foot_L{i}"]

            # Hip
            hip_ratio = 0.0
            if hip.torque_magnitude is not None and hip.max_torque > 0:
                hip_ratio = min(hip.torque_magnitude / hip.max_torque, 1.0)
            ax.scatter(*hip.position, color=self.cmap(norm(hip_ratio)),
                       s=80, edgecolors="black", linewidth=0.5, zorder=5,
                       depthshade=False)

            # Knee
            knee_ratio = 0.0
            if knee.torque_magnitude is not None and knee.max_torque > 0:
                knee_ratio = min(knee.torque_magnitude / knee.max_torque, 1.0)
            ax.scatter(*knee.position, color=self.cmap(norm(knee_ratio)),
                       s=60, edgecolors="black", linewidth=0.5, zorder=5,
                       depthshade=False)

            # Foot
            if foot.is_contact:
                ax.scatter(*foot.position, color="royalblue", marker="v",
                           s=50, edgecolors="black", linewidth=0.5, zorder=5,
                           depthshade=False)
            else:
                ax.scatter(*foot.position, color="lightgray", marker="v",
                           s=50, edgecolors="gray", linewidth=0.5, zorder=5,
                           depthshade=False)

        # Torque colorbar
        sm = cm.ScalarMappable(cmap=self.cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.08)
        cbar.set_label("Torque ratio (torque / max torque)")

    def _draw_force_vectors(self, ax) -> None:
        max_force = 0.0
        contact_feet = self.robot.graph.get_contact_feet()
        for foot in contact_feet:
            if foot.normal_force is not None:
                mag = np.linalg.norm(foot.normal_force)
                if mag > max_force:
                    max_force = mag

        if max_force < 1e-10:
            return

        # Scale arrows so the largest is ~15% of body length
        arrow_scale = self.robot.body_config.length * 0.15 / max_force

        for foot in contact_feet:
            if foot.normal_force is None:
                continue
            f = foot.normal_force * arrow_scale
            p = foot.position
            ax.quiver(p[0], p[1], p[2], f[0], f[1], f[2],
                      color="orangered", arrow_length_ratio=0.2,
                      linewidth=1.8)

    def _set_equal_aspect(self, ax) -> None:
        """Set equal aspect ratio for 3D axes."""
        all_points = []
        for node in self.robot.graph.nodes.values():
            all_points.append(node.position)
        all_points.append(self.robot.body_position)
        pts = np.array(all_points)

        mid = (pts.max(axis=0) + pts.min(axis=0)) / 2
        span = (pts.max(axis=0) - pts.min(axis=0)).max() / 2
        span = max(span, 0.05)  # minimum span

        ax.set_xlim3d(mid[0] - span, mid[0] + span)
        ax.set_ylim3d(mid[1] - span, mid[1] + span)
        ax.set_zlim3d(mid[2] - span, mid[2] + span)
