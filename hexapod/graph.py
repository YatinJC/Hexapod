"""Graph data structure for the hexapod robot.

Nodes represent joints (hip, knee) and endpoints (foot).
Edges represent rigid leg segments.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class NodeType(Enum):
    HIP = "hip"
    KNEE = "knee"
    FOOT = "foot"


@dataclass
class JointNode:
    """A node in the robot graph."""
    node_id: str
    node_type: NodeType
    position: np.ndarray  # shape (3,), world frame

    # Joint properties (None for FOOT nodes)
    joint_dof: Optional[int] = None
    rotation_axes: Optional[np.ndarray] = None  # (2,3) for hip, (3,) for knee
    max_torque: float = float("inf")

    # Computed by statics solver
    torque_vector: Optional[np.ndarray] = None  # shape (3,)
    torque_magnitude: Optional[float] = None
    torque_components: Optional[dict[str, float]] = None  # per-DOF breakdown

    # Foot-specific
    is_contact: bool = False
    normal_force: Optional[np.ndarray] = None   # shape (3,), reaction force
    surface_normal: Optional[np.ndarray] = None  # shape (3,), unit normal


@dataclass
class SegmentEdge:
    """An edge in the robot graph representing a rigid segment."""
    edge_id: str
    parent_node_id: str
    child_node_id: str
    length: float


@dataclass
class RobotGraph:
    """Graph-based representation of the hexapod."""
    nodes: dict[str, JointNode] = field(default_factory=dict)
    edges: dict[str, SegmentEdge] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)
    parent: dict[str, Optional[str]] = field(default_factory=dict)

    def add_node(self, node: JointNode) -> None:
        self.nodes[node.node_id] = node
        if node.node_id not in self.children:
            self.children[node.node_id] = []
        if node.node_id not in self.parent:
            self.parent[node.node_id] = None

    def add_edge(self, edge: SegmentEdge) -> None:
        self.edges[edge.edge_id] = edge
        self.parent[edge.child_node_id] = edge.parent_node_id
        if edge.parent_node_id not in self.children:
            self.children[edge.parent_node_id] = []
        self.children[edge.parent_node_id].append(edge.child_node_id)

    def get_leg_chain(self, leg_index: int) -> list[str]:
        """Return ordered node_ids [hip, knee, foot] for a leg."""
        return [
            f"hip_L{leg_index}",
            f"knee_L{leg_index}",
            f"foot_L{leg_index}",
        ]

    def get_all_feet(self) -> list[JointNode]:
        return [n for n in self.nodes.values() if n.node_type == NodeType.FOOT]

    def get_contact_feet(self) -> list[JointNode]:
        return [n for n in self.nodes.values()
                if n.node_type == NodeType.FOOT and n.is_contact]

    def get_all_joints(self) -> list[JointNode]:
        return [n for n in self.nodes.values()
                if n.node_type in (NodeType.HIP, NodeType.KNEE)]
