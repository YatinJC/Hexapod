"""Tripod stance: 3 alternating legs in contact, 3 lifted.

Tests the underdetermined force solver with exactly 3 contacts.
"""

import numpy as np

from hexapod.robot import HexapodRobot, BodyConfig, LegConfig
from hexapod.statics import solve_statics
from hexapod.visualization import HexapodVisualizer


def run():
    body = BodyConfig(length=0.30, width=0.15, mass=2.0)
    leg = LegConfig(upper_length=0.08, lower_length=0.12,
                    max_hip_torque=10.0, max_knee_torque=8.0)

    robot = HexapodRobot(
        body_config=body,
        leg_configs=[leg] * 6,
        body_position=np.array([0.0, 0.0, 0.12]),
        body_orientation_euler=np.array([0.0, 0.0, 0.0]),
    )

    # Tripod: L0, L3, L4 in contact; L1, L2, L5 lifted
    robot.foot_contacts = np.array([True, False, False, True, True, False])

    # Lift non-contact feet slightly
    for i in [1, 2, 5]:
        robot.foot_positions[i, 2] = 0.05

    solve_statics(robot)

    print("=== Tripod Stance ===\n")
    for i in range(6):
        foot = robot.graph.nodes[f"foot_L{i}"]
        hip = robot.graph.nodes[f"hip_L{i}"]
        knee = robot.graph.nodes[f"knee_L{i}"]
        f = foot.normal_force if foot.normal_force is not None else np.zeros(3)
        contact_str = "CONTACT" if foot.is_contact else "lifted"
        print(f"Leg {i} ({contact_str}):")
        print(f"  Foot force:  {f}  (|F|={np.linalg.norm(f):.3f} N)")
        print(f"  Hip torque:  {hip.torque_magnitude:.4f} Nm")
        print(f"  Knee torque: {knee.torque_magnitude:.4f} Nm")
        print()

    viz = HexapodVisualizer(robot)
    viz.draw()


if __name__ == "__main__":
    run()
