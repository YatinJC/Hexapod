"""Symmetric 6-foot stance on flat ground.

All feet in contact, body level. The expected result is equal reaction forces
(mg/6 each, purely vertical) and symmetric joint torques.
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

    # Use default foot positions (splayed outward, on the ground)
    solve_statics(robot)

    # Print results
    print("=== Flat Ground Symmetric Stance ===\n")
    expected_fz = robot.body_config.mass * 9.81 / 6
    print(f"Expected vertical force per foot: {expected_fz:.3f} N\n")

    for i in range(6):
        foot = robot.graph.nodes[f"foot_L{i}"]
        hip = robot.graph.nodes[f"hip_L{i}"]
        knee = robot.graph.nodes[f"knee_L{i}"]
        f = foot.normal_force if foot.normal_force is not None else np.zeros(3)
        print(f"Leg {i}:")
        print(f"  Foot pos:    {foot.position}")
        print(f"  Foot force:  {f}  (|F|={np.linalg.norm(f):.3f} N)")
        print(f"  Hip torque:  {hip.torque_magnitude:.4f} Nm "
              f"(max {hip.max_torque})")
        print(f"  Knee torque: {knee.torque_magnitude:.4f} Nm "
              f"(max {knee.max_torque})")
        print()

    # Visualize
    viz = HexapodVisualizer(robot)
    viz.draw()


if __name__ == "__main__":
    run()
