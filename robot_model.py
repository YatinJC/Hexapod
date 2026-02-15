import numpy as np
from hexapod.robot import HexapodRobot, BodyConfig, LegConfig
from hexapod.statics import solve_statics
from hexapod.visualization import HexapodVisualizer

body = BodyConfig(length=0.30, width=0.15, mass=2.0)
leg = LegConfig(upper_length=0.08, lower_length=0.12)
robot = HexapodRobot(
    body_config=body,
    leg_configs=[leg] * 6,
    body_position=np.array([0.0, 0.0, 0.12]),
)

# Set individual foot positions (world frame)
# Leg order: L0=rear-left, L1=rear-right, L2=mid-left,
#            L3=mid-right, L4=front-left, L5=front-right
robot.foot_positions[0] = [-0.20, -0.12, 0.0]
robot.foot_positions[1] = [-0.20,  0.12, 0.0]
robot.foot_positions[2] = [ 0.00, -0.15, 0.0]
robot.foot_positions[3] = [ 0.00,  0.15, 0.0]
robot.foot_positions[4] = [ 0.20, -0.12, 0.0]
robot.foot_positions[5] = [ 0.20,  0.12, 0.05]  # on a 5cm platform

# Set which feet are in contact
robot.foot_contacts = np.array([False, True, True, False, False, True])

# Optionally set surface normals per foot (defaults to [0,0,1] i.e. flat ground)
robot.foot_surface_normals[5] = [0.0, 0.0, 1.0]  # platform is flat

solve_statics(robot, ik_mode="min_torque")

# Print torque and force info for each leg
for i in range(6):
    hip = robot.graph.nodes[f"hip_L{i}"]
    knee = robot.graph.nodes[f"knee_L{i}"]
    foot = robot.graph.nodes[f"foot_L{i}"]
    f = foot.normal_force if foot.normal_force is not None else np.zeros(3)
    contact = "contact" if foot.is_contact else "lifted"
    print(f"Leg {i} ({contact}):")
    print(f"  Foot force:    [{f[0]:+.4f}, {f[1]:+.4f}, {f[2]:+.4f}] N  "
          f"(|F| = {np.linalg.norm(f):.4f} N)")
    hc = hip.torque_components or {}
    print(f"  Hip torque:    {hip.torque_magnitude:.4f} / {hip.max_torque:.1f} Nm  "
          f"(yaw={hc.get('yaw', 0):+.4f}, lift={hc.get('lift', 0):+.4f})")
    print(f"  Knee torque:   {knee.torque_magnitude:.4f} / {knee.max_torque:.1f} Nm")

HexapodVisualizer(robot).draw()