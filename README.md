# Hexapod Static Pose Simulator

A physics-based simulator for hexapod (6-legged) robots that computes ground reaction forces and joint torques for any static pose, with 3D visualization.

## What it does

Given a hexapod body configuration, leg geometry, and desired pose, the simulator:

1. Solves **inverse kinematics** to place knee joints (with optional torque-minimizing placement)
2. Computes **ground reaction forces** at contact feet via constrained quadratic programming
3. Propagates forces to compute **joint torques** at each hip (2-DOF) and knee (1-DOF)
4. Optionally **optimizes foot placement** to maximize the stability margin
5. Renders a **3D visualization** with force vectors and torque-coded joint colors

The robot is modeled as a point mass body supported by six massless 2-link legs. Legs are treated as rigid segments, and static equilibrium is enforced through QP optimization subject to friction cone and non-tensile contact constraints.

## Quick Start

```bash
pip install -r requirements.txt
python main.py flat      # symmetric 6-foot stance
python main.py tripod    # alternating 3-foot tripod stance
```

```python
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

solve_statics(robot)
HexapodVisualizer(robot).draw()
```

## Dependencies

- **numpy** — linear algebra
- **scipy** — QP contact force solver and stance optimizer (optional; falls back to numpy pseudoinverse)
- **matplotlib** — 3D visualization

## Project Structure

```
hexapod/
  robot.py           # HexapodRobot: body/leg config, 2-link IK, pose updates
  statics.py         # Contact force solver (QP) + joint torque propagation
  optimizer.py       # Stance optimization for stability margin
  graph.py           # JointNode, SegmentEdge, RobotGraph dataclasses
  joints.py          # HipJoint (2-DOF) and KneeJoint (1-DOF) models
  geometry.py        # Rotation matrices, skew-symmetric, normalization
  visualization.py   # 3D matplotlib visualization
examples/
  flat_ground.py     # Symmetric 6-foot stance
  tripod_stance.py   # 3-foot alternating stance
robot_model.py       # Custom pose with manual foot placement
main.py              # CLI entry point
```

## Documentation

See [DOCUMENTATION.md](DOCUMENTATION.md) for the full API reference, including body/leg configuration, IK modes, stance optimization, joint torque decomposition, and the graph data structure.
