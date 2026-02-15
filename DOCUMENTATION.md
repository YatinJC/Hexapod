# Hexapod Static Pose Simulator

A hexapod robot simulator that computes ground reaction forces and joint torques for a given static pose, with 3D visualization.

## Project Structure

```
Hexapod/
  hexapod/
    __init__.py
    geometry.py        # Rotation matrices, skew-symmetric, normalize
    graph.py           # JointNode, SegmentEdge, RobotGraph dataclasses
    joints.py          # HipJoint (2-DOF) and KneeJoint (1-DOF) helpers
    robot.py           # HexapodRobot: graph construction, 2-link IK, pose updates
    statics.py         # Contact force solver + joint torque propagation
    visualization.py   # 3D matplotlib visualization
    optimizer.py       # Stance optimization for stability margin
  examples/
    flat_ground.py     # Symmetric 6-foot stance
    tripod_stance.py   # 3-foot alternating stance
  main.py              # Entry point (python main.py flat|tripod)
  robot_model.py       # Custom pose with manual foot placement
```

## Dependencies

- **numpy** - linear algebra
- **scipy** - QP contact force solver, stance optimizer (optional; numpy pseudoinverse fallback works without it)
- **matplotlib** - 3D visualization

## Quick Start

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

## Robot Configuration

### BodyConfig

| Field    | Type    | Description                          |
|----------|---------|--------------------------------------|
| `length` | `float` | Body length along X axis (meters)    |
| `width`  | `float` | Body width along Y axis (meters)     |
| `mass`   | `float` | Point mass at body center (kg)       |

### LegConfig

| Field             | Type    | Default | Description                 |
|-------------------|---------|---------|-----------------------------|
| `upper_length`    | `float` | —       | Hip-to-knee segment (m)     |
| `lower_length`    | `float` | —       | Knee-to-foot segment (m)    |
| `max_hip_torque`  | `float` | `10.0`  | Hip torque limit (Nm)       |
| `max_knee_torque` | `float` | `8.0`   | Knee torque limit (Nm)      |

Each leg can have its own `LegConfig`. Pass a list of 6 to `HexapodRobot`.

## Coordinate System

- **X** = forward (along body length)
- **Y** = left (along body width)
- **Z** = up

## Leg Numbering and Anchor Positions

Anchors are at corners and midpoints of the longer sides of the body rectangle, in body frame:

| Leg | ID  | Position (body frame)       | Location     |
|-----|-----|-----------------------------|--------------|
| L0  | 0   | `(-length/2, -width/2, 0)`  | Rear left    |
| L1  | 1   | `(-length/2, +width/2, 0)`  | Rear right   |
| L2  | 2   | `(0, -width/2, 0)`          | Mid left     |
| L3  | 3   | `(0, +width/2, 0)`          | Mid right    |
| L4  | 4   | `(+length/2, -width/2, 0)`  | Front left   |
| L5  | 5   | `(+length/2, +width/2, 0)`  | Front right  |

## Setting the Body Pose

```python
# Position: [x, y, z] in world frame (meters)
robot.body_position = np.array([0.0, 0.0, 0.12])

# Orientation: [yaw, pitch, roll] in radians (ZYX Euler convention)
#   yaw   = rotation about Z (turn left/right)
#   pitch = rotation about Y (tilt forward/back)
#   roll  = rotation about X (lean left/right)
robot.body_orientation_euler = np.array([0.0, 0.1, 0.0])  # 0.1 rad pitch
```

After changing the pose, call `solve_statics(robot)` to recompute forces and torques.

## Setting Foot Positions and Contacts

```python
# Foot positions: (6, 3) array, world frame coordinates
robot.foot_positions[0] = [-0.20, -0.12, 0.0]   # L0 rear-left
robot.foot_positions[1] = [-0.20,  0.12, 0.0]   # L1 rear-right
robot.foot_positions[2] = [ 0.00, -0.15, 0.0]   # L2 mid-left
robot.foot_positions[3] = [ 0.00,  0.15, 0.0]   # L3 mid-right
robot.foot_positions[4] = [ 0.20, -0.12, 0.0]   # L4 front-left
robot.foot_positions[5] = [ 0.20,  0.12, 0.05]  # L5 on a 5cm platform

# Which feet are touching the ground: (6,) bool array
robot.foot_contacts = np.array([True, True, True, True, True, True])

# Surface normals per foot: (6, 3) array, defaults to [0, 0, 1] (flat ground)
robot.foot_surface_normals[5] = [0.0, 0.0, 1.0]  # flat platform
```

If no foot positions are set, the robot uses a default stance with feet splayed outward at half reach on the ground plane.

## Solving Statics

```python
from hexapod.statics import solve_statics

# Default IK (knee bends downward)
solve_statics(robot)

# Torque-minimizing IK (reduces knee torques by ~80%)
solve_statics(robot, ik_mode="min_torque")
```

### Parameters

| Parameter        | Default            | Description                                       |
|------------------|--------------------|---------------------------------------------------|
| `friction_coeff` | `0.8`              | Coulomb friction coefficient for contact forces    |
| `ik_mode`        | `"preferred_down"` | `"preferred_down"` or `"min_torque"`               |
| `max_iterations` | `5`                | Max iterations for min_torque IK loop              |

### What it computes

1. **Phase 1 — Contact forces**: Solves for ground reaction forces at each contact foot via constrained QP optimization (minimize total force magnitude subject to equilibrium, non-tensile contact, and friction cone constraints). Falls back to numpy pseudoinverse if scipy is unavailable.

2. **Phase 2 — Joint torques**: Propagates forces from foot to body to compute torques at each hip and knee joint.

3. **Verification**: Checks force/moment balance and warns if any torque exceeds the joint's max limit.

## Reading Results

After `solve_statics()`, results are stored on graph nodes:

```python
for i in range(6):
    hip  = robot.graph.nodes[f"hip_L{i}"]
    knee = robot.graph.nodes[f"knee_L{i}"]
    foot = robot.graph.nodes[f"foot_L{i}"]

    # Foot reaction force (3D vector, Newtons)
    force = foot.normal_force          # np.ndarray shape (3,)

    # Hip torque
    hip.torque_magnitude               # float, Nm (combined yaw + lift)
    hip.torque_components              # {"yaw": float, "lift": float}
    hip.max_torque                     # float, Nm limit

    # Knee torque
    knee.torque_magnitude              # float, Nm (about hinge axis)
    knee.torque_components             # {"hinge": float}
    knee.max_torque                    # float, Nm limit
```

### Hip Torque Decomposition

- **yaw**: Torque about the body normal axis (swings the leg fore/aft)
- **lift**: Torque about the elevation axis (raises/lowers the leg)
- `torque_magnitude = sqrt(yaw^2 + lift^2)`

### Knee Torque

- **hinge**: Torque about the knee hinge axis (perpendicular to the hip-knee-foot plane)

## Joint Model

Each leg has 2 segments and 2 joints:

- **Hip** (2 DOF): azimuth (yaw about body normal) + elevation (lift perpendicular to the outward direction). Connects the body to the upper leg segment.
- **Knee** (1 DOF): hinge joint. The axis is perpendicular to the plane defined by hip, knee, and foot positions. Connects upper and lower leg segments.

Legs are **massless**. The only mass is a point mass at the body center. This simplifies torque computation:

```
tau_joint = -(foot_pos - joint_pos) x F_foot
```

## IK Modes

### `preferred_down` (default)

The knee lies on a circle in 3D space (all points at distance `upper_length` from hip and `lower_length` from foot). This mode picks the point on that circle closest to the "downward" direction, producing a natural knee-down pose.

### `min_torque`

Minimizes knee joint torque by finding the point on the knee circle that is closest to the line of action of the foot force. Uses a vectorized 72-sample sweep followed by golden section refinement for machine-precision convergence.

Hip torque is **invariant** to knee position (it depends only on hip position, foot position, and foot force), so only knee torque benefits from this optimization.

## Stance Optimization

Given which feet are in contact, find foot placements that maximize the **stability margin** (minimum distance from the CoM projection to the nearest edge of the support polygon).

```python
from hexapod.optimizer import optimize_stance, stability_margin

result = optimize_stance(robot, ik_mode="min_torque")
print(f"Stability margin: {result['margin']:.4f} m")
print(f"Converged: {result['success']}")
print(f"Iterations: {result['iterations']}")

# After optimization, robot.foot_positions are updated in-place
HexapodVisualizer(robot).draw()
```

### Parameters

| Parameter               | Default        | Description                              |
|-------------------------|----------------|------------------------------------------|
| `ik_mode`               | `"min_torque"` | IK mode for internal statics solves      |
| `torque_safety_factor`  | `0.9`          | Fraction of max torque allowed (0..1)    |
| `friction_coeff`        | `0.8`          | Friction coefficient for force solver    |

### Constraints

- **Reachability**: Each foot stays within its leg's kinematic range (`|upper - lower|` to `upper + lower` from hip)
- **Torque limits**: All joint torques stay within `max_torque * safety_factor`

### `stability_margin(contact_xy, com_xy)`

Standalone function to compute the stability margin:

```python
contact_xy = robot.foot_positions[robot.foot_contacts][:, :2]
com_xy = robot.body_position[:2]
margin = stability_margin(contact_xy, com_xy)
# Positive = stable (CoM inside polygon)
# Negative = unstable (CoM outside polygon)
```

## Visualization

```python
from hexapod.visualization import HexapodVisualizer

fig, ax = HexapodVisualizer(robot).draw()
```

The 3D plot shows:
- **Body**: Sky blue rectangle with black CoM dot
- **Legs**: Gray line segments (upper and lower)
- **Joints**: Colored by torque ratio (green = low, red = high) using `RdYlGn_r` colormap
- **Feet**: Blue triangles (contact) or gray triangles (lifted)
- **Force vectors**: Orange-red arrows at contact feet, scaled proportionally
- **Ground plane**: Semi-transparent gray rectangle at z=0
- **Colorbar**: Torque ratio legend (torque / max_torque, 0 to 1)

## Graph Structure

The robot is represented as a directed graph with 18 nodes and 12 edges (3 nodes + 2 edges per leg):

```
hip_L0 --[upper_L0]--> knee_L0 --[lower_L0]--> foot_L0
hip_L1 --[upper_L1]--> knee_L1 --[lower_L1]--> foot_L1
...
hip_L5 --[upper_L5]--> knee_L5 --[lower_L5]--> foot_L5
```

Access nodes and edges:
```python
robot.graph.nodes["hip_L0"]       # JointNode
robot.graph.edges["upper_L0"]     # SegmentEdge
robot.graph.get_leg_chain(0)      # ["hip_L0", "knee_L0", "foot_L0"]
robot.graph.get_all_feet()        # list of 6 foot JointNodes
robot.graph.get_contact_feet()    # list of contact foot JointNodes
robot.graph.get_all_joints()      # list of all hip + knee JointNodes
```

## Unreachable Feet

If a foot position is outside a leg's kinematic range, the IK solver issues a warning and extends the leg straight toward the foot:

- **Too far**: `distance > upper_length + lower_length`
- **Too close**: `distance < |upper_length - lower_length|`
- **Coincident**: hip and foot at the same position

The simulation continues with degraded accuracy rather than raising an error.

## Physics Summary

**Contact forces** (statically indeterminate with N >= 3 contacts):
- 6 equilibrium equations (3 force balance + 3 moment balance)
- 3N unknowns (3 force components per contact foot)
- Solved via QP: minimize `sum(||F_i||^2)` subject to equilibrium + non-tensile + friction cone

**Joint torques** (massless legs):
- `tau = -(foot_pos - joint_pos) x F_foot`
- Hip: decomposed into yaw (about body normal) and lift (about elevation axis)
- Knee: projected onto hinge axis (perpendicular to hip-knee-foot plane)
