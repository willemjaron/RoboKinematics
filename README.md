# RoboKinematics

Forward kinematics, velocity Jacobians, and singularity analysis for serial
robotic manipulators — built around reference-frame transformations and the
Jacobian mechanics from rigid-body dynamics.

Define an arm with a Denavit–Hartenberg table, and the library will chain the
frame transformations to find where the end-effector is, differentiate that map
to find how it moves, and tell you when the mechanism has degenerated.

```
                                  * (x, y)  end-effector
                                 /
                         a2 = 1 /
                               /
               theta2 ->  [J2] O
                              /
                      a1 = 1 /
     y                       /
     ^        theta1 -> [J1] O
     |                       |
     +------> x            base
```

---

## Features

- **DH parameter modelling** — `Link` and `Arm` classes with revolute and
  prismatic joints, joint limits, and optional base/tool offsets.
- **Forward kinematics** — chains `T_0^n = T_0^1 · T_1^2 · … · T_(n-1)^n` and
  returns the end-effector position and rotation matrix, plus every
  intermediate frame.
- **Velocity Jacobian** — the full 6×n geometric Jacobian by central finite
  differences, with the angular rows recovered correctly from `Ṙ Rᵀ` rather
  than by naively differencing rotation matrices.
- **Singularity analysis** — `det(J_v)`, Yoshikawa manipulability, singular
  values, rank, and condition number, with a verdict that catches the position
  singularities of reduced-DOF arms.
- **3D visualization** — matplotlib rendering of the linkage with reference
  frame triads at every joint, plus configuration overlays and animation.
- **Tested** — 67 unit tests checking against hand-derived closed forms.

---

## Installation

```bash
git clone https://github.com/willemjaron/RoboKinematics.git
cd RoboKinematics
pip install -r requirements.txt
```

Requires Python 3.10+. No build step — the packages are imported directly from
the project root.

---

## Quick start

```python
import numpy as np
from kinematics import Arm, Link, forward_kinematics, compute_jacobian

# A 2-DOF planar arm: two 1 m links, both revolute, in the x-y plane.
arm = Arm(
    [
        Link(a=1.0, alpha=0.0, d=0.0, theta=0.0, name="upper arm"),
        Link(a=1.0, alpha=0.0, d=0.0, theta=0.0, name="forearm"),
    ],
    name="2-DOF planar arm",
)

# Forward kinematics: joint angles -> end-effector pose.
position, rotation = forward_kinematics(arm, [0.0, np.pi / 2])
print(position)                      # [1. 1. 0.]
print(np.degrees(forward_kinematics(arm, [0.0, np.pi / 2]).rpy()[2]))  # 90.0

# Velocity Jacobian: joint rates -> end-effector twist.
J = compute_jacobian(arm, [0.0, np.pi / 2])
print(J.shape)                       # (6, 2)

tip_velocity = J[:3] @ np.array([1.0, 0.0])   # drive joint 1 at 1 rad/s
print(tip_velocity)                  # [-1.  1.  0.]
```

### Checking for singularities

```python
from kinematics import analyze_singularity

report = analyze_singularity(arm, [0.3, 0.0])   # elbow straight
print(report.singular)                # True
print(report.velocity_determinant)    # ~0  -> tip cannot move radially

print(analyze_singularity(arm, [0.3, np.pi / 2]).singular)   # False
```

### Visualizing

```python
import matplotlib.pyplot as plt
from simulation import plot_arm, plot_configurations

# One configuration, with the reference frame triads at each joint.
plot_arm(arm, np.radians([45.0, 45.0]))
plt.show()

# Several configurations overlaid.
plot_configurations(
    arm,
    [np.radians(q) for q in ([0, 0], [0, 90], [45, 45], [135, 60])],
    show_frames=False,
)
plt.show()
```

`plot_arm` picks its camera automatically — top-down for a planar mechanism,
isometric for a spatial one — and enforces equal axis scaling so angles are not
distorted.

### A spatial arm

Nothing is specific to the planar case; add a twist and the chain leaves the
plane:

```python
arm3 = Arm([
    Link(a=0.0,  alpha=np.pi / 2, d=0.35),   # shoulder yaw, axis tipped 90 deg
    Link(a=0.70, alpha=0.0,       d=0.0),    # upper arm
    Link(a=0.55, alpha=0.0,       d=0.0),    # forearm
], name="3-DOF spatial arm")

print(forward_kinematics(arm3, [0.6, 0.5, -0.9]).position)
```

---

## Running the example

The worked 2-DOF example prints forward kinematics against hand-derived values,
the Jacobian at each pose, an elbow sweep showing manipulability collapse, and
renders both figures:

```bash
python examples/planar_2dof_arm.py
```

```bash
python examples/planar_2dof_arm.py --save-dir figures --no-show
```

Sample output:

```
  theta1   theta2 |     x [m]     y [m]  yaw [deg] |     |err|  description
------------------------------------------------------------------------------
     0.0      0.0 |    2.0000    0.0000       0.00 |  0.00e+00  fully extended along +x (singular)
     0.0     90.0 |    1.0000    1.0000      90.00 |  0.00e+00  elbow bent 90 deg
    45.0     45.0 |    0.7071    1.7071      90.00 |  1.11e-16  shoulder and elbow at 45 deg
```

```
 theta2 [deg]      det(Jv)   sigma_min(Jv)            verdict
------------------------------------------------------------------------------
        90.00    1.000e+00       6.180e-01                 ok
        30.00    5.000e-01       2.312e-01                 ok
         1.00    1.745e-02       7.805e-03                 ok
         0.00    1.487e-11       6.652e-12           SINGULAR
```

---

## Running the tests

```bash
pip install pytest
python -m pytest tests/ -v
```

The suite checks forward kinematics against hand calculations, the numerical
Jacobian against the analytically differentiated one, and the singularity
detector at both the straight-elbow and folded configurations.

---

## Project layout

```
RoboKinematics/
├── kinematics/
│   ├── dh_parameters.py       # Link and Arm classes; the DH transform
│   ├── forward_kinematics.py  # chained transforms -> end-effector pose
│   └── jacobian.py            # 6xn Jacobian; singularity analysis
├── simulation/
│   └── visualizer.py          # matplotlib 3D rendering
├── tests/
│   └── test_kinematics.py     # unit tests
├── examples/
│   └── planar_2dof_arm.py     # worked 2-DOF example
├── docs/
│   └── THEORY.md              # the mathematics, derived
├── requirements.txt
└── README.md
```

---

## Conventions

- **Standard (distal) DH.** Frame `{i}` is attached to the far end of link `i`.
  Craig's textbook uses the *modified* (proximal) convention with a different
  matrix — a DH table copied from a datasheet must match the convention it was
  written for.
- **Units.** Metres and radians throughout. Only display code converts to
  degrees.
- **Joint variables.** The stored `theta` (revolute) or `d` (prismatic) is a
  constant *offset*; the joint variable is added to it, so an arm can be zeroed
  at any mechanical home position.

---

## Mathematical background

See **[docs/THEORY.md](docs/THEORY.md)** for the full derivation: homogeneous
transformations, the DH convention and its transformation matrix, the 2-DOF
planar arm worked through by hand, the Jacobian and its relation to the
principle of virtual work (`tau = Jᵀ F`), the numerical differentiation scheme
and its step-size trade-off, and the geometry of singularities and the
manipulability ellipsoid.
