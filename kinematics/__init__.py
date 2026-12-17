"""RoboKinematics -- forward kinematics and Jacobian mechanics for serial arms.

Public API::

    from kinematics import Arm, Link, forward_kinematics, compute_jacobian

The package is organized around three ideas from rigid-body dynamics:

1. **Reference frames.** :mod:`kinematics.dh_parameters` attaches a frame to
   every link using the Denavit-Hartenberg convention and produces the
   homogeneous transform between consecutive frames.
2. **Composition.** :mod:`kinematics.forward_kinematics` chains those
   transforms into :math:`T_0^n(q)`, the pose of the end-effector.
3. **Differentiation.** :mod:`kinematics.jacobian` differentiates that map to
   get :math:`J(q)`, which relates joint rates to end-effector twist and
   exposes the singularities of the mechanism.
"""

from .dh_parameters import PRISMATIC, REVOLUTE, Arm, Link
from .forward_kinematics import (
    Pose,
    end_effector_position,
    forward_kinematics,
    frame_transforms,
    joint_positions,
)
from .jacobian import (
    SingularityReport,
    analyze_singularity,
    angular_jacobian,
    compute_jacobian,
    condition_number,
    is_singular,
    linear_jacobian,
    manipulability,
    velocity_determinant,
)

__version__ = "0.1.0"

__all__ = [
    # dh_parameters
    "Arm",
    "Link",
    "REVOLUTE",
    "PRISMATIC",
    # forward_kinematics
    "Pose",
    "forward_kinematics",
    "frame_transforms",
    "joint_positions",
    "end_effector_position",
    # jacobian
    "compute_jacobian",
    "linear_jacobian",
    "angular_jacobian",
    "manipulability",
    "velocity_determinant",
    "condition_number",
    "analyze_singularity",
    "is_singular",
    "SingularityReport",
    "__version__",
]
