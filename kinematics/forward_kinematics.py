"""Forward kinematics: joint configuration -> end-effector pose.

The forward kinematics of a serial chain is the ordered product of the
per-link DH transformations:

.. math::

    T_0^n(q) = T_0^1(q_1)\\, T_1^2(q_2) \\cdots T_{n-1}^n(q_n)

Each factor is supplied by :meth:`kinematics.dh_parameters.Link.transform`.
Because matrix multiplication is associative but *not* commutative, the order
of the product is the physical order of the links from the base outward --
reversing it describes a different mechanism entirely.

If the arm carries a ``base`` and/or ``tool`` transform, the full chain is

.. math::

    T_\\text{world}^\\text{tool}(q) = T_\\text{base}\\, T_0^n(q)\\, T_\\text{tool}
"""

from __future__ import annotations

from typing import List, NamedTuple, Sequence

import numpy as np

from .dh_parameters import Arm

__all__ = [
    "Pose",
    "forward_kinematics",
    "frame_transforms",
    "joint_positions",
    "end_effector_position",
]


class Pose(NamedTuple):
    """Rigid-body pose of a frame, split into translation and rotation.

    ``Pose`` is a :class:`~typing.NamedTuple`, so it unpacks positionally::

        position, rotation = forward_kinematics(arm, q)

    Attributes:
        position: ``(3,)`` array -- origin :math:`(x, y, z)` in metres.
        rotation: ``(3, 3)`` rotation matrix whose columns are the frame's
            :math:`\\hat{x}, \\hat{y}, \\hat{z}` axes in base coordinates.
    """

    position: np.ndarray
    rotation: np.ndarray

    @property
    def matrix(self) -> np.ndarray:
        """numpy.ndarray: The equivalent ``(4, 4)`` homogeneous transform.

        .. math::

            T = \\begin{bmatrix} R & p \\\\ 0 & 1 \\end{bmatrix}
        """
        T = np.eye(4)
        T[:3, :3] = self.rotation
        T[:3, 3] = self.position
        return T

    @classmethod
    def from_matrix(cls, T: np.ndarray) -> "Pose":
        """Split a homogeneous transform into a :class:`Pose`.

        Args:
            T: ``(4, 4)`` homogeneous transformation matrix.

        Returns:
            Pose: The translation/rotation pair extracted from ``T``.

        Raises:
            ValueError: If ``T`` is not ``(4, 4)``.
        """
        T = np.asarray(T, dtype=float)
        if T.shape != (4, 4):
            raise ValueError(f"expected a (4, 4) matrix, got {T.shape}")
        return cls(position=T[:3, 3].copy(), rotation=T[:3, :3].copy())

    def rpy(self) -> np.ndarray:
        """Convert the rotation to roll-pitch-yaw (fixed-axis XYZ) angles.

        Uses the ZYX Euler / XYZ fixed-axis convention, i.e.
        :math:`R = R_z(\\text{yaw})\\,R_y(\\text{pitch})\\,R_x(\\text{roll})`.

        Returns:
            numpy.ndarray: ``(3,)`` array of ``[roll, pitch, yaw]`` in radians.

        Note:
            At pitch = :math:`\\pm\\pi/2` the representation is singular
            (gimbal lock); roll is set to zero and the rotation is folded into
            yaw.
        """
        R = self.rotation
        sy = -R[2, 0]
        # Clip guards against |sy| drifting past 1 from round-off.
        pitch = np.arcsin(np.clip(sy, -1.0, 1.0))
        if np.isclose(abs(sy), 1.0, atol=1e-9):
            roll = 0.0
            yaw = np.arctan2(-R[0, 1], R[1, 1])
        else:
            roll = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(R[1, 0], R[0, 0])
        return np.array([roll, pitch, yaw])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        x, y, z = self.position
        r, p, yw = np.degrees(self.rpy())
        return (
            f"Pose(position=[{x:.4f}, {y:.4f}, {z:.4f}] m, "
            f"rpy=[{r:.2f}, {p:.2f}, {yw:.2f}] deg)"
        )


def frame_transforms(arm: Arm, joint_angles: Sequence[float]) -> List[np.ndarray]:
    """Cumulative transforms :math:`T_0^i` for every frame in the chain.

    This is the workhorse behind both :func:`forward_kinematics` and the
    visualizer: the ``i``-th entry places frame ``{i}`` in base coordinates, so
    the list contains every joint origin *and* every joint axis direction.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables (rad or m).

    Returns:
        list[numpy.ndarray]: ``n + 2`` matrices of shape ``(4, 4)``. Index 0 is
        the base frame, indices ``1..n`` are the DH frames ``{1}..{n}``, and
        the final entry is the tool frame. When ``arm.tool`` is the identity
        the last two entries coincide.

    Example:
        >>> from kinematics import Arm, Link
        >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
        >>> Ts = frame_transforms(arm, [0.0, 0.0])
        >>> np.round(Ts[-1][:3, 3], 6)
        array([2., 0., 0.])
    """
    transforms = [arm.base.copy()]
    T = arm.base.copy()
    for T_link in arm.link_transforms(joint_angles):
        T = T @ T_link
        transforms.append(T)
    transforms.append(T @ arm.tool)
    return transforms


def forward_kinematics(arm: Arm, joint_angles: Sequence[float]) -> Pose:
    """Compute the end-effector pose for a joint configuration.

    Chains the per-link DH transforms:

    .. math::

        T_0^n = T_0^1 T_1^2 \\cdots T_{n-1}^n

    and returns the translation and rotation of the resulting frame.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables -- angles in radians
            for revolute joints, displacements in metres for prismatic ones.

    Returns:
        Pose: Named tuple ``(position, rotation)`` where ``position`` is the
        ``(3,)`` end-effector origin :math:`(x, y, z)` in metres and
        ``rotation`` is the ``(3, 3)`` orientation matrix, both expressed in
        the base frame.

    Raises:
        ValueError: If ``joint_angles`` does not have ``arm.n_joints`` entries.

    Example:
        A 2-DOF planar arm with unit links, folded to 90 degrees at the elbow::

            >>> from kinematics import Arm, Link
            >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
            >>> pose = forward_kinematics(arm, [0.0, np.pi / 2])
            >>> np.round(pose.position, 6)
            array([1., 1., 0.])
    """
    return Pose.from_matrix(frame_transforms(arm, joint_angles)[-1])


def joint_positions(arm: Arm, joint_angles: Sequence[float]) -> np.ndarray:
    """Origins of every frame in the chain, for plotting the arm's skeleton.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables.

    Returns:
        numpy.ndarray: ``(n + 2, 3)`` array of frame origins in base
        coordinates, ordered base -> joints -> tool. Consecutive rows are the
        line segments that draw the arm.
    """
    return np.array([T[:3, 3] for T in frame_transforms(arm, joint_angles)])


def end_effector_position(arm: Arm, joint_angles: Sequence[float]) -> np.ndarray:
    """Convenience wrapper returning only the end-effector translation.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables.

    Returns:
        numpy.ndarray: ``(3,)`` position :math:`(x, y, z)` in metres.
    """
    return forward_kinematics(arm, joint_angles).position
