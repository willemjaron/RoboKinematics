"""Denavit-Hartenberg parameter definitions for serial manipulators.

This module provides the two building blocks of the library:

* :class:`Link` -- one row of a DH parameter table, i.e. the rigid-body
  transformation that carries frame ``{i-1}`` onto frame ``{i}``.
* :class:`Arm` -- an ordered chain of links, plus the joint-limit and
  joint-type bookkeeping the rest of the library needs.

Convention
----------
We use the *standard* (distal / Craig's "classic") DH convention, in which
frame ``{i}`` is attached to the **distal** end of link ``i`` and the
transformation from frame ``{i-1}`` to frame ``{i}`` is the product of four
elementary motions::

    T_{i-1}^{i} = Rot_z(theta_i) * Trans_z(d_i) * Trans_x(a_i) * Rot_x(alpha_i)

Multiplying those four matrices out gives the closed form used in
:meth:`Link.transform`:

.. math::

    T_{i-1}^{i} =
    \\begin{bmatrix}
    c\\theta & -s\\theta c\\alpha &  s\\theta s\\alpha & a\\,c\\theta \\\\
    s\\theta &  c\\theta c\\alpha & -c\\theta s\\alpha & a\\,s\\theta \\\\
    0        &  s\\alpha          &  c\\alpha          & d            \\\\
    0        &  0                 &  0                 & 1
    \\end{bmatrix}

where :math:`c\\theta = \\cos\\theta_i`, :math:`s\\alpha = \\sin\\alpha_i`, etc.

The four parameters have the following physical meaning:

==========  ==========================================================
Parameter   Meaning
==========  ==========================================================
``a``       Link length: distance from :math:`z_{i-1}` to :math:`z_i`
            measured along :math:`x_i`.
``alpha``   Link twist: angle from :math:`z_{i-1}` to :math:`z_i`
            measured about :math:`x_i`.
``d``       Link offset: distance from :math:`x_{i-1}` to :math:`x_i`
            measured along :math:`z_{i-1}`.
``theta``   Joint angle: angle from :math:`x_{i-1}` to :math:`x_i`
            measured about :math:`z_{i-1}`.
==========  ==========================================================

For a revolute joint ``theta`` is the joint variable and the stored value acts
as a constant offset; for a prismatic joint ``d`` is the joint variable and the
stored value acts as the offset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

import numpy as np

__all__ = ["Link", "Arm", "REVOLUTE", "PRISMATIC"]

REVOLUTE = "revolute"
PRISMATIC = "prismatic"


@dataclass
class Link:
    """A single link/joint pair described by one row of a DH table.

    Args:
        a: Link length :math:`a_i` in metres -- the common-normal distance
            between consecutive joint axes, measured along :math:`x_i`.
        alpha: Link twist :math:`\\alpha_i` in radians -- the angle between
            :math:`z_{i-1}` and :math:`z_i`, measured about :math:`x_i`.
        d: Link offset :math:`d_i` in metres. For a prismatic joint this is
            the *offset* added to the joint variable.
        theta: Joint angle :math:`\\theta_i` in radians. For a revolute joint
            this is the *offset* added to the joint variable.
        joint_type: Either ``"revolute"`` (default) or ``"prismatic"``.
        limits: ``(lower, upper)`` bounds on the joint variable, in radians
            for a revolute joint or metres for a prismatic one. Defaults to
            unbounded.
        name: Optional human-readable label, used by the visualizer.

    Example:
        A 1 m revolute link lying in the x-y plane::

            >>> link = Link(a=1.0, alpha=0.0, d=0.0, theta=0.0)
            >>> T = link.transform(np.pi / 2)
            >>> np.round(T[:3, 3], 6)
            array([0., 1., 0.])
    """

    a: float = 0.0
    alpha: float = 0.0
    d: float = 0.0
    theta: float = 0.0
    joint_type: str = REVOLUTE
    limits: Tuple[float, float] = (-np.inf, np.inf)
    name: str = ""

    def __post_init__(self) -> None:
        if self.joint_type not in (REVOLUTE, PRISMATIC):
            raise ValueError(
                f"joint_type must be {REVOLUTE!r} or {PRISMATIC!r}, "
                f"got {self.joint_type!r}"
            )
        lower, upper = self.limits
        if lower > upper:
            raise ValueError(
                f"lower joint limit {lower} exceeds upper limit {upper}"
            )
        self.a = float(self.a)
        self.alpha = float(self.alpha)
        self.d = float(self.d)
        self.theta = float(self.theta)

    @property
    def is_revolute(self) -> bool:
        """bool: ``True`` if the joint variable rotates about :math:`z_{i-1}`."""
        return self.joint_type == REVOLUTE

    def joint_values(self, q: float) -> Tuple[float, float]:
        """Resolve the DH pair ``(theta, d)`` for a given joint variable.

        The stored ``theta``/``d`` act as constant offsets so that a joint can
        be zeroed at any mechanical home position.

        Args:
            q: Joint variable -- an angle (rad) for a revolute joint, a
                displacement (m) for a prismatic joint.

        Returns:
            tuple[float, float]: The ``(theta, d)`` pair to substitute into the
            DH transformation matrix.
        """
        if self.is_revolute:
            return self.theta + float(q), self.d
        return self.theta, self.d + float(q)

    def transform(self, q: float = 0.0) -> np.ndarray:
        """Homogeneous transformation :math:`T_{i-1}^{i}` for this link.

        Implements the closed form of
        ``Rot_z(theta) @ Trans_z(d) @ Trans_x(a) @ Rot_x(alpha)``:

        .. math::

            T_{i-1}^{i} =
            \\begin{bmatrix}
            c\\theta & -s\\theta c\\alpha &  s\\theta s\\alpha & a\\,c\\theta \\\\
            s\\theta &  c\\theta c\\alpha & -c\\theta s\\alpha & a\\,s\\theta \\\\
            0        &  s\\alpha          &  c\\alpha          & d            \\\\
            0        &  0                 &  0                 & 1
            \\end{bmatrix}

        Args:
            q: Joint variable for this link (rad or m). Defaults to ``0``,
                which evaluates the link at its stored home configuration.

        Returns:
            numpy.ndarray: A ``(4, 4)`` homogeneous transformation matrix whose
            upper-left ``3x3`` block is the rotation :math:`R_{i-1}^{i}` and
            whose last column holds the origin of frame ``{i}`` expressed in
            frame ``{i-1}``.
        """
        theta, d = self.joint_values(q)
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(self.alpha), np.sin(self.alpha)
        a = self.a

        return np.array(
            [
                [ct, -st * ca, st * sa, a * ct],
                [st, ct * ca, -ct * sa, a * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        label = f"{self.name!r}, " if self.name else ""
        return (
            f"Link({label}a={self.a:g}, alpha={self.alpha:g}, "
            f"d={self.d:g}, theta={self.theta:g}, joint_type={self.joint_type!r})"
        )


@dataclass
class Arm:
    """A serial kinematic chain built from an ordered list of :class:`Link`.

    Links are stored base-to-tip: ``links[0]`` connects the base frame ``{0}``
    to frame ``{1}``, and ``links[-1]`` produces the end-effector frame.

    Args:
        links: Links ordered from the base outward.
        name: Optional label for plots and printouts.
        base: Optional ``(4, 4)`` transform from the world frame to the robot
            base frame ``{0}``. Defaults to the identity.
        tool: Optional ``(4, 4)`` transform from the last DH frame ``{n}`` to
            the tool tip. Defaults to the identity.

    Example:
        A 2-DOF planar arm with two 1 m links::

            >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
            >>> arm.n_joints
            2
    """

    links: List[Link] = field(default_factory=list)
    name: str = "arm"
    base: np.ndarray = field(default_factory=lambda: np.eye(4))
    tool: np.ndarray = field(default_factory=lambda: np.eye(4))

    def __post_init__(self) -> None:
        self.links = list(self.links)
        if not self.links:
            raise ValueError("an Arm needs at least one Link")
        if not all(isinstance(link, Link) for link in self.links):
            raise TypeError("every element of `links` must be a Link instance")
        self.base = np.asarray(self.base, dtype=float)
        self.tool = np.asarray(self.tool, dtype=float)
        for label, mat in (("base", self.base), ("tool", self.tool)):
            if mat.shape != (4, 4):
                raise ValueError(f"`{label}` must be a (4, 4) matrix, got {mat.shape}")

    def __len__(self) -> int:
        return len(self.links)

    def __iter__(self):
        return iter(self.links)

    def __getitem__(self, index: int) -> Link:
        return self.links[index]

    @property
    def n_joints(self) -> int:
        """int: Number of joints (degrees of freedom) in the chain."""
        return len(self.links)

    @property
    def joint_limits(self) -> np.ndarray:
        """numpy.ndarray: ``(n, 2)`` array of ``(lower, upper)`` joint limits."""
        return np.array([link.limits for link in self.links], dtype=float)

    def validate_joint_angles(self, joint_angles: Sequence[float]) -> np.ndarray:
        """Coerce a joint vector to a float array and check its length.

        Args:
            joint_angles: Sequence of ``n`` joint variables.

        Returns:
            numpy.ndarray: A contiguous ``(n,)`` float array.

        Raises:
            ValueError: If the vector is not one-dimensional with ``n`` entries.
        """
        q = np.asarray(joint_angles, dtype=float).ravel()
        if q.size != self.n_joints:
            raise ValueError(
                f"expected {self.n_joints} joint values for arm {self.name!r}, "
                f"got {q.size}"
            )
        return q

    def within_limits(self, joint_angles: Sequence[float]) -> bool:
        """Check a joint vector against the per-link limits.

        Args:
            joint_angles: Sequence of ``n`` joint variables.

        Returns:
            bool: ``True`` if every joint lies inside its ``[lower, upper]``
            interval (inclusive).
        """
        q = self.validate_joint_angles(joint_angles)
        limits = self.joint_limits
        return bool(np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]))

    def link_transforms(self, joint_angles: Sequence[float]) -> List[np.ndarray]:
        """Per-link transforms :math:`T_{i-1}^{i}` at a given configuration.

        Args:
            joint_angles: Sequence of ``n`` joint variables.

        Returns:
            list[numpy.ndarray]: ``n`` matrices of shape ``(4, 4)``, ordered
            base-to-tip. The chained product of this list (pre-multiplied by
            ``base`` and post-multiplied by ``tool``) is the forward kinematics.
        """
        q = self.validate_joint_angles(joint_angles)
        return [link.transform(qi) for link, qi in zip(self.links, q)]

    def dh_table(self) -> np.ndarray:
        """Return the DH table as a numeric array.

        Returns:
            numpy.ndarray: ``(n, 4)`` array whose columns are
            ``[a, alpha, d, theta]``. Entries for joint variables hold the
            stored offsets, not the current configuration.
        """
        return np.array(
            [[link.a, link.alpha, link.d, link.theta] for link in self.links],
            dtype=float,
        )

    def describe(self) -> str:
        """Format the DH table as a human-readable string.

        Returns:
            str: A fixed-width table with one row per link, angles in degrees.
        """
        header = (
            f"{self.name} ({self.n_joints} DOF)\n"
            f"{'i':>2}  {'a [m]':>9}  {'alpha [deg]':>12}  "
            f"{'d [m]':>9}  {'theta [deg]':>12}  {'type':>9}\n"
        )
        rows = []
        for i, link in enumerate(self.links, start=1):
            rows.append(
                f"{i:>2}  {link.a:>9.4f}  {np.degrees(link.alpha):>12.2f}  "
                f"{link.d:>9.4f}  {np.degrees(link.theta):>12.2f}  "
                f"{link.joint_type:>9}"
            )
        return header + "\n".join(rows)

    @classmethod
    def from_dh_table(
        cls,
        table: Iterable[Sequence[float]],
        joint_types: Sequence[str] | None = None,
        name: str = "arm",
    ) -> "Arm":
        """Build an :class:`Arm` from a raw DH table.

        Args:
            table: Iterable of ``(a, alpha, d, theta)`` rows, base to tip.
            joint_types: Optional per-row joint types. Defaults to all
                revolute.
            name: Label for the resulting arm.

        Returns:
            Arm: The assembled kinematic chain.

        Example:
            >>> arm = Arm.from_dh_table([(1.0, 0, 0, 0), (1.0, 0, 0, 0)])
            >>> arm.n_joints
            2
        """
        rows = [tuple(float(v) for v in row) for row in table]
        if any(len(row) != 4 for row in rows):
            raise ValueError("each DH row must have exactly 4 entries: a, alpha, d, theta")
        if joint_types is None:
            joint_types = [REVOLUTE] * len(rows)
        if len(joint_types) != len(rows):
            raise ValueError("joint_types must have one entry per DH row")

        links = [
            Link(a=a, alpha=alpha, d=d, theta=theta, joint_type=jt, name=f"link{i}")
            for i, ((a, alpha, d, theta), jt) in enumerate(zip(rows, joint_types), start=1)
        ]
        return cls(links=links, name=name)
