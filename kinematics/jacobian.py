"""Velocity Jacobian by numerical differentiation, plus singularity analysis.

The geometric Jacobian :math:`J(q) \\in \\mathbb{R}^{6 \\times n}` maps joint
rates to the end-effector twist:

.. math::

    \\begin{bmatrix} v \\\\ \\omega \\end{bmatrix}
    = J(q)\\, \\dot{q},
    \\qquad
    J(q) = \\begin{bmatrix} J_v(q) \\\\ J_\\omega(q) \\end{bmatrix}

where :math:`v \\in \\mathbb{R}^3` is the linear velocity of the end-effector
origin and :math:`\\omega \\in \\mathbb{R}^3` its angular velocity, both
expressed in the base frame.

Two derivatives are needed, and they are obtained differently:

**Linear part.** The end-effector position :math:`p(q)` is an ordinary vector
function, so column :math:`i` of :math:`J_v` is just a partial derivative,
approximated here by a central difference:

.. math::

    \\frac{\\partial p}{\\partial q_i}
    \\approx \\frac{p(q + \\epsilon e_i) - p(q - \\epsilon e_i)}{2\\epsilon}

**Angular part.** Rotation matrices live on :math:`SO(3)`, not in a vector
space, so :math:`\\partial R / \\partial q_i` is not itself an angular
velocity. The angular velocity is recovered from the skew-symmetric matrix

.. math::

    S(\\omega_i) = \\frac{\\partial R}{\\partial q_i} R^{\\!\\top},
    \\qquad
    S(\\omega) = \\begin{bmatrix}
        0 & -\\omega_z & \\omega_y \\\\
        \\omega_z & 0 & -\\omega_x \\\\
        -\\omega_y & \\omega_x & 0
    \\end{bmatrix}

which is the matrix form of the familiar :math:`\\dot{R} = \\omega \\times R`
result from rigid-body dynamics.

Step size
---------
Central differences carry truncation error :math:`O(\\epsilon^2)` and
round-off error :math:`O(\\epsilon_\\text{mach} / \\epsilon)`. Balancing the two
puts the optimum near :math:`\\epsilon_\\text{mach}^{1/3} \\approx 6 \\times
10^{-6}`, which motivates the default ``epsilon = 1e-6``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .dh_parameters import Arm
from .forward_kinematics import forward_kinematics

__all__ = [
    "compute_jacobian",
    "linear_jacobian",
    "angular_jacobian",
    "manipulability",
    "velocity_determinant",
    "condition_number",
    "SingularityReport",
    "analyze_singularity",
    "is_singular",
]

#: Default finite-difference step, near the optimum for float64 central
#: differences (see module docstring).
DEFAULT_EPSILON = 1e-6

#: Default smallest-singular-value threshold below which a configuration is
#: reported as singular.
DEFAULT_SINGULARITY_TOL = 1e-4


def _skew_to_vector(S: np.ndarray) -> np.ndarray:
    """Extract the axial vector :math:`\\omega` from a skew-symmetric matrix.

    Inverse of :math:`\\omega \\mapsto S(\\omega)`. The symmetric part of ``S``
    is averaged away, which suppresses the round-off that finite differencing
    leaves behind.

    Args:
        S: ``(3, 3)`` (approximately) skew-symmetric matrix.

    Returns:
        numpy.ndarray: ``(3,)`` vector ``[omega_x, omega_y, omega_z]``.
    """
    return 0.5 * np.array(
        [S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]]
    )


def compute_jacobian(
    arm: Arm,
    joint_angles: Sequence[float],
    epsilon: float = DEFAULT_EPSILON,
) -> np.ndarray:
    """Compute the 6xn geometric Jacobian by central finite differences.

    Each joint is perturbed by :math:`\\pm\\epsilon` in turn; forward
    kinematics is evaluated at both perturbed configurations and the resulting
    pose difference is divided by :math:`2\\epsilon`. The linear rows come
    straight from the position difference, the angular rows from the
    skew-symmetric matrix :math:`\\dot{R} R^{\\top}`.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables about which to
            linearize.
        epsilon: Half-width of the finite-difference step. Must be positive.
            Defaults to ``1e-6``.

    Returns:
        numpy.ndarray: ``(6, n)`` Jacobian. Rows ``0:3`` are :math:`J_v`
        (m per rad or m per m), rows ``3:6`` are :math:`J_\\omega`
        (rad per rad or rad per m), both in base-frame coordinates.

    Raises:
        ValueError: If ``epsilon`` is not positive, or ``joint_angles`` has the
            wrong length.

    Example:
        For a 2-DOF planar arm at :math:`q = (0, \\pi/2)`, the end-effector sits
        at :math:`(1, 1, 0)` and both joints spin about :math:`+z`::

            >>> from kinematics import Arm, Link
            >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
            >>> J = compute_jacobian(arm, [0.0, np.pi / 2])
            >>> np.round(J[:3], 4)
            array([[-1., -1.],
                   [ 1.,  0.],
                   [ 0.,  0.]])
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive, got {epsilon}")

    q = arm.validate_joint_angles(joint_angles)
    n = arm.n_joints

    # Rotation at the nominal configuration, used to map dR back to omega.
    R_nominal = forward_kinematics(arm, q).rotation

    J = np.zeros((6, n))
    for i in range(n):
        step = np.zeros(n)
        step[i] = epsilon

        pose_plus = forward_kinematics(arm, q + step)
        pose_minus = forward_kinematics(arm, q - step)

        # Linear: dp/dq_i, a plain vector derivative.
        J[:3, i] = (pose_plus.position - pose_minus.position) / (2.0 * epsilon)

        # Angular: omega_i from S(omega_i) = (dR/dq_i) R^T.
        dR = (pose_plus.rotation - pose_minus.rotation) / (2.0 * epsilon)
        J[3:, i] = _skew_to_vector(dR @ R_nominal.T)

    return J


def linear_jacobian(
    arm: Arm,
    joint_angles: Sequence[float],
    epsilon: float = DEFAULT_EPSILON,
) -> np.ndarray:
    """Return only the translational block :math:`J_v`.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables.
        epsilon: Finite-difference step. Defaults to ``1e-6``.

    Returns:
        numpy.ndarray: ``(3, n)`` matrix mapping joint rates to the linear
        velocity of the end-effector origin.
    """
    return compute_jacobian(arm, joint_angles, epsilon)[:3, :]


def angular_jacobian(
    arm: Arm,
    joint_angles: Sequence[float],
    epsilon: float = DEFAULT_EPSILON,
) -> np.ndarray:
    """Return only the rotational block :math:`J_\\omega`.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables.
        epsilon: Finite-difference step. Defaults to ``1e-6``.

    Returns:
        numpy.ndarray: ``(3, n)`` matrix mapping joint rates to the angular
        velocity of the end-effector.
    """
    return compute_jacobian(arm, joint_angles, epsilon)[3:, :]


def _min_singular_value(M: np.ndarray) -> float:
    """Smallest *non-trivial* singular value of a matrix.

    For an ``(m, n)`` matrix only ``min(m, n)`` singular values exist; the
    remaining ones are structurally zero and say nothing about conditioning.
    This helper returns :math:`\\sigma_{\\min(m,n)}`, i.e. the distance to rank
    deficiency, rather than a padded zero.

    Args:
        M: ``(m, n)`` matrix.

    Returns:
        float: The smallest non-trivial singular value.
    """
    M = np.asarray(M, dtype=float)
    sigma = np.linalg.svd(M, compute_uv=False)
    return float(sigma[min(M.shape) - 1])


def velocity_determinant(J: np.ndarray) -> float:
    """Scalar "volume" of the linear-velocity submatrix :math:`J_v`.

    For a 3-joint arm :math:`J_v` is square and this is literally
    :math:`\\det(J_v)`, whose vanishing marks a singular configuration. For any
    other joint count the determinant is undefined, so the generalized volume

    .. math::

        \\sqrt{\\det\\!\\left(J_v J_v^{\\!\\top}\\right)}
        \\;=\\; \\prod_i \\sigma_i(J_v)

    is returned instead -- the product of the non-trivial singular values,
    which reduces to :math:`|\\det(J_v)|` in the square case.

    Args:
        J: ``(6, n)`` Jacobian, or a ``(3, n)`` linear block.

    Returns:
        float: :math:`\\det(J_v)` when :math:`J_v` is square, otherwise the
        non-negative generalized volume. Near-zero magnitude indicates loss of
        translational mobility in at least one direction.
    """
    J = np.asarray(J, dtype=float)
    Jv = J[:3, :] if J.shape[0] >= 3 else J
    if Jv.shape[0] == Jv.shape[1]:
        return float(np.linalg.det(Jv))
    sigma = np.linalg.svd(Jv, compute_uv=False)
    k = min(Jv.shape)
    return float(np.prod(sigma[:k]))


def manipulability(J: np.ndarray) -> float:
    """Yoshikawa's manipulability measure of a Jacobian.

    .. math::

        w(q) = \\sqrt{\\det\\!\\left(J J^{\\!\\top}\\right)}
             = \\prod_{i} \\sigma_i(J)

    This is the volume of the ellipsoid of end-effector velocities reachable
    from a unit ball of joint rates. It goes to zero exactly at a singularity,
    where the ellipsoid collapses to a lower-dimensional disc.

    Args:
        J: ``(m, n)`` Jacobian.

    Returns:
        float: Non-negative manipulability :math:`w`.
    """
    J = np.asarray(J, dtype=float)
    sigma = np.linalg.svd(J, compute_uv=False)
    return float(np.prod(sigma[: min(J.shape)]))


def condition_number(J: np.ndarray) -> float:
    """Ratio of largest to smallest singular value of ``J``.

    A large condition number means small joint rates in one direction produce
    disproportionately large end-effector motion -- the numerical fingerprint
    of approaching a singularity.

    Args:
        J: ``(m, n)`` Jacobian.

    Returns:
        float: :math:`\\sigma_\\max / \\sigma_\\min`, or ``inf`` if
        :math:`\\sigma_\\min` is exactly zero.
    """
    J = np.asarray(J, dtype=float)
    sigma = np.linalg.svd(J, compute_uv=False)
    smallest = sigma[min(J.shape) - 1]
    if smallest == 0.0:
        return float("inf")
    return float(sigma[0] / smallest)


@dataclass
class SingularityReport:
    """Summary of the conditioning of a Jacobian at one configuration.

    Attributes:
        singular: ``True`` if either the full twist map or the translational
            map lost rank -- see :func:`analyze_singularity` for why both are
            checked.
        manipulability: Yoshikawa measure :math:`w = \\sqrt{\\det(JJ^\\top)}`.
        velocity_determinant: :math:`\\det(J_v)` (square case) or the
            generalized volume of :math:`J_v`.
        min_singular_value: Smallest non-trivial singular value
            :math:`\\sigma_\\min` of the full 6xn Jacobian.
        min_singular_value_linear: Smallest non-trivial singular value of the
            3xn translational block :math:`J_v`.
        condition_number: :math:`\\sigma_\\max / \\sigma_\\min`.
        rank: Numerical rank of the Jacobian.
        singular_values: All singular values of the full Jacobian, largest
            first.
        tolerance: Threshold used for the ``singular`` verdict.
    """

    singular: bool
    manipulability: float
    velocity_determinant: float
    min_singular_value: float
    min_singular_value_linear: float
    condition_number: float
    rank: int
    singular_values: np.ndarray
    tolerance: float

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        verdict = "SINGULAR" if self.singular else "well-conditioned"
        return (
            f"[{verdict}] w={self.manipulability:.3e}  "
            f"det(Jv)={self.velocity_determinant:.3e}  "
            f"sigma_min={self.min_singular_value:.3e}  "
            f"sigma_min(Jv)={self.min_singular_value_linear:.3e}  "
            f"cond={self.condition_number:.3e}  rank={self.rank}"
        )


def analyze_singularity(
    arm: Arm,
    joint_angles: Sequence[float],
    tol: float = DEFAULT_SINGULARITY_TOL,
    epsilon: float = DEFAULT_EPSILON,
    jacobian: np.ndarray | None = None,
) -> SingularityReport:
    """Assess how close a configuration is to a kinematic singularity.

    A singularity is a configuration where :math:`J(q)` loses rank: some
    end-effector twist becomes unreachable no matter how the joints are driven,
    and the inverse-velocity problem :math:`\\dot{q} = J^{-1} v` blows up. The
    check here is based on singular values rather than on testing a
    determinant against zero, which is far better conditioned numerically.

    Two blocks are tested, and either one dropping rank flags the
    configuration:

    * the full 6xn Jacobian :math:`J`, which catches the general case;
    * the 3xn translational block :math:`J_v`, which catches the classic
      *position* singularities of arms with fewer than six joints.

    The second test is not redundant. Take the 2-DOF planar arm with the elbow
    straight: the two links line up, the tip can no longer move radially, and
    :math:`\\det(J_v) \\to 0` -- yet the full :math:`J` stays rank 2, because
    both joints still contribute an independent-looking :math:`\\omega_z` row.
    Testing only :math:`J` would call that textbook singularity
    well-conditioned.

    Note:
        The converse caveat applies to a pure-orientation mechanism such as a
        spherical wrist, where :math:`J_v` is identically zero and every
        configuration is reported singular. That verdict is technically correct
        for the translational task, but not usually what you want; test
        :attr:`SingularityReport.min_singular_value` alone in that case.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables.
        tol: Threshold on :math:`\\sigma_\\min` below which the configuration is
            declared singular. Defaults to ``1e-4``.
        epsilon: Finite-difference step used if ``jacobian`` is not supplied.
        jacobian: Optional precomputed ``(6, n)`` Jacobian, to avoid
            recomputing forward kinematics.

    Returns:
        SingularityReport: Manipulability, :math:`\\det(J_v)`, singular values,
        rank, condition number, and the boolean verdict.

    Example:
        A 2-DOF planar arm is singular with the elbow straight, where the two
        links line up and the tip can only move perpendicular to the arm::

            >>> from kinematics import Arm, Link
            >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
            >>> analyze_singularity(arm, [0.3, 0.0]).singular
            True
            >>> analyze_singularity(arm, [0.3, np.pi / 2]).singular
            False
    """
    J = compute_jacobian(arm, joint_angles, epsilon) if jacobian is None else np.asarray(
        jacobian, dtype=float
    )
    sigma = np.linalg.svd(J, compute_uv=False)
    sigma_min = float(sigma[min(J.shape) - 1])
    sigma_min_linear = _min_singular_value(J[:3, :])

    return SingularityReport(
        singular=bool(sigma_min < tol or sigma_min_linear < tol),
        manipulability=manipulability(J),
        velocity_determinant=velocity_determinant(J),
        min_singular_value=sigma_min,
        min_singular_value_linear=sigma_min_linear,
        condition_number=condition_number(J),
        rank=int(np.linalg.matrix_rank(J, tol=tol)),
        singular_values=sigma,
        tolerance=tol,
    )


def is_singular(
    arm: Arm,
    joint_angles: Sequence[float],
    tol: float = DEFAULT_SINGULARITY_TOL,
    epsilon: float = DEFAULT_EPSILON,
) -> bool:
    """Boolean shorthand for :func:`analyze_singularity`.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables.
        tol: Threshold on the smallest singular value. Defaults to ``1e-4``.
        epsilon: Finite-difference step. Defaults to ``1e-6``.

    Returns:
        bool: ``True`` if the Jacobian is rank-deficient to within ``tol``.
    """
    return analyze_singularity(arm, joint_angles, tol, epsilon).singular
