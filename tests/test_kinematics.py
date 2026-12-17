"""Unit tests for the RoboKinematics forward-kinematics and Jacobian code.

The tests are organized around three questions:

1. Does :func:`forward_kinematics` reproduce hand calculations? The 2-DOF
   planar arm has a closed-form solution simple enough to differentiate on
   paper, so it is the reference throughout.
2. Does the numerically differentiated Jacobian match the analytic one?
3. Does the singularity detector fire exactly at the configurations where the
   mechanism actually degenerates?

Run with ``pytest`` from the project root::

    pytest -v
"""

from __future__ import annotations

import numpy as np
import pytest

from kinematics import (
    Arm,
    Link,
    analyze_singularity,
    compute_jacobian,
    forward_kinematics,
    frame_transforms,
    is_singular,
    joint_positions,
    manipulability,
    velocity_determinant,
)
from kinematics.dh_parameters import PRISMATIC

# Link lengths for the reference planar arm, in metres.
A1 = 1.0
A2 = 1.0


@pytest.fixture
def planar_2dof() -> Arm:
    """A 2-DOF planar arm with two 1 m links, both revolute in the x-y plane."""
    return Arm(
        [Link(a=A1, alpha=0.0, d=0.0, theta=0.0, name="upper"),
         Link(a=A2, alpha=0.0, d=0.0, theta=0.0, name="fore")],
        name="planar 2-DOF",
    )


@pytest.fixture
def spatial_3dof() -> Arm:
    """A 3-DOF arm with an out-of-plane shoulder twist, for spatial coverage."""
    return Arm(
        [
            Link(a=0.0, alpha=np.pi / 2, d=0.35),
            Link(a=0.70, alpha=0.0, d=0.0),
            Link(a=0.55, alpha=0.0, d=0.0),
        ],
        name="spatial 3-DOF",
    )


def planar_fk_closed_form(theta1: float, theta2: float) -> np.ndarray:
    """Hand-derived end-effector position of the 2-DOF planar arm.

    Chaining the two DH transforms by hand gives

    .. math::

        x = a_1 \\cos\\theta_1 + a_2 \\cos(\\theta_1 + \\theta_2), \\quad
        y = a_1 \\sin\\theta_1 + a_2 \\sin(\\theta_1 + \\theta_2), \\quad
        z = 0

    Args:
        theta1: Shoulder angle in radians.
        theta2: Elbow angle in radians, measured relative to link 1.

    Returns:
        numpy.ndarray: ``(3,)`` position ``[x, y, z]``.
    """
    return np.array(
        [
            A1 * np.cos(theta1) + A2 * np.cos(theta1 + theta2),
            A1 * np.sin(theta1) + A2 * np.sin(theta1 + theta2),
            0.0,
        ]
    )


def planar_jacobian_closed_form(theta1: float, theta2: float) -> np.ndarray:
    """Hand-derived 6x2 Jacobian of the 2-DOF planar arm.

    Differentiating :func:`planar_fk_closed_form` with respect to
    :math:`\\theta_1, \\theta_2` gives the translational rows. Both joint axes
    point along :math:`+\\hat{z}`, so the angular rows are constant.

    Args:
        theta1: Shoulder angle in radians.
        theta2: Elbow angle in radians.

    Returns:
        numpy.ndarray: ``(6, 2)`` geometric Jacobian.
    """
    s1, c1 = np.sin(theta1), np.cos(theta1)
    s12, c12 = np.sin(theta1 + theta2), np.cos(theta1 + theta2)

    return np.array(
        [
            [-A1 * s1 - A2 * s12, -A2 * s12],
            [A1 * c1 + A2 * c12, A2 * c12],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
        ]
    )


# --------------------------------------------------------------------------
# DH transformation matrices
# --------------------------------------------------------------------------

class TestLinkTransform:
    """The single-link DH transformation matrix."""

    def test_identity_at_zero(self):
        """A link with all-zero DH parameters must produce the identity."""
        assert np.allclose(Link().transform(0.0), np.eye(4))

    def test_pure_translation_along_x(self):
        """theta = alpha = d = 0 leaves a pure translation of `a` along x."""
        T = Link(a=2.5).transform(0.0)
        assert np.allclose(T[:3, :3], np.eye(3))
        assert np.allclose(T[:3, 3], [2.5, 0.0, 0.0])

    def test_rotation_about_z(self):
        """The joint variable of a revolute link rotates about z_{i-1}."""
        T = Link(a=1.0).transform(np.pi / 2)
        assert np.allclose(T[:3, 3], [0.0, 1.0, 0.0], atol=1e-12)
        expected_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(T[:3, :3], expected_R, atol=1e-12)

    def test_twist_reorients_z_axis(self):
        """alpha = 90 deg must tip z_{i} onto the previous frame's -y axis."""
        T = Link(alpha=np.pi / 2).transform(0.0)
        assert np.allclose(T[:3, 2], [0.0, -1.0, 0.0], atol=1e-12)

    def test_is_a_valid_rigid_transform(self):
        """The rotation block must be orthonormal with determinant +1."""
        T = Link(a=0.3, alpha=0.7, d=0.2, theta=0.1).transform(0.9)
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
        assert np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0])

    def test_prismatic_joint_extends_along_z(self):
        """A prismatic joint variable adds to `d`, sliding along z_{i-1}."""
        T = Link(joint_type=PRISMATIC, d=0.1).transform(0.4)
        assert np.allclose(T[:3, 3], [0.0, 0.0, 0.5])
        assert np.allclose(T[:3, :3], np.eye(3))

    def test_stored_theta_acts_as_offset(self):
        """For a revolute joint the stored theta offsets the joint variable."""
        offset_link = Link(a=1.0, theta=np.pi / 4)
        assert np.allclose(
            offset_link.transform(np.pi / 4), Link(a=1.0).transform(np.pi / 2)
        )

    def test_rejects_unknown_joint_type(self):
        with pytest.raises(ValueError, match="joint_type"):
            Link(joint_type="helical")


# --------------------------------------------------------------------------
# Forward kinematics
# --------------------------------------------------------------------------

class TestForwardKinematics:
    """Chained transforms against hand calculations."""

    @pytest.mark.parametrize(
        "theta1, theta2, expected",
        [
            # Fully extended along +x: the two links simply add.
            (0.0, 0.0, [2.0, 0.0, 0.0]),
            # Shoulder at 90 deg, elbow straight: extended along +y.
            (np.pi / 2, 0.0, [0.0, 2.0, 0.0]),
            # Elbow folded 90 deg: link 1 along +x, link 2 along +y.
            (0.0, np.pi / 2, [1.0, 1.0, 0.0]),
            # Folded back on itself: the tip returns to the base.
            (0.0, np.pi, [0.0, 0.0, 0.0]),
            # 45/45: x = cos45 + cos90 = 0.7071, y = sin45 + sin90 = 1.7071.
            (np.pi / 4, np.pi / 4, [np.sqrt(2) / 2, 1.0 + np.sqrt(2) / 2, 0.0]),
            # Negative elbow mirrors the folded case about link 1.
            (0.0, -np.pi / 2, [1.0, -1.0, 0.0]),
        ],
    )
    def test_against_hand_calculated_positions(self, planar_2dof, theta1, theta2, expected):
        """Tip position must match values worked out on paper."""
        position, _ = forward_kinematics(planar_2dof, [theta1, theta2])
        assert np.allclose(position, expected, atol=1e-12)

    def test_matches_closed_form_across_the_workspace(self, planar_2dof):
        """FK must agree with the closed form at many random configurations."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            q = rng.uniform(-np.pi, np.pi, size=2)
            position, _ = forward_kinematics(planar_2dof, q)
            assert np.allclose(position, planar_fk_closed_form(*q), atol=1e-12)

    def test_orientation_is_the_summed_joint_angle(self, planar_2dof):
        """For a planar arm the tip yaw is theta1 + theta2."""
        q = [0.4, 0.9]
        pose = forward_kinematics(planar_2dof, q)
        assert np.isclose(pose.rpy()[2], sum(q), atol=1e-12)

    def test_rotation_is_orthonormal(self, spatial_3dof):
        """The end-effector rotation must remain a proper rotation matrix."""
        rng = np.random.default_rng(1)
        for _ in range(50):
            _, R = forward_kinematics(spatial_3dof, rng.uniform(-np.pi, np.pi, size=3))
            assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
            assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)

    def test_pose_unpacks_and_round_trips_through_a_matrix(self, spatial_3dof):
        """Pose <-> homogeneous matrix conversion must be lossless."""
        pose = forward_kinematics(spatial_3dof, [0.3, -0.6, 1.1])
        position, rotation = pose            # NamedTuple unpacking
        assert np.allclose(position, pose.matrix[:3, 3])
        assert np.allclose(rotation, pose.matrix[:3, :3])

    def test_reach_never_exceeds_the_sum_of_link_lengths(self, planar_2dof):
        """No configuration may place the tip outside the reachable annulus."""
        rng = np.random.default_rng(2)
        for _ in range(200):
            position, _ = forward_kinematics(planar_2dof, rng.uniform(-np.pi, np.pi, 2))
            assert np.linalg.norm(position) <= A1 + A2 + 1e-12

    def test_frame_transforms_reports_every_frame(self, planar_2dof):
        """One transform per frame: base, each joint, then the tool."""
        transforms = frame_transforms(planar_2dof, [0.2, 0.3])
        assert len(transforms) == planar_2dof.n_joints + 2
        assert np.allclose(transforms[0], np.eye(4))
        # With no tool offset the last two frames coincide.
        assert np.allclose(transforms[-1], transforms[-2])

    def test_joint_positions_trace_the_linkage(self, planar_2dof):
        """Elbow and tip land where the closed form says they should."""
        points = joint_positions(planar_2dof, [0.0, np.pi / 2])
        assert np.allclose(points[0], [0.0, 0.0, 0.0])       # base
        assert np.allclose(points[1], [1.0, 0.0, 0.0])       # elbow
        assert np.allclose(points[-1], [1.0, 1.0, 0.0])      # tip

    def test_base_transform_shifts_the_whole_chain(self):
        """A base offset must translate the end-effector rigidly."""
        base = np.eye(4)
        base[:3, 3] = [0.5, -0.25, 2.0]
        shifted = Arm([Link(a=A1), Link(a=A2)], base=base)
        nominal = Arm([Link(a=A1), Link(a=A2)])
        q = [0.3, 0.8]
        assert np.allclose(
            forward_kinematics(shifted, q).position,
            forward_kinematics(nominal, q).position + base[:3, 3],
        )

    def test_tool_transform_extends_the_end_effector(self):
        """A tool offset acts along the final frame's own x axis."""
        tool = np.eye(4)
        tool[:3, 3] = [0.3, 0.0, 0.0]
        arm = Arm([Link(a=A1), Link(a=A2)], tool=tool)
        # Straight out along +x, so the tool offset simply adds to the reach.
        assert np.allclose(forward_kinematics(arm, [0.0, 0.0]).position, [2.3, 0.0, 0.0])

    def test_rejects_wrong_number_of_joint_angles(self, planar_2dof):
        with pytest.raises(ValueError, match="expected 2 joint values"):
            forward_kinematics(planar_2dof, [0.1, 0.2, 0.3])


# --------------------------------------------------------------------------
# Jacobian
# --------------------------------------------------------------------------

class TestJacobian:
    """Numerically differentiated Jacobian against the analytic result."""

    def test_shape_is_six_by_n(self, spatial_3dof):
        assert compute_jacobian(spatial_3dof, [0.1, 0.2, 0.3]).shape == (6, 3)

    @pytest.mark.parametrize(
        "q",
        [(0.0, 0.0), (0.0, np.pi / 2), (np.pi / 3, -np.pi / 4), (1.2, 0.7), (-2.0, 2.5)],
    )
    def test_matches_closed_form_planar_jacobian(self, planar_2dof, q):
        """Finite differences must reproduce the hand-differentiated Jacobian."""
        J_numeric = compute_jacobian(planar_2dof, q)
        J_analytic = planar_jacobian_closed_form(*q)
        # Central differences with eps=1e-6 give roughly 1e-10 accuracy here.
        assert np.allclose(J_numeric, J_analytic, atol=1e-8)

    def test_matches_closed_form_across_the_workspace(self, planar_2dof):
        """The agreement must hold at random configurations, not just nice ones."""
        rng = np.random.default_rng(3)
        for _ in range(100):
            q = rng.uniform(-np.pi, np.pi, size=2)
            assert np.allclose(
                compute_jacobian(planar_2dof, q),
                planar_jacobian_closed_form(*q),
                atol=1e-8,
            )

    def test_linear_block_matches_a_position_finite_difference(self, spatial_3dof):
        """J_v must equal dp/dq computed independently of the library."""
        q = np.array([0.4, -0.7, 1.1])
        step = 1e-6
        expected = np.zeros((3, 3))
        for i in range(3):
            perturbation = np.zeros(3)
            perturbation[i] = step
            forward = forward_kinematics(spatial_3dof, q + perturbation).position
            backward = forward_kinematics(spatial_3dof, q - perturbation).position
            expected[:, i] = (forward - backward) / (2 * step)

        assert np.allclose(compute_jacobian(spatial_3dof, q)[:3, :], expected, atol=1e-9)

    def test_predicts_end_effector_motion_for_a_small_joint_step(self, spatial_3dof):
        """J dq must predict the actual displacement to first order.

        This is the physical meaning of the Jacobian, so it is worth testing
        directly rather than only comparing matrix entries.
        """
        q = np.array([0.3, 0.5, -0.4])
        dq = np.array([1e-5, -2e-5, 1.5e-5])

        predicted = compute_jacobian(spatial_3dof, q)[:3, :] @ dq
        actual = (
            forward_kinematics(spatial_3dof, q + dq).position
            - forward_kinematics(spatial_3dof, q).position
        )
        # Second-order truncation leaves an O(|dq|^2) ~ 1e-10 residual.
        assert np.allclose(predicted, actual, atol=1e-9)

    def test_angular_rows_are_the_joint_axes(self, planar_2dof):
        """Both planar joints spin about +z, so J_omega is all z unit vectors."""
        J = compute_jacobian(planar_2dof, [0.6, -0.2])
        assert np.allclose(J[3:, :], [[0, 0], [0, 0], [1, 1]], atol=1e-8)

    def test_angular_block_of_a_twisted_arm(self, spatial_3dof):
        """After a 90 deg twist the outer joints rotate about the base -y axis."""
        J = compute_jacobian(spatial_3dof, [0.0, 0.3, -0.2])
        assert np.allclose(J[3:, 0], [0.0, 0.0, 1.0], atol=1e-8)   # shoulder yaw
        assert np.allclose(J[3:, 1], [0.0, -1.0, 0.0], atol=1e-8)  # tipped by alpha
        assert np.allclose(J[3:, 2], [0.0, -1.0, 0.0], atol=1e-8)

    def test_prismatic_joint_gives_a_constant_unit_column(self):
        """A prismatic joint contributes a unit translation and no rotation."""
        arm = Arm([Link(joint_type=PRISMATIC)], name="slider")
        J = compute_jacobian(arm, [0.7])
        assert np.allclose(J[:3, 0], [0.0, 0.0, 1.0], atol=1e-8)
        assert np.allclose(J[3:, 0], [0.0, 0.0, 0.0], atol=1e-8)

    def test_step_size_is_validated(self, planar_2dof):
        with pytest.raises(ValueError, match="epsilon must be positive"):
            compute_jacobian(planar_2dof, [0.0, 0.0], epsilon=0.0)

    @pytest.mark.parametrize("epsilon", [1e-4, 1e-5, 1e-6, 1e-7])
    def test_accuracy_is_robust_to_the_step_size(self, planar_2dof, epsilon):
        """Any sane epsilon must stay well inside a loose tolerance."""
        q = (0.8, -0.6)
        J = compute_jacobian(planar_2dof, q, epsilon=epsilon)
        assert np.allclose(J, planar_jacobian_closed_form(*q), atol=1e-6)


# --------------------------------------------------------------------------
# Singularity detection
# --------------------------------------------------------------------------

class TestSingularityDetection:
    """Rank analysis at degenerate and well-conditioned configurations."""

    @pytest.mark.parametrize("theta1", [0.0, 0.5, -1.3, 2.7])
    def test_straight_elbow_is_singular(self, planar_2dof, theta1):
        """theta2 = 0 aligns both links: the tip cannot move radially."""
        assert is_singular(planar_2dof, [theta1, 0.0])

    @pytest.mark.parametrize("theta1", [0.0, 0.5, -1.3])
    def test_fully_folded_elbow_is_singular(self, planar_2dof, theta1):
        """theta2 = pi folds link 2 back onto link 1, the inner workspace bound."""
        assert is_singular(planar_2dof, [theta1, np.pi])

    @pytest.mark.parametrize("theta2", [np.pi / 2, -np.pi / 2, 1.0, 2.0])
    def test_bent_elbow_is_well_conditioned(self, planar_2dof, theta2):
        """Any genuinely bent elbow spans the plane and is non-singular."""
        assert not is_singular(planar_2dof, [0.35, theta2])

    def test_velocity_determinant_vanishes_at_the_singularity(self, planar_2dof):
        """det(J_v) is the classic indicator and must collapse when aligned."""
        singular = velocity_determinant(compute_jacobian(planar_2dof, [0.4, 0.0]))
        regular = velocity_determinant(compute_jacobian(planar_2dof, [0.4, np.pi / 2]))
        assert abs(singular) < 1e-8
        assert abs(regular) > 0.5

    def test_full_jacobian_rank_alone_would_miss_it(self, planar_2dof):
        """Document why J_v is checked separately from the full J.

        With the elbow straight the arm is unmistakably singular, yet the full
        6x2 Jacobian keeps full column rank because both joints still supply an
        independent-looking omega_z row. Testing only sigma_min(J) would call
        this textbook singularity healthy -- hence the extra J_v check.
        """
        report = analyze_singularity(planar_2dof, [0.4, 0.0])
        assert report.singular
        assert report.min_singular_value > 0.1          # full J looks fine
        assert report.min_singular_value_linear < 1e-8  # J_v is what collapses

    def test_manipulability_decreases_towards_a_singularity(self, planar_2dof):
        """Yoshikawa's measure must fall monotonically as the elbow straightens."""
        measures = [
            manipulability(compute_jacobian(planar_2dof, [0.3, theta2])[:3, :])
            for theta2 in (np.pi / 2, 0.4, 0.1, 0.01)
        ]
        assert all(a > b for a, b in zip(measures, measures[1:]))
        assert measures[-1] < 1e-2

    def test_report_fields_are_self_consistent(self, planar_2dof):
        """The verdict must follow from the tolerance and the singular values."""
        report = analyze_singularity(planar_2dof, [0.3, np.pi / 2])
        assert not report.singular
        assert report.rank == 2
        assert report.condition_number >= 1.0
        assert len(report.singular_values) == min(6, planar_2dof.n_joints)
        assert report.min_singular_value == pytest.approx(report.singular_values[-1])

    def test_tolerance_controls_the_verdict(self, planar_2dof):
        """A near-singular pose flips verdict as the tolerance is widened."""
        near_singular = [0.3, 1e-3]
        assert not is_singular(planar_2dof, near_singular, tol=1e-6)
        assert is_singular(planar_2dof, near_singular, tol=1e-1)

    def test_accepts_a_precomputed_jacobian(self, planar_2dof):
        """Passing J in must not change the result, only avoid recomputation."""
        q = [0.4, 0.0]
        J = compute_jacobian(planar_2dof, q)
        assert analyze_singularity(planar_2dof, q, jacobian=J).singular
        assert analyze_singularity(planar_2dof, q, jacobian=J).velocity_determinant == (
            pytest.approx(velocity_determinant(J))
        )


# --------------------------------------------------------------------------
# Arm bookkeeping
# --------------------------------------------------------------------------

class TestArm:
    """Container behaviour, validation, and joint limits."""

    def test_reports_its_degrees_of_freedom(self, planar_2dof):
        assert planar_2dof.n_joints == len(planar_2dof) == 2

    def test_is_indexable_and_iterable(self, planar_2dof):
        assert planar_2dof[0].name == "upper"
        assert [link.a for link in planar_2dof] == [A1, A2]

    def test_dh_table_columns(self, planar_2dof):
        assert np.allclose(planar_2dof.dh_table(), [[A1, 0, 0, 0], [A2, 0, 0, 0]])

    def test_requires_at_least_one_link(self):
        with pytest.raises(ValueError, match="at least one Link"):
            Arm([])

    def test_rejects_non_link_members(self):
        with pytest.raises(TypeError, match="must be a Link"):
            Arm([Link(a=1.0), "not a link"])

    def test_joint_limits_are_enforced_on_request(self):
        """`within_limits` reports violations; FK itself stays unconstrained."""
        arm = Arm([Link(a=1.0, limits=(-np.pi / 2, np.pi / 2))])
        assert arm.within_limits([0.5])
        assert not arm.within_limits([3.0])

    def test_from_dh_table_round_trips(self):
        arm = Arm.from_dh_table([(A1, 0, 0, 0), (A2, 0, 0, 0)], name="built")
        assert arm.n_joints == 2
        assert np.allclose(
            forward_kinematics(arm, [0.0, np.pi / 2]).position, [1.0, 1.0, 0.0]
        )

    def test_from_dh_table_rejects_malformed_rows(self):
        with pytest.raises(ValueError, match="exactly 4 entries"):
            Arm.from_dh_table([(1.0, 0.0, 0.0)])

    def test_describe_lists_every_link(self, planar_2dof):
        text = planar_2dof.describe()
        assert "planar 2-DOF" in text
        assert len(text.splitlines()) == 2 + planar_2dof.n_joints
