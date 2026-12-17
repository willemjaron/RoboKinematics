"""Worked example: the 2-DOF planar arm.

This is the "hello world" of manipulator kinematics, and the arm every other
result in the library is checked against. Two revolute joints, both spinning
about :math:`\\hat{z}`, with unit-length links confined to the x-y plane:

.. code-block:: text

                                 * (x, y)  end-effector
                                /
                        a2 = 1 /
                              /
              theta2 -> [J2] O
                            /
                    a1 = 1 /
                          /
        y                /
        ^      theta1 -> O [J1]
        |                |
        +-----> x      base

DH table (all revolute, both joint variables are theta):

===  =======  ===========  =======  ============
 i    a [m]    alpha [rad]   d [m]    theta [rad]
===  =======  ===========  =======  ============
 1     1.0        0.0        0.0      theta1 (var)
 2     1.0        0.0        0.0      theta2 (var)
===  =======  ===========  =======  ============

Because both twists are zero and both offsets are zero, the chain never leaves
the z=0 plane, and the forward kinematics collapse to the closed form

.. math::

    x = a_1 \\cos\\theta_1 + a_2 \\cos(\\theta_1 + \\theta_2), \\qquad
    y = a_1 \\sin\\theta_1 + a_2 \\sin(\\theta_1 + \\theta_2)

which the script prints alongside the library's own numbers as a check.

Run it::

    python examples/planar_2dof_arm.py
    python examples/planar_2dof_arm.py --save-dir figures --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Allow running the file directly from a clone, without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kinematics import (  # noqa: E402
    Arm,
    Link,
    analyze_singularity,
    compute_jacobian,
    forward_kinematics,
)

# Link lengths, in metres.
A1 = 1.0
A2 = 1.0

#: Configurations to survey, as ``(theta1_deg, theta2_deg, description)``.
CONFIGURATIONS = [
    (0.0, 0.0, "fully extended along +x (singular)"),
    (0.0, 90.0, "elbow bent 90 deg"),
    (45.0, 45.0, "shoulder and elbow at 45 deg"),
    (90.0, -90.0, "reaching along +y then back to +x"),
    (135.0, 60.0, "folded into the second quadrant"),
    (0.0, 180.0, "folded flat onto itself (singular)"),
]


def build_planar_2dof() -> Arm:
    """Assemble the 2-DOF planar arm from its DH table.

    Both links use ``alpha = 0`` and ``d = 0``, which is exactly what keeps the
    mechanism planar: a nonzero twist would tip the second joint axis out of
    the x-y plane, and a nonzero offset would lift the frame along z.

    Returns:
        Arm: The two-link planar chain.
    """
    return Arm(
        [
            Link(a=A1, alpha=0.0, d=0.0, theta=0.0, name="upper arm"),
            Link(a=A2, alpha=0.0, d=0.0, theta=0.0, name="forearm"),
        ],
        name="2-DOF planar arm",
    )


def closed_form_position(theta1: float, theta2: float) -> np.ndarray:
    """Hand-derived tip position, used to corroborate the library result.

    Args:
        theta1: Shoulder angle in radians.
        theta2: Elbow angle in radians.

    Returns:
        numpy.ndarray: ``(3,)`` position ``[x, y, z]`` in metres.
    """
    return np.array(
        [
            A1 * np.cos(theta1) + A2 * np.cos(theta1 + theta2),
            A1 * np.sin(theta1) + A2 * np.sin(theta1 + theta2),
            0.0,
        ]
    )


def report_forward_kinematics(arm: Arm) -> None:
    """Print the end-effector pose at every surveyed configuration.

    Args:
        arm: The planar arm.
    """
    print("=" * 78)
    print("FORWARD KINEMATICS")
    print("=" * 78)
    print(arm.describe())
    print()
    print(
        f"{'theta1':>8} {'theta2':>8} | {'x [m]':>9} {'y [m]':>9} "
        f"{'yaw [deg]':>10} | {'|err|':>9}  description"
    )
    print("-" * 78)

    for theta1_deg, theta2_deg, description in CONFIGURATIONS:
        q = np.radians([theta1_deg, theta2_deg])
        pose = forward_kinematics(arm, q)

        # The tip yaw of a planar arm is just the sum of the joint angles.
        yaw_deg = np.degrees(pose.rpy()[2])
        error = np.linalg.norm(pose.position - closed_form_position(*q))

        print(
            f"{theta1_deg:>8.1f} {theta2_deg:>8.1f} | "
            f"{pose.position[0]:>9.4f} {pose.position[1]:>9.4f} "
            f"{yaw_deg:>10.2f} | {error:>9.2e}  {description}"
        )

    print("\n'|err|' is the gap between the library result and the hand-derived")
    print("closed form -- it should sit at machine precision throughout.\n")


def report_jacobian(arm: Arm) -> None:
    """Print the Jacobian and its singularity analysis at a few poses.

    Args:
        arm: The planar arm.
    """
    print("=" * 78)
    print("VELOCITY JACOBIAN AND SINGULARITIES")
    print("=" * 78)
    print(
        "J maps joint rates to the end-effector twist:  [v; omega] = J(q) qdot\n"
        "Rows 0-2 are linear velocity, rows 3-5 angular. For this planar arm\n"
        "only vx, vy and omega_z can ever be nonzero.\n"
    )

    for theta1_deg, theta2_deg, description in CONFIGURATIONS:
        q = np.radians([theta1_deg, theta2_deg])
        J = compute_jacobian(arm, q)
        report = analyze_singularity(arm, q, jacobian=J)

        print(f"q = [{theta1_deg:.0f}, {theta2_deg:.0f}] deg  --  {description}")
        print("  J =")
        for row_label, row in zip(("vx", "vy", "vz", "wx", "wy", "wz"), J):
            print(f"    {row_label}  [{row[0]:>9.4f} {row[1]:>9.4f}]")
        print(f"  {report}")

        if report.singular:
            # At a singularity the reachable velocity set collapses from the
            # full plane onto a single line. Report the direction that
            # survives: the left singular vector of the one nonzero singular
            # value. (Naming the *lost* direction is ambiguous here -- z is
            # unreachable at every configuration of a planar arm, singular or
            # not, so it would be reported without ever being newly lost.)
            U, _, _ = np.linalg.svd(J[:3, :])
            reachable = U[:, 0]
            print(
                f"  -> tip velocity confined to the line +/- "
                f"[{reachable[0]:>6.3f} {reachable[1]:>6.3f} {reachable[2]:>6.3f}]"
            )
        print()


def report_singularity_sweep(arm: Arm) -> None:
    """Sweep the elbow angle and tabulate how conditioning degrades.

    Args:
        arm: The planar arm.
    """
    print("=" * 78)
    print("ELBOW SWEEP: HOW MANIPULABILITY COLLAPSES")
    print("=" * 78)
    print(f"{'theta2 [deg]':>13} {'det(Jv)':>12} {'sigma_min(Jv)':>15} {'verdict':>18}")
    print("-" * 78)

    for theta2_deg in (90.0, 60.0, 30.0, 10.0, 1.0, 0.1, 0.0):
        report = analyze_singularity(arm, np.radians([30.0, theta2_deg]))
        verdict = "SINGULAR" if report.singular else "ok"
        print(
            f"{theta2_deg:>13.2f} {report.velocity_determinant:>12.3e} "
            f"{report.min_singular_value_linear:>15.3e} {verdict:>18}"
        )

    print(
        "\ndet(Jv) -> 0 as the elbow straightens: the two links line up and the\n"
        "tip can no longer be driven radially, only perpendicular to the arm.\n"
    )


def visualize(arm: Arm, save_dir: Path | None, show: bool) -> None:
    """Render the surveyed configurations, individually and overlaid.

    Args:
        arm: The planar arm.
        save_dir: Directory to write PNGs into, or ``None`` to skip saving.
        show: Whether to open an interactive matplotlib window.
    """
    # Imported lazily so the numeric half of this example still runs if
    # matplotlib is unavailable.
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from simulation import plot_arm, plot_configurations

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    configurations = [np.radians([t1, t2]) for t1, t2, _ in CONFIGURATIONS]
    labels = [
        f"[{t1:.0f}, {t2:.0f}] deg -- {description}"
        for t1, t2, description in CONFIGURATIONS
    ]

    # Frames are omitted here -- six overlaid triads obscure the linkage. The
    # second figure below shows them for a single pose instead.
    plot_configurations(arm, configurations, labels=labels, show_frames=False)
    if save_dir is not None:
        path = save_dir / "planar_2dof_configurations.png"
        plt.savefig(path, dpi=140)
        print(f"wrote {path}")

    # A single, clearly non-singular pose with its reference frames drawn.
    plot_arm(arm, np.radians([45.0, 45.0]))
    if save_dir is not None:
        path = save_dir / "planar_2dof_frames.png"
        plt.savefig(path, dpi=140)
        print(f"wrote {path}")

    if show:
        plt.show()
    else:
        plt.close("all")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options.

    Args:
        argv: Argument list. Defaults to ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: Parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="directory to write figure PNGs into (default: do not save)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="skip the interactive matplotlib window (use in headless runs)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="print the numerical results only, no figures at all",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the full worked example.

    Args:
        argv: Argument list. Defaults to ``sys.argv[1:]``.

    Returns:
        int: Process exit status.
    """
    args = parse_args(argv)
    arm = build_planar_2dof()

    report_forward_kinematics(arm)
    report_jacobian(arm)
    report_singularity_sweep(arm)

    if not args.no_plots:
        visualize(arm, save_dir=args.save_dir, show=not args.no_show)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
