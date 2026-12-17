"""3D visualization of a serial arm with matplotlib.

Drawing the arm is mostly an exercise in reading :func:`frame_transforms`
output: the translation column of each :math:`T_0^i` gives a joint origin (the
polyline of the arm), and the rotation block gives that frame's orientation
(the little RGB triads).

The colour convention for the triads is the usual one:
:math:`\\hat{x}` red, :math:`\\hat{y}` green, :math:`\\hat{z}` blue.

Example:
    >>> from kinematics import Arm, Link
    >>> from simulation import plot_arm
    >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
    >>> ax = plot_arm(arm, [0.4, 0.9])          # doctest: +SKIP
    >>> import matplotlib.pyplot as plt; plt.show()   # doctest: +SKIP
"""

from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)

from kinematics.dh_parameters import Arm
from kinematics.forward_kinematics import forward_kinematics, frame_transforms

__all__ = [
    "plot_arm",
    "plot_configurations",
    "draw_frame",
    "animate_trajectory",
]

#: Axis colours for the reference-frame triads: x red, y green, z blue.
AXIS_COLORS = ("#d62728", "#2ca02c", "#1f77b4")


def draw_frame(
    ax: "Axes3D",
    T: np.ndarray,
    scale: float = 0.2,
    alpha: float = 1.0,
    linewidth: float = 1.6,
) -> None:
    """Draw the three coordinate axes of a frame as an RGB triad.

    The columns of the rotation block of ``T`` *are* the frame's unit axes
    expressed in base coordinates, so each arrow is simply
    :math:`p + s\\,\\hat{e}_k` for column :math:`k`.

    Args:
        ax: A matplotlib 3D axes.
        T: ``(4, 4)`` homogeneous transform locating the frame in the base
            frame.
        scale: Arrow length in metres. Defaults to ``0.2``.
        alpha: Opacity of the arrows, in ``[0, 1]``. Defaults to ``1.0``.
        linewidth: Arrow line width in points. Defaults to ``1.6``.
    """
    origin = T[:3, 3]
    for axis_index, color in enumerate(AXIS_COLORS):
        direction = T[:3, axis_index]
        ax.quiver(
            origin[0],
            origin[1],
            origin[2],
            direction[0],
            direction[1],
            direction[2],
            length=scale,
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            arrow_length_ratio=0.25,
        )


def _set_equal_aspect(
    ax: "Axes3D", points: np.ndarray, margin_fraction: float = 0.12
) -> float:
    """Give the axes equal scaling on all three axes without wasting space.

    Matplotlib's 3D axes do not honour ``set_aspect("equal")``, so the scaling
    is imposed manually. The naive fix -- a cube centred on the data -- is
    geometrically correct but renders a planar arm as a thin sliver floating in
    a mostly empty box. Instead the limits follow the data range per axis and
    ``set_box_aspect`` is given those same ranges, so one metre spans the same
    number of screen units on every axis while the box hugs the mechanism.

    A degenerate axis (a planar arm has zero z extent) is floored at a fraction
    of the largest span so the box stays renderable.

    Args:
        ax: A matplotlib 3D axes.
        points: ``(m, 3)`` array of points that must remain visible.
        margin_fraction: Padding on each side as a fraction of the largest data
            span. Defaults to ``0.12``.

    Returns:
        float: The largest data span in metres, useful for scaling glyphs.
    """
    points = np.atleast_2d(np.asarray(points, dtype=float))
    lower, upper = points.min(axis=0), points.max(axis=0)
    span = upper - lower
    max_span = max(float(span.max()), 1e-6)

    pad = margin_fraction * max_span
    # Floor every extent so a flat (planar) axis still produces a valid box.
    extents = np.maximum(span + 2.0 * pad, 0.18 * max_span)
    center = (upper + lower) / 2.0

    ax.set_xlim(center[0] - extents[0] / 2, center[0] + extents[0] / 2)
    ax.set_ylim(center[1] - extents[1] / 2, center[1] + extents[1] / 2)
    ax.set_zlim(center[2] - extents[2] / 2, center[2] + extents[2] / 2)

    if hasattr(ax, "set_box_aspect"):  # matplotlib >= 3.3
        ax.set_box_aspect(tuple(extents))

    return max_span


def _new_axes(figsize=(8.0, 7.0)) -> "Axes3D":
    """Create a figure with a single 3D axes.

    Args:
        figsize: Figure size in inches. Defaults to ``(8.0, 7.0)``.

    Returns:
        Axes3D: The new 3D axes.
    """
    fig = plt.figure(figsize=figsize)
    return fig.add_subplot(111, projection="3d")


#: Named camera angles as ``(elevation, azimuth)`` in degrees.
VIEW_ANGLES = {
    "iso": (26.0, -55.0),
    "top": (90.0, -90.0),
    "front": (0.0, -90.0),
    "side": (0.0, 0.0),
}


def _label_axes(ax: "Axes3D", title: str | None) -> None:
    """Apply the standard axis labels and title.

    Args:
        ax: A matplotlib 3D axes.
        title: Optional title string; skipped when falsy.
    """
    ax.set_xlabel("x [m]", labelpad=8)
    ax.set_ylabel("y [m]", labelpad=8)
    ax.set_zlabel("z [m]", labelpad=6)
    # Cap the tick count: the default density crowds a small 3D axes into
    # overlapping labels.
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=6))
    if title:
        ax.set_title(title)


def _apply_view(ax: "Axes3D", view: str, points: np.ndarray) -> None:
    """Point the camera at the mechanism, choosing a sensible angle.

    An isometric view is the right default for a spatial arm, but it makes a
    planar linkage hard to read -- angles foreshorten and the links cross. When
    ``view="auto"`` a mechanism confined to the z=0 plane is therefore shown
    top-down, which renders its geometry true to scale.

    Args:
        ax: A matplotlib 3D axes.
        view: One of ``"auto"``, ``"iso"``, ``"top"``, ``"front"``, ``"side"``.
        points: ``(m, 3)`` array of the plotted points, used by ``"auto"``.

    Raises:
        ValueError: If ``view`` is not a recognized name.
    """
    if view == "auto":
        span = np.ptp(np.atleast_2d(points), axis=0)
        max_span = max(float(span.max()), 1e-12)
        view = "top" if span[2] / max_span < 1e-6 else "iso"

    if view not in VIEW_ANGLES:
        raise ValueError(
            f"unknown view {view!r}; expected 'auto' or one of {sorted(VIEW_ANGLES)}"
        )
    elevation, azimuth = VIEW_ANGLES[view]
    ax.view_init(elev=elevation, azim=azimuth)

    # A projected view looks straight down one axis, so that axis carries no
    # information -- its ticks just pile up on top of each other. Hide it.
    collapsed = {"top": "z", "front": "y", "side": "x"}.get(view)
    if collapsed:
        getattr(ax, f"set_{collapsed}ticks")([])
        getattr(ax, f"set_{collapsed}label")("")
        getattr(ax, f"{collapsed}axis").set_pane_color((1.0, 1.0, 1.0, 0.0))


def plot_arm(
    arm: Arm,
    joint_angles: Sequence[float],
    ax: "Axes3D" | None = None,
    show_frames: bool = True,
    frame_scale: float | None = None,
    label_joints: bool = True,
    color: str = "#333333",
    alpha: float = 1.0,
    title: str | None = None,
    view: str = "auto",
) -> "Axes3D":
    """Plot one arm configuration in 3D.

    Renders the link polyline, a marker at every joint origin, the reference
    frame triad at each joint, and a highlighted end-effector marker.

    Args:
        arm: The kinematic chain.
        joint_angles: Sequence of ``n`` joint variables (rad or m).
        ax: Existing 3D axes to draw into. A new figure is created when
            ``None``.
        show_frames: Draw the RGB coordinate triads. Defaults to ``True``.
        frame_scale: Triad arrow length in metres. Defaults to 18% of the
            arm's largest spatial extent in this configuration.
        label_joints: Annotate joints with ``J1..Jn`` and the tip with ``EE``.
            Defaults to ``True``.
        color: Colour of the link polyline. Defaults to dark grey.
        alpha: Opacity of the linkage, in ``[0, 1]``. Useful for ghosting
            several configurations onto one axes. Defaults to ``1.0``.
        title: Axes title. Defaults to an auto-generated one naming the arm and
            listing the joint values in degrees.
        view: Camera angle -- ``"auto"`` (top-down for a planar arm, isometric
            otherwise), or one of ``"iso"``, ``"top"``, ``"front"``,
            ``"side"``.

    Returns:
        Axes3D: The axes that were drawn into, so further configurations can be
        overlaid.

    Example:
        >>> from kinematics import Arm, Link
        >>> arm = Arm([Link(a=1.0), Link(a=1.0)])
        >>> ax = plot_arm(arm, [0.0, 1.2])       # doctest: +SKIP
    """
    q = arm.validate_joint_angles(joint_angles)
    transforms = frame_transforms(arm, q)
    points = np.array([T[:3, 3] for T in transforms])

    if ax is None:
        ax = _new_axes()

    # Scale the triads off what the arm actually spans here, not off its
    # nominal reach -- a folded arm needs smaller arrows than an extended one.
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    if frame_scale is None:
        frame_scale = 0.18 * (extent if extent > 1e-9 else 1.0)

    # Links: the polyline through consecutive frame origins.
    ax.plot(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        color=color,
        linewidth=3.5,
        alpha=alpha,
        solid_capstyle="round",
        zorder=2,
    )

    # Joint origins (everything except the tool tip).
    ax.scatter(
        points[:-1, 0],
        points[:-1, 1],
        points[:-1, 2],
        s=55,
        color=color,
        alpha=alpha,
        depthshade=False,
        zorder=3,
    )

    # End-effector.
    tip = points[-1]
    ax.scatter(
        *tip,
        s=150,
        marker="*",
        color="#ff7f0e",
        edgecolors="black",
        linewidths=0.6,
        alpha=alpha,
        depthshade=False,
        zorder=4,
        label="end-effector",
    )

    if show_frames:
        for T in transforms:
            draw_frame(ax, T, scale=frame_scale, alpha=alpha)

    if label_joints:
        # Without a tool offset the last DH frame sits exactly on the tool
        # point, so labelling both would stack "Jn" and "EE" on one marker.
        tool_is_offset = not np.allclose(points[-1], points[-2])
        last_joint = len(points) - 2

        for i, point in enumerate(points[:-1]):
            if i == last_joint and not tool_is_offset:
                continue
            label = "base" if i == 0 else f"J{i}"
            ax.text(*point, f"  {label}", fontsize=8, alpha=alpha, color=color)
        ax.text(*tip, "  EE", fontsize=9, alpha=alpha, color="#ff7f0e")

    # Include the triad tips so long arrows are not clipped by the view box.
    _set_equal_aspect(ax, np.vstack([points, points + frame_scale, points - frame_scale]))

    if title is None:
        degrees = ", ".join(
            f"{np.degrees(v):.1f}" if link.is_revolute else f"{v:.3f}"
            for v, link in zip(q, arm.links)
        )
        title = f"{arm.name}  |  q = [{degrees}] (deg / m)"
    _label_axes(ax, title)
    _apply_view(ax, view, points)

    return ax


def plot_configurations(
    arm: Arm,
    configurations: Iterable[Sequence[float]],
    labels: Sequence[str] | None = None,
    ax: "Axes3D" | None = None,
    show_frames: bool = True,
    title: str | None = None,
    view: str = "auto",
) -> "Axes3D":
    """Overlay several configurations of the same arm on one axes.

    Each configuration gets its own colour from the default matplotlib cycle,
    and the end-effector positions are joined implicitly by their markers --
    handy for seeing how the tip sweeps as one joint is driven.

    Args:
        arm: The kinematic chain.
        configurations: Iterable of joint vectors, each with ``n`` entries.
        labels: Optional legend labels, one per configuration. Defaults to the
            joint angles in degrees.
        ax: Existing 3D axes to draw into. A new figure is created when
            ``None``.
        show_frames: Draw coordinate triads for every pose. Defaults to
            ``True``; consider ``False`` for a busy plot.
        title: Axes title. Defaults to naming the arm and the pose count.
        view: Camera angle; see :func:`plot_arm`. Chosen once from the union of
            all configurations so the overlay stays consistent.

    Returns:
        Axes3D: The axes that were drawn into.
    """
    configurations = [arm.validate_joint_angles(q) for q in configurations]
    if labels is not None and len(labels) != len(configurations):
        raise ValueError("`labels` must have one entry per configuration")

    if ax is None:
        ax = _new_axes()

    palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    handles = []
    all_points = [
        np.array([T[:3, 3] for T in frame_transforms(arm, q)]) for q in configurations
    ]

    # One triad size for the whole overlay: per-configuration scaling would
    # make identical frames render at different sizes on the same axes.
    overlay_extent = float(np.max(np.ptp(np.vstack(all_points), axis=0)))
    frame_scale = 0.11 * (overlay_extent if overlay_extent > 1e-9 else 1.0)

    for i, q in enumerate(configurations):
        color = palette[i % len(palette)]
        plot_arm(
            arm,
            q,
            ax=ax,
            show_frames=show_frames,
            frame_scale=frame_scale,
            label_joints=False,
            color=color,
            alpha=0.9,
            title="",
        )

        if labels is not None:
            label = labels[i]
        else:
            label = "q = [" + ", ".join(f"{np.degrees(v):.0f}" for v in q) + "] deg"
        handles.append(plt.Line2D([0], [0], color=color, linewidth=3, label=label))

    stacked = np.vstack(all_points)
    _set_equal_aspect(ax, stacked)
    _label_axes(ax, title or f"{arm.name}  |  {len(configurations)} configurations")
    _apply_view(ax, view, stacked)
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.9)

    return ax


def animate_trajectory(
    arm: Arm,
    trajectory: Sequence[Sequence[float]],
    interval_ms: int = 60,
    show_frames: bool = True,
    trace_tip: bool = True,
    view: str = "auto",
):
    """Animate the arm sweeping through a joint-space trajectory.

    Args:
        arm: The kinematic chain.
        trajectory: Sequence of joint vectors, one per animation frame.
        interval_ms: Delay between frames in milliseconds. Defaults to ``60``.
        show_frames: Draw coordinate triads each frame. Defaults to ``True``.
        trace_tip: Leave a dotted trace of the end-effector path. Defaults to
            ``True``.
        view: Camera angle; see :func:`plot_arm`. Resolved once from the whole
            trajectory so the camera does not jump mid-animation.

    Returns:
        matplotlib.animation.FuncAnimation: The animation object. Keep a
        reference to it -- matplotlib discards animations that are garbage
        collected -- then call ``plt.show()`` or ``anim.save(...)``.
    """
    from matplotlib.animation import FuncAnimation

    trajectory = [arm.validate_joint_angles(q) for q in trajectory]
    if not trajectory:
        raise ValueError("`trajectory` must contain at least one configuration")

    tip_path = np.array([forward_kinematics(arm, q).position for q in trajectory])
    all_points = np.vstack(
        [np.array([T[:3, 3] for T in frame_transforms(arm, q)]) for q in trajectory]
    )

    ax = _new_axes()

    # Resolve "auto" against the whole trajectory: a single frame that happens
    # to be planar must not flip the camera for that frame alone.
    if view == "auto":
        span = np.ptp(all_points, axis=0)
        view = "top" if span[2] / max(float(span.max()), 1e-12) < 1e-6 else "iso"

    def update(frame_index: int):
        ax.clear()
        plot_arm(
            arm,
            trajectory[frame_index],
            ax=ax,
            show_frames=show_frames,
            title=f"{arm.name}  |  frame {frame_index + 1}/{len(trajectory)}",
            view=view,
        )
        if trace_tip:
            visible = tip_path[: frame_index + 1]
            ax.plot(
                visible[:, 0], visible[:, 1], visible[:, 2],
                linestyle=":", color="#ff7f0e", linewidth=1.4,
            )
        # Re-impose a fixed view box so the arm does not jitter between frames.
        _set_equal_aspect(ax, all_points)
        return ()

    return FuncAnimation(
        ax.figure, update, frames=len(trajectory), interval=interval_ms, blit=False
    )
