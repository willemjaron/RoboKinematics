"""Visualization helpers for RoboKinematics.

Thin matplotlib layer over :mod:`kinematics`. Importing this package pulls in
matplotlib, so keep it out of any code path that must stay headless.
"""

from .visualizer import (
    animate_trajectory,
    draw_frame,
    plot_arm,
    plot_configurations,
)

__all__ = [
    "plot_arm",
    "plot_configurations",
    "draw_frame",
    "animate_trajectory",
]
