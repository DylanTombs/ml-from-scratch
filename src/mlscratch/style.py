"""Shared dark plot theme. Call apply_style() before building any figure."""

import matplotlib.pyplot as plt

BACKGROUND = "#05060a"

THEME = {
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "savefig.facecolor": BACKGROUND,
    "axes.edgecolor": "#2a2d36",
    "grid.color": "#16181f",
    "font.family": "monospace",
    "font.size": 9,
}


def apply_style() -> None:
    """Switch matplotlib to the dark theme used by every animation."""
    plt.style.use("dark_background")
    plt.rcParams.update(THEME)


def hide_3d_panes(ax) -> None:
    """Transparent panes and faint grid lines for a 3D axis."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0, 0, 0, 0))
        axis._axinfo["grid"].update(color=(1, 1, 1, 0.12))
        axis.set_tick_params(colors=(1, 1, 1, 0.3), labelsize=7)
