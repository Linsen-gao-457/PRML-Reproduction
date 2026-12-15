"""Small Matplotlib helpers for drawing graphical models."""

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

NODE_RADIUS = 0.32


def _shorten(start, end, start_gap, end_gap):
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = (end - start) / np.linalg.norm(end - start)
    return start + start_gap * direction, end - end_gap * direction


def draw_edge(
    axis,
    start,
    end,
    *,
    directed=True,
    color="black",
    linestyle="-",
    linewidth=1.5,
    start_gap=NODE_RADIUS,
    end_gap=NODE_RADIUS,
):
    """Draw an arrow or line between two node centers."""
    a, b = _shorten(start, end, start_gap, end_gap)
    axis.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>" if directed else "-",
            mutation_scale=16,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def draw_node(
    axis,
    position,
    label,
    *,
    shaded=False,
    color="white",
    edgecolor="black",
    radius=NODE_RADIUS,
    fontsize=13,
):
    """Draw a variable node; observed nodes are shaded as in PRML."""
    axis.add_patch(
        Circle(
            position,
            radius,
            facecolor="#b8b8b8" if shaded else color,
            edgecolor=edgecolor,
            linewidth=1.5,
            zorder=2,
        )
    )
    axis.text(*position, label, ha="center", va="center", fontsize=fontsize, zorder=3)


def draw_factor(axis, position, label=None, *, size=0.3, fontsize=10):
    """Draw a factor node as a small filled square."""
    x, y = position
    axis.add_patch(
        Rectangle((x - size / 2, y - size / 2), size, size, facecolor="black", zorder=2)
    )
    if label:
        axis.text(
            x + 0.6 * size,
            y - 0.6 * size,
            label,
            ha="left",
            va="top",
            fontsize=fontsize,
        )


def draw_dag(axis, graph, positions, *, observed=(), labels=None, colors=None):
    """Draw a :class:`DirectedAcyclicGraph` with fixed node positions."""
    labels = labels or {}
    colors = colors or {}
    for parent, child in graph.edges:
        draw_edge(axis, positions[parent], positions[child])
    for node in graph.nodes:
        draw_node(
            axis,
            positions[node],
            labels.get(node, f"${node}$"),
            shaded=node in observed,
            color=colors.get(node, "white"),
        )
    finish_axis(axis, positions.values())


def finish_axis(axis, points, margin=0.6):
    """Equal aspect, hidden axes, and limits that fit all node positions."""
    points = np.asarray(list(points), float)
    axis.set_xlim(points[:, 0].min() - margin, points[:, 0].max() + margin)
    axis.set_ylim(points[:, 1].min() - margin, points[:, 1].max() + margin)
    axis.set_aspect("equal")
    axis.axis("off")
