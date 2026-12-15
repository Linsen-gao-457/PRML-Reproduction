"""D-separation queries on the example graph of Section 8.2.2.

Each panel shades the observed nodes C and highlights every node that is
d-connected to A. A is independent of B given C exactly when no node of B
is highlighted.

Run from the repository root with ``python -m chapters.ch08.d_separation``.
"""

import matplotlib.pyplot as plt

from chapters.ch08.graph_drawing import draw_dag
from prml.graphical_models import DirectedAcyclicGraph
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure


def format_set(nodes):
    return ", ".join(nodes) if nodes else "\\emptyset"


def create_figure(graph, config):
    plot = config["plot"]
    queries = config["queries"]
    figure, axes = plt.subplots(
        1, len(queries), figsize=plot["figure_size"], layout="constrained"
    )
    for axis, query in zip(axes, queries):
        a, b, c = query["A"], query["B"], query["C"]
        separated = graph.is_d_separated(a, b, given=c)
        reachable = graph.reachable(a, given=c) - set(a)
        draw_dag(
            axis,
            graph,
            config["graph"]["positions"],
            observed=set(c),
            colors={node: plot["reachable_color"] for node in reachable},
        )
        axis.set_title(
            f"Is ${format_set(a)} \\perp {format_set(b)} \\mid {format_set(c)}$?\n"
            + ("Yes: d-separated" if separated else "No: not d-separated"),
            color="black" if separated else "#c44e52",
        )
    figure.supxlabel("Shaded: observed.  Orange: d-connected to the first set.")
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/d_separation.yaml")
    graph = DirectedAcyclicGraph(config["graph"]["parents"])

    figure = create_figure(graph, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
