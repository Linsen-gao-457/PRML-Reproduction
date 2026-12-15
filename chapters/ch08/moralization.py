"""Moralization: convert a directed graph into an undirected moral graph.

Parents that share a child are joined ("married"), then all arrows lose
their direction (Section 8.3.4). Each node and its parents then form a
clique, so every conditional ``p(x_k | pa_k)`` fits one clique potential.

Run from the repository root with ``python -m chapters.ch08.moralization``.
"""

import matplotlib.pyplot as plt

from chapters.ch08.graph_drawing import draw_dag, draw_edge, draw_node, finish_axis
from prml.graphical_models import DirectedAcyclicGraph
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure


def label(node):
    return f"${node[0]}_{node[1:]}$"


def create_figure(graph, config):
    plot = config["plot"]
    positions = config["graph"]["positions"]
    moral = graph.moralize()
    married = {frozenset(edge) for edge in graph.married_pairs()}

    figure, (left, right) = plt.subplots(
        1, 2, figsize=plot["figure_size"], layout="constrained"
    )
    draw_dag(left, graph, positions, labels={n: label(n) for n in graph.nodes})
    left.set_title("Directed graph")

    for u, v in moral.edges:
        is_married = frozenset((u, v)) in married
        draw_edge(
            right,
            positions[u],
            positions[v],
            directed=False,
            color=plot["married_color"] if is_married else "black",
            linestyle="--" if is_married else "-",
            linewidth=2.0 if is_married else 1.5,
        )
    for node in moral.nodes:
        draw_node(right, positions[node], label(node))
    finish_axis(right, positions.values())
    right.set_title(f"Moral graph ({len(married)} married pairs dashed)")
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/moralization.yaml")
    graph = DirectedAcyclicGraph(config["graph"]["parents"])

    figure = create_figure(graph, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
