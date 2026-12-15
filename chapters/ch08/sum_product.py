"""Sum-product algorithm on the tree factor graph of Figure 8.51.

Marginals from two passes of messages are compared with brute-force sums of
the full joint, without evidence and with an observed variable.

Run from the repository root with ``python -m chapters.ch08.sum_product``.
"""

import matplotlib.pyplot as plt
import numpy as np

from chapters.ch08.graph_drawing import draw_edge, draw_factor, draw_node, finish_axis
from prml.graphical_models import Factor, FactorGraph
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure
from prml.utils.random import create_rng


def label(node):
    return f"${node[0]}_{node[1:]}$"


def create_graph(spec, rng):
    cards = spec["cardinalities"]
    factors = [
        Factor(scope, rng.random([cards[v] for v in scope]) + 0.1, name=name)
        for name, scope in spec["factors"].items()
    ]
    return FactorGraph(cards, factors)


def draw_factor_graph(axis, graph, plot, observed):
    variables, factors = plot["variable_positions"], plot["factor_positions"]
    for factor in graph.factors:
        for variable in factor.variables:
            draw_edge(
                axis,
                factors[factor.name],
                variables[variable],
                directed=False,
                start_gap=0.0,
            )
    for factor in graph.factors:
        draw_factor(axis, factors[factor.name], f"$f_{factor.name[1]}$")
    for variable in graph.variables:
        draw_node(
            axis, variables[variable], label(variable), shaded=variable in observed
        )
    finish_axis(axis, list(variables.values()) + list(factors.values()))


def compare_bars(axis, graph, evidence, plot):
    sum_product = graph.sum_product(evidence)
    brute_force = graph.brute_force_marginals(evidence)
    ticks, tick_labels, x = [], [], 0.0
    for variable in graph.variables:
        k = graph.cardinalities[variable]
        positions = x + np.arange(k)
        axis.bar(
            positions - 0.2,
            sum_product[variable],
            0.4,
            color=plot["sum_product_color"],
            label="Sum-product" if x == 0 else None,
        )
        axis.bar(
            positions + 0.2,
            brute_force[variable],
            0.4,
            color=plot["brute_force_color"],
            label="Brute force" if x == 0 else None,
        )
        ticks += list(positions)
        tick_labels += [f"{label(variable)}={s}" for s in range(k)]
        x += k + 1
    axis.set_xticks(ticks, tick_labels, rotation=60, fontsize=8)
    axis.set(ylim=(0, 1), ylabel="Marginal probability")
    error = max(
        np.max(np.abs(sum_product[v] - brute_force[v])) for v in graph.variables
    )
    return error


def create_figure(graph, config):
    plot = config["plot"]
    evidence = config["evidence"]
    figure, axes = plt.subplots(
        1,
        3,
        figsize=plot["figure_size"],
        layout="constrained",
        gridspec_kw={"width_ratios": [0.9, 1.2, 1.2]},
    )
    draw_factor_graph(axes[0], graph, plot, observed=set(evidence))
    axes[0].set_title("Tree factor graph (Figure 8.51)")

    error = compare_bars(axes[1], graph, None, plot)
    axes[1].set_title(f"No evidence\nmax |difference| = {error:.1e}")
    axes[1].legend(fontsize="small")

    error = compare_bars(axes[2], graph, evidence, plot)
    observed = ", ".join(f"{label(v)}={s}" for v, s in evidence.items())
    axes[2].set_title(f"Given {observed}\nmax |difference| = {error:.1e}")
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/sum_product.yaml")
    rng = create_rng(seed=config["graph"]["seed"])
    graph = create_graph(config["graph"], rng)

    figure = create_figure(graph, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
