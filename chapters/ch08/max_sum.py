"""Max-sum algorithm: the most probable joint state of a tree.

Picking each variable's most probable value separately does not, in general,
give the most probable joint state (Section 8.4.5). The left panel shows a
two-variable table where they differ; the right panel compares the max-sum
path through a chain with the per-node maximizers of the marginals.

Run from the repository root with ``python -m chapters.ch08.max_sum``.
"""

import matplotlib.pyplot as plt
import numpy as np

from prml.graphical_models import ChainMRF, Factor, FactorGraph
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure
from prml.utils.random import create_rng


def chain_factor_graph(n_nodes, n_states, coupling, rng):
    names = [f"x{n + 1}" for n in range(n_nodes)]
    factors = [Factor((names[0],), np.exp(coupling * rng.standard_normal(n_states)))]
    factors += [
        Factor((a, b), np.exp(coupling * rng.standard_normal((n_states, n_states))))
        for a, b in zip(names, names[1:])
    ]
    return FactorGraph({name: n_states for name in names}, factors)


def plot_table(axis, table, plot):
    graph = FactorGraph({"x": 2, "y": 2}, [Factor(("x", "y"), table)])
    assignment, _ = graph.max_sum()
    marginals = graph.sum_product()
    marginal_best = (marginals["x"].argmax(), marginals["y"].argmax())

    axis.imshow(
        table.T, origin="lower", cmap=plot["cmap"], vmin=0, vmax=table.max() * 1.4
    )
    for x in range(2):
        for y in range(2):
            axis.text(x, y, f"{table[x, y]:.1f}", ha="center", va="center", fontsize=14)
    axis.plot(
        assignment["x"],
        assignment["y"],
        "s",
        ms=60,
        mfc="none",
        mec=plot["map_color"],
        mew=3,
        label="Max-sum (joint maximum)",
    )
    axis.plot(
        *marginal_best,
        "o",
        ms=52,
        mfc="none",
        mec=plot["marginal_color"],
        mew=3,
        label="Maxima of the marginals",
    )
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel="$x$",
        ylabel="$y$",
        title=f"$p(x, y)$:  $p(x)$ = {np.round(marginals['x'], 2)},  "
        f"$p(y)$ = {np.round(marginals['y'], 2)}",
    )
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        fontsize="small",
        markerscale=0.25,
    )


def plot_chain(axis, graph, plot):
    marginals = graph.sum_product()
    assignment, _ = graph.max_sum()
    n = len(graph.variables)
    image = np.array([marginals[v] for v in graph.variables])
    map_path = [assignment[v] for v in graph.variables]
    marginal_path = [marginals[v].argmax() for v in graph.variables]

    # The full joint has K^N entries, so get log Z from chain message passing.
    unary = [graph.factors[0].table] + [
        np.ones(graph.cardinalities[v]) for v in graph.variables[1:]
    ]
    log_z = ChainMRF([f.table for f in graph.factors[1:]], unary).log_partition

    def log_prob(path):
        states = dict(zip(graph.variables, path))
        return (
            sum(
                np.log(f.table[tuple(states[v] for v in f.variables)])
                for f in graph.factors
            )
            - log_z
        )

    axis.imshow(
        image.T, origin="lower", aspect="auto", cmap=plot["cmap"], vmin=0, vmax=1
    )
    steps = np.arange(n)
    axis.plot(
        steps,
        map_path,
        "s-",
        color=plot["map_color"],
        lw=2,
        ms=8,
        label=f"Max-sum path, log p = {log_prob(map_path):.2f}",
    )
    axis.plot(
        steps,
        marginal_path,
        "o--",
        color=plot["marginal_color"],
        lw=1.5,
        ms=6,
        label=f"Per-node maxima, log p = {log_prob(marginal_path):.2f}",
    )
    differ = sum(a != b for a, b in zip(map_path, marginal_path))
    axis.set(
        xticks=steps,
        xticklabels=steps + 1,
        yticks=range(image.shape[1]),
        xlabel="Node $n$",
        ylabel="State",
        title=f"Chain of {n} nodes (background: marginals); {differ} nodes differ",
    )
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize="small")


def create_figure(table, graph, config):
    plot = config["plot"]
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=plot["figure_size"],
        layout="constrained",
        gridspec_kw={"width_ratios": [0.8, 1.6]},
    )
    plot_table(left, table, plot)
    plot_chain(right, graph, plot)
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/max_sum.yaml")
    table = np.asarray(config["two_variable_table"], dtype=float)
    spec = config["chain"]
    rng = create_rng(seed=spec["seed"])
    graph = chain_factor_graph(spec["n_nodes"], spec["n_states"], spec["coupling"], rng)

    figure = create_figure(table, graph, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
