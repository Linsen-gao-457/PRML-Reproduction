"""Discrete Bayesian network: exact inference and ancestral sampling.

Uses the fuel-gauge network of Section 8.2.1 to show "explaining away":
observing an empty gauge raises the probability of an empty tank, and then
also observing a flat battery lowers it again.

Run from the repository root with
``python -m chapters.ch08.discrete_bayesian_network``.
"""

import matplotlib.pyplot as plt
import numpy as np

from chapters.ch08.graph_drawing import draw_dag
from prml.graphical_models import DiscreteBayesianNetwork
from prml.utils.config import load_config
from prml.utils.path import CONFIGS_DIR, PROJECT_ROOT
from prml.utils.plotting import save_figure

QUERIES = [
    ("$p(F=0)$", {}),
    ("$p(F=0 \\mid G=0)$", {"G": 0}),
    ("$p(F=0 \\mid G=0, B=0)$", {"G": 0, "B": 0}),
]


def rejection_estimate(network, samples, evidence):
    """Estimate p(F=0 | evidence) from the samples that match the evidence."""
    keep = np.ones(len(samples), dtype=bool)
    for node, state in evidence.items():
        keep &= samples[:, network.nodes.index(node)] == state
    kept = samples[keep, network.nodes.index("F")]
    return np.mean(kept == 0) if kept.size else np.nan, kept.size


def create_figure(network, samples, config):
    plot = config["plot"]
    figure, (graph_axis, bar_axis, trace_axis) = plt.subplots(
        1,
        3,
        figsize=plot["figure_size"],
        layout="constrained",
        gridspec_kw={"width_ratios": [0.7, 1.2, 1.2]},
    )

    draw_dag(
        graph_axis,
        network.graph,
        plot["positions"],
        observed={"G"},
        labels={"B": "$B$", "F": "$F$", "G": "$G$"},
    )
    graph_axis.set_title("Battery, fuel and gauge\n(gauge observed)")

    exact = [network.query("F", evidence)[0] for _, evidence in QUERIES]
    sampled = [
        rejection_estimate(network, samples, evidence) for _, evidence in QUERIES
    ]
    positions = np.arange(len(QUERIES))
    bar_axis.bar(
        positions - 0.2,
        exact,
        0.4,
        color=plot["exact_color"],
        label="Exact (enumeration)",
    )
    bar_axis.bar(
        positions + 0.2,
        [s for s, _ in sampled],
        0.4,
        color=plot["sampled_color"],
        label="Ancestral sampling",
    )
    for x, (value, kept) in zip(positions, sampled):
        bar_axis.text(
            x + 0.2, value + 0.005, f"n={kept:,}", ha="center", va="bottom", fontsize=8
        )
    for x, value in zip(positions, exact):
        bar_axis.text(
            x - 0.2, value + 0.005, f"{value:.3f}", ha="center", va="bottom", fontsize=8
        )
    bar_axis.set_xticks(positions, [label for label, _ in QUERIES])
    bar_axis.set(
        ylabel="Probability that the tank is empty",
        title="Explaining away",
        ylim=(0, 1.2 * max(exact)),
    )
    bar_axis.legend(loc="upper left", fontsize="small")

    checkpoints = config["sampling"]["checkpoints"]
    for (label, evidence), color in zip(QUERIES[1:], ("tab:blue", "tab:green")):
        estimates = [
            rejection_estimate(network, samples[:n], evidence)[0] for n in checkpoints
        ]
        trace_axis.plot(
            checkpoints, estimates, "o-", color=color, label=f"Sampled {label}"
        )
        trace_axis.axhline(
            network.query("F", evidence)[0], color=color, linestyle="--", linewidth=1
        )
    trace_axis.set(
        xscale="log",
        xlabel="Number of ancestral samples",
        ylabel="Estimate",
        title="Rejection-sampling estimates\n(dashed: exact)",
    )
    trace_axis.legend(fontsize="small")
    return figure


def run():
    config = load_config(CONFIGS_DIR / "ch08/discrete_bayesian_network.yaml")
    spec = config["network"]
    network = DiscreteBayesianNetwork(
        spec["parents"], spec["cardinalities"], spec["cpts"]
    )
    samples = network.sample(
        config["sampling"]["n_samples"], rng=config["sampling"]["seed"]
    )

    figure = create_figure(network, samples, config)
    output = save_figure(figure, PROJECT_ROOT / config["output"])
    plt.close(figure)
    return output


def main():
    run()


if __name__ == "__main__":
    main()
